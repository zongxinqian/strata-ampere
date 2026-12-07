# Strata-Ampere v2.4 里程碑 1：`PhaseSwap` 轮间热替换生产合入设计

- **目标仓库**：`d:\Strata\work\strata-ampere`（当前基线 `v2.3.0+`，`STRATA_TP2=1` 双改卡 RTX 3080 20G + TR 3960X）
- **实证依据**：`d:\Strata\work\qwen38-roofline-lab` Milestone 4 (`results/m4_phaseswap.json`)
- **总路线（方案 A，分 4 阶段稳健合入）**：
  1. **M1 `PhaseSwap`（本文档）**：T=1/T=2 双 Profile 持久化 + `48 GB/s` 双 PCIe QD=2 抢占式轮间热替换 + 无缝接力在线 `adapt()`。
  2. **M2 `StreamPrefill`**：双独立 PCIe QD=2 流式 + `0-ULP` `sm_86` `imma` 分组 MoE Prefill（200K 压至 `35–41s`）。
  3. **M3 `AmpereMega (Q8_1+dp4a)`**：将 68-SM 持久化 GDN+HC 融合内核投影升级为 `Q8_1+dp4a`，真机跑赢 `v2.3.0` 后接入。
  4. **M4 `PipeSpec Mode A`**：打通 `STRATA_TP2=1` 多槽位并发 GPU/CPU 乒乓流水（`B=2..4` 吞吐 `1.45×–1.67×`）。

---

## 1. 意图与背景

在 `Qwen3.8-Flash-Next-UD-Q4_K_XL`（48 层 × 512 专家，104 GiB）的双 3080 20G（`STRATA_TP2=1`，约 `9,656` 个 VRAM 专家槽位）生产部署中：
- 现有 `strata-ampere` 只有**单一** learned profile（`<expert_profile>.learned`）与单一 `heat` 向量，把 `T=1`（直答/代码）和 `T=2`（`<think>` 循环推理）的路由热度混在一起。
- 实测表明，T=1 与 T=2 之间最优常驻专家池存在 **`2,367` 个专家差异**（跨阶段直接切换会导致 **`-8.00 / -12.74 pp`** 命中率断崖）。
- 实验室实测已证明：利用双独立 PCIe 4.0 x16（QD=2 聚合 `48.29 GB/s`），仅拷贝差集 `2,367` 个专家耗时仅 **`153.36 ms`**，可实现 `< 1 ms` 抢占中止且 `0` 撕裂槽位；将其作为**轮间预热**并与在线 `adapt()` 协同后，首轮命中率实测净增 **`+1.51 / +3.05 pp`**，全程净增 **`+0.43 / +0.75 pp`**。

---

## 2. 目标、非目标与底线

### 目标（Goals）
1. **双阶段独立画像与持久化**：将 T=1（`loop_passes == 1`）与 T=2（`loop_passes >= 2`）的路由热度分桶累计，并分别原子落盘为标准 `STRP` v1 格式的 `<expert_profile>.t1.learned` 与 `<expert_profile>.t2.learned`（不破坏原有 `<expert_profile>.learned` 兼容性）。
2. **48 GB/s 抢占式双卡 QD=2 轮间热替换**：在 `STRATA_TP2=1` + `PinnedArena` 模式下，通过 `adapt_stream`（GPU0）与 `tp1->adapt_stream`（GPU1）并行以 QD=2 小分块批量 H2D 仅拷贝 `target \ (res0 ∪ res1)` 差集；若在空闲预热期间有新请求到达 stdin，必须在 **`< 5 ms`** 内安全中止并提交所有已完成分块。
3. **三档大小类与最小层配额硬约束**：严格遵守 `open_sized` 槽位大小约束（每个替换必须满足 `blob_bytes(in_layer) == blob_bytes(out_layer)`，覆盖 `UD-Q4_K_XL` 的 `3.072 / 3.584 / 3.994 MB` 三档）以及每层 `min_layer_slots = 32` 下限；GPU0 与 GPU1 严格互斥（无重复常驻）。
4. **无缝接力在线 `adapt()`**：每次 PhaseSwap 提交后，同步刷新全部 5 张设备常驻表（GPU0 `d_res` / `d_res_self` / `d_res_peer`、GPU1 `tp1->d_res` / `tp1->d_res_peer`），并用目标阶段画像热度重种 `drive.d.usage`（及 `drive.d.usage_floor`），防止首轮 `adapt()` 把刚换入的专家当成 `u <= 0.15` 死槽误逐出。
5. **严格数学等价与可回退**：零权重修改、零算子数值改动，默认由环境变量 `STRATA_PHASE_SWAP=0` 关闭（真机验收通过后在生产配置设为 `1`）。`STRATA_PHASE_SWAP=0` 与 `v2.3.0` 100% 逐 token SHA 一致；`STRATA_PHASE_SWAP=1` 保证 VRAM 槽位与 `PinnedArena` 逐字节完全一致（`VERIFY=1` 读回 0 差异），且 teacher-forced logits/PPL 与任务准确率（needle/tool）严格等价（注：因 `strata-ampere` GPU 核与 CPU AVX2 核累加顺序存在微弱浮点舍入差异，命中率提升后贪心近并列 token 偶发跳变属于 `STRATA_ADAPT_XLAYER` 同款已知物理现象，不作为权重等价失败）。

### 非目标（Non-Goals）
- 不实现轮中并发 RCU 替换（Regime 2 暂不合入）。
- 不实现 T=1 内部静态子阶段切换（实验室已证伪 `-1.273 pp`）。
- 不改造单卡非 TP2、`--peer-device`、`FileExpertSource` 补集模式（`--resident-experts`）、`STRATA_EXPERT_NIBBLE=1` 封箱缓存或 `--batch` 批处理模式（遇到这些模式时 PhaseSwap 自动静默跳过）。

### 底线（Anti-Goals）
- 任何情况下（正常完成、提前抢占、`STOP` 中断、CUDA 错误）**绝不允许出现撕裂槽位（torn slot）或 5 张设备常驻表不一致**。
- 空闲预热被新 `GEN` 抢占时，额外阻塞延迟不得超过 `5 ms`。
- 严格遵守工作日北京时间 `08:00–18:00` 禁止操作 `192.168.10.91` 算力的红线：白天仅本地编码与 CPU 单测，18:00 后再做远端真机编译与 A/B 门控验收。

---

## 3. 架构方案对比

| 方案 | 做法 | 权衡 | 结论 |
|---|---|---|---|
| **方案 1（选定）：复用现有 `xcache` + `tp1->cache` 原地 QD=2 分块替换** | 仅在两轮对话之间（无 verify window 在飞）执行；将双卡差集切分为 8 专家/卡/半块（约 `49 MB ≈ 1.0 ms`），在现有 `adapt_stream` / `tp1->adapt_stream` 上以双事件 QD=2 流水拷贝；每块 sync 后立即提交到 `host_res` / `tp1->host_res`，结束或抢占收尾后统一调用 `res_upload_ex(false)` 刷新 5 张设备表 | **零额外显存占用**（不牺牲常驻槽位数）；与 `open_sized` 变长槽位天然兼容；抢占最多等待 2 个半块（`≤ 2 ms < 5 ms`）即可保证 `0` 撕裂 | **采用** |
| 方案 2：独立 Reserve VRAM Bank + RCU 快照表 | 复刻实验室每卡额外预留 64×3 档 reserve slots 的双缓冲池 | 每卡白白损失 ~`384–450 MiB` 显存（少常驻 ~130 个专家），且轮间本来没有并发读核，纯属过度设计 | 放弃 |
| 方案 3：魔改现有 `STRATA_ADAPT_IDLE_SWAPS` | 在轮末循环多跑几次 `adapt()` | 缺乏双阶段独立画像，且 `STRATA_ADAPT_IDLE_SWAPS` 不可被 stdin 抢占、逐轮重排开销高、无法精确只拷贝差集 | 放弃 |

---

## 4. 详细设计

### 4.1 开关与配置（全部默认安全，独立可控）
新增纯 C++20 无 CUDA 头文件 `include/strata/core/phase_swap.hpp`，通过环境变量解析 `PhaseSwapConfig`：
- `STRATA_PHASE_SWAP=0|1`（默认 `0`，真机门控验证通过后在生产配置开启 `1`）：总开关。
- `STRATA_PHASE_SWAP_IDLE=0|1`（默认 `1`，随总开关生效）：允许在 `loop_think_only=1` 轮末（刚由 T=2 切到 T=1 完成回答后）于 `DONE` 之后抢占式后台预热回 T=2。
- `STRATA_PHASE_SWAP_CHUNK=8`（范围 `1..64`）：每卡每个 QD=2 半块的专家数（默认 `8` 专家/卡 = 双卡 `16` 专家 ≈ `49 MB ≈ 1.02 ms`，抢占等待最多 2 个半块 ≈ `2.0 ms`）。
- `STRATA_PHASE_SWAP_MIN_DIFF=64`：差集小于该阈值时跳过本次替换，避免无意义抖动。
- `STRATA_PHASE_SWAP_MAX=0`（默认 `0` 不限）：可选单次最多替换专家数上限（便于灰度调试）。
- `STRATA_PHASE_SWAP_MIN_LAYER_SLOTS=32`：逐出保护下限，确保每层至少保留 32 个常驻槽位（与 `tp2_plan_balanced_swaps` 一致）。
- `STRATA_PHASE_SWAP_MIN_SAVE_UPDATES=8`：某阶段至少累计 8 次**解码期** `adapt()` 更新才落盘覆盖 `.t{1,2}.learned`，防止超短测试回合覆盖长期积累的成熟画像。
- `STRATA_PHASE_SWAP_PRIOR_WEIGHT=50.0`：重启后先验排名与本次会话累计热度的平滑混合等效权重（等效 ~50 轮解码窗口，既保证重启首轮不洗掉 9,000+ 未触发专家，又允许持续会话自然适应新工作负载）。
- `STRATA_PHASE_SWAP_VERIFY=0|1`（默认 `0`）：调试验证模式，提交后把新换入槽位 D2H 读回与 `PinnedArena` 逐字节比对（用于 18:00 真机门控验证）。
- `STRATA_PHASE_PROFILE_T1` / `STRATA_PHASE_PROFILE_T2`：显式指定 T=1 / T=2 画像路径；未设置且存在 `--expert-profile` 时，默认派生为 `<expert_profile>.t1.learned` 与 `<expert_profile>.t2.learned`。

### 4.2 模块 1：双阶段画像管理（`PhaseProfileStore`，位于 `phase_swap.hpp`）
- 维护两套阶段状态 `phase ∈ {0 (T1), 1 (T2)}`：
  - `heat[2]`：`n_layers × n_expert` 双精度累计热度（**仅吸收解码期 `AdaptCaller::Decode` 的 `drive.d.usage`**，隔离 prefill prewarm 与 idle swap，避免 prompt 路由污染 decode 画像）。
  - `updates[2]`：该阶段累计吸收的解码期 `adapt()` 轮次计数。
  - `ranked[2]`：该阶段当前最优 `(layer, expert)` 降序排名表；`has_profile(p)` 只要 `!ranked[p].empty()` 即为真（冷启动与热启动均生效）。
  - `prior[2]`：在 `generate.cpp:8275` 原地加权之前先快照一份原始未加权 `base_profile`（不依赖 `--expert-profile-save` 是否开启）。若磁盘上存在合法 `.t1.learned` / `.t2.learned` 则直接加载为对应 `prior[p]` 与 `ranked[p]`；否则 `prior[T1] = base_profile`，`prior[T2]` 按与 `generate.cpp:8277-8316` 相同的 core-layer 加权公式从 `base_profile` 派生，保证冷启动首轮即有合理 T=1/T=2 区分度。
- **不污染的独立排名函数 `rank_phase_profile(...)`**（替代 `rank_learned_profile`）：
  - 绝不把当前实时 `host_res ∪ tp1->host_res` 传给阶段排名（否则 `loop_think_only=1` 在 `DONE` 时已漂移到 T=1，会把 T=1 专家硬顶到 `.t2.learned` 头部）。
  - 按 `score[i] = prior_scale * (1.0 / pow(prior_rank[i] + 256.0, 0.85)) + heat[p][i]` 降序稳定排序（`prior_scale` 按 `prior_weight` 标定为约 50 轮解码热度量级）。
  - 每次回合结束（`DONE` 之后，仅当 `updates[p] >= min_save_updates` 且本轮有新增）及 `QUIT`/EOF 时，刷新 `ranked[p]` 并用原子写入 `write_expert_profile` 更新 `<expert_profile>.t1.learned` / `.t2.learned`（保留既有 `<expert_profile>.learned` 逻辑不变）。
- **启动常驻与初始 `active_phase`**：
  - 保持现有启动 VRAM 预填充路径 100% 不变（零启动风险）。
  - 若目标默认阶段已从磁盘加载了独立的 `.t1.learned` / `.t2.learned`，则初始化 `active_phase = -1`（首次 `GEN` 自动按真实 `target_phase` 对齐差集）；若为冷启动（无 `.t{1,2}.learned`），启动已按 `req_la.loaded() && num_passes >= 2` 装载对应先验，则初始化 `active_phase = (req_la.loaded() && req_la.num_passes >= 2) ? 1 : 0`。

### 4.3 模块 2：精确差集与同尺寸双卡均衡规划器（`plan_phase_swap`）
输入：
- 当前 `res0`（GPU0 `host_res`）、`res1`（GPU1 `tp1->host_res`）
- 目标排名 `target_ranked`
- 每层字节数 `layer_blob_bytes[n_layers]`（与 `open_sized` 一致）
- 保护参数 `min_layer_slots`、`max_swaps`

算法（纯 CPU，时间复杂度 `O(N log N)`，`N = 24,576`，耗时 `< 1 ms`）：
1. **统计当前各尺寸桶容量与层计数**：
   - 按 `blob_bytes(l)` 分桶（例如 `UD-Q4_K_XL` 自动识别出 `3072000` / `3584000` / `3993600` 三个桶，完全不硬编码具体数字，兼容任意量化）。
   - 统计每个尺寸桶 `b` 内，GPU0 当前持有的总槽位数 `cap0[b]` 与 GPU1 当前持有的总槽位数 `cap1[b]`，总容量 `cap[b] = cap0[b] + cap1[b]`。
2. **在每个尺寸桶 `b` 内构造目标常驻集合 `want[b]`**：
   - 按 `target_ranked` 顺序遍历属于桶 `b` 的 `(l, e)`，先保留每层保底的 `min_layer_slots`（优先选目标排名靠前者，防止某层被抽空），再按目标排名填满至 `cap[b]`。
3. **计算真实差集（零重复拷贝）**：
   - 已经在 GPU0 或 GPU1 常驻且属于 `want[b]` 的专家**原地不动**（即使它目前在 GPU1 而非 GPU0，也无需搬运）。
   - `incoming[b]` = 属于 `want[b]` 但 `res0[id] < 0 && res1[id] < 0` 的专家（按目标排名降序）。
   - `victims0[b]` = 当前在 GPU0（`res0[id] >= 0`）但不在 `want[b]` 的专家（按目标排名最冷优先）；同理 `victims1[b]`。
   - **恒等式保证**：因为 `|want[b]| == cap0[b] + cap1[b]` 且 GPU0/GPU1 互斥，必然有 `|incoming[b]| == |victims0[b]| + |victims1[b]|`！每个 incoming 专家必定能精准配对到一个同 `blob_bytes` 的 victim 槽位！
4. **双卡负载均衡配对**：
   - 将所有桶的 `(incoming, victim)` 汇总为 `gpu0_ops` 和 `gpu1_ops`（每项 `PhaseSwapOp{in_layer, in_expert, out_layer, out_expert, slot, blob_bytes}`），各按目标优先级（越热越先拷）排序，确保即使中途被抢占，最热的专家也已经优先落盘进 VRAM！
   - 若 `gpu0_ops.size() + gpu1_ops.size() < min_diff`，返回空计划跳过。若设置 `max_swaps > 0`，按两卡当前比例截断 `gpu0_ops` / `gpu1_ops`。

### 4.4 模块 3：QD=2 抢占式执行器（`execute_phase_swap_qd2`）
为了同时实现 `48 GB/s` 满速与 `< 5 ms` 安全抢占且**纯 CPU 可测**，将核心状态机写成模板/回调驱动函数：
- 将 `gpu0_ops` 与 `gpu1_ops` 按每步 `chunk_per_gpu`（默认 `8`）切片为 `n_chunks = max(ceil(|ops0|/C), ceil(|ops1|/C))` 个并行半块。
- 维护深度 `QD = 2` 的环形在飞队列（对应 GPU0 的 `ps_ev0[0..1]` 与 GPU1 的 `ps_ev1[0..1]`）：
  ```
  for c = 0 .. n_chunks - 1:
      if should_abort():
          aborted = true
          break
      // 若 QD=2 队列已满，先同步并提交 c - 2
      if inflight == 2:
          sync_chunk(ring[head])
          commit_chunk(ring[head], res0, res1)   // 更新 host_res / tp1->host_res
          pop head
      // 双卡并发提交半块 c（全部写入 victim 的原 slot）
      issue_gpu0_chunk(ops0_slice(c), ev0[slot_id])
      issue_gpu1_chunk(ops1_slice(c), ev1[slot_id])
      push chunk c into ring
  // 无论正常结束还是 aborted，必须把已发出（<= 2 个）的在飞半块全部 sync + commit！
  while inflight > 0:
      sync_chunk(ring[head])
      commit_chunk(ring[head], res0, res1)
      pop head
  ```
- **零撕裂不变量证明**：
  - 只有 `issue` 过的半块才会改写对应 victim 的 VRAM slot；
  - 任何 `issue` 过的半块在函数返回前都**必然**完成 `sync_chunk`（CUDA `cudaEventSynchronize`）并随后立即 `commit_chunk`（把 `res[out] = -1, res[in] = slot`）；
  - 未 `issue` 的半块从未触碰 VRAM，其 victim 保持完好且在 `res0/res1` 中继续保持有效。
  - 若 `issue` 或 `sync` 发生 CUDA 错误，立即停止发新块、记录错误并标记对应在飞 victim 为 `kNotResident`（降级回 CPU 计算，绝不让损坏槽位保留在 `res0/res1` 中）。

### 4.5 模块 4：`drive.d.usage` 接力重种（`reseed_usage_after_phase_swap`）
每次 PhaseSwap 提交 `committed > 0` 后，紧接着在进入下一轮前执行：
- 对刚换出的 `out` 专家：将其 `drive.d.usage[out]` 衰减（乘 `0.25f`），避免被 `adapt()` 第一轮又抢回来。
- 对刚换入的 `in` 专家：按目标阶段优先级计算保护种子值 `seed = max(existing_u, floor_base + rank_bonus)`，其中 `floor_base = 2.0f`（高于 `STRATA_ADAPT_MIN_U_DEAD = 1.0` 与 `dead_v <= 0.15`），`rank_bonus ∈ [0, 3.0]` 按目标排名线性递减；若 `drive.d.usage_floor` 非空，同步更新保护下限。
- 效果：新换入专家在首轮不会被误杀，同时一旦真实对话路由出现更高频新热点，在线 `adapt()` 仍能正常胜出接管。

### 4.6 `src/program/generate.cpp` 精确接入点
1. **`StdinShared` 零锁抢占信号（`generate.cpp:17168-17230`）**：
   - 增加 `std::atomic<bool> has_line{false}`：stdin 读线程在 `in_lines.push_back(...)` 后置 `true`，`next_line`/`try_next_line` 在取出后若队列空则置 `false`。
   - 空闲预热时 `should_abort()` 仅检查 `in_shared->has_line.load(acquire) || in_shared->stop_req.load(acquire)`，开销 `< 50 ns`。
2. **初始化与释放**：
   - 仅当 `cfg.enabled && tp1 != nullptr && srcp == &arena_src && !xcache.sealed() && !tp1->cache.sealed() && !batch_on()` 时激活，打印一行启动日志说明双画像加载状态。
   - 创建 GPU0 `ps_ev0[2]`、GPU1 `ps_ev1[2]`（`cudaEventDisableTiming`），退出时销毁。
3. **触发点 1 — 需求驱动跨模式切换（位于 `refill()` 恢复借出槽位之后、Decode 首 token 与 `STRATA_PREFILL_PREWARM` 之前，约 `generate.cpp:22130`）**：
   - 为什么放在 `refill()` 之后而非 prefill 之前：prefill 期间 `xcache` 与 `tp1->cache` 会借出尾部槽位作草稿缓冲并在结束时 `refill()` 拷回，若在 prefill 前替换会白白二次拷贝尾部槽位，还会被紧随其后的 `STRATA_PREFILL_PREWARM` 衰减 `0.72f` 覆盖。
   - 流程：先确保 `apply_pending(true)` 清空残余 async adapt；计算 `target_phase = (req_loop_passes >= 2) ? 1 : 0`；若 `target_phase != active_phase` 且 `phase_store.has_profile(target_phase)`：
     - 执行 `run_phase_swap(target_phase, /*preempt_on_line=*/false)`（仅响应 `stop_req`）；
     - 若 `committed > 0`：调用 `res_upload_ex(false)` 刷新全部 5 张设备表 + `reseed_usage_after_phase_swap(...)`，并在本回合跳过 `STRATA_PREFILL_PREWARM`（非切换回合 `STRATA_PREFILL_PREWARM` 原样运行）；
     - 未中止时更新 `active_phase = target_phase`。
4. **触发点 2 — `loop_think_only=1` 轮末空闲预热（`DONE` flush 之后，进入 `next_line` 之前）**：
   - 先调用 `save_phase_profiles()` 更新并原子落盘本轮达标的阶段画像。
   - 若本轮发生了 `loop_think_switched_t1`（以 T=2 起步、回答阶段切到 T=1），将 `active_phase` 标记为 `0 (T1)`；当 `cfg.idle_prewarm` 开启时，本轮跳过阻塞式的 `STRATA_ADAPT_IDLE_SWAPS`（避免二者反向打架），若 `!in_shared->has_line.load(acquire)` 则立即执行 `run_phase_swap(PhaseId::T2, /*preempt_on_line=*/true)`。
   - 若正常完成，`active_phase = 1 (T2)`；若被新请求抢占中止，`active_phase = -1`（仍立即执行 `res_upload_ex(false)` + 对已提交槽位 `reseed_usage_after_phase_swap`），下一条 `GEN` 到达时按实际 `target_phase` 精准补齐剩余差集，零撕裂、零浪费。
5. **`adapt()` 调用源标记**：为 `adapt()` 增加 `AdaptCaller` 参数（`Decode` / `PrefillPrewarm` / `Idle`），确保仅 `AdaptCaller::Decode` 更新 `phase_store.heat[exec_phase]` 与 `updates[exec_phase]`。
6. **可选 `STRATA_PHASE_SWAP_VERIFY=1` 校验**：
   - 同步完成后对每个已提交的 `PhaseSwapOp` 执行 `cudaMemcpy` D2H 读回与 `arena_src.blob_at(l, e)` `memcmp`，任意 1 字节不匹配直接报错退出。

---

## 5. 测试与验收计划

### 阶段 A：白天本地 CPU 单元测试（Windows `g++` / `cmake --preset cpu-check`，不碰远端 GPU）
新增 `tests/core/phase_swap_test.cpp` 并接入 `CMakeLists.txt`，覆盖：
1. 三档 `blob_bytes`（`3.072 / 3.584 / 3.994 MB`）尺寸类硬校验 + 跨层同桶替换 + `min_layer_slots = 32` 保底保护。
2. GPU0 / GPU1 互斥性检验 + 已在任一卡常驻专家零拷贝检验 + 双卡队列均衡检验。
3. QD=2 执行器状态机：模拟 0 块 / 1 块 / 半途 / 末块抢占中止，断言：
   - 每一个被写入的模拟 VRAM 槽位都 100% 完整且与 `res0/res1` 完全一致（`torn_slots == 0`）；
   - 未启动的槽位原字节纹丝不动且继续常驻；
   - 模拟单块 copy 失败时，失败槽位安全标为 `kNotResident`，绝不残留脏指针。
4. `PhaseProfileStore`：`STRP` v1 读写往返、T=1/T=2 热度分桶互不污染、损坏文件安全回退、`.t2.learned` 缺失时的 core-layer 加权派生。
5. `reseed_usage_after_phase_swap`：验证新换入专家的 `usage` 高于 `STRATA_ADAPT_MIN_U_DEAD`，模拟首轮 `adapt` 不会误逐出。

### 阶段 B：18:00 后远端真机门控验收（`192.168.10.91`，需遵守工作日 08:00–18:00 红线）
1. 在 `192.168.10.91` 编译 `build86/strata`（增量编译，验证零 warning/error）。
2. 开启 `STRATA_PHASE_SWAP=1 STRATA_PHASE_SWAP_VERIFY=1` 跑真实 `UD-Q4_K_XL` T=1 ↔ T=2 切换，确认 100% 字节读回通过、`0` torn slots、实测吞吐 `~48 GB/s`（`~150–160 ms`）、空闲抢占延迟 `< 5 ms`。
3. 200K Agent 多轮 T=1 ↔ T=2 实机 A/B（`STRATA_PHASE_SWAP=0` vs `1`）：
   - **零回归门控**：`STRATA_PHASE_SWAP=0` 与 `v2.3.0` 贪心 Turn-1 输出 SHA **100% 一致**；
   - **字节级等价门控**：`STRATA_PHASE_SWAP=1 STRATA_PHASE_SWAP_VERIFY=1` 全槽位 D2H 读回 **0 字节差异**，needle/tool 任务 100% PASS，teacher-forced logits/PPL 在既有 GPU-vs-CPU 累加容差内严格等价；
   - **性能收益门控**：首轮跨阶段切换命中率提升且端到端提速无回归；
   - **稳定性门控**：`dmesg` / `journalctl` 零新增 `Xid` / `AER` / `OOM`。
4. 验证通过后，更新生产配置并提交推送到 `strata-ampere` `main`。
