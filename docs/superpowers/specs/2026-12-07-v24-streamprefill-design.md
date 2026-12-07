# Strata-Ampere v2.4 里程碑 2：`StreamPrefill` 双独立 PCIe QD=2 流式 Prefill 生产合入设计

- **目标仓库**：`d:\Strata\work\strata-ampere`（基于已合入 M1 `PhaseSwap` 的 `main`）
- **实证依据**：`d:\Strata\work\qwen38-roofline-lab` Milestone 1 (`results/m1_stream_prefill.json`，48/48 层 `0-ULP` 逐比特等价，16K MoE `2,033.69 ms` / `8,056.3 tok/s`，`84.96%` H2D/计算重叠)

---

## 1. 现有瓶颈与优化机理

在 `strata-ampere` `v2.3.0` 的 `STRATA_TP2=1` 模式下，200K 上下文 Prefill 耗时约 `50.5 s`（`~3,960 tok/s`），核心结构瓶颈在于：
1. **巨型借用 Ring + 巨型 `m.Dm` 挤占常驻专家并压小 Chunk**：`prefill.cpp` 为 `m.ring`（`354–512` 槽位 × `3.994 MB` ≈ `1.4 GiB/GPU`）与 `m.Dm`（`T × 10 × 2560 × 4 B` = `800 MiB/GPU @ T=8192`）共借走约 **`2.2 GiB/GPU`** 显存，每次 Prefill 临时逐出 `500–1,000+` 个热专家并限制 Chunk 大小，导致 200K 需要 `25–33` 次冷专家全量扫描。
2. **无条件流式传输未路由冷专家 + 静态奇偶划分**：`strata-issue` 在 48 层循环前把所有非驻留专家按 `(l+e)&1` 塞进深队列，既浪费未路由专家 PCIe 带宽，又因冷热负载不均拖慢每层 P2P AllReduce 同步点，且深队列在双 3080 上反而低于 QD=2 峰值（`51.79 GB/s` vs `41.65 GB/s`）。
3. **快速数学漂移**：`moe_fused_iq.cu` 在 `-use_fast_math` 下使用 `__expf` 与自定义 32-elem 激活量化。

## 2. 目标、非目标与底线

### 目标
1. **显存瘦身（~1.8 GiB/GPU）**：在 `STRATA_STREAM_PREFILL=1` 下将 `ring_slots(T)` 收敛至 `STAGE_GRP`（32 槽位 `128 MiB`，其中 B3 仅用 `stage_dev[0..1]` 8 MiB QD=2），并将 `m.Dm` 缩至小尾块上限 `min(T, min_t-1)`，B3 工作区（`d_x_q8k` + `d_expert_out` + SoA `Q8_0` workspace + `GroupIndex`）复用 `m.region` MoE 共享段。
2. **确定性零通信双卡调度器**：GPU0 与 GPU1 基于本地完全一致的未掩码路由 `m.ids` 与 `(host_res, tp_peer_res)` 各自独立运行确定性 `build_dual_gpu_layer_plan`：只流式传输 `M_e > 0` 的冷专家、按 `(M_e desc)` 成对均衡分配双卡（`|cold0 - cold1| <= 1`）、并把热专家交错插入冷专家 H2D 阴影。零额外线程、零跨卡主机锁。
3. **0-ULP `sm_86` `imma` 分组 MoE 内核**：将实验室验证通过的 `grouped_moe_sm86.cu`（含 `< 0.51 ULP` `silu_expf_rn`、精确 GGML `Q8_K`/`Q8_0` 量化、`Q4_K/Q5_K` + `Q5_1/Q8_0` 三档量化支持）编译进 `strata_prefill`（**不加 `-use_fast_math`**），覆盖 `STRATA_MMQ=ON` 与 `OFF` 双构建。
4. **复用现有共享专家与 `TpComm` VMM P2P**：以 `moe_shared_init(m.shared, m.sg, m.bo, T, m.cs)` 初始化 `m.bo`，路由专家经 `scatter_add_weighted_kernel` 累加至 `m.bo`，直接对接现有 `prefill.cpp:7825` 的 `TpComm` 1-shot BF16 ReduceScatter / AllReduce（绝不调用 `cudaDeviceEnablePeerAccess`）。
5. **严格门控与可回退**：由 `STRATA_STREAM_PREFILL=0|1`（默认 `0`，真机验收后开启）控制，自动校验全部 48 层 `NativeFmt` 兼容性与 `PinnedArena` 条件，不满足时静默回退既有路径。

### 非目标与底线
- 不改动 HIP / SYCL / Metal / 非原生（`!lay.native`）或含 Hadamard / nibble 打包的模型路径。
- 小于 `STRATA_STREAM_PREFILL_MIN_T`（默认 `512`）的短提示/尾块保留原有 staged 路径。
- `STRATA_STREAM_PREFILL=0` 与 M1 基线零行为变化；`STRATA_STREAM_PREFILL=1` 须在 `192.168.10.91` 实机通过 32K/200K Prefill 提速 + 首 token / needle 准确性验收，且 `0` 新增 `Xid`/`AER`/`OOM`。

## 3. 文件结构

- **新增** `include/strata/prefill/stream_prefill.hpp`：纯 C++20 无 CUDA 规划器与配置（`StreamPrefillConfig`、`StreamPrefillLayerSpec`、`StreamPrefillPlan`、`build_stream_prefill_plan`、工作区字节估算 `stream_prefill_region_bytes`），可本地 Windows `g++` 单元测试。
- **新增** `include/strata/prefill/stream_prefill_sm86.hpp` + `src/prefill/stream_prefill_sm86.cu`：CUDA `sm_86` 0-ULP 分组/量化/`imma` MoE/加权累加内核 + `StreamPrefillRankRunner`（QD=2 `ev_h2d_done[2]` / `ev_slot_free[2]` / `ev_group_done` + 固定 pinned `h_counts` / `h_offsets`）。
- **新增** `tests/prefill/stream_prefill_plan_test.cpp` + 注册至 `CMakeLists.txt`：纯 CPU 规划与显存预算单元测试。
- **修改** `cmake/strata_gpu_engine.cmake`：在 `STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906` 下将 `src/prefill/stream_prefill_sm86.cu` 编入 `strata_prefill`（无 `-use_fast_math`），定义 `STRATA_HAVE_STREAM_PREFILL=1`。
- **修改** `src/prefill/prefill.cpp`：`stream_prefill_on()` 资格判定、`ring_slots`/`moe_set_bytes`/`carve`/`bytes_needed_impl` 显存瘦身、`run_impl` 中跳过 `strata-issue` 静态平铺流并在 MoE 段调用 `moe_shared_init` + `StreamPrefillRankRunner::run_layer`，无缝衔接既有 `TpComm` P2P AllReduce。
