# Strata-Ampere v2.4 Milestone 2 (`StreamPrefill`) Implementation Plan

**Goal:** Integrate B3 `StreamPrefill` (QD=2 dual-PCIe streaming + deterministic pair-balanced scheduler + 0-ULP `sm_86` `imma` grouped MoE kernel + ~1.8 GiB/GPU VRAM savings) behind `STRATA_STREAM_PREFILL=1` in `strata-ampere`.

**Spec:** `docs/superpowers/specs/2026-12-07-v24-streamprefill-design.md`

## Tasks
1. **Task 1 (CPU-testable planner & budget)**: Create `include/strata/prefill/stream_prefill.hpp` and `tests/prefill/stream_prefill_plan_test.cpp`, register in `CMakeLists.txt`, compile & pass locally on Windows `g++ -std=c++20 -Wall -Wextra -Werror`.
2. **Task 2 (0-ULP `sm_86` CUDA kernel & QD=2 rank runner)**: Create `include/strata/prefill/stream_prefill_sm86.hpp` and `src/prefill/stream_prefill_sm86.cu` (compiled without `-use_fast_math` in `cmake/strata_gpu_engine.cmake`), supporting exact `Q4_K/Q5_K` + `Q5_1/Q8_0`, QD=2 double-buffered H2D/compute overlap using caller-provided `stage_dev[0..1]` and `m.region` scratch slices (zero dynamic `cudaMalloc` per layer!).
3. **Task 3 (`prefill.cpp` integration)**: Shrink `ring_slots(T)` / `m.Dm` and size `m.region` via `stream_prefill_region_bytes(T)` when `STRATA_STREAM_PREFILL=1`; bypass static flat `seq` / `strata-issue` on B3 chunks (`T >= min_t`); run `moe_shared_init` + `StreamPrefillRankRunner::run_layer` per layer; keep `sr_n` route capture and `TpComm` P2P AR untouched.
4. **Task 4 (Real-hardware 32K/200K Gate A/B + `pro` Review)**: Sync & build on `192.168.10.91` (`build86` `-DSTRATA_MMQ=ON`), run Gate Mode A/B (`STRATA_STREAM_PREFILL=0` vs `=1`) on real 32K and 200K `UD-Q4_K_XL` prompts verifying prefill speedup, VRAM loan savings, output/needle quality, and `0` Xid/AER/OOM; run fresh `pro` review and fix any findings before merging to `main`.
