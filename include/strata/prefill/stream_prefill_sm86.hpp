// include/strata/prefill/stream_prefill_sm86.hpp - CUDA sm_86 0-ULP grouped MoE kernel
// and per-rank QD=2 double-buffered StreamPrefill runner.
#pragma once

#include "strata/prefill/stream_prefill.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::prefill::sp {

struct RunLayerArgs {
    int layer = 0;
    int rank = 0;
    bool dual_gpu = false;
    int T = 0;
    int n_experts = kMaxExperts;
    StreamPrefillLayerSpec spec{};

    const float* d_x_f32 = nullptr;       ///< [T, 2560] FP32 (m.mixed)
    const int32_t* d_topk_ids = nullptr;  ///< [T, 10] int32 unmasked router IDs (m.ids)
    const float* d_topk_w = nullptr;      ///< [T, 10] FP32 router weights (m.w)
    float* d_out_f32 = nullptr;           ///< [T, 2560] FP32 (m.bo, pre-initialized with moe_shared_init)

    uint8_t* region_base = nullptr;       ///< m.region scratch slice (>= compute_region_layout(T).total_bytes)
    size_t region_bytes = 0;
    uint8_t* scratch0 = nullptr;          ///< m.stage_dev[0] (>= spec.blob_bytes)
    uint8_t* scratch1 = nullptr;          ///< m.stage_dev[1] (>= spec.blob_bytes)

    const int32_t* res_gpu0 = nullptr;    ///< layer slice [n_experts] GPU0 residency slot or -1
    const int32_t* res_gpu1 = nullptr;    ///< layer slice [n_experts] GPU1 residency slot or -1 (null if !dual_gpu)

    const uint8_t* (*hot_ptr_fn)(void*, int32_t) = nullptr;
    void* hot_ctx = nullptr;
    const uint8_t* (*cold_host_ptr_fn)(void*, int32_t) = nullptr;
    void* cold_ctx = nullptr;

    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;

    int64_t* out_resident_cnt = nullptr;
    int64_t* out_streamed_cnt = nullptr;
};

class StreamPrefillRankRunner {
public:
    StreamPrefillRankRunner() = default;
    ~StreamPrefillRankRunner() { release(); }

    StreamPrefillRankRunner(const StreamPrefillRankRunner&) = delete;
    StreamPrefillRankRunner& operator=(const StreamPrefillRankRunner&) = delete;

    bool init(int device, int n_experts, std::string& err);
    void release() noexcept;
    void reset_slot_state() noexcept { slot_live_[0] = slot_live_[1] = false; }
    bool initialized() const noexcept { return initialized_; }

    /// Synchronizes any pending copy_stream work against ev_slot_free_ before chunk teardown.
    cudaError_t quiesce_copy_stream(cudaStream_t compute_stream, cudaStream_t copy_stream);

    bool run_layer(const RunLayerArgs& a, std::string& err);

private:
    int device_ = -1;
    int n_experts_ = 0;
    bool initialized_ = false;
    bool slot_live_[2] = {false, false};
    int32_t* h_counts_ = nullptr;
    int32_t* h_offsets_ = nullptr;
    cudaEvent_t ev_group_done_ = nullptr;
    cudaEvent_t ev_h2d_done_[2] = {nullptr, nullptr};
    cudaEvent_t ev_slot_free_[2] = {nullptr, nullptr};
    DualGpuLayerPlan plan_{};
};

}  // namespace strata::prefill::sp
