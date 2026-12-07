// include/strata/prefill/stream_prefill.hpp - B3 StreamPrefill: pure C++20 config,
// 3-tier NativeFmt validation, deterministic pair-balanced dual-GPU scheduler (with
// hot-in-H2D-shadow interleaving), and exact m.region workspace byte sizing.
//
// Zero CUDA dependency so all planning and sizing invariants are unit-tested on CPU.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::prefill::sp {

inline constexpr int kEmbd = 2560;
inline constexpr int kFf = 640;
inline constexpr int kTopK = 10;
inline constexpr int kMaxExperts = 512;
inline constexpr int kRingDepth = 2;   // QD=2 peak dual-PCIe 4.0 x16 (51.79 GB/s)
inline constexpr size_t kQ8KRowBytes = (kEmbd / 256) * 292u;   // 10 * 292 = 2920 B/row

// GGML type IDs matching strata-ggml & NativeFmt::gu_type / d_type
inline constexpr int kGgmlTypeQ5_1 = 7;
inline constexpr int kGgmlTypeQ8_0 = 8;
inline constexpr int kGgmlTypeQ4_K = 12;
inline constexpr int kGgmlTypeQ5_K = 13;

struct StreamPrefillConfig {
    bool enabled = false;   ///< STRATA_STREAM_PREFILL=1
    int min_tokens = 512;   ///< STRATA_STREAM_PREFILL_MIN_T (default 512)
};

inline StreamPrefillConfig stream_prefill_config_from_env() {
    StreamPrefillConfig cfg;
    auto env_int = [](const char* name, int def) {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return def;
        char* end = nullptr;
        const long x = std::strtol(v, &end, 10);
        return (end != v && *end == '\0') ? (int) x : def;
    };
    cfg.enabled = env_int("STRATA_STREAM_PREFILL", 0) != 0;
    cfg.min_tokens = std::max(1, env_int("STRATA_STREAM_PREFILL_MIN_T", 512));
    return cfg;
}

struct StreamPrefillLayerSpec {
    int gu_type = 0;
    int d_type = 0;
    size_t gate_bytes = 0;
    size_t up_bytes = 0;
    size_t down_bytes = 0;
    size_t blob_bytes = 0;
    bool supported = false;
};

/// Validates whether a NativeFmt layer entry is bit-exact compatible with the sm_86 B3 kernel
/// (2560 embd, 640 ff, Q4_K/Q5_K gate+up, Q5_1/Q8_0 down, contiguous [gate|up|down], no tail/Hadamard/nibble).
inline StreamPrefillLayerSpec inspect_layer_spec(int gu_type,
                                                 int d_type,
                                                 size_t up_off,
                                                 size_t down_off,
                                                 size_t bytes,
                                                 size_t tail_off,
                                                 bool had_gu,
                                                 bool had_d,
                                                 bool gu_nib,
                                                 int n_embd = kEmbd,
                                                 int n_ff = kFf) {
    StreamPrefillLayerSpec s{};
    s.gu_type = gu_type;
    s.d_type = d_type;
    if (n_embd != kEmbd || n_ff != kFf || tail_off != 0 || had_gu || had_d || gu_nib) return s;

    size_t gu_row = 0;
    if (gu_type == kGgmlTypeQ4_K) gu_row = (size_t) (kEmbd / 256) * 144u;       // 1440 B
    else if (gu_type == kGgmlTypeQ5_K) gu_row = (size_t) (kEmbd / 256) * 176u;  // 1760 B
    else return s;

    size_t d_row = 0;
    if (d_type == kGgmlTypeQ5_1) d_row = (size_t) (kFf / 32) * 24u;             // 480 B
    else if (d_type == kGgmlTypeQ8_0) d_row = (size_t) (kFf / 32) * 34u;        // 680 B
    else return s;

    s.gate_bytes = (size_t) kFf * gu_row;
    s.up_bytes = s.gate_bytes;
    s.down_bytes = (size_t) kEmbd * d_row;
    s.blob_bytes = s.gate_bytes + s.up_bytes + s.down_bytes;
    if (up_off != s.gate_bytes || down_off != s.gate_bytes + s.up_bytes || bytes != s.blob_bytes) {
        s.supported = false;
        return s;
    }
    s.supported = true;
    return s;
}

inline size_t align_up(size_t n, size_t a = 256u) {
    return (n + a - 1u) / a * a;
}

/// Exact byte layout of B3 StreamPrefill workspace carved inside `m.region` (overlaps GDN/QSA/tail-MoE).
struct StreamPrefillRegionLayout {
    size_t off_counts = 0;
    size_t off_offsets = 0;
    size_t off_write_cursor = 0;
    size_t off_sorted_tok = 0;
    size_t off_sorted_slot = 0;
    size_t off_sorted_w = 0;
    size_t off_act_qs = 0;
    size_t off_act_d_fp16 = 0;
    size_t off_act_sum = 0;
    size_t off_x_q8k = 0;
    size_t off_expert_out = 0;
    size_t total_bytes = 0;
};

inline StreamPrefillRegionLayout compute_region_layout(size_t T, int n_experts = kMaxExperts) {
    StreamPrefillRegionLayout l{};
    const size_t tk = T * (size_t) kTopK;
    const size_t ne = (size_t) std::max(1, n_experts);
    size_t cur = 0;
    auto take = [&](size_t bytes) {
        const size_t off = align_up(cur, 256u);
        cur = off + bytes;
        return off;
    };
    l.off_counts = take(ne * sizeof(int32_t));
    l.off_offsets = take((ne + 1u) * sizeof(int32_t));
    l.off_write_cursor = take(ne * sizeof(int32_t));
    l.off_sorted_tok = take(tk * sizeof(int32_t));
    l.off_sorted_slot = take(tk * sizeof(int32_t));
    l.off_sorted_w = take(tk * sizeof(float));
    l.off_act_qs = take(T * (size_t) kFf * sizeof(int8_t));
    l.off_act_d_fp16 = take(T * (size_t) (kFf / 32) * sizeof(uint16_t));
    l.off_act_sum = take(T * (size_t) (kFf / 32) * sizeof(int16_t));
    l.off_x_q8k = take(tk * kQ8KRowBytes);
    l.off_expert_out = take(T * (size_t) kEmbd * sizeof(float));
    l.total_bytes = align_up(cur, 256u);
    return l;
}

struct DualGpuLayerPlan {
    struct Step {
        int expert_id = 0;
        bool is_cold = false;
        int cold_idx = -1;
    };

    std::vector<int> cold_order[2];
    std::vector<int> hot_order[2];
    std::vector<Step> exec_order[2];
};

/// Deterministic dual-GPU (or single-GPU when `dual_gpu == false`) per-layer execution planner.
/// Identical inputs on GPU0 and GPU1 produce identical plans with ZERO cross-rank host sync!
///   - Skips all unrouted experts (`counts[e] <= 0`).
///   - Hot experts run on the GPU that holds them (`res0 >= 0` -> GPU0; `res1 >= 0` -> GPU1;
///     if both hold it, `(layer + e) & 1` breaks ties identically to `tp_owns_expert`).
///   - Cold experts: if `dual_gpu`, pair-balanced split guarantees `|cold[0] - cold[1]| <= 1`
///     (equal dual-PCIe H2D bytes) while balancing token load `M_e`.
///   - Interleaves hot experts (sorted ascending by `M_e`) into cold H2D shadows without overshoot.
inline void build_stream_prefill_plan(int layer,
                                      int n_experts,
                                      size_t blob_bytes,
                                      const int32_t* counts,
                                      const int32_t* res_gpu0,
                                      const int32_t* res_gpu1,
                                      bool dual_gpu,
                                      DualGpuLayerPlan& out) {
    for (int g = 0; g < 2; ++g) {
        out.cold_order[g].clear();
        out.hot_order[g].clear();
        out.exec_order[g].clear();
    }
    if (n_experts <= 0 || counts == nullptr) return;

    std::vector<int> all_cold;
    all_cold.reserve((size_t) n_experts);
    int64_t load_tokens[2] = {0, 0};

    for (int e = 0; e < n_experts; ++e) {
        const int32_t cnt = counts[e];
        if (cnt <= 0) continue;
        const bool h0 = (res_gpu0 != nullptr && res_gpu0[e] >= 0);
        const bool h1 = (dual_gpu && res_gpu1 != nullptr && res_gpu1[e] >= 0);
        if (h0 && h1) {
            const int owner = ((layer + e) & 1);
            out.hot_order[owner].push_back(e);
            load_tokens[owner] += cnt;
        } else if (h0) {
            out.hot_order[0].push_back(e);
            load_tokens[0] += cnt;
        } else if (h1) {
            out.hot_order[1].push_back(e);
            load_tokens[1] += cnt;
        } else {
            all_cold.push_back(e);
        }
    }

    std::sort(all_cold.begin(), all_cold.end(), [&](int a, int b) {
        if (counts[a] != counts[b]) return counts[a] > counts[b];
        return a < b;
    });

    if (!dual_gpu) {
        out.cold_order[0] = std::move(all_cold);
    } else {
        const size_t n_cold = all_cold.size();
        for (size_t i = 0; i + 1 < n_cold; i += 2) {
            const int e_hi = all_cold[i];
            const int e_lo = all_cold[i + 1];
            const int g_first = (load_tokens[0] <= load_tokens[1]) ? 0 : 1;
            const int g_second = 1 - g_first;
            out.cold_order[g_first].push_back(e_hi);
            out.cold_order[g_second].push_back(e_lo);
            load_tokens[g_first] += counts[e_hi];
            load_tokens[g_second] += counts[e_lo];
        }
        if ((n_cold & 1u) != 0u) {
            const int e_last = all_cold.back();
            const int g_last = (load_tokens[0] <= load_tokens[1]) ? 0 : 1;
            out.cold_order[g_last].push_back(e_last);
            load_tokens[g_last] += counts[e_last];
        }
    }

    const int n_gpus = dual_gpu ? 2 : 1;
    for (int g = 0; g < n_gpus; ++g) {
        std::sort(out.hot_order[g].begin(), out.hot_order[g].end(), [&](int a, int b) {
            if (counts[a] != counts[b]) return counts[a] < counts[b];
            return a < b;
        });
    }

    // Calibrated Ampere Phase-0 cost model:
    //   h2d_us  = blob_bytes / 25.35 GB/s (~121.2 us for 3.072 MB at dual QD=2 50.7 GB/s)
    //   comp_us = 10.0 + 0.31 * M_e       (~109.2 us for M_e=320)
    const double h2d_us = (double) blob_bytes / 25.35e3;
    auto est_comp_us = [](int m_e) noexcept -> double {
        return 10.0 + 0.31 * (double) m_e;
    };

    for (int g = 0; g < n_gpus; ++g) {
        const auto& colds = out.cold_order[g];
        const auto& hots = out.hot_order[g];
        auto& steps = out.exec_order[g];
        steps.reserve(colds.size() + hots.size());

        size_t hot_idx = 0;
        double cum_h2d_us = 0.0;
        double cum_comp_us = 0.0;
        for (size_t ci = 0; ci < colds.size(); ++ci) {
            const int cid = colds[ci];
            steps.push_back(DualGpuLayerPlan::Step{cid, true, (int) ci});
            cum_h2d_us += h2d_us;
            cum_comp_us += est_comp_us(counts[cid]);
            while (hot_idx < hots.size()) {
                const int hid = hots[hot_idx];
                const double hc = est_comp_us(counts[hid]);
                if (cum_comp_us + hc > cum_h2d_us) break;
                steps.push_back(DualGpuLayerPlan::Step{hid, false, -1});
                cum_comp_us += hc;
                ++hot_idx;
            }
        }
        while (hot_idx < hots.size()) {
            steps.push_back(DualGpuLayerPlan::Step{hots[hot_idx], false, -1});
            ++hot_idx;
        }
    }
}

}  // namespace strata::prefill::sp
