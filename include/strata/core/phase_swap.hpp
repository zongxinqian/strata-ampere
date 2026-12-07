// include/strata/core/phase_swap.hpp - B4 PhaseSwap: dual-profile (T=1/T=2) persistence,
// exact blob_bytes-matched dual-GPU diff planning, QD=2 preemptible inter-turn swap execution,
// and seamless online adapt() usage handoff.
//
// Pure C++20 (no CUDA dependency) so all planning, ranking, preemption, zero-torn-slot, and
// error-handling invariants are unit-tested on CPU without a GPU.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr int32_t kPhaseNotResident = -1;

enum class PhaseId : int {
    Unknown = -1,
    T1 = 0,
    T2 = 1,
};

enum class AdaptCaller : int {
    Decode = 0,
    PrefillPrewarm = 1,
    Idle = 2,
};

struct PhaseSwapConfig {
    bool enabled = false;           ///< STRATA_PHASE_SWAP=1
    bool idle_prewarm = true;       ///< STRATA_PHASE_SWAP_IDLE=0|1 (default 1)
    int chunk_per_gpu = 8;          ///< STRATA_PHASE_SWAP_CHUNK (1..64, default 8 -> ~49 MB / ~1 ms per half-chunk)
    int min_diff = 64;              ///< STRATA_PHASE_SWAP_MIN_DIFF (skip tiny swaps below threshold)
    int max_swaps = 0;              ///< STRATA_PHASE_SWAP_MAX (0 = unlimited)
    int min_layer_slots = 32;       ///< STRATA_PHASE_SWAP_MIN_LAYER_SLOTS (eviction floor per layer)
    int min_save_updates = 8;       ///< STRATA_PHASE_SWAP_MIN_SAVE_UPDATES (minimum decode adapt rounds before disk save)
    double prior_weight = 50.0;     ///< STRATA_PHASE_SWAP_PRIOR_WEIGHT (restart prior retention weight)
    bool verify = false;            ///< STRATA_PHASE_SWAP_VERIFY=1 (D2H byte-exact readback verification)
    std::string profile_t1_path;    ///< STRATA_PHASE_PROFILE_T1 or <expert_profile>.t1.learned
    std::string profile_t2_path;    ///< STRATA_PHASE_PROFILE_T2 or <expert_profile>.t2.learned
};

inline PhaseSwapConfig phase_swap_config_from_env(const std::string& expert_profile_path) {
    PhaseSwapConfig cfg;
    auto env_int = [](const char* name, int def) {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return def;
        char* end = nullptr;
        const long x = std::strtol(v, &end, 10);
        return (end != v && *end == '\0') ? (int) x : def;
    };
    auto env_double = [](const char* name, double def) {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return def;
        char* end = nullptr;
        const double x = std::strtod(v, &end);
        return (end != v && std::isfinite(x)) ? x : def;
    };
    cfg.enabled = env_int("STRATA_PHASE_SWAP", 0) != 0;
    cfg.idle_prewarm = env_int("STRATA_PHASE_SWAP_IDLE", 1) != 0;
    cfg.chunk_per_gpu = std::clamp(env_int("STRATA_PHASE_SWAP_CHUNK", 8), 1, 64);
    cfg.min_diff = std::max(0, env_int("STRATA_PHASE_SWAP_MIN_DIFF", 64));
    cfg.max_swaps = std::max(0, env_int("STRATA_PHASE_SWAP_MAX", 0));
    cfg.min_layer_slots = std::max(0, env_int("STRATA_PHASE_SWAP_MIN_LAYER_SLOTS", 32));
    cfg.min_save_updates = std::max(1, env_int("STRATA_PHASE_SWAP_MIN_SAVE_UPDATES", 8));
    cfg.prior_weight = std::max(0.0, env_double("STRATA_PHASE_SWAP_PRIOR_WEIGHT", 50.0));
    cfg.verify = env_int("STRATA_PHASE_SWAP_VERIFY", 0) != 0;

    const char* p1 = std::getenv("STRATA_PHASE_PROFILE_T1");
    const char* p2 = std::getenv("STRATA_PHASE_PROFILE_T2");
    if (p1 != nullptr && p1[0] != '\0') {
        cfg.profile_t1_path = p1;
    } else if (!expert_profile_path.empty()) {
        cfg.profile_t1_path = expert_profile_path + ".t1.learned";
    }
    if (p2 != nullptr && p2[0] != '\0') {
        cfg.profile_t2_path = p2;
    } else if (!expert_profile_path.empty()) {
        cfg.profile_t2_path = expert_profile_path + ".t2.learned";
    }
    return cfg;
}

/// Derives a T=2 loop-weighted profile from a base T=1 profile using the exact core-layer weighting
/// formula in generate.cpp: (in_core ? T_passes : 1.0) / pow(i + 256.0, 0.85).
inline std::vector<std::pair<int32_t, int32_t>> derive_loop_weighted_profile(
    const std::vector<std::pair<int32_t, int32_t>>& base,
    int core_start,
    int core_end,
    int num_passes) {
    if (base.empty() || num_passes <= 1) return base;
    struct Item {
        double score;
        size_t idx;
    };
    const size_t n = base.size();
    std::vector<Item> items(n);
    for (size_t i = 0; i < n; ++i) {
        const int32_t l = base[i].first;
        const bool in_core = (l >= core_start && l < core_end);
        items[i] = {(in_core ? (double) num_passes : 1.0) / std::pow((double) i + 256.0, 0.85), i};
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.idx < b.idx;
    });
    std::vector<std::pair<int32_t, int32_t>> out;
    out.reserve(n);
    for (const auto& it : items) out.push_back(base[it.idx]);
    return out;
}

/// Non-contaminating per-phase profile ranking (independent of live VRAM residency!).
/// Combines smooth prior rank decay `prior_weight * (256 / (rank + 256))^0.85` with phase-specific
/// decode heat so restarts never blow away mature persisted profiles on short turns while sustained
/// sessions naturally adapt.
inline std::vector<std::pair<int32_t, int32_t>> rank_phase_profile(
    int64_t n_layers,
    int64_t n_expert,
    const std::vector<double>& heat,
    const std::vector<std::pair<int32_t, int32_t>>& prior,
    double prior_weight = 50.0) {
    if (n_layers <= 0 || n_expert <= 0) return {};
    const size_t n = (size_t) (n_layers * n_expert);
    std::vector<int64_t> prior_rank(n, std::numeric_limits<int64_t>::max());
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
            int64_t& pr = prior_rank[(size_t) (l * n_expert + e)];
            if (pr == std::numeric_limits<int64_t>::max()) pr = (int64_t) r;
        }
    }
    const double pw = std::max(0.0, prior_weight);
    std::vector<double> score(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double s = (i < heat.size() && std::isfinite(heat[i])) ? heat[i] : 0.0;
        if (pw > 0.0 && prior_rank[i] != std::numeric_limits<int64_t>::max()) {
            s += pw * std::pow(256.0 / ((double) prior_rank[i] + 256.0), 0.85);
        }
        score[i] = s;
    }
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (score[a] != score[b]) return score[a] > score[b];
        if (prior_rank[a] != prior_rank[b]) return prior_rank[a] < prior_rank[b];
        return a < b;
    });
    std::vector<std::pair<int32_t, int32_t>> ranked(n);
    for (size_t r = 0; r < n; ++r) {
        ranked[r] = {(int32_t) (order[r] / (size_t) n_expert), (int32_t) (order[r] % (size_t) n_expert)};
    }
    return ranked;
}

class PhaseProfileStore {
public:
    void init(int64_t n_layers,
              int64_t n_expert,
              const std::vector<std::pair<int32_t, int32_t>>& raw_base_profile,
              const std::vector<std::pair<int32_t, int32_t>>& loaded_t1,
              const std::vector<std::pair<int32_t, int32_t>>& loaded_t2,
              int core_start,
              int core_end,
              int num_passes,
              int min_save_updates = 8,
              double prior_weight = 50.0) {
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        min_save_updates_ = std::max(1, min_save_updates);
        prior_weight_ = std::max(0.0, prior_weight);
        const size_t n = (n_layers > 0 && n_expert > 0) ? (size_t) (n_layers * n_expert) : 0;

        for (int p = 0; p < 2; ++p) {
            heat_[p].assign(n, 0.0);
            updates_[p] = 0;
            dirty_[p] = false;
            loaded_from_disk_[p] = false;
        }
        if (!loaded_t1.empty()) {
            prior_[0] = loaded_t1;
            ranked_[0] = loaded_t1;
            loaded_from_disk_[0] = true;
        } else {
            prior_[0] = raw_base_profile;
            ranked_[0] = raw_base_profile;
        }
        if (!loaded_t2.empty()) {
            prior_[1] = loaded_t2;
            ranked_[1] = loaded_t2;
            loaded_from_disk_[1] = true;
        } else {
            prior_[1] = derive_loop_weighted_profile(raw_base_profile, core_start, core_end, std::max(2, num_passes));
            ranked_[1] = prior_[1];
        }
    }

    void record_decode_usage(PhaseId phase, const std::vector<float>& usage) {
        const int p = phase_index(phase);
        if (p < 0 || heat_[p].empty()) return;
        const size_t lim = std::min(heat_[p].size(), usage.size());
        for (size_t i = 0; i < lim; ++i) {
            if (std::isfinite(usage[i]) && usage[i] > 0.0f) heat_[p][i] += (double) usage[i];
        }
        ++updates_[p];
        dirty_[p] = true;
    }

    bool has_profile(PhaseId phase) const {
        const int p = phase_index(phase);
        return p >= 0 && !ranked_[p].empty();
    }

    bool loaded_from_disk(PhaseId phase) const {
        const int p = phase_index(phase);
        return p >= 0 && loaded_from_disk_[p];
    }

    int updates(PhaseId phase) const {
        const int p = phase_index(phase);
        return p >= 0 ? updates_[p] : 0;
    }

    bool needs_save(PhaseId phase) const {
        const int p = phase_index(phase);
        return p >= 0 && dirty_[p] && updates_[p] >= min_save_updates_;
    }

    const std::vector<std::pair<int32_t, int32_t>>& ranked(PhaseId phase) const {
        static const std::vector<std::pair<int32_t, int32_t>> kEmpty;
        const int p = phase_index(phase);
        return p >= 0 ? ranked_[p] : kEmpty;
    }

    /// Recomputes and caches `ranked_[p]` from `heat_[p]` + `prior_[p]`.
    const std::vector<std::pair<int32_t, int32_t>>& refresh_ranked(PhaseId phase) {
        static const std::vector<std::pair<int32_t, int32_t>> kEmpty;
        const int p = phase_index(phase);
        if (p < 0) return kEmpty;
        if (updates_[p] > 0) {
            ranked_[p] = rank_phase_profile(n_layers_, n_expert_, heat_[p], prior_[p], prior_weight_);
        }
        return ranked_[p];
    }

    void mark_saved(PhaseId phase) {
        const int p = phase_index(phase);
        if (p >= 0) dirty_[p] = false;
    }

    const std::vector<double>& heat(PhaseId phase) const {
        static const std::vector<double> kEmpty;
        const int p = phase_index(phase);
        return p >= 0 ? heat_[p] : kEmpty;
    }

private:
    static int phase_index(PhaseId phase) {
        if (phase == PhaseId::T1) return 0;
        if (phase == PhaseId::T2) return 1;
        return -1;
    }

    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int min_save_updates_ = 8;
    double prior_weight_ = 50.0;
    std::vector<double> heat_[2];
    int updates_[2] = {0, 0};
    bool dirty_[2] = {false, false};
    bool loaded_from_disk_[2] = {false, false};
    std::vector<std::pair<int32_t, int32_t>> prior_[2];
    std::vector<std::pair<int32_t, int32_t>> ranked_[2];
};

struct PhaseSwapOp {
    int32_t in_layer = 0;
    int32_t in_expert = 0;
    int32_t out_layer = 0;
    int32_t out_expert = 0;
    int32_t slot = -1;
    int32_t in_rank = 0;
    size_t blob_bytes = 0;
};

struct PhaseSwapPlan {
    std::vector<PhaseSwapOp> gpu0_ops;
    std::vector<PhaseSwapOp> gpu1_ops;
    int total_diff = 0;
};

struct PhaseSwapStats {
    int diff_planned = 0;
    int committed_gpu0 = 0;
    int committed_gpu1 = 0;
    int chunks_issued = 0;
    size_t bytes_copied = 0;
    bool aborted = false;
    bool failed = false;
    bool table_sync_failed = false;
    double wall_ms = 0.0;
    double abort_ms = 0.0;

    int committed_total() const { return committed_gpu0 + committed_gpu1; }
};

/// Computes the exact minimal dual-GPU diff plan transforming `(res0, res1)` toward `target_ranked`.
/// Invariants guaranteed on output:
///   1. Exact size-class match: `layer_blob_bytes[op.in_layer] == layer_blob_bytes[op.out_layer] == op.blob_bytes`.
///   2. Layer floor protection: no layer is evicted below `min(min_layer_slots, current_slots_of_layer)`.
///   3. Zero redundant copies: experts already resident on GPU0 or GPU1 and wanted in target stay untouched.
///   4. Strict GPU0/GPU1 disjointness & unique victim slots across all ops.
///   5. Both `gpu0_ops` and `gpu1_ops` ordered hottest-incoming-first so partial preemption keeps top value.
inline PhaseSwapPlan plan_phase_swap(
    int64_t n_layers,
    int64_t n_expert,
    const std::vector<int32_t>& res0,
    const std::vector<int32_t>& res1,
    const std::vector<std::pair<int32_t, int32_t>>& target_ranked,
    const std::vector<size_t>& layer_blob_bytes,
    int min_layer_slots = 32,
    int min_diff = 64,
    int max_swaps = 0) {
    PhaseSwapPlan plan;
    if (n_layers <= 0 || n_expert <= 0 || target_ranked.empty()) return plan;
    const size_t N = (size_t) (n_layers * n_expert);
    if (res0.size() != N || res1.size() != N || layer_blob_bytes.size() != (size_t) n_layers) return plan;

    const int32_t kInfRank = std::numeric_limits<int32_t>::max();
    std::vector<int32_t> rank_of(N, kInfRank);
    for (size_t r = 0; r < target_ranked.size(); ++r) {
        const auto [l, e] = target_ranked[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
            int32_t& slot_r = rank_of[(size_t) (l * n_expert + e)];
            if (slot_r == kInfRank) slot_r = (int32_t) r;
        }
    }

    // Group layers by exact blob_bytes so variable-sized ExpertCache slots never mix size classes.
    std::map<size_t, std::vector<int32_t>> size_buckets;
    for (int32_t l = 0; l < (int32_t) n_layers; ++l) {
        if (layer_blob_bytes[(size_t) l] > 0) size_buckets[layer_blob_bytes[(size_t) l]].push_back(l);
    }

    // Current residency ownership: 0 = cold, 1 = GPU0, 2 = GPU1 (GPU0 wins if a corrupt duplicate existed).
    std::vector<uint8_t> owner(N, 0);
    std::vector<int> cur_layer_slots((size_t) n_layers, 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        for (int64_t e = 0; e < n_expert; ++e) {
            const size_t idx = (size_t) (l * n_expert + e);
            if (res0[idx] >= 0) {
                owner[idx] = 1;
                ++cur_layer_slots[(size_t) l];
            } else if (res1[idx] >= 0) {
                owner[idx] = 2;
                ++cur_layer_slots[(size_t) l];
            }
        }
    }

    std::vector<uint8_t> wanted(N, 0);
    for (const auto& [blob_b, layers] : size_buckets) {
        size_t cap = 0;
        for (int32_t l : layers) cap += (size_t) cur_layer_slots[(size_t) l];
        if (cap == 0) continue;

        size_t picked = 0;
        // Pass 1: preserve per-layer floor `min(min_layer_slots, cur_layer_slots[l])` (hottest in target first).
        if (min_layer_slots > 0) {
            std::vector<size_t> layer_cands;
            layer_cands.reserve((size_t) n_expert);
            for (int32_t l : layers) {
                const int floor_l = std::min(min_layer_slots, cur_layer_slots[(size_t) l]);
                if (floor_l <= 0) continue;
                layer_cands.clear();
                for (int64_t e = 0; e < n_expert; ++e) layer_cands.push_back((size_t) (l * n_expert + e));
                std::stable_sort(layer_cands.begin(), layer_cands.end(), [&](size_t a, size_t b) {
                    if (rank_of[a] != rank_of[b]) return rank_of[a] < rank_of[b];
                    const bool ra = owner[a] != 0, rb = owner[b] != 0;
                    if (ra != rb) return ra;   // tiebreak keeps already-resident to save H2D
                    return a < b;
                });
                const int take = std::min(floor_l, (int) layer_cands.size());
                for (int i = 0; i < take && picked < cap; ++i) {
                    wanted[layer_cands[(size_t) i]] = 1;
                    ++picked;
                }
            }
        }

        // Pass 2: fill remaining bucket capacity globally by target rank (preferring already-resident on ties).
        if (picked < cap) {
            std::vector<size_t> rem;
            rem.reserve(layers.size() * (size_t) n_expert);
            for (int32_t l : layers) {
                for (int64_t e = 0; e < n_expert; ++e) {
                    const size_t idx = (size_t) (l * n_expert + e);
                    if (!wanted[idx]) rem.push_back(idx);
                }
            }
            const size_t need = std::min(cap - picked, rem.size());
            auto cmp = [&](size_t a, size_t b) {
                if (rank_of[a] != rank_of[b]) return rank_of[a] < rank_of[b];
                const bool ra = owner[a] != 0, rb = owner[b] != 0;
                if (ra != rb) return ra;
                return a < b;
            };
            std::nth_element(rem.begin(), rem.begin() + (std::ptrdiff_t) need, rem.end(), cmp);
            for (size_t i = 0; i < need; ++i) {
                wanted[rem[i]] = 1;
                ++picked;
            }
        }

        // Collect true diff: incoming (wanted & cold) and victims (unwanted & resident on GPU0/GPU1).
        std::vector<size_t> incoming, victims0, victims1;
        for (int32_t l : layers) {
            for (int64_t e = 0; e < n_expert; ++e) {
                const size_t idx = (size_t) (l * n_expert + e);
                if (wanted[idx] && owner[idx] == 0) {
                    incoming.push_back(idx);
                } else if (!wanted[idx] && owner[idx] == 1) {
                    victims0.push_back(idx);
                } else if (!wanted[idx] && owner[idx] == 2) {
                    victims1.push_back(idx);
                }
            }
        }
        // Incoming hottest-first; victims coldest-first (largest target rank evicted first).
        std::sort(incoming.begin(), incoming.end(), [&](size_t a, size_t b) {
            if (rank_of[a] != rank_of[b]) return rank_of[a] < rank_of[b];
            return a < b;
        });
        auto victim_cmp = [&](size_t a, size_t b) {
            if (rank_of[a] != rank_of[b]) return rank_of[a] > rank_of[b];
            return a > b;
        };
        std::sort(victims0.begin(), victims0.end(), victim_cmp);
        std::sort(victims1.begin(), victims1.end(), victim_cmp);

        // Interleave incoming experts across GPU0 and GPU1 proportionally to each GPU's victim count.
        const size_t n0_tot = victims0.size();
        const size_t n1_tot = victims1.size();
        const size_t n_pair = std::min(incoming.size(), n0_tot + n1_tot);
        size_t i0 = 0, i1 = 0;
        size_t acc0 = (n0_tot + n1_tot) / 2;
        for (size_t k = 0; k < n_pair; ++k) {
            bool pick0 = false;
            if (i0 < n0_tot && i1 < n1_tot) {
                acc0 += n0_tot;
                if (acc0 >= n0_tot + n1_tot) {
                    acc0 -= (n0_tot + n1_tot);
                    pick0 = true;
                }
            } else {
                pick0 = (i0 < n0_tot);
            }
            const size_t in_idx = incoming[k];
            const size_t out_idx = pick0 ? victims0[i0++] : victims1[i1++];
            PhaseSwapOp op;
            op.in_layer = (int32_t) (in_idx / (size_t) n_expert);
            op.in_expert = (int32_t) (in_idx % (size_t) n_expert);
            op.out_layer = (int32_t) (out_idx / (size_t) n_expert);
            op.out_expert = (int32_t) (out_idx % (size_t) n_expert);
            op.slot = pick0 ? res0[out_idx] : res1[out_idx];
            op.in_rank = rank_of[in_idx];
            op.blob_bytes = blob_b;
            if (pick0) plan.gpu0_ops.push_back(op);
            else plan.gpu1_ops.push_back(op);
        }
    }

    auto op_hot_cmp = [](const PhaseSwapOp& a, const PhaseSwapOp& b) {
        if (a.in_rank != b.in_rank) return a.in_rank < b.in_rank;
        if (a.in_layer != b.in_layer) return a.in_layer < b.in_layer;
        return a.in_expert < b.in_expert;
    };
    std::sort(plan.gpu0_ops.begin(), plan.gpu0_ops.end(), op_hot_cmp);
    std::sort(plan.gpu1_ops.begin(), plan.gpu1_ops.end(), op_hot_cmp);

    const int raw_total = (int) (plan.gpu0_ops.size() + plan.gpu1_ops.size());
    if (raw_total < min_diff) {
        plan.gpu0_ops.clear();
        plan.gpu1_ops.clear();
        plan.total_diff = 0;
        return plan;
    }
    if (max_swaps > 0 && raw_total > max_swaps) {
        const size_t cap = (size_t) max_swaps;
        const size_t g0_keep = std::min(plan.gpu0_ops.size(),
                                        (plan.gpu0_ops.size() * cap + (size_t) raw_total / 2) / (size_t) raw_total);
        size_t g1_keep = std::min(plan.gpu1_ops.size(), cap - g0_keep);
        size_t g0_final = g0_keep;
        if (g0_final + g1_keep < cap && g0_final < plan.gpu0_ops.size()) {
            g0_final = std::min(plan.gpu0_ops.size(), cap - g1_keep);
        }
        plan.gpu0_ops.resize(g0_final);
        plan.gpu1_ops.resize(g1_keep);
    }
    plan.total_diff = (int) (plan.gpu0_ops.size() + plan.gpu1_ops.size());
    return plan;
}

/// Callback-driven QD=2 dual-GPU preemptible executor.
/// Zero-torn-slot guarantee:
///   - Every issued half-chunk is guaranteed to finish `sync_gpu` before returning.
///   - `res0` / `res1` are updated ONLY after the owning half-chunk completes `sync_gpu`.
///   - On preemption (`should_abort() == true`), no new half-chunks are issued; at most 2 in-flight
///     half-chunks drain and commit cleanly, leaving unlaunched victim slots untouched.
///   - On `issue_gpu` or `sync_gpu` error, affected in-flight victim entries are marked
///     `kPhaseNotResident` (fail-safe fallback to CPU; never leaves a torn slot resident).
template <class ShouldAbortFn, class IssueGpuFn, class SyncGpuFn>
PhaseSwapStats execute_phase_swap_qd2(
    const PhaseSwapPlan& plan,
    int chunk_per_gpu,
    int64_t n_expert,
    std::vector<int32_t>& res0,
    std::vector<int32_t>& res1,
    ShouldAbortFn&& should_abort,
    IssueGpuFn&& issue_gpu,
    SyncGpuFn&& sync_gpu,
    std::vector<PhaseSwapOp>* committed0 = nullptr,
    std::vector<PhaseSwapOp>* committed1 = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    PhaseSwapStats st;
    st.diff_planned = plan.total_diff;
    if (plan.gpu0_ops.empty() && plan.gpu1_ops.empty()) return st;

    const size_t C = (size_t) std::max(1, chunk_per_gpu);
    const size_t n_chunks0 = (plan.gpu0_ops.size() + C - 1) / C;
    const size_t n_chunks1 = (plan.gpu1_ops.size() + C - 1) / C;
    const size_t n_chunks = std::max(n_chunks0, n_chunks1);

    struct Inflight {
        int ev_slot = 0;
        size_t s0 = 0, n0 = 0;
        size_t s1 = 0, n1 = 0;
        bool ok0 = false;
        bool ok1 = false;
    };
    Inflight ring[2]{};
    int head = 0, tail = 0, inflight = 0;

    auto evict_failed_slice = [&](const std::vector<PhaseSwapOp>& ops, size_t start, size_t count,
                                  std::vector<int32_t>& res) {
        for (size_t i = 0; i < count; ++i) {
            const PhaseSwapOp& op = ops[start + i];
            const size_t out_idx = (size_t) (op.out_layer * n_expert + op.out_expert);
            if (out_idx < res.size()) res[out_idx] = kPhaseNotResident;
        }
    };

    auto commit_slice = [&](const std::vector<PhaseSwapOp>& ops, size_t start, size_t count,
                            std::vector<int32_t>& res, std::vector<PhaseSwapOp>* out_vec, int& committed_cnt) {
        for (size_t i = 0; i < count; ++i) {
            const PhaseSwapOp& op = ops[start + i];
            const size_t out_idx = (size_t) (op.out_layer * n_expert + op.out_expert);
            const size_t in_idx = (size_t) (op.in_layer * n_expert + op.in_expert);
            if (out_idx < res.size()) res[out_idx] = kPhaseNotResident;
            if (in_idx < res.size()) res[in_idx] = op.slot;
            if (out_vec != nullptr) out_vec->push_back(op);
            ++committed_cnt;
            st.bytes_copied += op.blob_bytes;
        }
    };

    auto drain_one = [&]() {
        const Inflight& ch = ring[head];
        head = (head + 1) & 1;
        --inflight;
        if (ch.n0 > 0) {
            if (ch.ok0 && sync_gpu(0, ch.ev_slot)) {
                commit_slice(plan.gpu0_ops, ch.s0, ch.n0, res0, committed0, st.committed_gpu0);
            } else {
                st.failed = true;
                evict_failed_slice(plan.gpu0_ops, ch.s0, ch.n0, res0);
            }
        }
        if (ch.n1 > 0) {
            if (ch.ok1 && sync_gpu(1, ch.ev_slot)) {
                commit_slice(plan.gpu1_ops, ch.s1, ch.n1, res1, committed1, st.committed_gpu1);
            } else {
                st.failed = true;
                evict_failed_slice(plan.gpu1_ops, ch.s1, ch.n1, res1);
            }
        }
    };

    Clock::time_point t_abort0{};
    for (size_t c = 0; c < n_chunks; ++c) {
        if (should_abort()) {
            st.aborted = true;
            t_abort0 = Clock::now();
            break;
        }
        if (inflight == 2) {
            drain_one();
            if (st.failed) break;
        }
        const int ev_slot = tail;
        const size_t s0 = c * C;
        const size_t n0 = (s0 < plan.gpu0_ops.size()) ? std::min(C, plan.gpu0_ops.size() - s0) : 0;
        const size_t s1 = c * C;
        const size_t n1 = (s1 < plan.gpu1_ops.size()) ? std::min(C, plan.gpu1_ops.size() - s1) : 0;

        bool ok0 = true;
        if (n0 > 0) ok0 = issue_gpu(0, ev_slot, plan.gpu0_ops.data() + s0, n0);
        bool ok1 = true;
        if (n1 > 0) ok1 = issue_gpu(1, ev_slot, plan.gpu1_ops.data() + s1, n1);

        Inflight ch;
        ch.ev_slot = ev_slot;
        ch.s0 = s0;
        ch.n0 = n0;
        ch.s1 = s1;
        ch.n1 = n1;
        ch.ok0 = ok0;
        ch.ok1 = ok1;
        ring[tail] = ch;
        tail = (tail + 1) & 1;
        ++inflight;
        ++st.chunks_issued;

        if (!ok0 || !ok1) {
            st.failed = true;
            break;
        }
    }

    while (inflight > 0) drain_one();

    const auto t1 = Clock::now();
    st.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (st.aborted) {
        st.abort_ms = std::chrono::duration<double, std::milli>(t1 - t_abort0).count();
    }
    return st;
}

/// Re-seeds `drive.d.usage` (and optional `usage_floor`) after PhaseSwap commits so online `adapt()`
/// does not immediately treat newly promoted experts (`u == 0`) as dead victims on Window 1.
inline void reseed_usage_after_phase_swap(
    int64_t n_layers,
    int64_t n_expert,
    const std::vector<PhaseSwapOp>& committed0,
    const std::vector<PhaseSwapOp>& committed1,
    size_t target_ranked_size,
    std::vector<float>& usage,
    std::vector<float>& usage_floor,
    float floor_base = 2.0f,
    float rank_bonus_max = 3.0f,
    float evict_decay = 0.25f) {
    if (n_layers <= 0 || n_expert <= 0 || usage.empty()) return;
    const size_t N = (size_t) (n_layers * n_expert);
    const double denom = (double) std::max<size_t>(1, target_ranked_size);
    const bool has_floor = (usage_floor.size() == usage.size());

    auto apply_ops = [&](const std::vector<PhaseSwapOp>& ops) {
        for (const PhaseSwapOp& op : ops) {
            const size_t out_idx = (size_t) (op.out_layer * n_expert + op.out_expert);
            if (out_idx < usage.size() && out_idx < N) {
                usage[out_idx] *= evict_decay;
                if (has_floor) usage_floor[out_idx] *= evict_decay;
            }
            const size_t in_idx = (size_t) (op.in_layer * n_expert + op.in_expert);
            if (in_idx < usage.size() && in_idx < N) {
                const double frac = (op.in_rank >= 0 && (size_t) op.in_rank < target_ranked_size)
                    ? (1.0 - (double) op.in_rank / denom)
                    : 0.0;
                const float seed = floor_base + rank_bonus_max * (float) std::clamp(frac, 0.0, 1.0);
                if (usage[in_idx] < seed) usage[in_idx] = seed;
                if (has_floor && usage_floor[in_idx] < floor_base * 0.5f) {
                    usage_floor[in_idx] = floor_base * 0.5f;
                }
            }
        }
    };
    apply_ops(committed0);
    apply_ops(committed1);
}

}  // namespace strata::core
