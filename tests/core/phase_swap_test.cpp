// tests/core/phase_swap_test.cpp - CPU-only unit tests for B4 PhaseSwap (header-only, no GPU).
#include "strata/core/phase_swap.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <set>
#include <vector>

using namespace strata::core;

namespace {

// Deterministic synthetic 64-bit payload per (layer, expert) for torn-slot verification.
uint64_t expert_tag(int32_t layer, int32_t expert) {
    return (uint64_t(uint32_t(layer)) << 32) | uint64_t(uint32_t(expert)) | 0xA500000000000000ULL;
}

void test_three_tier_size_classes_floor_and_cross_gpu_zero_copy() {
    // 6 layers across 3 exact UD-Q4_K_XL size classes:
    //   L0, L1, L3: 3,072,000 B (Tier 0)
    //   L4, L5:     3,584,000 B (Tier 1)
    //   L2:         3,993,600 B (Tier 2)
    const int64_t L = 6, E = 64;
    const size_t N = (size_t) (L * E);
    const std::vector<size_t> blob_bytes = {
        3072000u, 3072000u, 3993600u, 3072000u, 3584000u, 3584000u
    };

    std::vector<int32_t> res0(N, kPhaseNotResident);
    std::vector<int32_t> res1(N, kPhaseNotResident);
    int32_t next0 = 0, next1 = 0;
    // Populate 20 experts/layer: even experts on GPU0, odd experts on GPU1 (10 per GPU per layer).
    for (int32_t l = 0; l < L; ++l) {
        for (int32_t e = 0; e < 20; ++e) {
            const size_t idx = (size_t) (l * E + e);
            if ((e & 1) == 0) res0[idx] = next0++;
            else res1[idx] = next1++;
        }
    }

    // Target wants:
    // - L0 experts 30..59 (completely cold), L1 experts 1,3,5,7 (already on GPU1!), plus some cold in L2, L4, L5.
    std::vector<std::pair<int32_t, int32_t>> target;
    // Put already-on-GPU1 experts of L1 at the very top to verify cross-GPU zero-copy preservation.
    for (int32_t e : {1, 3, 5, 7}) target.push_back({1, e});
    for (int32_t e = 30; e < 60; ++e) target.push_back({0, e});
    for (int32_t e = 25; e < 45; ++e) target.push_back({2, e});
    for (int32_t e = 25; e < 50; ++e) target.push_back({4, e});
    for (int32_t e = 25; e < 40; ++e) target.push_back({5, e});

    const int min_floor = 8;
    const PhaseSwapPlan plan = plan_phase_swap(L, E, res0, res1, target, blob_bytes, min_floor, /*min_diff=*/1, /*max_swaps=*/0);
    assert(plan.total_diff > 0);
    assert(!plan.gpu0_ops.empty());
    assert(!plan.gpu1_ops.empty());

    // Apply plan virtually and check ALL invariants.
    std::set<std::pair<int, int32_t>> used_slots;
    auto check_ops = [&](int gpu, const std::vector<PhaseSwapOp>& ops, std::vector<int32_t>& res,
                         const std::vector<int32_t>& other_res) {
        for (const auto& op : ops) {
            // 1. Exact blob_bytes match!
            assert(blob_bytes[(size_t) op.in_layer] == blob_bytes[(size_t) op.out_layer]);
            assert(op.blob_bytes == blob_bytes[(size_t) op.in_layer]);
            // 2. Slot uniqueness and matches victim's old slot.
            assert(used_slots.insert({gpu, op.slot}).second);
            const size_t out_idx = (size_t) (op.out_layer * E + op.out_expert);
            const size_t in_idx = (size_t) (op.in_layer * E + op.in_expert);
            assert(res[out_idx] == op.slot);
            // 3. Incoming was strictly cold on BOTH GPUs (zero redundant copy!).
            assert(res[in_idx] == kPhaseNotResident);
            assert(other_res[in_idx] == kPhaseNotResident);
        }
    };
    check_ops(0, plan.gpu0_ops, res0, res1);
    check_ops(1, plan.gpu1_ops, res1, res0);

    // Apply swaps to verify post-swap floor & cross-GPU preservation.
    for (const auto& op : plan.gpu0_ops) {
        res0[(size_t) (op.out_layer * E + op.out_expert)] = kPhaseNotResident;
        res0[(size_t) (op.in_layer * E + op.in_expert)] = op.slot;
    }
    for (const auto& op : plan.gpu1_ops) {
        res1[(size_t) (op.out_layer * E + op.out_expert)] = kPhaseNotResident;
        res1[(size_t) (op.in_layer * E + op.in_expert)] = op.slot;
    }
    // Cross-GPU experts {1, 1/3/5/7} stayed on GPU1 without ever being touched!
    for (int32_t e : {1, 3, 5, 7}) {
        const size_t idx = (size_t) (1 * E + e);
        assert(res1[idx] >= 0);
        assert(res0[idx] == kPhaseNotResident);
    }
    // Every layer respects min_floor = 8, and GPU0/GPU1 are strictly disjoint!
    for (int32_t l = 0; l < L; ++l) {
        int cnt = 0;
        for (int32_t e = 0; e < E; ++e) {
            const size_t idx = (size_t) (l * E + e);
            assert(!(res0[idx] >= 0 && res1[idx] >= 0));
            if (res0[idx] >= 0 || res1[idx] >= 0) ++cnt;
        }
        assert(cnt >= min_floor);
    }
    std::printf("[PASS] test_three_tier_size_classes_floor_and_cross_gpu_zero_copy (diff=%d, g0=%zu, g1=%zu)\n",
                plan.total_diff, plan.gpu0_ops.size(), plan.gpu1_ops.size());
}

void test_qd2_preemption_and_zero_torn_slots() {
    const int64_t L = 4, E = 128;
    const size_t N = (size_t) (L * E);
    const std::vector<size_t> blob_bytes(L, 3072000u);

    auto run_case = [&](int abort_at_chunk) {
        std::vector<int32_t> res0(N, kPhaseNotResident), res1(N, kPhaseNotResident);
        std::vector<uint64_t> vram0, vram1;
        // Initialize 40 slots/layer split 20 GPU0 + 20 GPU1 (total 80 per GPU).
        for (int32_t l = 0; l < L; ++l) {
            for (int32_t e = 0; e < 40; ++e) {
                const size_t idx = (size_t) (l * E + e);
                if (e < 20) {
                    res0[idx] = (int32_t) vram0.size();
                    vram0.push_back(expert_tag(l, e));
                } else {
                    res1[idx] = (int32_t) vram1.size();
                    vram1.push_back(expert_tag(l, e));
                }
            }
        }
        // Target wants completely disjoint cold experts 60..99 for every layer.
        std::vector<std::pair<int32_t, int32_t>> target;
        for (int32_t e = 60; e < 100; ++e)
            for (int32_t l = 0; l < L; ++l) target.push_back({l, e});

        const PhaseSwapPlan plan = plan_phase_swap(L, E, res0, res1, target, blob_bytes, /*min_floor=*/0, /*min_diff=*/1, 0);
        assert(plan.total_diff == 160);   // 80 GPU0 + 80 GPU1

        // Simulate staged DMA: issue writes a "pending" marker into vram, sync finalizes the real expert_tag.
        // If any slot were left with pending marker or mismatched tag vs res0/res1, torn_slots > 0!
        struct PendingWrite { int32_t slot; uint64_t final_tag; };
        std::vector<PendingWrite> pending[2][2];   // [gpu][ev_slot]
        int poll_count = 0;
        std::vector<PhaseSwapOp> comm0, comm1;
        const PhaseSwapStats st = execute_phase_swap_qd2(
            plan, /*chunk_per_gpu=*/8, E, res0, res1,
            [&]() -> bool {
                const bool stop = (abort_at_chunk >= 0 && poll_count >= abort_at_chunk);
                ++poll_count;
                return stop;
            },
            [&](int gpu, int ev_slot, const PhaseSwapOp* ops, size_t cnt) -> bool {
                auto& vram = (gpu == 0) ? vram0 : vram1;
                pending[gpu][ev_slot].clear();
                for (size_t i = 0; i < cnt; ++i) {
                    vram[(size_t) ops[i].slot] = 0xDEADBEEFDEADBEEFULL;   // in-flight marker
                    pending[gpu][ev_slot].push_back({ops[i].slot, expert_tag(ops[i].in_layer, ops[i].in_expert)});
                }
                return true;
            },
            [&](int gpu, int ev_slot) -> bool {
                auto& vram = (gpu == 0) ? vram0 : vram1;
                for (const auto& pw : pending[gpu][ev_slot]) vram[(size_t) pw.slot] = pw.final_tag;
                pending[gpu][ev_slot].clear();
                return true;
            },
            &comm0, &comm1);

        if (abort_at_chunk < 0) {
            assert(!st.aborted && !st.failed);
            assert(st.committed_total() == 160);
        } else {
            assert(st.aborted && !st.failed);
            assert(st.committed_total() == std::min(160, abort_at_chunk * 16));
        }

        // Verify ZERO torn slots across 100% of active resident entries on both GPUs!
        int active0 = 0, active1 = 0;
        for (int32_t l = 0; l < L; ++l) {
            for (int32_t e = 0; e < E; ++e) {
                const size_t idx = (size_t) (l * E + e);
                assert(!(res0[idx] >= 0 && res1[idx] >= 0));
                if (res0[idx] >= 0) {
                    assert(vram0[(size_t) res0[idx]] == expert_tag(l, e));
                    ++active0;
                }
                if (res1[idx] >= 0) {
                    assert(vram1[(size_t) res1[idx]] == expert_tag(l, e));
                    ++active1;
                }
            }
        }
        assert(active0 == 80 && active1 == 80);
    };

    run_case(-1);   // Full completion
    run_case(0);    // Immediate abort before chunk 0
    run_case(1);    // Abort after 1 chunk (QD=1 in flight)
    run_case(3);    // Abort mid-plan (QD=2 in flight)
    run_case(9);    // Abort right before last chunk
    std::printf("[PASS] test_qd2_preemption_and_zero_torn_slots (all 5 abort points verified, 0 torn slots)\n");
}

void test_qd2_copy_failure_fails_closed() {
    const int64_t L = 2, E = 32;
    const size_t N = (size_t) (L * E);
    const std::vector<size_t> blob_bytes(L, 3072000u);
    std::vector<int32_t> res0(N, kPhaseNotResident), res1(N, kPhaseNotResident);
    for (int32_t e = 0; e < 16; ++e) {
        res0[(size_t) e] = e;
        res1[(size_t) (E + e)] = e;
    }
    std::vector<std::pair<int32_t, int32_t>> target;
    for (int32_t e = 16; e < 32; ++e) {
        target.push_back({0, e});
        target.push_back({1, e});
    }
    const PhaseSwapPlan plan = plan_phase_swap(L, E, res0, res1, target, blob_bytes, 0, 1, 0);
    assert(plan.gpu0_ops.size() == 16 && plan.gpu1_ops.size() == 16);

    int calls_gpu0 = 0;
    const PhaseSwapStats st = execute_phase_swap_qd2(
        plan, /*chunk_per_gpu=*/8, E, res0, res1,
        [] { return false; },
        [&](int gpu, int, const PhaseSwapOp*, size_t) -> bool {
            if (gpu == 0 && ++calls_gpu0 == 2) return false;   // fail chunk 1 on GPU0
            return true;
        },
        [](int, int) { return true; });

    assert(st.failed);
    // Chunk 0 (8 ops on GPU0 + 8 ops on GPU1) succeeded; Chunk 1 on GPU1 succeeded; Chunk 1 on GPU0 failed safely:
    assert(st.committed_gpu0 == 8);
    assert(st.committed_gpu1 == 16);
    // Failed GPU0 chunk 1 victims MUST be kPhaseNotResident (never pointing to half-written VRAM),
    // and failed GPU0 chunk 1 incoming experts MUST NOT be marked resident!
    for (size_t i = 8; i < 16; ++i) {
        const auto& op = plan.gpu0_ops[i];
        assert(res0[(size_t) (op.out_layer * E + op.out_expert)] == kPhaseNotResident);
        assert(res0[(size_t) (op.in_layer * E + op.in_expert)] == kPhaseNotResident);
    }
    std::printf("[PASS] test_qd2_copy_failure_fails_closed\n");
}

void test_qd2_sync_failure_asymmetric_and_limits() {
    // 1. Asymmetric ops (gpu0 has 12 ops, gpu1 has 0 ops) + sync_gpu failure on chunk 1 -> fail-closed!
    const int64_t L = 2, E = 32;
    const size_t N = (size_t) (L * E);
    const std::vector<size_t> blob_bytes(L, 3072000u);
    std::vector<int32_t> res0(N, kPhaseNotResident), res1(N, kPhaseNotResident);
    for (int32_t e = 0; e < 12; ++e) res0[(size_t) e] = e;
    std::vector<std::pair<int32_t, int32_t>> target;
    for (int32_t e = 12; e < 24; ++e) target.push_back({0, e});

    // Empty target -> empty plan
    assert(plan_phase_swap(L, E, res0, res1, {}, blob_bytes, 0, 1, 0).total_diff == 0);
    // min_diff > actual diff (12 < 20) -> skipped cleanly
    assert(plan_phase_swap(L, E, res0, res1, target, blob_bytes, 0, /*min_diff=*/20, 0).total_diff == 0);
    // max_swaps truncation (12 -> 5)
    const PhaseSwapPlan trunc = plan_phase_swap(L, E, res0, res1, target, blob_bytes, 0, 1, /*max_swaps=*/5);
    assert(trunc.total_diff == 5 && trunc.gpu0_ops.size() == 5 && trunc.gpu1_ops.empty());

    const PhaseSwapPlan plan = plan_phase_swap(L, E, res0, res1, target, blob_bytes, 0, 1, 0);
    assert(plan.gpu0_ops.size() == 12 && plan.gpu1_ops.empty());
    int sync_calls = 0;
    const PhaseSwapStats st = execute_phase_swap_qd2(
        plan, /*chunk_per_gpu=*/8, E, res0, res1,
        [] { return false; },
        [](int, int, const PhaseSwapOp*, size_t) { return true; },
        [&](int gpu, int) -> bool {
            assert(gpu == 0);
            return (++sync_calls == 1);   // chunk 0 succeeds (8 ops), chunk 1 fails sync (4 ops)
        });
    assert(st.failed && st.committed_gpu0 == 8 && st.committed_gpu1 == 0);
    for (size_t i = 8; i < 12; ++i) {
        const auto& op = plan.gpu0_ops[i];
        assert(res0[(size_t) (op.out_layer * E + op.out_expert)] == kPhaseNotResident);
        assert(res0[(size_t) (op.in_layer * E + op.in_expert)] == kPhaseNotResident);
    }
    std::printf("[PASS] test_qd2_sync_failure_asymmetric_and_limits\n");
}

void test_profile_store_prior_retention_and_reseed_handoff() {
    const int64_t L = 4, E = 32;
    std::vector<std::pair<int32_t, int32_t>> raw_base;
    for (int32_t l = 0; l < L; ++l)
        for (int32_t e = 0; e < E; ++e) raw_base.push_back({l, e});

    PhaseProfileStore store;
    store.init(L, E, raw_base, /*loaded_t1=*/{}, /*loaded_t2=*/{}, /*core_start=*/1, /*core_end=*/3, /*num_passes=*/2,
               /*min_save_updates=*/8, /*prior_weight=*/50.0);

    // Cold start: both T1 and T2 already have valid profiles, and T2 boosts core layers [1, 3).
    assert(store.has_profile(PhaseId::T1));
    assert(store.has_profile(PhaseId::T2));
    assert(!store.loaded_from_disk(PhaseId::T1));
    assert(!store.loaded_from_disk(PhaseId::T2));
    assert(store.ranked(PhaseId::T2)[0].first == 1);   // core layer boosted to rank 0

    // Short turn (3 decode updates < min_save_updates=8): must NOT trigger disk overwrite.
    std::vector<float> u((size_t) (L * E), 0.0f);
    u[(size_t) (3 * E + 31)] = 1.0f;   // previously coldest expert gets tiny heat
    for (int i = 0; i < 3; ++i) store.record_decode_usage(PhaseId::T1, u);
    assert(!store.needs_save(PhaseId::T1));

    // After 8 updates, save becomes allowed, AND prior-blended ranking keeps top prior experts
    // ahead of a single low-heat expert (unlike pure-heat which would blow away 9,000 unrouted experts!).
    for (int i = 0; i < 5; ++i) store.record_decode_usage(PhaseId::T1, u);
    assert(store.needs_save(PhaseId::T1));
    const auto& r1 = store.refresh_ranked(PhaseId::T1);
    assert(r1[0].first == 0 && r1[0].second == 0);   // prior rank 0 (score 50.0) beats cold expert with heat 8.0!

    // Sustained heat in T1 (200.0) naturally overrides prior rank 0 (50.0), without polluting T2!
    std::vector<float> hot_t1((size_t) (L * E), 0.0f);
    hot_t1[(size_t) (3 * E + 30)] = 200.0f;
    store.record_decode_usage(PhaseId::T1, hot_t1);
    const auto& r1_after = store.refresh_ranked(PhaseId::T1);
    assert(r1_after[0].first == 3 && r1_after[0].second == 30);
    assert(store.updates(PhaseId::T2) == 0);   // zero cross-phase contamination!

    // Usage reseed handoff: promoted experts rise above STRATA_ADAPT_MIN_U_DEAD (1.0), victims decay.
    std::vector<float> usage((size_t) (L * E), 0.0f);
    std::vector<float> floor((size_t) (L * E), 0.0f);
    usage[(size_t) (0 * E + 5)] = 4.0f;   // victim
    std::vector<PhaseSwapOp> comm0 = {PhaseSwapOp{3, 30, 0, 5, 7, 0, 3072000u}};
    std::vector<PhaseSwapOp> comm1;
    reseed_usage_after_phase_swap(L, E, comm0, comm1, r1_after.size(), usage, floor);
    assert(usage[(size_t) (3 * E + 30)] >= 4.9f);   // floor_base(2.0) + rank_bonus(~3.0)
    assert(usage[(size_t) (0 * E + 5)] <= 1.01f);   // decayed 4.0 * 0.25 = 1.0
    assert(floor[(size_t) (3 * E + 30)] >= 1.0f);
    std::printf("[PASS] test_profile_store_prior_retention_and_reseed_handoff\n");
}

}  // namespace

int main() {
    test_three_tier_size_classes_floor_and_cross_gpu_zero_copy();
    test_qd2_preemption_and_zero_torn_slots();
    test_qd2_copy_failure_fails_closed();
    test_qd2_sync_failure_asymmetric_and_limits();
    test_profile_store_prior_retention_and_reseed_handoff();
    std::printf("ALL phase_swap_test PASSED\n");
    return 0;
}
