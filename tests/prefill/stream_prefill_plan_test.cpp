// tests/prefill/stream_prefill_plan_test.cpp - CPU-only unit tests for B3 StreamPrefill planner & sizing.
#include "strata/prefill/stream_prefill.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <set>
#include <vector>

using namespace strata::prefill::sp;

namespace {

void test_three_tier_spec_validation() {
    // Tier 0: Q4_K + Q5_1 -> 3,072,000 B
    const auto t0 = inspect_layer_spec(kGgmlTypeQ4_K, kGgmlTypeQ5_1, 921600u, 1843200u, 3072000u, 0, false, false, false);
    assert(t0.supported && t0.blob_bytes == 3072000u);
    // Tier 1: Q4_K + Q8_0 -> 3,584,000 B
    const auto t1 = inspect_layer_spec(kGgmlTypeQ4_K, kGgmlTypeQ8_0, 921600u, 1843200u, 3584000u, 0, false, false, false);
    assert(t1.supported && t1.blob_bytes == 3584000u);
    // Tier 2: Q5_K + Q8_0 -> 3,993,600 B
    const auto t2 = inspect_layer_spec(kGgmlTypeQ5_K, kGgmlTypeQ8_0, 1126400u, 2252800u, 3993600u, 0, false, false, false);
    assert(t2.supported && t2.blob_bytes == 3993600u);
    // Reject Hadamard / tail_off / nibble / wrong offset / unsupported type
    assert(!inspect_layer_spec(kGgmlTypeQ4_K, kGgmlTypeQ5_1, 921600u, 1843200u, 3072000u, 16, false, false, false).supported);
    assert(!inspect_layer_spec(kGgmlTypeQ4_K, kGgmlTypeQ5_1, 921600u, 1843200u, 3072000u, 0, true, false, false).supported);
    assert(!inspect_layer_spec(kGgmlTypeQ4_K, kGgmlTypeQ5_1, 921600u, 1843200u, 3072000u, 0, false, false, true).supported);
    assert(!inspect_layer_spec(2, kGgmlTypeQ5_1, 921600u, 1843200u, 3072000u, 0, false, false, false).supported);
    std::printf("[PASS] test_three_tier_spec_validation\n");
}

void test_dual_gpu_plan_invariants_and_determinism() {
    const int E = 512;
    std::vector<int32_t> counts(E, 0);
    std::vector<int32_t> res0(E, -1), res1(E, -1);

    // 100 hot on GPU0, 110 hot on GPU1, 200 routed cold (skewed counts), 102 unrouted (counts=0)
    for (int e = 0; e < 100; ++e) { res0[e] = e; counts[e] = 5 + (e % 40); }
    for (int e = 100; e < 210; ++e) { res1[e] = e - 100; counts[e] = 8 + (e % 35); }
    for (int e = 210; e < 410; ++e) { counts[e] = 1 + ((e * 17) % 120); }
    // e in [410, 512) has counts == 0 (unrouted!)

    DualGpuLayerPlan p_rank0, p_rank1;
    build_stream_prefill_plan(7, E, 3072000u, counts.data(), res0.data(), res1.data(), true, p_rank0);
    build_stream_prefill_plan(7, E, 3072000u, counts.data(), res0.data(), res1.data(), true, p_rank1);

    // 100% deterministic across independent rank invocations!
    assert(p_rank0.cold_order[0] == p_rank1.cold_order[0]);
    assert(p_rank0.cold_order[1] == p_rank1.cold_order[1]);
    assert(p_rank0.hot_order[0] == p_rank1.hot_order[0]);
    assert(p_rank0.hot_order[1] == p_rank1.hot_order[1]);
    assert(p_rank0.exec_order[0].size() == p_rank1.exec_order[0].size());
    assert(p_rank0.exec_order[1].size() == p_rank1.exec_order[1].size());

    // Exact pair-balanced cold count: |cold0 - cold1| <= 1, and ZERO unrouted experts!
    assert(p_rank0.cold_order[0].size() == 100 && p_rank0.cold_order[1].size() == 100);
    assert(p_rank0.hot_order[0].size() == 100 && p_rank0.hot_order[1].size() == 110);

    // Every routed expert [0, 410) executed EXACTLY ONCE across GPU0 U GPU1, and zero in [410, 512)!
    std::set<int> seen;
    for (int g = 0; g < 2; ++g) {
        int next_cold = 0;
        for (const auto& step : p_rank0.exec_order[g]) {
            assert(step.expert_id >= 0 && step.expert_id < 410);
            assert(counts[step.expert_id] > 0);
            assert(seen.insert(step.expert_id).second);
            if (step.is_cold) {
                assert(step.cold_idx == next_cold++);
                assert(step.expert_id == p_rank0.cold_order[g][(size_t) step.cold_idx]);
            }
        }
        assert(next_cold == (int) p_rank0.cold_order[g].size());
    }
    assert(seen.size() == 410);
    std::printf("[PASS] test_dual_gpu_plan_invariants_and_determinism\n");
}

void test_single_gpu_and_region_layout() {
    const int E = 64;
    std::vector<int32_t> counts(E, 10), res0(E, -1), res1(E, -1);
    for (int e = 0; e < 20; ++e) res0[e] = e;
    DualGpuLayerPlan p;
    build_stream_prefill_plan(0, E, 3072000u, counts.data(), res0.data(), res1.data(), false, p);
    assert(p.cold_order[0].size() == 44 && p.hot_order[0].size() == 20);
    assert(p.cold_order[1].empty() && p.hot_order[1].empty() && p.exec_order[1].empty());

    // Region layout alignment & non-overlap check for T=8192
    const auto rl = compute_region_layout(8192, 512);
    assert((rl.off_x_q8k & 255u) == 0u);
    assert((rl.off_expert_out & 255u) == 0u);
    assert((rl.total_bytes & 255u) == 0u);
    assert(rl.total_bytes < 360ULL * 1024 * 1024);   // ~315 MiB << 800 MiB old m.Dm!
    std::printf("[PASS] test_single_gpu_and_region_layout (T=8192 region=%.1f MiB)\n",
                (double) rl.total_bytes / (1024.0 * 1024.0));
}

}  // namespace

int main() {
    test_three_tier_spec_validation();
    test_dual_gpu_plan_invariants_and_determinism();
    test_single_gpu_and_region_layout();
    std::printf("ALL stream_prefill_plan_test PASSED\n");
    return 0;
}
