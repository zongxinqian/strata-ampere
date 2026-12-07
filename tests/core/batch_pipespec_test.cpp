#include "strata/core/batch_pipespec.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_single_and_empty() {
    const int one[] = {0};
    check(strata::core::batch_split_point(nullptr, 2) == 0, "null rows");
    check(strata::core::batch_split_point(one, 0) == 0, "S=0");
    check(strata::core::batch_split_point(one, 1) == 0, "S=1");
    const int same3[] = {2, 2, 2};
    check(strata::core::batch_split_point(same3, 3) == 0, "all same slot -> no split");
    std::printf("[PASS] test_single_and_empty\n");
}

void test_one_row_per_slot() {
    const int s2[] = {0, 1};
    check(strata::core::batch_split_point(s2, 2) == 1, "S=2 -> 1+1");
    const int s3[] = {0, 1, 2};
    check(strata::core::batch_split_point(s3, 3) == 2, "S=3 -> 2+1");
    const int s4[] = {0, 1, 2, 3};
    check(strata::core::batch_split_point(s4, 4) == 2, "S=4 -> 2+2");
    const int s5[] = {0, 1, 2, 3, 4};
    check(strata::core::batch_split_point(s5, 5) == 3, "S=5 -> 3+2");
    std::printf("[PASS] test_one_row_per_slot\n");
}

void test_multi_row_slot_boundaries() {
    const int a[] = {0, 0, 0, 1};
    check(strata::core::batch_split_point(a, 4) == 3, "[0,0,0,1] -> split at 3");
    const int b[] = {0, 1, 1, 1};
    check(strata::core::batch_split_point(b, 4) == 1, "[0,1,1,1] -> split at 1");
    const int c[] = {0, 0, 0, 0, 1, 1, 1, 1};
    check(strata::core::batch_split_point(c, 8) == 4, "2x4 DFlash2 batch -> split at 4");
    const int d[] = {1, 1, 3, 3, 5, 5};
    const int md = strata::core::batch_split_point(d, 6);
    check(md == 4 && d[md] != d[md - 1], "3x2 slots -> never splits a slot");
    std::printf("[PASS] test_multi_row_slot_boundaries\n");
}

void test_gate_conditions() {
    const int s4[] = {0, 1, 2, 3};
    check(strata::core::batch_pipespec_split_if(false, true, s4, 4) == 0, "disabled -> 0");
    check(strata::core::batch_pipespec_split_if(true, false, s4, 4) == 0, "non-TP -> 0");
    check(strata::core::batch_pipespec_split_if(true, true, s4, 4) == 2, "enabled+TP -> 2");
    std::printf("[PASS] test_gate_conditions\n");
}

}  // namespace

int main() {
    test_single_and_empty();
    test_one_row_per_slot();
    test_multi_row_slot_boundaries();
    test_gate_conditions();
    std::printf("ALL batch_pipespec_test PASSED\n");
    return 0;
}
