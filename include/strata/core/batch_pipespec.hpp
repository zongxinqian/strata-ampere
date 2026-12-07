// include/strata/core/batch_pipespec.hpp - PipeSpec Mode A (STRATA_TP2=1 + --batch 2..4)
// slot-boundary micro-batch split helper for intra-window G=2 GPU/CPU ping-pong.
#pragma once

#include <cstdlib>

namespace strata::core {

/// Finds the contiguous slot boundary `m` in `[1, S - 1]` (`rows[m] != rows[m - 1]`)
/// closest to `(S + 1) / 2` so Group 0 `[0, m)` and Group 1 `[m, S)` own strictly
/// disjoint batch slots. Returns 0 when `S < 2` or all rows belong to a single slot.
inline int batch_split_point(const int* rows, int S) {
    if (rows == nullptr || S < 2) return 0;
    int best_m = 0;
    int best_dist = S + 1;
    for (int m = 1; m < S; ++m) {
        if (rows[m] == rows[m - 1]) continue;
        // Minimize |2*m - S|; on a tie (e.g. S=3: m=1 vs m=2 -> dist=1), prefer larger m
        // so Group 0 matches the solo `(T + 1) / 2` split convention (2+1 for S=3).
        const int diff = 2 * m - S;
        const int dist = diff < 0 ? -diff : diff;
        if (dist < best_dist || (dist == best_dist && m > best_m)) {
            best_dist = dist;
            best_m = m;
        }
    }
    return best_m;
}

/// Opt-in gate for PipeSpec Mode A intra-window G=2 ping-pong on TP=2 batch windows.
/// Set `STRATA_TP2_PIPESPEC=1` to enable; unset or `0` keeps G=1.
inline bool batch_pipespec_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TP2_PIPESPEC");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

/// Pure testable variant (accepts explicit `enabled` flag instead of reading env).
inline int batch_pipespec_split_if(bool enabled, bool has_tp, const int* rows, int S) {
    if (!enabled || !has_tp) return 0;
    return batch_split_point(rows, S);
}

/// Returns the Group 0/1 split index `m > 0` when PipeSpec Mode A is active for this
/// TP=2 batch window, or 0 when the window runs as a single group (`G = 1`).
inline int batch_pipespec_split(bool has_tp, const int* rows, int S) {
    return batch_pipespec_split_if(batch_pipespec_env(), has_tp, rows, S);
}

}  // namespace strata::core
