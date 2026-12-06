// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
    size_t cap = 1;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    table6_.assign(cap, Slot6{});
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens);
}

void SuffixDrafter::reset() {
    hist_.clear();
    std::fill(table_.begin(), table_.end(), Slot{});
    std::fill(table6_.begin(), table6_.end(), Slot6{});
    last_match_ = 0;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

uint64_t SuffixDrafter::key6_at(size_t end) const {
    uint64_t h = (uint32_t) hist_[end - 5] * 0x9E3779B97F4A7C15ull;
    h = mix(h ^ ((uint64_t) (uint32_t) hist_[end - 4] + 0x632BE59BD9B4E019ull));
    h = mix(h ^ ((uint64_t) (uint32_t) hist_[end - 3] * 0xBF58476D1CE4E5B9ull));
    h = mix(h ^ ((uint64_t) (uint32_t) hist_[end - 2] * 0x94D049BB133111EBull));
    h = mix(h ^ ((uint64_t) (uint32_t) hist_[end - 1] + 0x517CC1B727220A95ull));
    h = mix(h ^ ((uint64_t) (uint32_t) hist_[end] << 1));
    return h | 1ull;
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

SuffixDrafter::Slot6* SuffixDrafter::find_slot6(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot6& s = table6_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end >= 2) {
            if (Slot* s = find_slot(key_at(end), true)) {
                for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
                s->pos[0] = (uint32_t) end;
                if (s->n < WAYS) ++s->n;
            }
        }
        if (end >= 5) {
            if (Slot6* s6 = find_slot6(key6_at(end), true)) {
                for (int w = WAYS6 - 1; w > 0; --w) s6->pos[w] = s6->pos[w - 1];
                s6->pos[0] = (uint32_t) end;
                if (s6->n < WAYS6) ++s6->n;
            }
        }
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    size_t best_end = 0;
    int best_len = 0;
    auto scan = [&](const uint32_t* pos, int cnt) {
        for (int w = 0; w < cnt; ++w) {
            const size_t p = pos[w];
            if (p >= cur) continue;                             // the current suffix itself
            int len = 0;
            while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
            if (len > best_len || (len == best_len && p > best_end)) { best_len = len; best_end = p; }
        }
    };
    if (cur >= 5) {
        if (const Slot6* s6 = find_slot6(key6_at(cur), false)) scan(s6->pos, s6->n);
    }
    if (const Slot* s = find_slot(key_at(cur), false)) scan(s->pos, s->n);
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's n-grams only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    return k;
}

int SuffixDrafter::propose_query(const int32_t* query, int n_query, int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || query == nullptr || n_query < 3 || max_k <= 0) return 0;
    size_t best_end = 0;
    int best_len = 0;
    const int lim_q = std::min(max_match_, n_query);
    auto scan = [&](const uint32_t* pos, int cnt) {
        for (int w = 0; w < cnt; ++w) {
            const size_t p = pos[w];
            if (p + 1 >= n) continue;   // need at least 1 continuation token after match
            int len = 0;
            while (len < lim_q && len <= (int) p && hist_[p - (size_t) len] == query[n_query - 1 - len]) ++len;
            if (len > best_len || (len == best_len && p > best_end)) { best_len = len; best_end = p; }
        }
    };
    if (n_query >= 6) {
        uint64_t h = (uint32_t) query[n_query - 6] * 0x9E3779B97F4A7C15ull;
        h = mix(h ^ ((uint64_t) (uint32_t) query[n_query - 5] + 0x632BE59BD9B4E019ull));
        h = mix(h ^ ((uint64_t) (uint32_t) query[n_query - 4] * 0xBF58476D1CE4E5B9ull));
        h = mix(h ^ ((uint64_t) (uint32_t) query[n_query - 3] * 0x94D049BB133111EBull));
        h = mix(h ^ ((uint64_t) (uint32_t) query[n_query - 2] + 0x517CC1B727220A95ull));
        h = mix(h ^ ((uint64_t) (uint32_t) query[n_query - 1] << 1));
        if (const Slot6* s6 = find_slot6(h | 1ull, false)) scan(s6->pos, s6->n);
    }
    const uint64_t a = (uint32_t) query[n_query - 3];
    const uint64_t b = (uint32_t) query[n_query - 2];
    const uint64_t c = (uint32_t) query[n_query - 1];
    const uint64_t key = mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    if (const Slot* s = find_slot(key, false)) scan(s->pos, s->n);
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    int k = 0;
    for (size_t q = best_end + 1; q < n && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

void SuffixDrafter::compact_keep_recent(size_t keep_tokens) {
    if (hist_.size() <= keep_tokens) return;
    std::vector<int32_t> tail(hist_.end() - (std::ptrdiff_t) keep_tokens, hist_.end());
    reset();
    append(tail.data(), tail.size());
}

}  // namespace strata::spec
