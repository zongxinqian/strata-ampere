// src/prefill/stream_prefill_sm86.cu - B3 StreamPrefill: 0-ULP sm_86 INT8 Tensor Core
// grouped MoE kernel + QD=2 double-buffered per-rank streaming runner.
//
// IMPORTANT: Compiled in `strata_prefill` WITHOUT `-use_fast_math` to preserve exact IEEE
// rounding in `silu_expf_rn`, `quantize_gather_q8_k_kernel`, and `scatter_add_weighted_kernel`.
#include "strata/prefill/stream_prefill_sm86.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace strata::prefill::sp {

namespace {

// Exact GGML quantization block layouts (verified against strata-ggml & UD-Q4_K_XL).
struct BlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K must be 144 bytes");

struct BlockQ5K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ5K) == 176, "BlockQ5K must be 176 bytes");

struct BlockQ5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_1) == 24, "BlockQ5_1 must be 24 bytes");

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

struct BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(BlockQ8K) == 292, "BlockQ8K must be 292 bytes");

// ============================================================================
// Device PTX & bit-packing helpers (sm_86 INT8 Tensor Core m16n8k32)
// ============================================================================

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
    (void) a0; (void) a1; (void) a2; (void) a3;
    (void) b0; (void) b1;
    (void) c0; (void) c1; (void) c2; (void) c3;
    d0 = d1 = d2 = d3 = 0;
    __trap();
#endif
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j,
                                                     const uint8_t* q,
                                                     uint8_t& sc,
                                                     uint8_t& m) {
    if (j < 4) {
        sc = static_cast<uint8_t>(q[j] & 63u);
        m  = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m  = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

__device__ __forceinline__ uint32_t expand_4bits_to_bit4_bytes(uint32_t bits4) {
    return ((bits4 & 1u) << 4) |
           ((bits4 & 2u) << 11) |
           ((bits4 & 4u) << 18) |
           ((bits4 & 8u) << 25);
}

__device__ __forceinline__ uint32_t load_u32_from_2b_aligned(const void* ptr) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
    return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
}

// Pure-FP32 Cody-Waite + degree-7 Horner expf (< 0.51 ULP for x in [-17, 88.72]).
__device__ __forceinline__ float silu_expf_rn(float x) {
    if (x < -17.0f) return 0.0f;
    if (x > 88.722839f) return __int_as_float(0x7F800000);
    const float k = rintf(x * 1.4426950408889634f);
    float r = fmaf(k, -0.693145751953125f, x);
    r       = fmaf(k, -1.4286067653301870e-6f, r);
    float p = 1.98412698e-4f;
    p = fmaf(p, r, 1.38888889e-3f);
    p = fmaf(p, r, 8.33333333e-3f);
    p = fmaf(p, r, 4.16666667e-2f);
    p = fmaf(p, r, 1.66666667e-1f);
    p = fmaf(p, r, 5.00000000e-1f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    const int ki = __float2int_rn(k);
    const int ka = ki >> 1;
    const int kb = ki - ka;
    const float sa = __int_as_float((ka + 127) << 23);
    const float sb = __int_as_float((kb + 127) << 23);
    return (p * sa) * sb;
}

// ============================================================================
// 1. Token Grouping Kernels
// ============================================================================

__global__ void count_experts_smem512_kernel(const int32_t* __restrict__ d_topk_ids,
                                             int total,
                                             int n_experts,
                                             int32_t* __restrict__ counts) {
    __shared__ int32_t s_hist[512];
    const int tid = static_cast<int>(threadIdx.x);
    s_hist[tid] = 0;
    s_hist[tid + 256] = 0;
    __syncthreads();

    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int idx = static_cast<int>(blockIdx.x) * 256 + tid; idx < total; idx += stride) {
        const int32_t e = d_topk_ids[idx];
        if (e >= 0 && e < n_experts) atomicAdd(&s_hist[e], 1);
    }
    __syncthreads();

    if (tid < n_experts && s_hist[tid] > 0) atomicAdd(&counts[tid], s_hist[tid]);
    if (tid + 256 < n_experts && s_hist[tid + 256] > 0) atomicAdd(&counts[tid + 256], s_hist[tid + 256]);
}

__global__ void count_experts_generic_kernel(const int32_t* __restrict__ d_topk_ids,
                                             int total,
                                             int n_experts,
                                             int32_t* __restrict__ counts) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int32_t e = d_topk_ids[idx];
    if (e >= 0 && e < n_experts) atomicAdd(&counts[e], 1);
}

__global__ void exclusive_scan_512_kernel(const int32_t* __restrict__ counts,
                                          int n_experts,
                                          int32_t* __restrict__ offsets,
                                          int32_t* __restrict__ write_cursor) {
    __shared__ int32_t s_warp_totals[16];
    __shared__ int32_t s_warp_bases[16];
    __shared__ int32_t s_total;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t val = (tid < n_experts) ? counts[tid] : 0;
    int32_t inc = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t up = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += up;
    }
    if (lane == 31) s_warp_totals[warp] = inc;
    __syncthreads();

    if (warp == 0) {
        const int32_t wt = (lane < 16) ? s_warp_totals[lane] : 0;
        int32_t winc = wt;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int32_t up = __shfl_up_sync(0xFFFFFFFFu, winc, off);
            if (lane >= off) winc += up;
        }
        if (lane < 16) s_warp_bases[lane] = winc - wt;
        if (lane == 15) s_total = winc;
    }
    __syncthreads();

    const int32_t exc = s_warp_bases[warp] + (inc - val);
    if (tid < n_experts) {
        offsets[tid] = exc;
        write_cursor[tid] = exc;
    }
    if (tid == 0) offsets[n_experts] = s_total;
}

__global__ void exclusive_scan_serial_kernel(const int32_t* __restrict__ counts,
                                             int n_experts,
                                             int32_t* __restrict__ offsets,
                                             int32_t* __restrict__ write_cursor) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int32_t acc = 0;
    for (int e = 0; e < n_experts; ++e) {
        offsets[e] = acc;
        write_cursor[e] = acc;
        acc += counts[e];
    }
    offsets[n_experts] = acc;
}

__global__ void scatter_grouped_tokens_kernel(const int32_t* __restrict__ d_topk_ids,
                                              const float* __restrict__ d_topk_w,
                                              int total,
                                              int K,
                                              int n_experts,
                                              int32_t* __restrict__ write_cursor,
                                              int32_t* __restrict__ sorted_tok_idx,
                                              int32_t* __restrict__ sorted_slot_idx,
                                              float* __restrict__ sorted_w) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int32_t e = d_topk_ids[idx];
    if (e < 0 || e >= n_experts) return;
    const int32_t pos = atomicAdd(&write_cursor[e], 1);
    sorted_tok_idx[pos] = idx / K;
    sorted_slot_idx[pos] = idx % K;
    sorted_w[pos] = d_topk_w[idx];
}

// ============================================================================
// 2. Fused Gather + Exact Q8_K Quantization Kernel
// ============================================================================

__global__ void quantize_gather_q8_k_kernel(const float* __restrict__ d_x_f32,
                                            const int32_t* __restrict__ d_sorted_tok_idx,
                                            const int32_t* __restrict__ d_offsets,
                                            int n_experts,
                                            int T_tokens,
                                            int total_rows,
                                            int n_embd,
                                            int n_blocks,
                                            BlockQ8K* __restrict__ d_x_q8k) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp_in_blk;
    const int active_rows = (d_offsets != nullptr) ? d_offsets[n_experts] : total_rows;
    const int safe_rows   = (active_rows < total_rows) ? active_rows : total_rows;
    const int total_warps = safe_rows * n_blocks;
    if (global_warp >= total_warps) return;

    const int row = global_warp / n_blocks;
    const int blk = global_warp % n_blocks;
    const int src_tok = (d_sorted_tok_idx != nullptr) ? d_sorted_tok_idx[row] : row;
    if (src_tok < 0 || src_tok >= T_tokens) return;

    const float* x_ptr = d_x_f32 + static_cast<size_t>(src_tok) * n_embd + static_cast<size_t>(blk) * 256;

    float xv[8];
    float best_ax  = -1.0f;
    float best_val = 0.0f;
    int   best_idx = 256;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int idx = t * 32 + lane;
        const float v = x_ptr[idx];
        xv[t] = v;
        const float ax = fabsf(v);
        if (ax > best_ax || (ax == best_ax && idx < best_idx)) {
            best_ax  = ax;
            best_val = v;
            best_idx = idx;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o_ax  = __shfl_xor_sync(0xFFFFFFFFu, best_ax, off);
        const float o_val = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
        const int   o_idx = __shfl_xor_sync(0xFFFFFFFFu, best_idx, off);
        if (o_ax > best_ax || (o_ax == best_ax && o_idx < best_idx)) {
            best_ax  = o_ax;
            best_val = o_val;
            best_idx = o_idx;
        }
    }

    BlockQ8K* out_blk = d_x_q8k + static_cast<size_t>(global_warp);
    if (best_ax == 0.0f) {
        if (lane == 0) out_blk->d = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) out_blk->qs[t * 32 + lane] = 0;
        if (lane < 16) out_blk->bsums[lane] = 0;
        return;
    }

    const float iscale = -127.0f / best_val;
    if (lane == 0) out_blk->d = 1.0f / iscale;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        int q = __float2int_rn(iscale * xv[t]);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        out_blk->qs[t * 32 + lane] = static_cast<int8_t>(q);

        int s = q;
        s += __shfl_down_sync(0xFFFFFFFFu, s, 8);
        s += __shfl_down_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_down_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_down_sync(0xFFFFFFFFu, s, 1);
        if (lane == 0) out_blk->bsums[2 * t] = static_cast<int16_t>(s);
        else if (lane == 16) out_blk->bsums[2 * t + 1] = static_cast<int16_t>(s);
    }
}

// ============================================================================
// 3. Fused Gate + Up (Q4_K / Q5_K x Q8_K) + SiLU -> Q8_0 sm_86 INT8 TC Kernel
// ============================================================================

template <int QT_GU>
__global__ void fused_gate_up_silu_q8_0_kernel(const void* __restrict__ d_gate_void,
                                               const void* __restrict__ d_up_void,
                                               const BlockQ8K* __restrict__ d_x_q8k,
                                               int M_e,
                                               int8_t* __restrict__ d_act_qs,
                                               uint16_t* __restrict__ d_act_d_fp16,
                                               int16_t* __restrict__ d_act_sum) {
    static_assert(QT_GU == kGgmlTypeQ4_K || QT_GU == kGgmlTypeQ5_K, "Unsupported QT_GU");
    using WeightBlock = std::conditional_t<QT_GU == kGgmlTypeQ4_K, BlockQ4K, BlockQ5K>;

    constexpr int kNbK    = 10;
    constexpr int kNff    = 640;
    constexpr int kNbNff  = 20;
    constexpr int kStride = 80;

    const auto* gate_w = static_cast<const WeightBlock*>(d_gate_void);
    const auto* up_w   = static_cast<const WeightBlock*>(d_up_void);

    __shared__ union {
        struct {
            alignas(16) int8_t A[32][kStride];
            alignas(16) int8_t Wg[32][kStride];
            alignas(16) int8_t Wu[32][kStride];
        } tile;
        alignas(16) float up_f32[32][32];
    } smem;

    __shared__ uint8_t smem_sc_g[32][8];
    __shared__ uint8_t smem_mn_g[32][8];
    __shared__ uint8_t smem_sc_u[32][8];
    __shared__ uint8_t smem_mn_u[32][8];
    __shared__ float2  smem_dm_g[32];
    __shared__ float2  smem_dm_u[32];
    __shared__ float   smem_x_d[32];
    __shared__ int32_t smem_x_bsum[32][8];

    const int bm = static_cast<int>(blockIdx.y) * 32;
    const int bn = static_cast<int>(blockIdx.x) * 32;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane_id    = tid & 31;
    const int group_id   = lane_id >> 2;
    const int tid_in_grp = lane_id & 3;

    const bool is_up  = (warp_id >= 2);
    const int  warp_m = warp_id & 1;

    const int ld_row = tid >> 2;
    const int ld_seg = tid & 3;

    float acc_f32[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc_f32[ni][0] = 0.0f; acc_f32[ni][1] = 0.0f;
        acc_f32[ni][2] = 0.0f; acc_f32[ni][3] = 0.0f;
    }

    const int ar0 = warp_m * 16 + group_id;
    const int ar1 = ar0 + 8;

    for (int ib = 0; ib < kNbK; ++ib) {
        if (tid < 32) {
            const int gr = bm + tid;
            if (gr < M_e) {
                const BlockQ8K& xb = d_x_q8k[static_cast<size_t>(gr) * kNbK + ib];
                smem_x_d[tid] = xb.d;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    smem_x_bsum[tid][s] = static_cast<int32_t>(xb.bsums[2 * s]) +
                                          static_cast<int32_t>(xb.bsums[2 * s + 1]);
                }
            } else {
                smem_x_d[tid] = 0.0f;
                #pragma unroll
                for (int s = 0; s < 8; ++s) smem_x_bsum[tid][s] = 0;
            }
        } else if (tid < 64) {
            const int c = tid - 32;
            const WeightBlock& wb = gate_w[static_cast<size_t>(bn + c) * kNbK + ib];
            smem_dm_g[c] = make_float2(__half2float(__ushort_as_half(wb.d)),
                                       __half2float(__ushort_as_half(wb.dmin)));
            #pragma unroll
            for (int s = 0; s < 8; ++s) get_scale_min_k4_dev(s, wb.scales, smem_sc_g[c][s], smem_mn_g[c][s]);
        } else if (tid < 96) {
            const int c = tid - 64;
            const WeightBlock& wb = up_w[static_cast<size_t>(bn + c) * kNbK + ib];
            smem_dm_u[c] = make_float2(__half2float(__ushort_as_half(wb.d)),
                                       __half2float(__ushort_as_half(wb.dmin)));
            #pragma unroll
            for (int s = 0; s < 8; ++s) get_scale_min_k4_dev(s, wb.scales, smem_sc_u[c][s], smem_mn_u[c][s]);
        }

        int32_t sb_i32[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            sb_i32[ni][0] = 0; sb_i32[ni][1] = 0;
            sb_i32[ni][2] = 0; sb_i32[ni][3] = 0;
        }

        const int col_q = ld_seg * 8;
        const WeightBlock& bg = gate_w[static_cast<size_t>(bn + ld_row) * kNbK + ib];
        const WeightBlock& bu = up_w[static_cast<size_t>(bn + ld_row) * kNbK + ib];
        uint2 qh_g2 = make_uint2(0u, 0u);
        uint2 qh_u2 = make_uint2(0u, 0u);
        if constexpr (QT_GU == kGgmlTypeQ5_K) {
            qh_g2 = *reinterpret_cast<const uint2*>(&bg.qh[col_q]);
            qh_u2 = *reinterpret_cast<const uint2*>(&bu.qh[col_q]);
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gr = bm + ld_row;
            const int col_a = ld_seg * 16;
            uint32_t* dst_a = reinterpret_cast<uint32_t*>(&smem.tile.A[ld_row][col_a]);
            if (gr < M_e) {
                const uint32_t* src_a = reinterpret_cast<const uint32_t*>(
                    &d_x_q8k[static_cast<size_t>(gr) * kNbK + ib].qs[j * 64 + col_a]);
                dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
            } else {
                dst_a[0] = 0u; dst_a[1] = 0u; dst_a[2] = 0u; dst_a[3] = 0u;
            }

            const uint2 q8_g = *reinterpret_cast<const uint2*>(&bg.qs[j * 32 + col_q]);
            const uint2 q8_u = *reinterpret_cast<const uint2*>(&bu.qs[j * 32 + col_q]);

            uint32_t lo_g0 = q8_g.x & 0x0F0F0F0Fu;
            uint32_t hi_g0 = (q8_g.x >> 4) & 0x0F0F0F0Fu;
            uint32_t lo_g1 = q8_g.y & 0x0F0F0F0Fu;
            uint32_t hi_g1 = (q8_g.y >> 4) & 0x0F0F0F0Fu;

            uint32_t lo_u0 = q8_u.x & 0x0F0F0F0Fu;
            uint32_t hi_u0 = (q8_u.x >> 4) & 0x0F0F0F0Fu;
            uint32_t lo_u1 = q8_u.y & 0x0F0F0F0Fu;
            uint32_t hi_u1 = (q8_u.y >> 4) & 0x0F0F0F0Fu;

            if constexpr (QT_GU == kGgmlTypeQ5_K) {
                lo_g0 |= ((qh_g2.x >> (2 * j))     & 0x01010101u) << 4;
                hi_g0 |= ((qh_g2.x >> (2 * j + 1)) & 0x01010101u) << 4;
                lo_g1 |= ((qh_g2.y >> (2 * j))     & 0x01010101u) << 4;
                hi_g1 |= ((qh_g2.y >> (2 * j + 1)) & 0x01010101u) << 4;

                lo_u0 |= ((qh_u2.x >> (2 * j))     & 0x01010101u) << 4;
                hi_u0 |= ((qh_u2.x >> (2 * j + 1)) & 0x01010101u) << 4;
                lo_u1 |= ((qh_u2.y >> (2 * j))     & 0x01010101u) << 4;
                hi_u1 |= ((qh_u2.y >> (2 * j + 1)) & 0x01010101u) << 4;
            }

            *reinterpret_cast<uint2*>(&smem.tile.Wg[ld_row][col_q])      = make_uint2(lo_g0, lo_g1);
            *reinterpret_cast<uint2*>(&smem.tile.Wg[ld_row][32 + col_q]) = make_uint2(hi_g0, hi_g1);
            *reinterpret_cast<uint2*>(&smem.tile.Wu[ld_row][col_q])      = make_uint2(lo_u0, lo_u1);
            *reinterpret_cast<uint2*>(&smem.tile.Wu[ld_row][32 + col_q]) = make_uint2(hi_u0, hi_u1);

            __syncthreads();

            const int8_t (*W_smem)[kStride] = is_up ? smem.tile.Wu : smem.tile.Wg;
            const uint8_t (*sc_smem)[8]     = is_up ? smem_sc_u : smem_sc_g;

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int s = 2 * j + sub;
                const int k_off = sub * 32 + tid_in_grp * 4;

                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.tile.A[ar0][k_off]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.tile.A[ar1][k_off]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.tile.A[ar0][k_off + 16]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.tile.A[ar1][k_off + 16]);

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int br = ni * 8 + group_id;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&W_smem[br][k_off]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&W_smem[br][k_off + 16]);

                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);

                    const int col0 = ni * 8 + tid_in_grp * 2;
                    const int col1 = col0 + 1;
                    const int32_t sc0 = static_cast<int32_t>(sc_smem[col0][s]);
                    const int32_t sc1 = static_cast<int32_t>(sc_smem[col1][s]);

                    sb_i32[ni][0] += sc0 * d0;
                    sb_i32[ni][1] += sc1 * d1;
                    sb_i32[ni][2] += sc0 * d2;
                    sb_i32[ni][3] += sc1 * d3;
                }
            }

            if (j < 3) __syncthreads();
        }

        const uint8_t (*mn_smem)[8] = is_up ? smem_mn_u : smem_mn_g;
        const float2* dm_smem       = is_up ? smem_dm_u : smem_dm_g;
        const float xd0 = smem_x_d[ar0];
        const float xd1 = smem_x_d[ar1];

        int32_t bs0[8], bs1[8];
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            bs0[s] = smem_x_bsum[ar0][s];
            bs1[s] = smem_x_bsum[ar1][s];
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = ni * 8 + tid_in_grp * 2;
            const int col1 = col0 + 1;
            int32_t md0 = 0, md1 = 0, md2 = 0, md3 = 0;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int32_t m0 = static_cast<int32_t>(mn_smem[col0][s]);
                const int32_t m1 = static_cast<int32_t>(mn_smem[col1][s]);
                md0 += bs0[s] * m0; md1 += bs0[s] * m1;
                md2 += bs1[s] * m0; md3 += bs1[s] * m1;
            }
            const float2 dm0 = dm_smem[col0];
            const float2 dm1 = dm_smem[col1];
            acc_f32[ni][0] = fmaf(dm0.x * xd0, static_cast<float>(sb_i32[ni][0]), acc_f32[ni][0]);
            acc_f32[ni][0] = fmaf(-(dm0.y * xd0), static_cast<float>(md0), acc_f32[ni][0]);
            acc_f32[ni][1] = fmaf(dm1.x * xd0, static_cast<float>(sb_i32[ni][1]), acc_f32[ni][1]);
            acc_f32[ni][1] = fmaf(-(dm1.y * xd0), static_cast<float>(md1), acc_f32[ni][1]);
            acc_f32[ni][2] = fmaf(dm0.x * xd1, static_cast<float>(sb_i32[ni][2]), acc_f32[ni][2]);
            acc_f32[ni][2] = fmaf(-(dm0.y * xd1), static_cast<float>(md2), acc_f32[ni][2]);
            acc_f32[ni][3] = fmaf(dm1.x * xd1, static_cast<float>(sb_i32[ni][3]), acc_f32[ni][3]);
            acc_f32[ni][3] = fmaf(-(dm1.y * xd1), static_cast<float>(md3), acc_f32[ni][3]);
        }
        __syncthreads();
    }

    if (is_up) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = ni * 8 + tid_in_grp * 2;
            smem.up_f32[ar0][col0]     = acc_f32[ni][0];
            smem.up_f32[ar0][col0 + 1] = acc_f32[ni][1];
            smem.up_f32[ar1][col0]     = acc_f32[ni][2];
            smem.up_f32[ar1][col0 + 1] = acc_f32[ni][3];
        }
    }
    __syncthreads();

    if (!is_up) {
        #pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int r_local = (rp == 0) ? ar0 : ar1;
            const int global_r = bm + r_local;

            float v[8];
            float local_amax = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col0 = ni * 8 + tid_in_grp * 2;
                const float g0 = (rp == 0) ? acc_f32[ni][0] : acc_f32[ni][2];
                const float g1 = (rp == 0) ? acc_f32[ni][1] : acc_f32[ni][3];
                const float u0 = smem.up_f32[r_local][col0];
                const float u1 = smem.up_f32[r_local][col0 + 1];
                const float a0 = (g0 / (1.0f + silu_expf_rn(-g0))) * u0;
                const float a1 = (g1 / (1.0f + silu_expf_rn(-g1))) * u1;
                v[2 * ni + 0] = a0;
                v[2 * ni + 1] = a1;
                local_amax = fmaxf(local_amax, fmaxf(fabsf(a0), fabsf(a1)));
            }

            local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1));
            local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 2));

            const float d = local_amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const uint16_t d_fp16 = __half_as_ushort(__float2half_rn(d));

            int8_t qv[8];
            int32_t local_sum = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int q = static_cast<int>(roundf(v[k] * id));
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                qv[k] = static_cast<int8_t>(q);
                local_sum += q;
            }
            local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, 1);
            local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, 2);

            if (global_r < M_e) {
                int8_t* dst_qs = d_act_qs + static_cast<size_t>(global_r) * kNff + bn;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int col0 = ni * 8 + tid_in_grp * 2;
                    dst_qs[col0]     = qv[2 * ni + 0];
                    dst_qs[col0 + 1] = qv[2 * ni + 1];
                }
                if (tid_in_grp == 0) {
                    const size_t blk_idx = static_cast<size_t>(global_r) * kNbNff + static_cast<size_t>(blockIdx.x);
                    d_act_d_fp16[blk_idx] = d_fp16;
                    d_act_sum[blk_idx]    = static_cast<int16_t>(local_sum);
                }
            }
        }
    }
}

// ============================================================================
// 4. Down Projection (Q5_1 / Q8_0 x Q8_0) sm_86 INT8 TC Kernel
// ============================================================================

template <int QT_DN>
__global__ void down_proj_int8_tc_kernel(const void* __restrict__ d_down_void,
                                         const int8_t* __restrict__ d_act_qs,
                                         const uint16_t* __restrict__ d_act_d_fp16,
                                         const int16_t* __restrict__ d_act_sum,
                                         int M_e,
                                         float* __restrict__ d_out_f32) {
    static_assert(QT_DN == kGgmlTypeQ5_1 || QT_DN == kGgmlTypeQ8_0, "Unsupported QT_DN");
    using WeightBlock = std::conditional_t<QT_DN == kGgmlTypeQ5_1, BlockQ5_1, BlockQ8_0>;

    constexpr int kNembd  = 2560;
    constexpr int kNff    = 640;
    constexpr int kNbK    = 20;
    constexpr int kKtMax  = 10;
    constexpr int kStride = 80;

    const auto* down_w = static_cast<const WeightBlock*>(d_down_void);

    __shared__ alignas(16) int8_t smem_A[32][kStride];
    __shared__ alignas(16) int8_t smem_W[64][kStride];
    __shared__ float   smem_x_d[32][2];
    __shared__ int32_t smem_x_sum[32][2];
    __shared__ float   smem_w_d[64][2];
    __shared__ float   smem_w_m[64][2];

    const int bm = static_cast<int>(blockIdx.y) * 32;
    const int bn = static_cast<int>(blockIdx.x) * 64;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int warp_m     = warp_id >> 1;
    const int warp_n     = warp_id & 1;
    const int lane_id    = tid & 31;
    const int group_id   = lane_id >> 2;
    const int tid_in_grp = lane_id & 3;

    const int ld_row_a = tid >> 2;
    const int ld_seg_a = tid & 3;

    float acc_f32[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc_f32[ni][0] = 0.0f; acc_f32[ni][1] = 0.0f;
        acc_f32[ni][2] = 0.0f; acc_f32[ni][3] = 0.0f;
    }

    const int ar0 = warp_m * 16 + group_id;
    const int ar1 = ar0 + 8;

    for (int kt = 0; kt < kKtMax; ++kt) {
        const int gr_a = bm + ld_row_a;
        uint4* dst_a4 = reinterpret_cast<uint4*>(&smem_A[ld_row_a][ld_seg_a * 16]);
        if (gr_a < M_e) {
            *dst_a4 = *reinterpret_cast<const uint4*>(
                &d_act_qs[static_cast<size_t>(gr_a) * kNff + kt * 64 + ld_seg_a * 16]);
        } else {
            *dst_a4 = make_uint4(0u, 0u, 0u, 0u);
        }

        if (tid < 64) {
            const int r = tid >> 1;
            const int sub = tid & 1;
            const int gr = bm + r;
            if (gr < M_e) {
                const size_t idx = static_cast<size_t>(gr) * kNbK + (2 * kt + sub);
                smem_x_d[r][sub] = __half2float(__ushort_as_half(d_act_d_fp16[idx]));
                if constexpr (QT_DN == kGgmlTypeQ5_1) smem_x_sum[r][sub] = static_cast<int32_t>(d_act_sum[idx]);
            } else {
                smem_x_d[r][sub] = 0.0f;
                if constexpr (QT_DN == kGgmlTypeQ5_1) smem_x_sum[r][sub] = 0;
            }
        }

        if constexpr (QT_DN == kGgmlTypeQ5_1) {
            const int row_w = tid >> 1;
            const int half  = tid & 1;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const BlockQ5_1& wb = down_w[static_cast<size_t>(bn + row_w) * kNbK + (2 * kt + sub)];
                const uint32_t qh = *reinterpret_cast<const uint32_t*>(wb.qh);
                if (half == 0) {
                    smem_w_d[row_w][sub] = __half2float(__ushort_as_half(wb.d));
                    smem_w_m[row_w][sub] = __half2float(__ushort_as_half(wb.m));
                }
                const uint2 q8 = *reinterpret_cast<const uint2*>(&wb.qs[half * 8]);
                const int p0 = half * 2;
                const int p1 = p0 + 1;
                const uint32_t lo0 = (q8.x & 0x0F0F0F0Fu) | expand_4bits_to_bit4_bytes((qh >> (4 * p0)) & 0xFu);
                const uint32_t hi0 = ((q8.x >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_bit4_bytes((qh >> (16 + 4 * p0)) & 0xFu);
                const uint32_t lo1 = (q8.y & 0x0F0F0F0Fu) | expand_4bits_to_bit4_bytes((qh >> (4 * p1)) & 0xFu);
                const uint32_t hi1 = ((q8.y >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_bit4_bytes((qh >> (16 + 4 * p1)) & 0xFu);
                *reinterpret_cast<uint2*>(&smem_W[row_w][sub * 32 + p0 * 4])      = make_uint2(lo0, lo1);
                *reinterpret_cast<uint2*>(&smem_W[row_w][sub * 32 + 16 + p0 * 4]) = make_uint2(hi0, hi1);
            }
        } else {
            const int r_in_half = tid >> 2;
            const int seg       = tid & 3;
            #pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const int row_w = rh * 32 + r_in_half;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const BlockQ8_0& wb = down_w[static_cast<size_t>(bn + row_w) * kNbK + (2 * kt + sub)];
                    if (seg == 0) smem_w_d[row_w][sub] = __half2float(__ushort_as_half(wb.d));
                    const uint32_t w0 = load_u32_from_2b_aligned(&wb.qs[seg * 8]);
                    const uint32_t w1 = load_u32_from_2b_aligned(&wb.qs[seg * 8 + 4]);
                    *reinterpret_cast<uint2*>(&smem_W[row_w][sub * 32 + seg * 8]) = make_uint2(w0, w1);
                }
            }
        }

        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k_off = sub * 32 + tid_in_grp * 4;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_A[ar0][k_off]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_A[ar1][k_off]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_A[ar0][k_off + 16]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_A[ar1][k_off + 16]);

            const float xd0 = smem_x_d[ar0][sub];
            const float xd1 = smem_x_d[ar1][sub];
            int32_t xs0 = 0, xs1 = 0;
            if constexpr (QT_DN == kGgmlTypeQ5_1) {
                xs0 = smem_x_sum[ar0][sub];
                xs1 = smem_x_sum[ar1][sub];
            }

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = warp_n * 32 + ni * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_W[br][k_off]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_W[br][k_off + 16]);

                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);

                const int col0 = warp_n * 32 + ni * 8 + tid_in_grp * 2;
                const int col1 = col0 + 1;
                const float wd0 = smem_w_d[col0][sub];
                const float wd1 = smem_w_d[col1][sub];

                if constexpr (QT_DN == kGgmlTypeQ5_1) {
                    const float wm0 = smem_w_m[col0][sub];
                    const float wm1 = smem_w_m[col1][sub];
                    acc_f32[ni][0] = fmaf(wd0 * xd0, static_cast<float>(d0), acc_f32[ni][0]);
                    acc_f32[ni][0] = fmaf(wm0 * xd0, static_cast<float>(xs0), acc_f32[ni][0]);
                    acc_f32[ni][1] = fmaf(wd1 * xd0, static_cast<float>(d1), acc_f32[ni][1]);
                    acc_f32[ni][1] = fmaf(wm1 * xd0, static_cast<float>(xs0), acc_f32[ni][1]);
                    acc_f32[ni][2] = fmaf(wd0 * xd1, static_cast<float>(d2), acc_f32[ni][2]);
                    acc_f32[ni][2] = fmaf(wm0 * xd1, static_cast<float>(xs1), acc_f32[ni][2]);
                    acc_f32[ni][3] = fmaf(wd1 * xd1, static_cast<float>(d3), acc_f32[ni][3]);
                    acc_f32[ni][3] = fmaf(wm1 * xd1, static_cast<float>(xs1), acc_f32[ni][3]);
                } else {
                    acc_f32[ni][0] = fmaf(wd0 * xd0, static_cast<float>(d0), acc_f32[ni][0]);
                    acc_f32[ni][1] = fmaf(wd1 * xd0, static_cast<float>(d1), acc_f32[ni][1]);
                    acc_f32[ni][2] = fmaf(wd0 * xd1, static_cast<float>(d2), acc_f32[ni][2]);
                    acc_f32[ni][3] = fmaf(wd1 * xd1, static_cast<float>(d3), acc_f32[ni][3]);
                }
            }
        }

        if (kt + 1 < kKtMax) __syncthreads();
    }

    const int gr0 = bm + ar0;
    const int gr1 = bm + ar1;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gc = bn + warp_n * 32 + ni * 8 + tid_in_grp * 2;
        if (gr0 < M_e && gc + 1 < kNembd) {
            d_out_f32[static_cast<size_t>(gr0) * kNembd + gc]     = acc_f32[ni][0];
            d_out_f32[static_cast<size_t>(gr0) * kNembd + gc + 1] = acc_f32[ni][1];
        }
        if (gr1 < M_e && gc + 1 < kNembd) {
            d_out_f32[static_cast<size_t>(gr1) * kNembd + gc]     = acc_f32[ni][2];
            d_out_f32[static_cast<size_t>(gr1) * kNembd + gc + 1] = acc_f32[ni][3];
        }
    }
}

// ============================================================================
// 5. Weighted Float4 Scatter-Add (exact non-FMA __fmul_rn + __fadd_rn)
// ============================================================================

__global__ void scatter_add_weighted_kernel(const float* __restrict__ d_expert_out,
                                            const int32_t* __restrict__ d_sorted_tok_idx,
                                            const float* __restrict__ d_sorted_w,
                                            int beg,
                                            int M_e,
                                            int T_tokens,
                                            int n_embd,
                                            float* __restrict__ d_partial_out) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= M_e) return;

    const int tok = d_sorted_tok_idx[beg + r];
    if (tok < 0 || tok >= T_tokens) return;
    const float w = d_sorted_w[beg + r];

    const float4* src4 = reinterpret_cast<const float4*>(
        d_expert_out + static_cast<size_t>(r) * static_cast<size_t>(n_embd));
    float4* dst4 = reinterpret_cast<float4*>(
        d_partial_out + static_cast<size_t>(tok) * static_cast<size_t>(n_embd));

    const int n_vec4 = n_embd >> 2;
    for (int c4 = static_cast<int>(threadIdx.x); c4 < n_vec4; c4 += static_cast<int>(blockDim.x)) {
        const float4 v = src4[c4];
        float4 d = dst4[c4];
        d.x = __fadd_rn(d.x, __fmul_rn(w, v.x));
        d.y = __fadd_rn(d.y, __fmul_rn(w, v.y));
        d.z = __fadd_rn(d.z, __fmul_rn(w, v.z));
        d.w = __fadd_rn(d.w, __fmul_rn(w, v.w));
        dst4[c4] = d;
    }
}

inline cudaError_t launch_single_expert(const uint8_t* d_blob,
                                        const StreamPrefillLayerSpec& spec,
                                        const BlockQ8K* d_x_q8k,
                                        int M_e,
                                        int8_t* d_act_qs,
                                        uint16_t* d_act_d_fp16,
                                        int16_t* d_act_sum,
                                        float* d_out_f32,
                                        cudaStream_t stream) {
    if (M_e <= 0) return cudaSuccess;
    const void* d_gate = d_blob;
    const void* d_up   = d_blob + spec.gate_bytes;
    const void* d_down = d_blob + spec.gate_bytes + spec.up_bytes;

    const int m_blocks = (M_e + 31) / 32;
    const dim3 gu_grid(20, static_cast<unsigned>(m_blocks));
    if (spec.gu_type == kGgmlTypeQ4_K) {
        fused_gate_up_silu_q8_0_kernel<kGgmlTypeQ4_K><<<gu_grid, 128, 0, stream>>>(
            d_gate, d_up, d_x_q8k, M_e, d_act_qs, d_act_d_fp16, d_act_sum);
    } else if (spec.gu_type == kGgmlTypeQ5_K) {
        fused_gate_up_silu_q8_0_kernel<kGgmlTypeQ5_K><<<gu_grid, 128, 0, stream>>>(
            d_gate, d_up, d_x_q8k, M_e, d_act_qs, d_act_d_fp16, d_act_sum);
    } else {
        return cudaErrorInvalidValue;
    }

    const dim3 dn_grid(40, static_cast<unsigned>(m_blocks));
    if (spec.d_type == kGgmlTypeQ5_1) {
        down_proj_int8_tc_kernel<kGgmlTypeQ5_1><<<dn_grid, 128, 0, stream>>>(
            d_down, d_act_qs, d_act_d_fp16, d_act_sum, M_e, d_out_f32);
    } else if (spec.d_type == kGgmlTypeQ8_0) {
        down_proj_int8_tc_kernel<kGgmlTypeQ8_0><<<dn_grid, 128, 0, stream>>>(
            d_down, d_act_qs, d_act_d_fp16, d_act_sum, M_e, d_out_f32);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

}  // namespace

// ============================================================================
// StreamPrefillRankRunner Implementation
// ============================================================================

bool StreamPrefillRankRunner::init(int device, int n_experts, std::string& err) {
    release();
    if (device < 0 || n_experts <= 0) {
        err = "StreamPrefillRankRunner::init: invalid device or n_experts";
        return false;
    }
    int prev = 0;
    (void) cudaGetDevice(&prev);
    if (cudaSetDevice(device) != cudaSuccess) {
        err = "StreamPrefillRankRunner::init: cudaSetDevice failed";
        return false;
    }
    int cc_major = 0;
    if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess || cc_major < 8) {
        err = "StreamPrefillRankRunner::init: requires sm_80+ (Ampere or newer) GPU";
        (void) cudaSetDevice(prev);
        return false;
    }
    device_ = device;
    n_experts_ = n_experts;

    auto fail = [&](const char* what, cudaError_t ce) {
        err = std::string("StreamPrefillRankRunner::init: ") + what + ": " + cudaGetErrorString(ce);
        release();
        (void) cudaSetDevice(prev);
        return false;
    };

    cudaError_t ce = cudaHostAlloc(&h_counts_, (size_t) n_experts * sizeof(int32_t), cudaHostAllocPortable);
    if (ce != cudaSuccess) return fail("cudaHostAlloc(h_counts)", ce);
    ce = cudaHostAlloc(&h_offsets_, (size_t) (n_experts + 1) * sizeof(int32_t), cudaHostAllocPortable);
    if (ce != cudaSuccess) return fail("cudaHostAlloc(h_offsets)", ce);
    ce = cudaEventCreateWithFlags(&ev_group_done_, cudaEventDisableTiming);
    if (ce != cudaSuccess) return fail("cudaEventCreate(ev_group_done)", ce);
    for (int s = 0; s < 2; ++s) {
        ce = cudaEventCreateWithFlags(&ev_h2d_done_[s], cudaEventDisableTiming);
        if (ce != cudaSuccess) return fail("cudaEventCreate(ev_h2d_done)", ce);
        ce = cudaEventCreateWithFlags(&ev_slot_free_[s], cudaEventDisableTiming);
        if (ce != cudaSuccess) return fail("cudaEventCreate(ev_slot_free)", ce);
    }
    slot_live_[0] = slot_live_[1] = false;
    initialized_ = true;
    (void) cudaSetDevice(prev);
    return true;
}

void StreamPrefillRankRunner::release() noexcept {
    if (device_ >= 0) {
        int prev = 0;
        (void) cudaGetDevice(&prev);
        (void) cudaSetDevice(device_);
        if (ev_group_done_) cudaEventDestroy(ev_group_done_);
        for (int s = 0; s < 2; ++s) {
            if (ev_h2d_done_[s]) cudaEventDestroy(ev_h2d_done_[s]);
            if (ev_slot_free_[s]) cudaEventDestroy(ev_slot_free_[s]);
            ev_h2d_done_[s] = nullptr;
            ev_slot_free_[s] = nullptr;
        }
        ev_group_done_ = nullptr;
        if (h_counts_) cudaFreeHost(h_counts_);
        if (h_offsets_) cudaFreeHost(h_offsets_);
        h_counts_ = nullptr;
        h_offsets_ = nullptr;
        (void) cudaSetDevice(prev);
    }
    device_ = -1;
    n_experts_ = 0;
    slot_live_[0] = slot_live_[1] = false;
    initialized_ = false;
}

cudaError_t StreamPrefillRankRunner::quiesce_copy_stream(cudaStream_t copy_stream) {
    if (!initialized_) return cudaSuccess;
    for (int s = 0; s < 2; ++s) {
        if (slot_live_[s]) {
            const cudaError_t e = cudaStreamWaitEvent(copy_stream, ev_slot_free_[s], 0);
            if (e != cudaSuccess) return e;
            slot_live_[s] = false;
        }
    }
    return cudaSuccess;
}

bool StreamPrefillRankRunner::run_layer(const RunLayerArgs& a, std::string& err) {
    if (!initialized_ || !a.spec.supported || a.T <= 0 || a.n_experts != n_experts_ ||
        !a.d_x_f32 || !a.d_topk_ids || !a.d_topk_w || !a.d_out_f32 ||
        !a.region_base || !a.scratch0 || !a.scratch1 ||
        !a.hot_ptr_fn || !a.cold_host_ptr_fn || !a.compute_stream || !a.copy_stream) {
        err = "StreamPrefillRankRunner::run_layer: invalid arguments";
        return false;
    }
    if (a.dual_gpu && (a.rank != 0 && a.rank != 1)) {
        err = "StreamPrefillRankRunner::run_layer: dual_gpu requires rank 0 or 1";
        return false;
    }
    if (!a.dual_gpu && a.rank != 0) {
        err = "StreamPrefillRankRunner::run_layer: single-GPU mode requires rank 0";
        return false;
    }

    const StreamPrefillRegionLayout rl = compute_region_layout((size_t) a.T, a.n_experts);
    if (rl.total_bytes > a.region_bytes) {
        err = "StreamPrefillRankRunner::run_layer: region buffer too small";
        return false;
    }

    auto* d_counts       = reinterpret_cast<int32_t*>(a.region_base + rl.off_counts);
    auto* d_offsets      = reinterpret_cast<int32_t*>(a.region_base + rl.off_offsets);
    auto* d_write_cursor = reinterpret_cast<int32_t*>(a.region_base + rl.off_write_cursor);
    auto* d_sorted_tok   = reinterpret_cast<int32_t*>(a.region_base + rl.off_sorted_tok);
    auto* d_sorted_slot  = reinterpret_cast<int32_t*>(a.region_base + rl.off_sorted_slot);
    auto* d_sorted_w     = reinterpret_cast<float*>(a.region_base + rl.off_sorted_w);
    auto* d_act_qs       = reinterpret_cast<int8_t*>(a.region_base + rl.off_act_qs);
    auto* d_act_d_fp16   = reinterpret_cast<uint16_t*>(a.region_base + rl.off_act_d_fp16);
    auto* d_act_sum      = reinterpret_cast<int16_t*>(a.region_base + rl.off_act_sum);
    auto* d_x_q8k        = reinterpret_cast<BlockQ8K*>(a.region_base + rl.off_x_q8k);
    auto* d_expert_out   = reinterpret_cast<float*>(a.region_base + rl.off_expert_out);

    auto fail_cuda = [&](const char* what, cudaError_t ce) {
        err = std::string("StreamPrefillRankRunner::run_layer: ") + what + ": " + cudaGetErrorString(ce);
        return false;
    };

    // 1. Group tokens by expert on compute_stream and D2H copy counts/offsets to pinned host buffers.
    const int total = a.T * kTopK;
    const size_t e_bytes = (size_t) a.n_experts * sizeof(int32_t);
    const size_t e1_bytes = (size_t) (a.n_experts + 1) * sizeof(int32_t);
    cudaError_t ce = cudaMemsetAsync(d_counts, 0, e_bytes, a.compute_stream);
    if (ce != cudaSuccess) return fail_cuda("cudaMemsetAsync(counts)", ce);

    const int c_blocks = std::min((total + 255) / 256, 2048);
    if (a.n_experts <= 512) {
        count_experts_smem512_kernel<<<c_blocks, 256, 0, a.compute_stream>>>(a.d_topk_ids, total, a.n_experts, d_counts);
        exclusive_scan_512_kernel<<<1, 512, 0, a.compute_stream>>>(d_counts, a.n_experts, d_offsets, d_write_cursor);
    } else {
        const int g_blocks = (total + 255) / 256;
        count_experts_generic_kernel<<<g_blocks, 256, 0, a.compute_stream>>>(a.d_topk_ids, total, a.n_experts, d_counts);
        exclusive_scan_serial_kernel<<<1, 1, 0, a.compute_stream>>>(d_counts, a.n_experts, d_offsets, d_write_cursor);
    }
    const int s_blocks = (total + 255) / 256;
    scatter_grouped_tokens_kernel<<<s_blocks, 256, 0, a.compute_stream>>>(
        a.d_topk_ids, a.d_topk_w, total, kTopK, a.n_experts, d_write_cursor, d_sorted_tok, d_sorted_slot, d_sorted_w);

    ce = cudaMemcpyAsync(h_counts_, d_counts, e_bytes, cudaMemcpyDeviceToHost, a.compute_stream);
    if (ce != cudaSuccess) return fail_cuda("D2H(counts)", ce);
    ce = cudaMemcpyAsync(h_offsets_, d_offsets, e1_bytes, cudaMemcpyDeviceToHost, a.compute_stream);
    if (ce != cudaSuccess) return fail_cuda("D2H(offsets)", ce);
    ce = cudaEventRecord(ev_group_done_, a.compute_stream);
    if (ce != cudaSuccess) return fail_cuda("cudaEventRecord(ev_group_done)", ce);

    // 2. Overlap: launch gather+Q8_K quantization on GPU BEFORE waiting on ev_group_done_!
    {
        const int n_blocks = kEmbd / 256;
        const int total_warps = total * n_blocks;
        const int q_grid = (total_warps + 7) / 8;
        quantize_gather_q8_k_kernel<<<q_grid, 256, 0, a.compute_stream>>>(
            a.d_x_f32, d_sorted_tok, d_offsets, a.n_experts, a.T, total, kEmbd, n_blocks, d_x_q8k);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) return fail_cuda("quantize_gather_q8_k", ce);
    }

    // 3. Synchronize pinned host counts/offsets and build deterministic dual-GPU plan (zero cross-rank lock!).
    ce = cudaEventSynchronize(ev_group_done_);
    if (ce != cudaSuccess) return fail_cuda("cudaEventSynchronize(ev_group_done)", ce);
    if (h_offsets_[a.n_experts] != total) {
        err = "StreamPrefillRankRunner::run_layer: invalid router expert IDs (grouped count " +
              std::to_string(h_offsets_[a.n_experts]) + " != expected " + std::to_string(total) + ")";
        return false;
    }

    build_stream_prefill_plan(a.layer, a.n_experts, a.spec.blob_bytes, h_counts_, a.res_gpu0, a.res_gpu1,
                              a.dual_gpu, plan_);

    const int my_g = a.dual_gpu ? a.rank : 0;
    const auto& colds = plan_.cold_order[my_g];
    const auto& steps = plan_.exec_order[my_g];
    uint8_t* scratch[2] = {a.scratch0, a.scratch1};

    auto issue_cold = [&](size_t ci) -> bool {
        const int s = static_cast<int>(ci & 1u);
        const int eid = colds[ci];
        const uint8_t* h_blob = a.cold_host_ptr_fn(a.cold_ctx, eid);
        if (h_blob == nullptr) {
            err = "StreamPrefillRankRunner::run_layer: null cold host blob";
            return false;
        }
        if (slot_live_[s]) {
            ce = cudaStreamWaitEvent(a.copy_stream, ev_slot_free_[s], 0);
            if (ce != cudaSuccess) return fail_cuda("StreamWait(ev_slot_free)", ce);
        }
        ce = cudaMemcpyAsync(scratch[s], h_blob, a.spec.blob_bytes, cudaMemcpyHostToDevice, a.copy_stream);
        if (ce != cudaSuccess) return fail_cuda("H2D(cold_blob)", ce);
        ce = cudaEventRecord(ev_h2d_done_[s], a.copy_stream);
        if (ce != cudaSuccess) return fail_cuda("EventRecord(ev_h2d_done)", ce);
        if (a.out_streamed_cnt) ++(*a.out_streamed_cnt);
        return true;
    };

    // 4. Pre-issue QD=2 cold experts on copy_stream while compute_stream finishes quantize_gather_q8_k.
    size_t next_cold = 0;
    while (next_cold < colds.size() && next_cold < (size_t) kRingDepth) {
        if (!issue_cold(next_cold++)) return false;
    }

    // 5. Walk interleaved execution order (hot experts hidden inside cold H2D shadows).
    for (const auto& step : steps) {
        const int eid = step.expert_id;
        const int M_e = h_counts_[eid];
        if (M_e <= 0) continue;
        const int beg = h_offsets_[eid];
        if (beg < 0 || beg + M_e > total) {
            err = "StreamPrefillRankRunner::run_layer: expert offset out of bounds";
            return false;
        }
        const BlockQ8K* x_e = d_x_q8k + static_cast<size_t>(beg) * (kEmbd / 256);

        if (!step.is_cold) {
            const uint8_t* d_blob = a.hot_ptr_fn(a.hot_ctx, eid);
            if (d_blob == nullptr) {
                err = "StreamPrefillRankRunner::run_layer: null hot device blob";
                return false;
            }
            ce = launch_single_expert(d_blob, a.spec, x_e, M_e, d_act_qs, d_act_d_fp16, d_act_sum,
                                      d_expert_out, a.compute_stream);
            if (ce != cudaSuccess) return fail_cuda("launch_single_expert(hot)", ce);
            scatter_add_weighted_kernel<<<M_e, 256, 0, a.compute_stream>>>(
                d_expert_out, d_sorted_tok, d_sorted_w, beg, M_e, a.T, kEmbd, a.d_out_f32);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) return fail_cuda("scatter_add(hot)", ce);
            if (a.out_resident_cnt) ++(*a.out_resident_cnt);
        } else {
            const int s = step.cold_idx & 1;
            ce = cudaStreamWaitEvent(a.compute_stream, ev_h2d_done_[s], 0);
            if (ce != cudaSuccess) return fail_cuda("StreamWait(ev_h2d_done)", ce);
            ce = launch_single_expert(scratch[s], a.spec, x_e, M_e, d_act_qs, d_act_d_fp16, d_act_sum,
                                      d_expert_out, a.compute_stream);
            if (ce != cudaSuccess) return fail_cuda("launch_single_expert(cold)", ce);
            // Release scratch slot BEFORE scatter-add so copy_stream starts next H2D immediately!
            ce = cudaEventRecord(ev_slot_free_[s], a.compute_stream);
            if (ce != cudaSuccess) return fail_cuda("EventRecord(ev_slot_free)", ce);
            slot_live_[s] = true;

            scatter_add_weighted_kernel<<<M_e, 256, 0, a.compute_stream>>>(
                d_expert_out, d_sorted_tok, d_sorted_w, beg, M_e, a.T, kEmbd, a.d_out_f32);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) return fail_cuda("scatter_add(cold)", ce);

            if (next_cold < colds.size()) {
                if (!issue_cold(next_cold++)) return false;
            }
        }
    }

    return true;
}

}  // namespace strata::prefill::sp
