// kernels/moe_nvfp4.hip — IEEE-Strict (`-fno-fast-math -ffp-contract=off`) Wave32 NVFP4 MoE Kernels
// + Shared Union Builder, Zero-Sync Prefill Pair/Tile Scheduler, High-Throughput Coalesced
//   `gfx1201` BF16/FP8 WMMA MoE Prefill, Zero-Spill Templated Union (`R=2..16`),
//   and GDDR6-Saturating `v_perm_b32` Decode (`R=1`)
// targeting AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, wave32).

#include "common.cuh"

namespace magneto {
namespace kernels {

namespace {

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

constexpr uint32_t kNvLg = 8u; // 8 lanes/row, 4 rows/wave32 (72 = 8*9 exact on H=2304)

// Hardware gfx1201 wave32 WMMA vector types & intrinsics (FP32 accumulation).
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));
typedef int    v2i32  __attribute__((ext_vector_type(2)));
typedef float  v2f32  __attribute__((ext_vector_type(2)));
typedef float  v8f32  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8bf16 u4_to_v8bf16(uint4 x) {
    return __builtin_bit_cast(v8bf16, x);
}

__device__ __forceinline__ v2i32 u2_to_v2i32(uint2 x) {
    return __builtin_bit_cast(v2i32, x);
}

__device__ __forceinline__ v8f32 wmma_bf16_16x16x16(v8bf16 a, v8bf16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ v8f32 wmma_fp8_16x16x16(v2i32 a, v2i32 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t nv_tie_after(uint32_t v, float dep) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v) : "v"(dep));
#else
    (void)dep;
#endif
    return v;
}

// Hardware 1-cycle `v_perm_b32` exact zero-LUT E2M1 -> 8x FP32 decoder (0-bit-diff vs `nv_e2m1_to_f32`
// across ALL 16 nibble codes including -0.0f!). Cuts decode VALU count ~4x vs branchy bit-ops.
//   u=0..7 hi bytes: [0x00, 0x3F, 0x3F, 0x3F | 0x40, 0x40, 0x40, 0x40]
//   u=0..7 lo bytes: [0x00, 0x00, 0x80, 0xC0 | 0x00, 0x40, 0x80, 0xC0]
__device__ __forceinline__ void nv_unpack8_f4_perm(uint32_t w, float4& a, float4& b) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel_e = w & 0x07070707u;
    const uint32_t sgn_e = (w & 0x08080808u) << 4;
    const uint32_t hi_e  = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, sel_e) | sgn_e;
    const uint32_t lo_e  = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, sel_e);

    const uint32_t w_odd = w >> 4;
    const uint32_t sel_o = w_odd & 0x07070707u;
    const uint32_t sgn_o = (w_odd & 0x08080808u) << 4;
    const uint32_t hi_o  = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, sel_o) | sgn_o;
    const uint32_t lo_o  = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, sel_o);

    a = make_float4(
        __uint_as_float(__builtin_amdgcn_perm(hi_e, lo_e, 0x04000C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_o, lo_o, 0x04000C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_e, lo_e, 0x05010C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_o, lo_o, 0x05010C0Cu)));
    b = make_float4(
        __uint_as_float(__builtin_amdgcn_perm(hi_e, lo_e, 0x06020C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_o, lo_o, 0x06020C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_e, lo_e, 0x07030C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_o, lo_o, 0x07030C0Cu)));
#else
    nv_unpack8_f4(w, a, b);
#endif
}

// 100% branchless `v_perm_b32` E4M3FN byte -> exact FP32 (0-bit-diff vs `fp8_e4m3_to_f32`
// across ALL 256 bytes incl. 0x7F/0xFF -> qNaN, 0x80 -> -0.0f, and all 14 subnormals!).
__device__ __forceinline__ float nv_fp8_e4m3_to_f32_perm(uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_cvt_f32_fp8(b, 0);
#elif defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u      = b & 0x7Fu;
    const uint32_t s      = (b & 0x80u) << 24;
    const uint32_t norm   = (u << 20) + 0x3C000000u;
    const uint32_t sub_hi = __builtin_amdgcn_perm(0x3C3C3C3Cu, 0x3B3B3B00u, u & 7u);
    const uint32_t sub_lo = __builtin_amdgcn_perm(0x60402000u, 0xC0800000u, u & 7u);
    const uint32_t sub    = __builtin_amdgcn_perm(sub_hi, sub_lo, 0x04000C0Cu);
    const uint32_t mag    = (u < 8u) ? sub : norm;
    const uint32_t bits   = (u == 0x7Fu) ? 0x7FC00000u : (s | mag);
    return __uint_as_float(bits);
#else
    return fp8_e4m3_to_f32(b);
#endif
}

// 1-instruction gfx1201 hardware OCP E4M3FN pair -> float2 (2 block scales in 1 VALU!).
__device__ __forceinline__ float2 nv_fp8_e4m3x2_to_f32x2(uint32_t s16) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const v2f32 v = __builtin_amdgcn_cvt_pk_f32_fp8(s16, false);
    return make_float2(v[0], v[1]);
#else
    return make_float2(nv_fp8_e4m3_to_f32_perm(s16 & 0xFFu),
                       nv_fp8_e4m3_to_f32_perm((s16 >> 8) & 0xFFu));
#endif
}

// Strict 0-bit-diff 16-element NVFP4 dot directly from packed BF16 `uint4` (saves 12 VGPRs vs bf_unpack8_f4!).
__device__ __forceinline__ void nv_dot8_init_u4(float4 w0, float4 w1, uint4 x0,
                                                float& p0, float& p1, float& p2, float& p3) {
    p0 = fmaf(w1.x, bf_lo(x0.z), w0.x * bf_lo(x0.x));
    p1 = fmaf(w1.y, bf_hi(x0.z), w0.y * bf_hi(x0.x));
    p2 = fmaf(w1.z, bf_lo(x0.w), w0.z * bf_lo(x0.y));
    p3 = fmaf(w1.w, bf_hi(x0.w), w0.w * bf_hi(x0.y));
}

__device__ __forceinline__ float nv_dot8_finish_u4(float4 w2, float4 w3, uint4 x1, float sc,
                                                   float p0, float p1, float p2, float p3, float acc) {
    p0 = fmaf(w3.x, bf_lo(x1.z), fmaf(w2.x, bf_lo(x1.x), p0));
    p1 = fmaf(w3.y, bf_hi(x1.z), fmaf(w2.y, bf_hi(x1.x), p1));
    p2 = fmaf(w3.z, bf_lo(x1.w), fmaf(w2.z, bf_lo(x1.y), p2));
    p3 = fmaf(w3.w, bf_hi(x1.w), fmaf(w2.w, bf_hi(x1.y), p3));
    return fmaf((p0 + p1) + (p2 + p3), sc, acc);
}

__device__ __forceinline__ float nv_dot16_u4(float4 w0, float4 w1, float4 w2, float4 w3, float sc,
                                             uint4 x0, uint4 x1, float acc) {
    float p0, p1, p2, p3;
    nv_dot8_init_u4(w0, w1, x0, p0, p1, p2, p3);
    return nv_dot8_finish_u4(w2, w3, x1, sc, p0, p1, p2, p3, acc);
}

// Exact bit-lossless pack of two `e2m1 * e4m3` FP32 products into 1 BF16 pair in 1 `v_perm_b32`.
// Every finite `e2m1 * e4m3` product has <= 6 significant bits (< 8 in BF16), so FP32 bits [15:0] == 0
// and qNaN (0x7FC00000) maps cleanly to 0x7FC0!
__device__ __forceinline__ uint32_t pack_bf16x2_exact(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
#else
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ uint4 nv_decode8_to_u4_bf16(uint32_t w_u32, float sc) {
    float4 w0, w1;
    nv_unpack8_f4_perm(w_u32, w0, w1);
    return make_uint4(
        pack_bf16x2_exact(w0.x * sc, w0.y * sc),
        pack_bf16x2_exact(w0.z * sc, w0.w * sc),
        pack_bf16x2_exact(w1.x * sc, w1.y * sc),
        pack_bf16x2_exact(w1.z * sc, w1.w * sc));
}

// Hardware 1-cycle `v_perm_b32` exact E2M1 -> OCP FP8 E4M3FN byte pack (8 nibbles -> 8 FP8 bytes in 6 VALUs!).
__device__ __forceinline__ v2i32 nv_decode8_to_v2i32_fp8(uint32_t w_u32) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel_e = w_u32 & 0x07070707u;
    const uint32_t sgn_e = (w_u32 & 0x08080808u) << 4;
    const uint32_t fp8_e = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_e) | sgn_e;

    const uint32_t w_odd = w_u32 >> 4;
    const uint32_t sel_o = w_odd & 0x07070707u;
    const uint32_t sgn_o = (w_odd & 0x08080808u) << 4;
    const uint32_t fp8_o = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_o) | sgn_o;

    const uint32_t p0 = __builtin_amdgcn_perm(fp8_o, fp8_e, 0x05010400u);
    const uint32_t p1 = __builtin_amdgcn_perm(fp8_o, fp8_e, 0x07030602u);
    return u2_to_v2i32(make_uint2(p0, p1));
#else
    auto nib2fp8 = [](uint32_t nib) -> uint32_t {
        constexpr uint32_t kLo = 0x3C383000u, kHi = 0x4C484440u;
        const uint32_t lut = ((nib & 4u) != 0u) ? kHi : kLo;
        return ((lut >> ((nib & 3u) * 8u)) & 0xFFu) | ((nib & 8u) << 4);
    };
    const uint32_t p0 = nib2fp8(w_u32) | (nib2fp8(w_u32 >> 4) << 8)
                      | (nib2fp8(w_u32 >> 8) << 16) | (nib2fp8(w_u32 >> 12) << 24);
    const uint32_t p1 = nib2fp8(w_u32 >> 16) | (nib2fp8(w_u32 >> 20) << 8)
                      | (nib2fp8(w_u32 >> 24) << 16) | (nib2fp8(w_u32 >> 28) << 24);
    return u2_to_v2i32(make_uint2(p0, p1));
#endif
}

// IEEE RNE float -> OCP FP8 E4M3FN byte (saturating at +-448.0f, NaN -> 0x7F).
__device__ __forceinline__ uint32_t fp8_e4m3_encode_rne_dev(float v) {
    if (ink_isnan(v)) return 0x7Fu;
    const uint32_t sign = (__float_as_uint(v) >> 24) & 0x80u;
    const float a = fabsf(v);
    if (a >= 448.0f) return sign | 0x7Eu;
    uint32_t code;
    if (a < 0.015625f) {
        code = static_cast<uint32_t>(rintf(a * 512.0f));
    } else {
        uint32_t b = __float_as_uint(a);
        b += 0x7FFFFu + ((b >> 20) & 1u);
        code = (b >> 20) - 960u;
    }
    return sign | code;
}

// ============================================================================
// 1. On-Device Unique Active Expert Union Builder (`R = 1..16`, Option A ABI)
//    Writes 16 B `UnionTableHeader` + `UnionEntry[u_count]` (24 B each) + `*d_u_count`.
// ============================================================================
__global__ void moe_build_union_kernel(const int32_t* __restrict__ expert_ids,
                                       uint8_t* __restrict__       union_buf,
                                       uint32_t* __restrict__      d_u_count,
                                       uint32_t num_rows,
                                       uint32_t num_experts,
                                       uint32_t topk) {
    __shared__ uint32_t s_sg_sum[4];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t R    = (num_rows < 16u) ? num_rows : 16u;
    const uint32_t E    = (num_experts < 128u) ? num_experts : 128u;

    uint32_t max_dup = 0u;
    if (tid < E) {
        for (uint32_t r = 0u; r < R; ++r) {
            uint32_t dup = 0u;
            for (uint32_t k = 0u; k < topk; ++k) {
                if (expert_ids[r * topk + k] == static_cast<int32_t>(tid)) ++dup;
            }
            if (dup > max_dup) max_dup = dup;
        }
    }

    const uint32_t sg_pre = wave32_excl_scan_u32(max_dup, lane);
    const uint32_t sg_tot = wave32_sum_u32(max_dup);
    if (lane == 0u) s_sg_sum[sg] = sg_tot;
    __syncthreads();

    uint32_t sg_base = 0u, total_u = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (s < sg) sg_base += s_sg_sum[s];
        total_u += s_sg_sum[s];
    }
    const uint32_t u_cap = (total_u < 128u) ? total_u : 128u;
    uint32_t out_idx = sg_base + sg_pre;

    if (tid == 0u) {
        auto* hdr     = reinterpret_cast<UnionTableHeader*>(union_buf);
        hdr->u_count  = u_cap;
        hdr->num_rows = R;
        hdr->pad[0]   = 0u;
        hdr->pad[1]   = 0u;
        if (d_u_count != nullptr) {
            d_u_count[0] = u_cap;
        }
    }

    if (tid < E && max_dup > 0u) {
        auto* entries = reinterpret_cast<UnionEntry*>(union_buf + sizeof(UnionTableHeader));
        for (uint32_t occ = 0u; occ < max_dup; ++occ) {
            UnionEntry ent;
            ent.expert_id = tid;
            ent.row_mask  = 0u;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) ent.slot_for_row[i] = 0xFFu;

            for (uint32_t r = 0u; r < R; ++r) {
                uint32_t seen = 0u;
                for (uint32_t k = 0u; k < topk; ++k) {
                    if (expert_ids[r * topk + k] == static_cast<int32_t>(tid)) {
                        if (seen == occ) {
                            ent.row_mask |= (1u << r);
                            ent.slot_for_row[r] = static_cast<uint8_t>(k);
                            break;
                        }
                        ++seen;
                    }
                }
            }
            if (out_idx < 128u) {
                entries[out_idx] = ent;
            }
            ++out_idx;
        }
    }
}

// ============================================================================
// 2. Deterministic Prefill Pair Sorter & Zero-Host-Sync Flat Tile Schedule Builder
//    Outputs: `off[0..E]`, `pairs[0..P)`, optional `inv_perm[0..P)`,
//             optional `tile_map[0..total_tiles)` = {(expert_id | (rows << 16)), s0},
//             optional `d_num_tiles[0] = total_tiles`.
// ============================================================================
__global__ void moe_group_pairs_tiles_kernel(const int32_t* __restrict__ expert_ids,
                                             int32_t* __restrict__       pairs,
                                             int32_t* __restrict__       inv_perm,
                                             int32_t* __restrict__       off,
                                             uint2* __restrict__         tile_map,
                                             uint32_t* __restrict__      d_num_tiles,
                                             uint32_t num_rows,
                                             uint32_t num_experts,
                                             uint32_t topk,
                                             uint32_t bm,
                                             uint32_t max_tiles) {
    __shared__ uint32_t sg_cnt[8][128];
    __shared__ uint32_t sg_off[8][128];
    __shared__ uint32_t s_sg_tot[4];
    __shared__ uint32_t s_tg_tile[4];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t E    = (num_experts < 128u) ? num_experts : 128u;
    const uint32_t P    = num_rows * topk;

    for (uint32_t idx = tid; idx < 8u * 128u; idx += 256u) {
        sg_cnt[idx >> 7][idx & 127u] = 0u;
    }
    __syncthreads();

    const uint32_t i_start = static_cast<uint32_t>((static_cast<uint64_t>(sg) * P) / 8ULL);
    const uint32_t i_end   = static_cast<uint32_t>((static_cast<uint64_t>(sg + 1u) * P) / 8ULL);
    for (uint32_t i = i_start + lane; i < i_end; i += kWaveSize) {
        const int32_t id = expert_ids[i];
        if (id >= 0 && static_cast<uint32_t>(id) < E) {
            atomicAdd(&sg_cnt[sg][static_cast<uint32_t>(id)], 1u);
        }
    }
    __syncthreads();

    uint32_t c = 0u, pre_o = 0u, n_t = 0u, pre_t = 0u;
    uint32_t sg_pre[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (tid < 128u) {
        if (tid < E) {
            uint32_t run = 0u;
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                sg_pre[s] = run;
                run += sg_cnt[s][tid];
            }
            c = run;
            if (bm > 0u && c > 0u) {
                n_t = (c + bm - 1u) / bm;
            }
        }
        pre_o = wave32_excl_scan_u32(c, lane);
        const uint32_t tot_o = wave32_sum_u32(c);
        if (lane == 0u) s_sg_tot[sg] = tot_o;

        if (bm > 0u) {
            pre_t = wave32_excl_scan_u32(n_t, lane);
            const uint32_t tot_t = wave32_sum_u32(n_t);
            if (lane == 0u) s_tg_tile[sg] = tot_t;
        }
    }
    __syncthreads();

    if (tid < 128u) {
        uint32_t base_o = 0u, all_o = 0u;
        uint32_t base_t = 0u, all_t = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (s < sg) {
                base_o += s_sg_tot[s];
                if (bm > 0u) base_t += s_tg_tile[s];
            }
            all_o += s_sg_tot[s];
            if (bm > 0u) all_t += s_tg_tile[s];
        }
        const uint32_t o_e = base_o + pre_o;
        const uint32_t t_e = base_t + pre_t;
        if (tid < E) {
            off[tid] = static_cast<int32_t>(o_e);
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                sg_off[s][tid] = o_e + sg_pre[s];
            }
            if (tile_map != nullptr && bm > 0u && n_t > 0u) {
                for (uint32_t k = 0u; k < n_t; ++k) {
                    const uint32_t dst_t = t_e + k;
                    if (dst_t < max_tiles) {
                        const uint32_t s0   = o_e + k * bm;
                        const uint32_t rem  = c - k * bm;
                        const uint32_t rows = (rem < bm) ? rem : bm;
                        tile_map[dst_t] = make_uint2((tid & 0xFFFFu) | (rows << 16), s0);
                    }
                }
            }
        }
        if (tid == 0u) {
            off[E] = static_cast<int32_t>(all_o);
            if (d_num_tiles != nullptr) {
                d_num_tiles[0] = (all_t < max_tiles) ? all_t : max_tiles;
            }
        }
    }
    __syncthreads();

    for (uint32_t base = i_start; base < i_end; base += kWaveSize) {
        const uint32_t i      = base + lane;
        const int32_t  id_raw = (i < i_end) ? expert_ids[i] : -1;
        const int32_t  id     = (id_raw >= 0 && static_cast<uint32_t>(id_raw) < E) ? id_raw : -1;
        uint32_t my_rank = 0u, tot = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            const int32_t other = __shfl(id, static_cast<int>(j), 32);
            const bool eq = (id >= 0) && (other == id);
            my_rank += static_cast<uint32_t>(eq && (j < lane));
            tot     += static_cast<uint32_t>(eq);
        }
        const uint32_t dst_base = (id >= 0) ? sg_off[sg][static_cast<uint32_t>(id)] : 0u;
        __builtin_amdgcn_wave_barrier();
        if (id >= 0) {
            const uint32_t dst = dst_base + my_rank;
            pairs[dst] = static_cast<int32_t>(i);
            if (inv_perm != nullptr) inv_perm[i] = static_cast<int32_t>(dst);
            if (my_rank + 1u == tot) {
                sg_off[sg][static_cast<uint32_t>(id)] = dst_base + tot;
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
}

__global__ void moe_gather_x_wts_kernel(const uint16_t* __restrict__ mlp_in,
                                        const float* __restrict__    expert_wts,
                                        const int32_t* __restrict__  pairs,
                                        uint16_t* __restrict__       x_sorted,
                                        float* __restrict__          wts_sorted,
                                        uint32_t total_pairs,
                                        uint32_t hidden_size,
                                        uint32_t topk) {
    const uint32_t idx = blockIdx.x;
    if (idx >= total_pairs) return;
    const uint32_t pr  = static_cast<uint32_t>(pairs[idx]);
    const uint32_t row = pr / topk;
    if (threadIdx.x == 0u) {
        wts_sorted[idx] = expert_wts[pr];
    }
    const uint16_t* src = mlp_in   + static_cast<uint64_t>(row) * hidden_size;
    uint16_t*       dst = x_sorted + static_cast<uint64_t>(idx) * hidden_size;
    const bool a16 = ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
                     ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) &&
                     ((hidden_size & 7u) == 0u);
    if (a16) {
        const uint32_t n8 = hidden_size >> 3;
        for (uint32_t c = threadIdx.x; c < n8; c += blockDim.x) {
            reinterpret_cast<uint4*>(dst)[c] = reinterpret_cast<const uint4*>(src)[c];
        }
    } else {
        for (uint32_t c = threadIdx.x; c < hidden_size; c += blockDim.x) {
            dst[c] = src[c];
        }
    }
}

// ============================================================================
// 3. Shared Strictly-Ascending `k = 0..topk-1` Combine + Optional `TAIL = 1`
// ============================================================================
__device__ __forceinline__ int32_t tree_step_prev(const uint32_t* tp, int32_t cur) {
    if (cur < 0) return cur - 1;
    const uint32_t w = tp[static_cast<uint32_t>(cur) >> 2];
    const int8_t   p = static_cast<int8_t>((w >> ((static_cast<uint32_t>(cur) & 3u) * 8u)) & 0xFFu);
    return (p < 0) ? -1 : static_cast<int32_t>(p);
}

__global__ __launch_bounds__(64) void moe_gather_tail_kernel(const uint16_t* __restrict__   y_pair,
                                                             const int32_t* __restrict__    expert_ids,
                                                             uint16_t* __restrict__         out_moe,
                                                             const uint16_t* __restrict__   sconv_w,
                                                             uint16_t* __restrict__         conv_ring,
                                                             const uint16_t* __restrict__   attn_out,
                                                             uint16_t* __restrict__         blocks,
                                                             uint16_t* __restrict__         partial,
                                                             const StepParams* __restrict__ step_params,
                                                             MoeSimtParams                  p) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t H = p.hidden_size;
    if (c >= H) return;

    const uint32_t R = (p.num_rows < 16u) ? p.num_rows : 16u;
    const uint32_t K = p.topk;
    const uint32_t E = p.num_experts;
    const bool fuse_tail      = (p.flags & 1u) != 0u;
    const bool is_block_first = (p.flags & 2u) != 0u;
    const bool has_tree_conv  = (p.flags & 32u) != 0u;

    uint16_t moe_col[16];
    for (uint32_t r = 0u; r < R; ++r) {
        float sum_c = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            const int32_t id = expert_ids[r * K + k];
            if (id < 0 || static_cast<uint32_t>(id) >= E) continue;
            sum_c += bf2f(y_pair[(static_cast<uint64_t>(r) * K + k) * H + c]);
        }
        const uint16_t m_bf = f2bf_rne(sum_c);
        moe_col[r] = m_bf;
        if (!fuse_tail) {
            out_moe[static_cast<uint64_t>(r) * H + c] = m_bf;
        }
    }
    if (!fuse_tail) return;

    const uint32_t pos0 = (step_params != nullptr) ? step_params->pos0 : p.pos0;
    const uint32_t Rr   = (p.ring_rows >= 4u) ? p.ring_rows : 19u;

    float pre_ring[3];
    #pragma unroll
    for (uint32_t l = 1u; l <= 3u; ++l) {
        const int32_t q = static_cast<int32_t>(pos0) - static_cast<int32_t>(l);
        pre_ring[l - 1u] = (q >= 0) ? bf2f(conv_ring[static_cast<uint64_t>(static_cast<uint32_t>(q) % Rr) * H + c]) : 0.0f;
    }

    const float tap0 = bf2f(sconv_w[0ULL * H + c]);
    const float tap1 = bf2f(sconv_w[1ULL * H + c]);
    const float tap2 = bf2f(sconv_w[2ULL * H + c]);
    const float tap3 = bf2f(sconv_w[3ULL * H + c]);

    for (uint32_t r = 0u; r < R; ++r) {
        const float x0 = bf2f(moe_col[r]);
        float x1, x2, x3;
        if (has_tree_conv) {
            const int32_t p1 = tree_step_prev(p.tree_parent, static_cast<int32_t>(r));
            const int32_t p2 = tree_step_prev(p.tree_parent, p1);
            const int32_t p3 = tree_step_prev(p.tree_parent, p2);
            x1 = (p1 >= 0) ? bf2f(moe_col[static_cast<uint32_t>(p1)]) : pre_ring[static_cast<uint32_t>(-1 - p1)];
            x2 = (p2 >= 0) ? bf2f(moe_col[static_cast<uint32_t>(p2)]) : pre_ring[static_cast<uint32_t>(-1 - p2)];
            x3 = (p3 >= 0) ? bf2f(moe_col[static_cast<uint32_t>(p3)]) : pre_ring[static_cast<uint32_t>(-1 - p3)];
        } else {
            x1 = (r >= 1u) ? bf2f(moe_col[r - 1u]) : pre_ring[0];
            x2 = (r >= 2u) ? bf2f(moe_col[r - 2u]) : ((r == 1u) ? pre_ring[0] : pre_ring[1]);
            x3 = (r >= 3u) ? bf2f(moe_col[r - 3u]) : ((r == 2u) ? pre_ring[0] : ((r == 1u) ? pre_ring[1] : pre_ring[2]));
        }

        float conv_sum = fmaf(tap0, x0, x0);
        conv_sum = fmaf(tap1, x1, conv_sum);
        conv_sum = fmaf(tap2, x2, conv_sum);
        conv_sum = fmaf(tap3, x3, conv_sum);
        const uint16_t mc_bf = f2bf_rne(conv_sum * kInvSqrt5);
        const float    mc_f  = bf2f(mc_bf);

        conv_ring[static_cast<uint64_t>((pos0 + r) % Rr) * H + c] = moe_col[r];

        const uint64_t idx   = static_cast<uint64_t>(r) * H + c;
        const float    a_f   = bf2f(attn_out[idx]);
        const uint16_t p_old = partial[idx];
        if (is_block_first) {
            blocks[(static_cast<uint64_t>(p.num_blocks) * R + r) * H + c] = p_old;
            partial[idx] = f2bf_rne(a_f + mc_f);
        } else {
            partial[idx] = f2bf_rne((bf2f(p_old) + a_f) + mc_f);
        }
    }
}

// Vectorized 16-byte `uint4` (8 BF16/thread) strictly-ascending `k = 0..topk-1` FP32 combine!
__global__ __launch_bounds__(256) void moe_combine_prefill_vec8_kernel(const uint16_t* __restrict__ y_pair,
                                                                       const int32_t* __restrict__  expert_ids,
                                                                       uint16_t* __restrict__       out_moe,
                                                                       uint32_t num_rows,
                                                                       uint32_t hidden_size,
                                                                       uint32_t num_experts,
                                                                       uint32_t topk) {
    const uint32_t h8    = hidden_size >> 3;
    const uint64_t total = static_cast<uint64_t>(num_rows) * h8;
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t r  = static_cast<uint32_t>(idx / h8);
    const uint32_t c8 = static_cast<uint32_t>(idx - static_cast<uint64_t>(r) * h8);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const uint4* __restrict__ yp4 = reinterpret_cast<const uint4*>(y_pair);
    const int32_t* __restrict__ idr = expert_ids + static_cast<uint64_t>(r) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        const int32_t id = idr[k];
        if (id < 0 || static_cast<uint32_t>(id) >= num_experts) continue;
        const uint4 v = yp4[(static_cast<uint64_t>(r) * topk + k) * h8 + c8];
        s0 += bf_lo(v.x); s1 += bf_hi(v.x);
        s2 += bf_lo(v.y); s3 += bf_hi(v.y);
        s4 += bf_lo(v.z); s5 += bf_hi(v.z);
        s6 += bf_lo(v.w); s7 += bf_hi(v.w);
    }
    reinterpret_cast<uint4*>(out_moe)[idx] = make_uint4(
        bf_pack2(s0, s1), bf_pack2(s2, s3), bf_pack2(s4, s5), bf_pack2(s6, s7));
}

__global__ __launch_bounds__(256) void moe_combine_prefill_scalar_kernel(const uint16_t* __restrict__ y_pair,
                                                                         const int32_t* __restrict__  expert_ids,
                                                                         uint16_t* __restrict__       out_moe,
                                                                         uint32_t num_rows,
                                                                         uint32_t hidden_size,
                                                                         uint32_t num_experts,
                                                                         uint32_t topk) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(num_rows) * hidden_size;
    if (idx >= total) return;

    const uint32_t r = static_cast<uint32_t>(idx / hidden_size);
    const uint32_t c = static_cast<uint32_t>(idx - static_cast<uint64_t>(r) * hidden_size);

    float sum_c = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        const int32_t id = expert_ids[static_cast<uint64_t>(r) * topk + k];
        if (id < 0 || static_cast<uint32_t>(id) >= num_experts) continue;
        sum_c += bf2f(y_pair[(static_cast<uint64_t>(r) * topk + k) * hidden_size + c]);
    }
    out_moe[idx] = f2bf_rne(sum_c);
}

// ============================================================================
// 4. Wave32 SIMT NVFP4 Decode (`R = 1`) — 4-Wave Exact CU Balance (9 / 18 WGs/CU),
//    ZERO LDS / ZERO Barriers, Direct L1-Cached Activations, `v_perm_b32` 4x Decode,
//    Hardware `v_cvt_pk_f32_fp8` Scales, SGPR Base + 32-bit VGPR Offsets,
//    Direct `uint4` Dot (<= 72 VGPRs, SPILL = 0, 0-Bit Diff vs Union!)
// ============================================================================
template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128, 3) void nv_moe_w13_situ_r1_kernel(const uint16_t* __restrict__ x,
                                                                    const int32_t* __restrict__  expert_ids,
                                                                    const float* __restrict__    expert_wts,
                                                                    const uint8_t* __restrict__  w13,
                                                                    const uint8_t* __restrict__  s13,
                                                                    const float* __restrict__    amax13,
                                                                    uint16_t* __restrict__       mid_out,
                                                                    MoeSimtParams                p) {
    const uint32_t slot = blockIdx.x;
    if (slot >= p.topk) return;
    const int32_t  eid  = expert_ids[slot];
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t li   = lane & 7u;
    const uint32_t r    = blockIdx.y * 16u + sg * 4u + (lane >> 3); // 128T = 4 waves = 16 rows/WG -> 576 WGs = 9.0/CU
    const uint32_t H    = p.hidden_size;
    const uint32_t I    = p.inter_size;
    if (r >= I) return;

    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) {
        if (li == 0u) mid_out[static_cast<uint64_t>(slot) * I + r] = 0u;
        return;
    }

    const uint32_t e         = static_cast<uint32_t>(eid);
    const uint32_t nc32      = H >> 5;
    const uint32_t nb16      = H >> 4;
    const uint32_t roww      = nb16 * 8u;
    const bool     x_a16     = FAST_ALIGNED || (((p.flags & 4u) != 0u) && ((H & 7u) == 0u));
    const bool     w_a16     = FAST_ALIGNED || (((p.flags & 8u) != 0u) && ((H & 31u) == 0u));
    const bool     s_even    = FAST_ALIGNED || (((reinterpret_cast<uintptr_t>(s13) & 1ULL) == 0ULL) && ((nb16 & 1u) == 0u));
    const bool     amax_pair = (p.flags & 16u) != 0u;

    // Uniform 64-bit SGPR bases + 32-bit VGPR row offsets -> saves 6 VGPRs!
    const uint64_t e_row_base = static_cast<uint64_t>(e) * 2ULL * I;
    const uint8_t* __restrict__ wg_base = w13 + e_row_base * roww;
    const uint8_t* __restrict__ wu_base = w13 + (e_row_base + I) * roww;
    const uint8_t* __restrict__ sg_base = s13 + e_row_base * nb16;
    const uint8_t* __restrict__ su_base = s13 + (e_row_base + I) * nb16;
    const uint32_t r_w_off   = r * roww;
    const uint32_t r_s_off   = r * nb16;

    float ag = 0.0f, au = 0.0f;
    if constexpr (FAST_ALIGNED) {
        const uint4* __restrict__ x4p = reinterpret_cast<const uint4*>(x);
        if (li < nc32) {
            uint4    wg4 = *reinterpret_cast<const uint4*>(wg_base + r_w_off + li * 16u);
            uint16_t sg2 = *reinterpret_cast<const uint16_t*>(sg_base + r_s_off + li * 2u);
            #pragma nounroll
            for (uint32_t c = li; c < nc32; c += kNvLg) {
                const uint4    wu4 = *reinterpret_cast<const uint4*>(wu_base + r_w_off + c * 16u);
                const uint16_t su2 = *reinterpret_cast<const uint16_t*>(su_base + r_s_off + c * 2u);
                const float2   scg = nv_fp8_e4m3x2_to_f32x2(sg2);
                const float2   scu = nv_fp8_e4m3x2_to_f32x2(su2);
                float4 w0, w1;
                {
                    const uint4 x0 = x4p[4u * c + 0u];
                    const uint4 x1 = x4p[4u * c + 1u];
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(wg4.x, w0, w1);
                    nv_dot8_init_u4(w0, w1, x0, p0, p1, p2, p3);
                    nv_unpack8_f4_perm(wg4.y, w0, w1);
                    ag = nv_dot8_finish_u4(w0, w1, x1, scg.x, p0, p1, p2, p3, ag);

                    nv_unpack8_f4_perm(wu4.x, w0, w1);
                    nv_dot8_init_u4(w0, w1, x0, p0, p1, p2, p3);
                    nv_unpack8_f4_perm(wu4.y, w0, w1);
                    au = nv_dot8_finish_u4(w0, w1, x1, scu.x, p0, p1, p2, p3, au);
                }
                const uint32_t c_nxt = c + kNvLg;
                uint4    wg4_n{};
                uint16_t sg2_n = 0u;
                if (c_nxt < nc32) {
                    wg4_n = *reinterpret_cast<const uint4*>(wg_base + r_w_off + c_nxt * 16u);
                    sg2_n = *reinterpret_cast<const uint16_t*>(sg_base + r_s_off + c_nxt * 2u);
                }
                {
                    const uint4 x2 = x4p[4u * c + 2u];
                    const uint4 x3 = x4p[4u * c + 3u];
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(wg4.z, w0, w1);
                    nv_dot8_init_u4(w0, w1, x2, p0, p1, p2, p3);
                    nv_unpack8_f4_perm(wg4.w, w0, w1);
                    ag = nv_dot8_finish_u4(w0, w1, x3, scg.y, p0, p1, p2, p3, ag);

                    nv_unpack8_f4_perm(wu4.z, w0, w1);
                    nv_dot8_init_u4(w0, w1, x2, p0, p1, p2, p3);
                    nv_unpack8_f4_perm(wu4.w, w0, w1);
                    au = nv_dot8_finish_u4(w0, w1, x3, scu.y, p0, p1, p2, p3, au);
                }
                wg4 = wg4_n; sg2 = sg2_n;
            }
        }
    } else {
        for (uint32_t c = li; c < nc32; c += kNvLg) {
            const uint4    wg4 = load_u4_bytes(wg_base + r_w_off + c * 16u, w_a16);
            const uint4    wu4 = load_u4_bytes(wu_base + r_w_off + c * 16u, w_a16);
            const uint16_t sg2 = load_u16_bytes(sg_base + r_s_off + c * 2u, s_even);
            const uint16_t su2 = load_u16_bytes(su_base + r_s_off + c * 2u, s_even);
            const float2   scg = nv_fp8_e4m3x2_to_f32x2(sg2);
            const float2   scu = nv_fp8_e4m3x2_to_f32x2(su2);
            float4 w0, w1;
            {
                const uint4 x0 = bf_load8(x + static_cast<uint64_t>(4u * c + 0u) * 8ULL, x_a16);
                const uint4 x1 = bf_load8(x + static_cast<uint64_t>(4u * c + 1u) * 8ULL, x_a16);
                float p0, p1, p2, p3;
                nv_unpack8_f4_perm(wg4.x, w0, w1); nv_dot8_init_u4(w0, w1, x0, p0, p1, p2, p3);
                nv_unpack8_f4_perm(wg4.y, w0, w1); ag = nv_dot8_finish_u4(w0, w1, x1, scg.x, p0, p1, p2, p3, ag);
                nv_unpack8_f4_perm(wu4.x, w0, w1); nv_dot8_init_u4(w0, w1, x0, p0, p1, p2, p3);
                nv_unpack8_f4_perm(wu4.y, w0, w1); au = nv_dot8_finish_u4(w0, w1, x1, scu.x, p0, p1, p2, p3, au);
            }
            {
                const uint4 x2 = bf_load8(x + static_cast<uint64_t>(4u * c + 2u) * 8ULL, x_a16);
                const uint4 x3 = bf_load8(x + static_cast<uint64_t>(4u * c + 3u) * 8ULL, x_a16);
                float p0, p1, p2, p3;
                nv_unpack8_f4_perm(wg4.z, w0, w1); nv_dot8_init_u4(w0, w1, x2, p0, p1, p2, p3);
                nv_unpack8_f4_perm(wg4.w, w0, w1); ag = nv_dot8_finish_u4(w0, w1, x3, scg.y, p0, p1, p2, p3, ag);
                nv_unpack8_f4_perm(wu4.z, w0, w1); nv_dot8_init_u4(w0, w1, x2, p0, p1, p2, p3);
                nv_unpack8_f4_perm(wu4.w, w0, w1); au = nv_dot8_finish_u4(w0, w1, x3, scu.y, p0, p1, p2, p3, au);
            }
        }
        if (((H & 16u) != 0u) && (li == 0u)) {
            const uint32_t u = nc32 * 2u;
            const uint4 x0 = bf_load8(x + static_cast<uint64_t>(u) * 16ULL,       x_a16);
            const uint4 x1 = bf_load8(x + static_cast<uint64_t>(u) * 16ULL + 8ULL, x_a16);
            ag = nv_dot16_u2(load_u2_bytes(wg_base + r_w_off + u * 8u, false), nv_fp8_e4m3_to_f32_perm(sg_base[r_s_off + u]), x0, x1, ag);
            au = nv_dot16_u2(load_u2_bytes(wu_base + r_w_off + u * 8u, false), nv_fp8_e4m3_to_f32_perm(su_base[r_s_off + u]), x0, x1, au);
        }
    }

    ag = group8_sum(ag);
    au = group8_sum(au);
    if (li == 0u) {
        const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
        const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
        mid_out[static_cast<uint64_t>(slot) * I + r] = ink_situ_bf16(ag * gs_g, au * gs_u, expert_wts[slot], p.gate_cap, p.up_cap);
    }
}

template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128, 3) void nv_moe_w2_r1_kernel(const uint16_t* __restrict__ mid_in,
                                                              const int32_t* __restrict__  expert_ids,
                                                              const uint8_t* __restrict__  w2,
                                                              const uint8_t* __restrict__  s2,
                                                              const float* __restrict__    amax2,
                                                              uint16_t* __restrict__       y_pair,
                                                              MoeSimtParams                p) {
    const uint32_t slot = blockIdx.x;
    if (slot >= p.topk) return;
    const int32_t  eid  = expert_ids[slot];
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t li   = lane & 7u;
    const uint32_t n    = blockIdx.y * 16u + sg * 4u + (lane >> 3); // 128T = 4 waves = 16 rows/WG -> 1152 WGs = 18.0/CU
    const uint32_t H    = p.hidden_size;
    const uint32_t I    = p.inter_size;
    if (n >= H) return;

    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) {
        if (li == 0u) y_pair[static_cast<uint64_t>(slot) * H + n] = 0u;
        return;
    }

    const uint32_t e      = static_cast<uint32_t>(eid);
    const uint32_t nc32   = I >> 5;
    const uint32_t nb16   = I >> 4;
    const uint32_t roww   = nb16 * 8u;
    const bool     m_a16  = FAST_ALIGNED || (((p.flags & 4u) != 0u) && ((I & 7u) == 0u));
    const bool     w_a16  = FAST_ALIGNED || (((p.flags & 8u) != 0u) && ((I & 31u) == 0u));
    const bool     s_even = FAST_ALIGNED || (((reinterpret_cast<uintptr_t>(s2) & 1ULL) == 0ULL) && ((nb16 & 1u) == 0u));
    const uint16_t* __restrict__ mr      = mid_in + static_cast<uint64_t>(slot) * I;
    const uint8_t*  __restrict__ w2_base = w2 + (static_cast<uint64_t>(e) * H) * roww;
    const uint8_t*  __restrict__ s2_base = s2 + (static_cast<uint64_t>(e) * H) * nb16;
    const uint32_t n_w_off = n * roww;
    const uint32_t n_s_off = n * nb16;

    float acc = 0.0f;
    if constexpr (FAST_ALIGNED) {
        const uint4* __restrict__ m4p = reinterpret_cast<const uint4*>(mr);
        if (li < nc32) {
            uint4    w4  = *reinterpret_cast<const uint4*>(w2_base + n_w_off + li * 16u);
            uint16_t s16 = *reinterpret_cast<const uint16_t*>(s2_base + n_s_off + li * 2u);
            #pragma nounroll
            for (uint32_t c = li; c < nc32; c += kNvLg) {
                const uint32_t c_nxt = c + kNvLg;
                uint4    w4_n{};
                uint16_t s16_n = 0u;
                if (c_nxt < nc32) {
                    w4_n  = *reinterpret_cast<const uint4*>(w2_base + n_w_off + c_nxt * 16u);
                    s16_n = *reinterpret_cast<const uint16_t*>(s2_base + n_s_off + c_nxt * 2u);
                }
                const float2 sc = nv_fp8_e4m3x2_to_f32x2(s16);
                float4 w0, w1;
                {
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(w4.x, w0, w1);
                    nv_dot8_init_u4(w0, w1, m4p[4u * c + 0u], p0, p1, p2, p3);
                    nv_unpack8_f4_perm(w4.y, w0, w1);
                    acc = nv_dot8_finish_u4(w0, w1, m4p[4u * c + 1u], sc.x, p0, p1, p2, p3, acc);
                }
                {
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(w4.z, w0, w1);
                    nv_dot8_init_u4(w0, w1, m4p[4u * c + 2u], p0, p1, p2, p3);
                    nv_unpack8_f4_perm(w4.w, w0, w1);
                    acc = nv_dot8_finish_u4(w0, w1, m4p[4u * c + 3u], sc.y, p0, p1, p2, p3, acc);
                }
                w4 = w4_n; s16 = s16_n;
            }
        }
    } else {
        for (uint32_t c = li; c < nc32; c += kNvLg) {
            const uint4    w4  = load_u4_bytes(w2_base + n_w_off + c * 16u, w_a16);
            const uint16_t s16 = load_u16_bytes(s2_base + n_s_off + c * 2u, s_even);
            const float2   sc  = nv_fp8_e4m3x2_to_f32x2(s16);
            float4 w0, w1;
            {
                float p0, p1, p2, p3;
                nv_unpack8_f4_perm(w4.x, w0, w1);
                nv_dot8_init_u4(w0, w1, bf_load8(mr + static_cast<uint64_t>(4u * c + 0u) * 8ULL, m_a16), p0, p1, p2, p3);
                nv_unpack8_f4_perm(w4.y, w0, w1);
                acc = nv_dot8_finish_u4(w0, w1, bf_load8(mr + static_cast<uint64_t>(4u * c + 1u) * 8ULL, m_a16), sc.x, p0, p1, p2, p3, acc);
            }
            {
                float p0, p1, p2, p3;
                nv_unpack8_f4_perm(w4.z, w0, w1);
                nv_dot8_init_u4(w0, w1, bf_load8(mr + static_cast<uint64_t>(4u * c + 2u) * 8ULL, m_a16), p0, p1, p2, p3);
                nv_unpack8_f4_perm(w4.w, w0, w1);
                acc = nv_dot8_finish_u4(w0, w1, bf_load8(mr + static_cast<uint64_t>(4u * c + 3u) * 8ULL, m_a16), sc.y, p0, p1, p2, p3, acc);
            }
        }
        if (((I & 16u) != 0u) && (li == 0u)) {
            const uint32_t u = nc32 * 2u;
            const uint4 h0 = bf_load8(mr + static_cast<uint64_t>(u) * 16ULL,       m_a16);
            const uint4 h1 = bf_load8(mr + static_cast<uint64_t>(u) * 16ULL + 8ULL, m_a16);
            acc = nv_dot16_u2(load_u2_bytes(w2_base + n_w_off + u * 8u, false), nv_fp8_e4m3_to_f32_perm(s2_base[n_s_off + u]), h0, h1, acc);
        }
    }

    acc = group8_sum(acc);
    if (li == 0u) {
        const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
        y_pair[static_cast<uint64_t>(slot) * H + n] = f2bf_rne(acc * gs2);
    }
}

// ============================================================================
// 5. Phase 4 Graph-Safe Zero-LDS Zero-Barrier Union NVFP4 MoE (`R = 2..16`)
//    - Uniform SGPR bases + 32-bit VGPR offsets, direct-L1 `uint4` streaming,
//      hardware `v_cvt_pk_f32_fp8` scales, full `WIN = 1..4` multi-row weight reuse!
//    - Target <= 80 VGPRs (<= 96 cap -> 3-4 WGs/CU), `SPILL = 0`, 0-Bit Diff vs `R=1`!
// ============================================================================
template <uint32_t WIN, bool FAST_ALIGNED>
__device__ __forceinline__ void nv_w13_union_win(const uint16_t* __restrict__ x,
                                                 const float* __restrict__    expert_wts,
                                                 const uint8_t* __restrict__  wg_base,
                                                 const uint8_t* __restrict__  wu_base,
                                                 const uint8_t* __restrict__  sg_base,
                                                 const uint8_t* __restrict__  su_base,
                                                 uint32_t r_w_off,
                                                 uint32_t r_s_off,
                                                 uint16_t* __restrict__       mid_out,
                                                 const uint32_t*              rows,
                                                 const uint32_t*              pairs,
                                                 uint32_t li,
                                                 uint32_t r,
                                                 uint32_t H,
                                                 uint32_t I,
                                                 uint32_t nc32,
                                                 bool     x_a16_rt,
                                                 bool     w_a16_rt,
                                                 bool     s_even_rt,
                                                 float    gs_g,
                                                 float    gs_u,
                                                 float    gate_cap,
                                                 float    up_cap) {
    const bool x_a16  = FAST_ALIGNED ? true : x_a16_rt;
    const bool w_a16  = FAST_ALIGNED ? true : w_a16_rt;
    const bool s_even = FAST_ALIGNED ? true : s_even_rt;

    float ag[WIN], au[WIN];
    #pragma unroll
    for (uint32_t q = 0u; q < WIN; ++q) { ag[q] = 0.0f; au[q] = 0.0f; }

    if (li < nc32) {
        if constexpr (WIN == 1u) {
            const uint16_t* __restrict__ xr = x + static_cast<uint64_t>(rows[0]) * H;
            uint4    wg4 = load_u4_bytes(wg_base + r_w_off + li * 16u, w_a16);
            uint16_t sg2 = load_u16_bytes(sg_base + r_s_off + li * 2u, s_even);
            #pragma nounroll
            for (uint32_t c = li; c < nc32; c += kNvLg) {
                const uint4    wu4 = load_u4_bytes(wu_base + r_w_off + c * 16u, w_a16);
                const uint16_t su2 = load_u16_bytes(su_base + r_s_off + c * 2u, s_even);
                const float2 scg = nv_fp8_e4m3x2_to_f32x2(sg2);
                const float2 scu = nv_fp8_e4m3x2_to_f32x2(su2);
                float4 w0, w1;
                {
                    const uint4 x0 = bf_load8(xr + static_cast<uint64_t>(4u * c + 0u) * 8ULL, x_a16);
                    const uint4 x1 = bf_load8(xr + static_cast<uint64_t>(4u * c + 1u) * 8ULL, x_a16);
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(wg4.x, w0, w1); nv_dot8_init_u4(w0, w1, x0, p0, p1, p2, p3);
                    nv_unpack8_f4_perm(wg4.y, w0, w1); ag[0] = nv_dot8_finish_u4(w0, w1, x1, scg.x, p0, p1, p2, p3, ag[0]);
                    nv_unpack8_f4_perm(wu4.x, w0, w1); nv_dot8_init_u4(w0, w1, x0, p0, p1, p2, p3);
                    nv_unpack8_f4_perm(wu4.y, w0, w1); au[0] = nv_dot8_finish_u4(w0, w1, x1, scu.x, p0, p1, p2, p3, au[0]);
                }
                const uint32_t cn = c + kNvLg;
                uint4    wg4_n{};
                uint16_t sg2_n = 0u;
                if (cn < nc32) {
                    wg4_n = load_u4_bytes(wg_base + r_w_off + cn * 16u, w_a16);
                    sg2_n = load_u16_bytes(sg_base + r_s_off + cn * 2u, s_even);
                }
                {
                    const uint4 x2 = bf_load8(xr + static_cast<uint64_t>(4u * c + 2u) * 8ULL, x_a16);
                    const uint4 x3 = bf_load8(xr + static_cast<uint64_t>(4u * c + 3u) * 8ULL, x_a16);
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(nv_tie_after(wg4.z, ag[0]), w0, w1); nv_dot8_init_u4(w0, w1, x2, p0, p1, p2, p3);
                    nv_unpack8_f4_perm(nv_tie_after(wg4.w, ag[0]), w0, w1); ag[0] = nv_dot8_finish_u4(w0, w1, x3, scg.y, p0, p1, p2, p3, ag[0]);
                    nv_unpack8_f4_perm(nv_tie_after(wu4.z, au[0]), w0, w1); nv_dot8_init_u4(w0, w1, x2, p0, p1, p2, p3);
                    nv_unpack8_f4_perm(nv_tie_after(wu4.w, au[0]), w0, w1); au[0] = nv_dot8_finish_u4(w0, w1, x3, scu.y, p0, p1, p2, p3, au[0]);
                }
                wg4 = wg4_n; sg2 = sg2_n;
            }
        } else {
            // Direct-L1 `WIN = 2..4` weight reuse with sequential single-row X streaming:
            // Gate kills wg4/sg2 BEFORE loading wu4/su2; chaining `x_c_off` across `q = 0..WIN-1`
            // keeps only ONE row's `x0,x1` (8 VGPRs) live at a time -> <= 96 VGPRs, 0 SPILL!
            #pragma nounroll
            for (uint32_t c = li; c < nc32; c += kNvLg) {
                const uint32_t x_c_off = c * 32u;
                {
                    const uint4    wg4 = load_u4_bytes(wg_base + r_w_off + c * 16u, w_a16);
                    const uint16_t sg2 = load_u16_bytes(sg_base + r_s_off + c * 2u, s_even);
                    const float2   scg = nv_fp8_e4m3x2_to_f32x2(nv_tie_after(sg2, ag[0]));
                    float4 w0, w1, w2v, w3v;
                    nv_unpack8_f4_perm(nv_tie_after(wg4.x, ag[0]), w0, w1);
                    nv_unpack8_f4_perm(nv_tie_after(wg4.y, ag[0]), w2v, w3v);
                    #pragma unroll
                    for (uint32_t q = 0u; q < WIN; ++q) {
                        const uint32_t xo = (q == 0u) ? x_c_off : nv_tie_after(x_c_off, ag[q - 1u]);
                        const uint16_t* xr = x + static_cast<uint64_t>(rows[q]) * H + xo;
                        ag[q] = nv_dot16_u4(w0, w1, w2v, w3v, scg.x,
                                            bf_load8(xr + 0u, x_a16), bf_load8(xr + 8u, x_a16), ag[q]);
                    }
                    nv_unpack8_f4_perm(nv_tie_after(wg4.z, ag[WIN - 1u]), w0, w1);
                    nv_unpack8_f4_perm(nv_tie_after(wg4.w, ag[WIN - 1u]), w2v, w3v);
                    #pragma unroll
                    for (uint32_t q = 0u; q < WIN; ++q) {
                        const uint32_t xo = nv_tie_after(x_c_off, ag[(q == 0u) ? (WIN - 1u) : (q - 1u)]);
                        const uint16_t* xr = x + static_cast<uint64_t>(rows[q]) * H + xo;
                        ag[q] = nv_dot16_u4(w0, w1, w2v, w3v, scg.y,
                                            bf_load8(xr + 16u, x_a16), bf_load8(xr + 24u, x_a16), ag[q]);
                    }
                }
                {
                    const uint32_t c_u = nv_tie_after(c, ag[WIN - 1u]);
                    const uint4    wu4 = load_u4_bytes(wu_base + r_w_off + c_u * 16u, w_a16);
                    const uint16_t su2 = load_u16_bytes(su_base + r_s_off + c_u * 2u, s_even);
                    const float2   scu = nv_fp8_e4m3x2_to_f32x2(nv_tie_after(su2, au[0]));
                    float4 w0, w1, w2v, w3v;
                    nv_unpack8_f4_perm(nv_tie_after(wu4.x, au[0]), w0, w1);
                    nv_unpack8_f4_perm(nv_tie_after(wu4.y, au[0]), w2v, w3v);
                    #pragma unroll
                    for (uint32_t q = 0u; q < WIN; ++q) {
                        const uint32_t xo = (q == 0u) ? nv_tie_after(x_c_off, ag[WIN - 1u]) : nv_tie_after(x_c_off, au[q - 1u]);
                        const uint16_t* xr = x + static_cast<uint64_t>(rows[q]) * H + xo;
                        au[q] = nv_dot16_u4(w0, w1, w2v, w3v, scu.x,
                                            bf_load8(xr + 0u, x_a16), bf_load8(xr + 8u, x_a16), au[q]);
                    }
                    nv_unpack8_f4_perm(nv_tie_after(wu4.z, au[WIN - 1u]), w0, w1);
                    nv_unpack8_f4_perm(nv_tie_after(wu4.w, au[WIN - 1u]), w2v, w3v);
                    #pragma unroll
                    for (uint32_t q = 0u; q < WIN; ++q) {
                        const uint32_t xo = nv_tie_after(x_c_off, au[(q == 0u) ? (WIN - 1u) : (q - 1u)]);
                        const uint16_t* xr = x + static_cast<uint64_t>(rows[q]) * H + xo;
                        au[q] = nv_dot16_u4(w0, w1, w2v, w3v, scu.y,
                                            bf_load8(xr + 16u, x_a16), bf_load8(xr + 24u, x_a16), au[q]);
                    }
                }
            }
        }
    }

    if constexpr (!FAST_ALIGNED) {
        if (((H & 16u) != 0u) && (li == 0u)) {
            const uint32_t u   = nc32 * 2u;
            const uint2    w_g = load_u2_bytes(wg_base + r_w_off + u * 8u, false);
            const uint2    w_u = load_u2_bytes(wu_base + r_w_off + u * 8u, false);
            const float    scg = nv_fp8_e4m3_to_f32_perm(sg_base[r_s_off + u]);
            const float    scu = nv_fp8_e4m3_to_f32_perm(su_base[r_s_off + u]);
            #pragma unroll
            for (uint32_t q = 0u; q < WIN; ++q) {
                const uint32_t m  = rows[q];
                const uint4    x0 = bf_load8(x + static_cast<uint64_t>(m) * H + static_cast<uint64_t>(u) * 16ULL,       x_a16);
                const uint4    x1 = bf_load8(x + static_cast<uint64_t>(m) * H + static_cast<uint64_t>(u) * 16ULL + 8ULL, x_a16);
                ag[q] = nv_dot16_u2(w_g, scg, x0, x1, ag[q]);
                au[q] = nv_dot16_u2(w_u, scu, x0, x1, au[q]);
            }
        }
    }
    #pragma unroll
    for (uint32_t q = 0u; q < WIN; ++q) {
        const float g_tot = group8_sum(ag[q]);
        const float u_tot = group8_sum(au[q]);
        if (li == 0u) {
            const uint64_t pi = pairs[q];
            mid_out[pi * I + r] = ink_situ_bf16(g_tot * gs_g, u_tot * gs_u, expert_wts[pi], gate_cap, up_cap);
        }
    }
}

template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128, 16) void nv_moe_w13_situ_union_kernel(const uint16_t* __restrict__ x,
                                                                       const float* __restrict__    expert_wts,
                                                                       const uint8_t* __restrict__  union_buf,
                                                                       const uint32_t* __restrict__ d_u_count,
                                                                       const uint8_t* __restrict__  w13,
                                                                       const uint8_t* __restrict__  s13,
                                                                       const float* __restrict__    amax13,
                                                                       uint16_t* __restrict__       mid_out,
                                                                       MoeSimtParams                p) {
    const uint32_t u_cnt = (d_u_count != nullptr)
                         ? d_u_count[0]
                         : reinterpret_cast<const UnionTableHeader*>(union_buf)->u_count;
    if (blockIdx.x >= u_cnt) return;

    const uint8_t* ent_base   = union_buf + (((p.flags & 64u) != 0u) ? sizeof(UnionTableHeader) : 0ULL);
    const UnionEntry* ent_ptr = reinterpret_cast<const UnionEntry*>(ent_base) + blockIdx.x;
    const uint32_t e          = ent_ptr->expert_id;
    const uint32_t rmask      = (p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u);
    uint32_t m_rem            = ent_ptr->row_mask & rmask;
    const uint32_t H          = p.hidden_size;
    const uint32_t I          = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || blockIdx.y * 16u >= I) return;

    const uint32_t tid       = threadIdx.x;
    const uint32_t sg        = tid >> 5;
    const uint32_t lane      = tid & 31u;
    const uint32_t li        = lane & 7u;
    const uint32_t r         = blockIdx.y * 16u + sg * 4u + (lane >> 3);
    if (r >= I) return;

    const uint32_t nc32      = H >> 5;
    const uint32_t nb16      = H >> 4;
    const uint32_t roww      = nb16 * 8u;
    const bool     x_a16     = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool     w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool     s_even    = ((reinterpret_cast<uintptr_t>(s13) & 1ULL) == 0ULL) && ((nb16 & 1u) == 0u);
    const bool     amax_pair = (p.flags & 16u) != 0u;

    const uint64_t e_row_base = static_cast<uint64_t>(e) * 2ULL * I;
    const uint8_t* __restrict__ wg_base = w13 + e_row_base * roww;
    const uint8_t* __restrict__ wu_base = w13 + (e_row_base + I) * roww;
    const uint8_t* __restrict__ sg_base = s13 + e_row_base * nb16;
    const uint8_t* __restrict__ su_base = s13 + (e_row_base + I) * nb16;
    const uint32_t r_w_off   = r * roww;
    const uint32_t r_s_off   = r * nb16;
    const float gs_g         = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u         = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);

    constexpr uint32_t kMaxWin = FAST_ALIGNED ? 4u : 1u;
    while (m_rem != 0u) {
        uint32_t rows[4], pairs[4];
        uint32_t wcnt = 0u;
        while (m_rem != 0u && wcnt < kMaxWin) {
            const uint32_t m = static_cast<uint32_t>(__ffs(static_cast<int>(m_rem)) - 1);
            m_rem &= (m_rem - 1u);
            rows[wcnt]  = m;
            pairs[wcnt] = m * p.topk + static_cast<uint32_t>(ent_ptr->slot_for_row[m]);
            ++wcnt;
        }
        if (wcnt == 1u) {
            nv_w13_union_win<1u, FAST_ALIGNED>(x, expert_wts, wg_base, wu_base, sg_base, su_base, r_w_off, r_s_off,
                                               mid_out, rows, pairs, li, r, H, I, nc32, x_a16, w_a16, s_even,
                                               gs_g, gs_u, p.gate_cap, p.up_cap);
        } else if constexpr (FAST_ALIGNED) {
            if (wcnt == 2u) {
                nv_w13_union_win<2u, true>(x, expert_wts, wg_base, wu_base, sg_base, su_base, r_w_off, r_s_off,
                                           mid_out, rows, pairs, li, r, H, I, nc32, x_a16, w_a16, s_even,
                                           gs_g, gs_u, p.gate_cap, p.up_cap);
            } else if (wcnt == 3u) {
                nv_w13_union_win<3u, true>(x, expert_wts, wg_base, wu_base, sg_base, su_base, r_w_off, r_s_off,
                                           mid_out, rows, pairs, li, r, H, I, nc32, x_a16, w_a16, s_even,
                                           gs_g, gs_u, p.gate_cap, p.up_cap);
            } else {
                nv_w13_union_win<4u, true>(x, expert_wts, wg_base, wu_base, sg_base, su_base, r_w_off, r_s_off,
                                           mid_out, rows, pairs, li, r, H, I, nc32, x_a16, w_a16, s_even,
                                           gs_g, gs_u, p.gate_cap, p.up_cap);
            }
        }
    }
}

template <uint32_t WIN, bool FAST_ALIGNED>
__device__ __forceinline__ void nv_w2_union_win(const uint16_t* __restrict__ mid_in,
                                                const uint8_t* __restrict__  w2_base,
                                                const uint8_t* __restrict__  s2_base,
                                                uint32_t n_w_off,
                                                uint32_t n_s_off,
                                                uint16_t* __restrict__       y_pair,
                                                const uint32_t*              pairs,
                                                uint32_t li,
                                                uint32_t n,
                                                uint32_t H,
                                                uint32_t I,
                                                uint32_t nc32,
                                                bool     m_a16_rt,
                                                bool     w_a16_rt,
                                                bool     s_even_rt,
                                                float    gs2) {
    const bool m_a16  = FAST_ALIGNED ? true : m_a16_rt;
    const bool w_a16  = FAST_ALIGNED ? true : w_a16_rt;
    const bool s_even = FAST_ALIGNED ? true : s_even_rt;

    float acc[WIN];
    #pragma unroll
    for (uint32_t q = 0u; q < WIN; ++q) acc[q] = 0.0f;

    if (li < nc32) {
        if constexpr (WIN == 1u) {
            const uint16_t* __restrict__ mr = mid_in + static_cast<uint64_t>(pairs[0]) * I;
            uint4    w4  = load_u4_bytes(w2_base + n_w_off + li * 16u, w_a16);
            uint16_t s16 = load_u16_bytes(s2_base + n_s_off + li * 2u, s_even);
            #pragma nounroll
            for (uint32_t c = li; c < nc32; c += kNvLg) {
                const uint32_t cn = c + kNvLg;
                uint4    w4_n{};
                uint16_t s16_n = 0u;
                if (cn < nc32) {
                    w4_n  = load_u4_bytes(w2_base + n_w_off + cn * 16u, w_a16);
                    s16_n = load_u16_bytes(s2_base + n_s_off + cn * 2u, s_even);
                }
                const float2 sc = nv_fp8_e4m3x2_to_f32x2(s16);
                float4 w0, w1;
                {
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(w4.x, w0, w1);
                    nv_dot8_init_u4(w0, w1, bf_load8(mr + static_cast<uint64_t>(4u * c + 0u) * 8ULL, m_a16), p0, p1, p2, p3);
                    nv_unpack8_f4_perm(w4.y, w0, w1);
                    acc[0] = nv_dot8_finish_u4(w0, w1, bf_load8(mr + static_cast<uint64_t>(4u * c + 1u) * 8ULL, m_a16), sc.x, p0, p1, p2, p3, acc[0]);
                }
                {
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(nv_tie_after(w4.z, acc[0]), w0, w1);
                    nv_dot8_init_u4(w0, w1, bf_load8(mr + static_cast<uint64_t>(4u * c + 2u) * 8ULL, m_a16), p0, p1, p2, p3);
                    nv_unpack8_f4_perm(nv_tie_after(w4.w, acc[0]), w0, w1);
                    acc[0] = nv_dot8_finish_u4(w0, w1, bf_load8(mr + static_cast<uint64_t>(4u * c + 3u) * 8ULL, m_a16), sc.y, p0, p1, p2, p3, acc[0]);
                }
                w4 = w4_n; s16 = s16_n;
            }
        } else {
            #pragma nounroll
            for (uint32_t c = li; c < nc32; c += kNvLg) {
                const uint32_t m_c_off = c * 32u;
                const uint4    w4      = load_u4_bytes(w2_base + n_w_off + c * 16u, w_a16);
                const uint16_t s16     = load_u16_bytes(s2_base + n_s_off + c * 2u, s_even);
                const float2   sc      = nv_fp8_e4m3x2_to_f32x2(nv_tie_after(s16, acc[0]));
                float4 w0, w1, w2v, w3v;
                nv_unpack8_f4_perm(nv_tie_after(w4.x, acc[0]), w0, w1);
                nv_unpack8_f4_perm(nv_tie_after(w4.y, acc[0]), w2v, w3v);
                #pragma unroll
                for (uint32_t q = 0u; q < WIN; ++q) {
                    const uint32_t mo = (q == 0u) ? m_c_off : nv_tie_after(m_c_off, acc[q - 1u]);
                    const uint16_t* mr = mid_in + static_cast<uint64_t>(pairs[q]) * I + mo;
                    acc[q] = nv_dot16_u4(w0, w1, w2v, w3v, sc.x,
                                         bf_load8(mr + 0u, m_a16), bf_load8(mr + 8u, m_a16), acc[q]);
                }
                nv_unpack8_f4_perm(nv_tie_after(w4.z, acc[WIN - 1u]), w0, w1);
                nv_unpack8_f4_perm(nv_tie_after(w4.w, acc[WIN - 1u]), w2v, w3v);
                #pragma unroll
                for (uint32_t q = 0u; q < WIN; ++q) {
                    const uint32_t mo = nv_tie_after(m_c_off, acc[(q == 0u) ? (WIN - 1u) : (q - 1u)]);
                    const uint16_t* mr = mid_in + static_cast<uint64_t>(pairs[q]) * I + mo;
                    acc[q] = nv_dot16_u4(w0, w1, w2v, w3v, sc.y,
                                         bf_load8(mr + 16u, m_a16), bf_load8(mr + 24u, m_a16), acc[q]);
                }
            }
        }
    }

    if constexpr (!FAST_ALIGNED) {
        if (((I & 16u) != 0u) && (li == 0u)) {
            const uint32_t u  = nc32 * 2u;
            const uint2    wv = load_u2_bytes(w2_base + n_w_off + u * 8u, false);
            const float    sc = nv_fp8_e4m3_to_f32_perm(s2_base[n_s_off + u]);
            #pragma unroll
            for (uint32_t q = 0u; q < WIN; ++q) {
                const uint32_t pr = pairs[q];
                const uint4    h0 = bf_load8(mid_in + static_cast<uint64_t>(pr) * I + static_cast<uint64_t>(u) * 16ULL,       m_a16);
                const uint4    h1 = bf_load8(mid_in + static_cast<uint64_t>(pr) * I + static_cast<uint64_t>(u) * 16ULL + 8ULL, m_a16);
                acc[q] = nv_dot16_u2(wv, sc, h0, h1, acc[q]);
            }
        }
    }
    #pragma unroll
    for (uint32_t q = 0u; q < WIN; ++q) {
        const float tot = group8_sum(acc[q]);
        if (li == 0u) {
            y_pair[static_cast<uint64_t>(pairs[q]) * H + n] = f2bf_rne(tot * gs2);
        }
    }
}

template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128, 16) void nv_moe_w2_union_kernel(const uint16_t* __restrict__ mid_in,
                                                                 const uint8_t* __restrict__  union_buf,
                                                                 const uint32_t* __restrict__ d_u_count,
                                                                 const uint8_t* __restrict__  w2,
                                                                 const uint8_t* __restrict__  s2,
                                                                 const float* __restrict__    amax2,
                                                                 uint16_t* __restrict__       y_pair,
                                                                 MoeSimtParams                p) {
    const uint32_t u_cnt = (d_u_count != nullptr)
                         ? d_u_count[0]
                         : reinterpret_cast<const UnionTableHeader*>(union_buf)->u_count;
    if (blockIdx.x >= u_cnt) return;

    const uint8_t* ent_base   = union_buf + (((p.flags & 64u) != 0u) ? sizeof(UnionTableHeader) : 0ULL);
    const UnionEntry* ent_ptr = reinterpret_cast<const UnionEntry*>(ent_base) + blockIdx.x;
    const uint32_t e          = ent_ptr->expert_id;
    const uint32_t rmask      = (p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u);
    uint32_t m_rem            = ent_ptr->row_mask & rmask;
    const uint32_t H          = p.hidden_size;
    const uint32_t I          = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || blockIdx.y * 16u >= H) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t sg     = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t li     = lane & 7u;
    const uint32_t n      = blockIdx.y * 16u + sg * 4u + (lane >> 3);
    if (n >= H) return;

    const uint32_t nc32   = I >> 5;
    const uint32_t nb16   = I >> 4;
    const uint32_t roww   = nb16 * 8u;
    const bool     m_a16  = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
    const bool     w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
    const bool     s_even = ((reinterpret_cast<uintptr_t>(s2) & 1ULL) == 0ULL) && ((nb16 & 1u) == 0u);

    const uint8_t* __restrict__ w2_base = w2 + (static_cast<uint64_t>(e) * H) * roww;
    const uint8_t* __restrict__ s2_base = s2 + (static_cast<uint64_t>(e) * H) * nb16;
    const uint32_t n_w_off = n * roww;
    const uint32_t n_s_off = n * nb16;
    const float gs2        = nv_global_scale(amax2[e], p.outer_denom);

    while (m_rem != 0u) {
        uint32_t pairs[4];
        uint32_t wcnt = 0u;
        while (m_rem != 0u && wcnt < 4u) {
            const uint32_t m = static_cast<uint32_t>(__ffs(static_cast<int>(m_rem)) - 1);
            m_rem &= (m_rem - 1u);
            pairs[wcnt] = m * p.topk + static_cast<uint32_t>(ent_ptr->slot_for_row[m]);
            ++wcnt;
        }
        if (wcnt == 1u) {
            nv_w2_union_win<1u, FAST_ALIGNED>(mid_in, w2_base, s2_base, n_w_off, n_s_off,
                                              y_pair, pairs, li, n, H, I, nc32, m_a16, w_a16, s_even, gs2);
        } else if (wcnt == 2u) {
            nv_w2_union_win<2u, FAST_ALIGNED>(mid_in, w2_base, s2_base, n_w_off, n_s_off,
                                              y_pair, pairs, li, n, H, I, nc32, m_a16, w_a16, s_even, gs2);
        } else if (wcnt == 3u) {
            nv_w2_union_win<3u, FAST_ALIGNED>(mid_in, w2_base, s2_base, n_w_off, n_s_off,
                                              y_pair, pairs, li, n, H, I, nc32, m_a16, w_a16, s_even, gs2);
        } else {
            nv_w2_union_win<4u, FAST_ALIGNED>(mid_in, w2_base, s2_base, n_w_off, n_s_off,
                                              y_pair, pairs, li, n, H, I, nc32, m_a16, w_a16, s_even, gs2);
        }
    }
}

// ============================================================================
// 6. Phase 4 Register-Direct Weight `gfx1201` BF16 WMMA NVFP4 MoE (`BM = 16/32/64/128`)
//    - ZERO weight LDS writes/reads, ZERO epilogue LDS/barriers (gate+up in same wave!),
//      2-shuffle 32B-sector coalesced `BK=64` register-direct NVFP4 -> BF16 decode,
//      hardware `v_cvt_pk_f32_fp8` scales, double-buffered `x[2][BM][72]` (1 barrier/64K = 4x fewer!).
//    - Adaptive `BM`: 16 (B=8..16 decode), 32 (T<=256), 64 (1K prefill), 128 (single-pass 2K prefill!).
// ============================================================================
__device__ __forceinline__ void nv_load_w64_lane(const uint8_t* __restrict__ w_row,
                                                 const uint8_t* __restrict__ s_row,
                                                 uint32_t k0, uint32_t K, uint32_t h_hlf,
                                                 bool w_a16, bool s_even,
                                                 uint4& out_w, uint16_t& out_s) {
    const uint32_t kc = k0 + h_hlf * 32u;
    if (kc + 32u <= K) {
        out_w = load_u4_bytes(w_row + (static_cast<uint64_t>(kc) >> 1), w_a16);
        out_s = load_u16_bytes(s_row + (static_cast<uint64_t>(kc) >> 4), s_even);
    } else if (kc < K) {
        const uint2 lo = load_u2_bytes(w_row + (static_cast<uint64_t>(kc) >> 1), false);
        out_w = make_uint4(lo.x, lo.y, 0u, 0u);
        out_s = static_cast<uint16_t>(s_row[kc >> 4]);
    } else {
        out_w = make_uint4(0u, 0u, 0u, 0u);
        out_s = 0u;
    }
}

template <uint32_t M_TILES>
__device__ __forceinline__ void nv_wmma_accum_k64(uint4 w4,
                                                  uint16_t s16,
                                                  const uint16_t* __restrict__ s_x_base,
                                                  uint32_t m_rows_in_slice,
                                                  uint32_t h_hlf,
                                                  uint32_t l_idx,
                                                  v8f32 (&acc)[M_TILES]) {
    const uint32_t p0   = __shfl_xor((h_hlf == 0u) ? w4.y : w4.x, 16, 32);
    const uint32_t p1   = __shfl_xor((h_hlf == 0u) ? w4.w : w4.z, 16, 32);
    const uint32_t sp   = __shfl_xor(static_cast<uint32_t>(s16), 16, 32);
    const float2   sc01 = nv_fp8_e4m3x2_to_f32x2((h_hlf == 0u) ? static_cast<uint32_t>(s16) : sp);
    const float2   sc23 = nv_fp8_e4m3x2_to_f32x2((h_hlf == 1u) ? static_cast<uint32_t>(s16) : sp);
    const uint32_t d[4] = {
        (h_hlf == 0u) ? w4.x : p0,
        (h_hlf == 0u) ? w4.z : p1,
        (h_hlf == 0u) ? p0   : w4.y,
        (h_hlf == 0u) ? p1   : w4.w
    };
    const float sc[4] = {sc01.x, sc01.y, sc23.x, sc23.y};

    #pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        const uint32_t w_ks  = (M_TILES >= 4u && ks > 0u) ? nv_tie_after(d[ks], acc[M_TILES - 1u][0]) : d[ks];
        const v8bf16   wf    = u4_to_v8bf16(nv_decode8_to_u4_bf16(w_ks, sc[ks]));
        const uint32_t k_raw = ks * 16u + h_hlf * 8u;
        const uint32_t k_lds = (M_TILES >= 4u && ks > 0u) ? nv_tie_after(k_raw, acc[M_TILES - 1u][0]) : k_raw;
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
            if (ms * 16u < m_rows_in_slice) {
                const v8bf16 xf = u4_to_v8bf16(*reinterpret_cast<const uint4*>(
                    s_x_base + (ms * 16u + l_idx) * 72u + k_lds));
                acc[ms] = wmma_bf16_16x16x16(wf, xf, acc[ms]);
            }
        }
    }
}

template <uint32_t BM>
__global__ __launch_bounds__(256) void nv_moe_wmma_w13_situ_reg_kernel(
    const uint16_t* __restrict__ mlp_in,
    const float* __restrict__    expert_wts,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w13,
    const uint8_t* __restrict__  s13,
    const float* __restrict__    amax13,
    uint16_t* __restrict__       mid_sorted,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t topk,
    bool     amax_pair,
    float    outer_denom,
    float    gate_cap,
    float    up_cap) {
    static_assert(BM == 16u || BM == 32u, "BM must be 16 or 32 for 1x8 topology");
    constexpr uint32_t M_TILES = BM / 16u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    if (nb * 128u >= inter_size) return;

    alignas(16) __shared__ uint16_t s_x[2][BM][72]; // 4.5 / 9 / 18 KiB double-buffered!
    __shared__ uint32_t s_tok[BM];
    __shared__ float    s_wt[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;   // 0..7 -> BN=128 (16 N-cols/wave, BOTH gate & up!)
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;  // 0..1
    const uint32_t l_idx = lane & 15u; // 0..15

    if (tid < BM) {
        if (tid < rows) {
            const uint32_t pr = static_cast<uint32_t>(pairs[s0 + tid]);
            s_tok[tid] = pr / topk;
            s_wt[tid]  = expert_wts[pr];
        } else {
            s_tok[tid] = 0u;
            s_wt[tid]  = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t n_abs   = nb * 128u + wave * 16u + l_idx;
    const uint32_t n_cl    = (n_abs < inter_size) ? n_abs : (inter_size - 1u);
    const uint32_t nb16    = hidden_size >> 4;
    const uint64_t row_w_b = static_cast<uint64_t>(nb16) * 8ULL;
    const uint64_t rg      = static_cast<uint64_t>(e) * 2ULL * inter_size + n_cl;
    const uint8_t* __restrict__ wg_row = w13 + rg * row_w_b;
    const uint8_t* __restrict__ wu_row = w13 + (rg + inter_size) * row_w_b;
    const uint8_t* __restrict__ sg_row = s13 + rg * nb16;
    const uint8_t* __restrict__ su_row = s13 + (rg + inter_size) * nb16;

    const bool w_a16  = ((reinterpret_cast<uintptr_t>(w13) & 15ULL) == 0ULL) && ((hidden_size & 31u) == 0u);
    const bool s_even = ((reinterpret_cast<uintptr_t>(s13) & 1ULL) == 0ULL) && ((nb16 & 1u) == 0u);
    const bool x_a16  = ((reinterpret_cast<uintptr_t>(mlp_in) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u);

    const uint32_t ld_ck = (tid & 7u) << 3; // 0, 8, 16, ..., 56 (8 uint4/row = 64 BF16)
    const uint32_t ld_m0 = tid >> 3;        // 0..31

    auto load_x_tile = [&](uint32_t k0, uint32_t buf) {
        if constexpr (BM == 16u) {
            if (ld_m0 < 16u) {
                const bool ok = (ld_m0 < rows) && (k0 + ld_ck < hidden_size);
                *reinterpret_cast<uint4*>(&s_x[buf][ld_m0][ld_ck]) = ok
                    ? bf_load8(mlp_in + static_cast<uint64_t>(s_tok[ld_m0]) * hidden_size + k0 + ld_ck, x_a16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        } else if constexpr (BM == 32u) {
            const bool ok = (ld_m0 < rows) && (k0 + ld_ck < hidden_size);
            *reinterpret_cast<uint4*>(&s_x[buf][ld_m0][ld_ck]) = ok
                ? bf_load8(mlp_in + static_cast<uint64_t>(s_tok[ld_m0]) * hidden_size + k0 + ld_ck, x_a16)
                : make_uint4(0u, 0u, 0u, 0u);
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t m = ld_m0 + i * 32u;
                const bool ok = (m < rows) && (k0 + ld_ck < hidden_size);
                *reinterpret_cast<uint4*>(&s_x[buf][m][ld_ck]) = ok
                    ? bf_load8(mlp_in + static_cast<uint64_t>(s_tok[m]) * hidden_size + k0 + ld_ck, x_a16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc_g[M_TILES], acc_u[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_g[ms] = z8;
        acc_u[ms] = z8;
    }

    if (hidden_size > 0u) {
        uint4 wg4{}, wu4{};
        uint16_t sg16 = 0u, su16 = 0u;
        load_x_tile(0u, 0u);
        nv_load_w64_lane(wg_row, sg_row, 0u, hidden_size, h_hlf, w_a16, s_even, wg4, sg16);
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t k0 = 0u; k0 < hidden_size; k0 += 64u) {
            const uint32_t next_k   = k0 + 64u;
            const uint32_t next_buf = buf ^ 1u;

            nv_load_w64_lane(wu_row, su_row, k0, hidden_size, h_hlf, w_a16, s_even, wu4, su16);
            if (next_k < hidden_size) {
                load_x_tile(next_k, next_buf);
            }

            nv_wmma_accum_k64<M_TILES>(wg4, sg16, &s_x[buf][0][0], rows, h_hlf, l_idx, acc_g);

            if (next_k < hidden_size) {
                nv_load_w64_lane(wg_row, sg_row, next_k, hidden_size, h_hlf, w_a16, s_even, wg4, sg16);
            }

            nv_wmma_accum_k64<M_TILES>(wu4, su16, &s_x[buf][0][0], rows, h_hlf, l_idx, acc_u);

            __syncthreads();
            buf = next_buf;
        }
    }

    // ZERO epilogue LDS, ZERO epilogue barriers! Gate & Up reside in the SAME wave's registers!
    const float gs_g    = nv_global_scale(amax13[amax_pair ? (2u * e) : e], outer_denom);
    const float gs_u    = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], outer_denom);
    const uint32_t col0 = nb * 128u + wave * 16u + h_hlf * 8u;
    if (col0 >= inter_size) return;

    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t m_loc = ms * 16u + l_idx;
        if (m_loc < rows) {
            const float wt = s_wt[m_loc];
            uint16_t* dst  = mid_sorted + static_cast<uint64_t>(s0 + m_loc) * inter_size + col0;
            if (col0 + 8u <= inter_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                uint16_t o[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    o[j] = ink_situ_bf16(acc_g[ms][j] * gs_g, acc_u[ms][j] * gs_u, wt, gate_cap, up_cap);
                }
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                    static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                    static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                    static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < inter_size) {
                        dst[j] = ink_situ_bf16(acc_g[ms][j] * gs_g, acc_u[ms][j] * gs_u, wt, gate_cap, up_cap);
                    }
                }
            }
        }
    }
}

// Prefill `BM = 64` (double-buffered 18 KiB, `M_TILES=2` -> ~76 VGPRs, 0 SPILL!) &
// Single-pass `T=2048` `BM = 128` (single-buffered 18 KiB, `M_TILES=4` -> <= 128 VGPRs, 0 SPILL!):
// `2 M-waves x 4 N-waves` (`BN=64`), BOTH gate & up in same wave -> ZERO epilogue LDS/barriers!
template <uint32_t BM>
__global__ __launch_bounds__(256) void nv_moe_wmma_w13_situ_2x4_kernel(
    const uint16_t* __restrict__ mlp_in,
    const float* __restrict__    expert_wts,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w13,
    const uint8_t* __restrict__  s13,
    const float* __restrict__    amax13,
    uint16_t* __restrict__       mid_sorted,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t topk,
    bool     amax_pair,
    float    outer_denom,
    float    gate_cap,
    float    up_cap) {
    static_assert(BM == 64u || BM == 128u, "BM must be 64 or 128 for 2x4 topology");
    constexpr uint32_t M_PER_WAVE = BM / 2u;
    constexpr uint32_t M_TILES    = M_PER_WAVE / 16u;
    constexpr uint32_t NBUF       = (BM == 64u) ? 2u : 1u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    if (nb * 64u >= inter_size) return;

    alignas(16) __shared__ uint16_t s_x[NBUF][BM][72]; // 18 KiB -> 3 WGs/CU!
    __shared__ uint32_t s_tok[BM];
    __shared__ float    s_wt[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;   // 0..7
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;  // 0..1 (`BM/2` M-rows/wave)
    const uint32_t n_wave = wave & 3u;  // 0..3 (16 N-cols/wave -> BN=64)
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < BM) {
        if (tid < rows) {
            const uint32_t pr = static_cast<uint32_t>(pairs[s0 + tid]);
            s_tok[tid] = pr / topk;
            s_wt[tid]  = expert_wts[pr];
        } else {
            s_tok[tid] = 0u;
            s_wt[tid]  = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t n_abs   = nb * 64u + n_wave * 16u + l_idx;
    const uint32_t n_cl    = (n_abs < inter_size) ? n_abs : (inter_size - 1u);
    const uint32_t nb16    = hidden_size >> 4;
    const uint64_t row_w_b = static_cast<uint64_t>(nb16) * 8ULL;
    const uint64_t rg      = static_cast<uint64_t>(e) * 2ULL * inter_size + n_cl;
    const uint8_t* __restrict__ wg_row = w13 + rg * row_w_b;
    const uint8_t* __restrict__ wu_row = w13 + (rg + inter_size) * row_w_b;
    const uint8_t* __restrict__ sg_row = s13 + rg * nb16;
    const uint8_t* __restrict__ su_row = s13 + (rg + inter_size) * nb16;

    const bool w_a16  = ((reinterpret_cast<uintptr_t>(w13) & 15ULL) == 0ULL) && ((hidden_size & 31u) == 0u);
    const bool s_even = ((reinterpret_cast<uintptr_t>(s13) & 1ULL) == 0ULL) && ((nb16 & 1u) == 0u);
    const bool x_a16  = ((reinterpret_cast<uintptr_t>(mlp_in) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u);

    const uint32_t ld_ck   = (tid & 7u) << 3;
    const uint32_t ld_m0   = tid >> 3;
    const uint32_t m_base  = m_wave * M_PER_WAVE;
    const uint32_t m_slice = (rows > m_base)
                           ? ((rows - m_base < M_PER_WAVE) ? (rows - m_base) : M_PER_WAVE)
                           : 0u;

    auto load_x_tile = [&](uint32_t k0, uint32_t buf) {
        constexpr uint32_t ITERS = BM / 32u;
        #pragma unroll
        for (uint32_t i = 0u; i < ITERS; ++i) {
            const uint32_t m = ld_m0 + i * 32u;
            const bool ok = (m < rows) && (k0 + ld_ck < hidden_size);
            *reinterpret_cast<uint4*>(&s_x[buf][m][ld_ck]) = ok
                ? bf_load8(mlp_in + static_cast<uint64_t>(s_tok[m]) * hidden_size + k0 + ld_ck, x_a16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc_g[M_TILES], acc_u[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_g[ms] = z8;
        acc_u[ms] = z8;
    }

    if (hidden_size > 0u) {
        uint4 wg4{}, wu4{};
        uint16_t sg16 = 0u, su16 = 0u;
        if constexpr (NBUF == 2u) {
            load_x_tile(0u, 0u);
            nv_load_w64_lane(wg_row, sg_row, 0u, hidden_size, h_hlf, w_a16, s_even, wg4, sg16);
            __syncthreads();

            uint32_t buf = 0u;
            for (uint32_t k0 = 0u; k0 < hidden_size; k0 += 64u) {
                const uint32_t next_k   = k0 + 64u;
                const uint32_t next_buf = buf ^ 1u;
                nv_load_w64_lane(wu_row, su_row, k0, hidden_size, h_hlf, w_a16, s_even, wu4, su16);
                if (next_k < hidden_size) {
                    load_x_tile(next_k, next_buf);
                }
                if (m_slice > 0u) {
                    nv_wmma_accum_k64<M_TILES>(wg4, sg16, &s_x[buf][m_base][0], m_slice, h_hlf, l_idx, acc_g);
                }
                if (next_k < hidden_size) {
                    nv_load_w64_lane(wg_row, sg_row, next_k, hidden_size, h_hlf, w_a16, s_even, wg4, sg16);
                }
                if (m_slice > 0u) {
                    nv_wmma_accum_k64<M_TILES>(wu4, su16, &s_x[buf][m_base][0], m_slice, h_hlf, l_idx, acc_u);
                }
                __syncthreads();
                buf = next_buf;
            }
        } else {
            nv_load_w64_lane(wg_row, sg_row, 0u, hidden_size, h_hlf, w_a16, s_even, wg4, sg16);
            for (uint32_t k0 = 0u; k0 < hidden_size; k0 += 64u) {
                load_x_tile(k0, 0u);
                nv_load_w64_lane(wu_row, su_row, k0, hidden_size, h_hlf, w_a16, s_even, wu4, su16);
                __syncthreads();
                if (m_slice > 0u) {
                    nv_wmma_accum_k64<M_TILES>(wg4, sg16, &s_x[0][m_base][0], m_slice, h_hlf, l_idx, acc_g);
                }
                if (k0 + 64u < hidden_size) {
                    nv_load_w64_lane(wg_row, sg_row, k0 + 64u, hidden_size, h_hlf, w_a16, s_even, wg4, sg16);
                }
                if (m_slice > 0u) {
                    nv_wmma_accum_k64<M_TILES>(wu4, su16, &s_x[0][m_base][0], m_slice, h_hlf, l_idx, acc_u);
                }
                __syncthreads();
            }
        }
    }

    if (m_slice == 0u) return;
    const float gs_g    = nv_global_scale(amax13[amax_pair ? (2u * e) : e], outer_denom);
    const float gs_u    = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], outer_denom);
    const uint32_t col0 = nb * 64u + n_wave * 16u + h_hlf * 8u;
    if (col0 >= inter_size) return;

    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t m_loc = m_base + ms * 16u + l_idx;
        if (m_loc < rows) {
            const float wt = s_wt[m_loc];
            uint16_t* dst  = mid_sorted + static_cast<uint64_t>(s0 + m_loc) * inter_size + col0;
            if (col0 + 8u <= inter_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                uint16_t o[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    o[j] = ink_situ_bf16(acc_g[ms][j] * gs_g, acc_u[ms][j] * gs_u, wt, gate_cap, up_cap);
                }
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                    static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                    static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                    static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < inter_size) {
                        dst[j] = ink_situ_bf16(acc_g[ms][j] * gs_g, acc_u[ms][j] * gs_u, wt, gate_cap, up_cap);
                    }
                }
            }
        }
    }
}

template <uint32_t BM>
__global__ __launch_bounds__(256) void nv_moe_wmma_w2_scatter_reg_kernel(
    const uint16_t* __restrict__ mid_sorted,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w2,
    const uint8_t* __restrict__  s2,
    const float* __restrict__    amax2,
    uint16_t* __restrict__       y_pair,
    uint32_t hidden_size,
    uint32_t inter_size,
    float    outer_denom) {
    static_assert(BM == 16u || BM == 32u || BM == 128u, "BM must be 16, 32, or 128 for 1x8 w2 topology");
    constexpr uint32_t M_TILES = BM / 16u;
    constexpr uint32_t NBUF    = (BM == 128u) ? 1u : 2u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    if (nb * 128u >= hidden_size) return;

    alignas(16) __shared__ uint16_t s_m[NBUF][BM][72]; // 4.5 / 9 / 18 / 18 KiB!
    __shared__ uint32_t s_pair[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;   // 0..7 -> BN=128 (16 N-cols/wave!)
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;

    if (tid < BM) {
        s_pair[tid] = (tid < rows) ? static_cast<uint32_t>(pairs[s0 + tid]) : 0u;
    }
    __syncthreads();

    const uint32_t n_abs   = nb * 128u + wave * 16u + l_idx;
    const uint32_t n_cl    = (n_abs < hidden_size) ? n_abs : (hidden_size - 1u);
    const uint32_t nb16    = inter_size >> 4;
    const uint64_t row_w_b = static_cast<uint64_t>(nb16) * 8ULL;
    const uint64_t rn      = static_cast<uint64_t>(e) * hidden_size + n_cl;
    const uint8_t* __restrict__ w2_row = w2 + rn * row_w_b;
    const uint8_t* __restrict__ s2_row = s2 + rn * nb16;

    const bool w_a16  = ((reinterpret_cast<uintptr_t>(w2) & 15ULL) == 0ULL) && ((inter_size & 31u) == 0u);
    const bool s_even = ((reinterpret_cast<uintptr_t>(s2) & 1ULL) == 0ULL) && ((nb16 & 1u) == 0u);
    const bool m_a16  = ((reinterpret_cast<uintptr_t>(mid_sorted) & 15ULL) == 0ULL) && ((inter_size & 7u) == 0u);

    const uint32_t ld_ck = (tid & 7u) << 3;
    const uint32_t ld_m0 = tid >> 3;

    auto load_m_tile = [&](uint32_t k0, uint32_t buf) {
        constexpr uint32_t ITERS = (BM + 31u) / 32u;
        #pragma unroll
        for (uint32_t i = 0u; i < ITERS; ++i) {
            const uint32_t m = ld_m0 + i * 32u;
            if (m < BM) {
                const bool ok = (m < rows) && (k0 + ld_ck < inter_size);
                *reinterpret_cast<uint4*>(&s_m[buf][m][ld_ck]) = ok
                    ? bf_load8(mid_sorted + static_cast<uint64_t>(s0 + m) * inter_size + k0 + ld_ck, m_a16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) acc[ms] = z8;

    if (inter_size > 0u) {
        uint4 w4{}, w4_n{};
        uint16_t s16 = 0u, s16_n = 0u;
        if constexpr (NBUF == 2u) {
            load_m_tile(0u, 0u);
            nv_load_w64_lane(w2_row, s2_row, 0u, inter_size, h_hlf, w_a16, s_even, w4, s16);
            __syncthreads();

            uint32_t buf = 0u;
            for (uint32_t k0 = 0u; k0 < inter_size; k0 += 64u) {
                const uint32_t next_k   = k0 + 64u;
                const uint32_t next_buf = buf ^ 1u;
                if (next_k < inter_size) {
                    load_m_tile(next_k, next_buf);
                    nv_load_w64_lane(w2_row, s2_row, next_k, inter_size, h_hlf, w_a16, s_even, w4_n, s16_n);
                }
                nv_wmma_accum_k64<M_TILES>(w4, s16, &s_m[buf][0][0], rows, h_hlf, l_idx, acc);
                w4  = w4_n;
                s16 = s16_n;
                __syncthreads();
                buf = next_buf;
            }
        } else {
            nv_load_w64_lane(w2_row, s2_row, 0u, inter_size, h_hlf, w_a16, s_even, w4, s16);
            for (uint32_t k0 = 0u; k0 < inter_size; k0 += 64u) {
                load_m_tile(k0, 0u);
                __syncthreads();
                if (k0 + 64u < inter_size) {
                    nv_load_w64_lane(w2_row, s2_row, k0 + 64u, inter_size, h_hlf, w_a16, s_even, w4_n, s16_n);
                }
                nv_wmma_accum_k64<M_TILES>(w4, s16, &s_m[0][0][0], rows, h_hlf, l_idx, acc);
                w4  = w4_n;
                s16 = s16_n;
                __syncthreads();
            }
        }
    }

    const float    gs2  = nv_global_scale(amax2[e], outer_denom);
    const uint32_t col0 = nb * 128u + wave * 16u + h_hlf * 8u;
    if (col0 >= hidden_size) return;

    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t m_loc = ms * 16u + l_idx;
        if (m_loc < rows) {
            uint16_t* dst = y_pair + static_cast<uint64_t>(s_pair[m_loc]) * hidden_size + col0;
            if (col0 + 8u <= hidden_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                uint16_t o[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) o[j] = f2bf_rne(acc[ms][j] * gs2);
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                    static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                    static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                    static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < hidden_size) dst[j] = f2bf_rne(acc[ms][j] * gs2);
                }
            }
        }
    }
}

// Phase 4b: Low-VGPR `2 M-waves x 4 N-waves` (`BM=64, BN=64, M_TILES=2`) double-buffered `w2` scatter!
// Cuts `BM=64` `w2` VGPRs from 233 (1 wave/SIMD) -> ~64 VGPRs (4-5 waves/SIMD, 3 WGs/CU = 24 waves/CU!).
__global__ __launch_bounds__(256) void nv_moe_wmma_w2_scatter_2x4_kernel(
    const uint16_t* __restrict__ mid_sorted,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w2,
    const uint8_t* __restrict__  s2,
    const float* __restrict__    amax2,
    uint16_t* __restrict__       y_pair,
    uint32_t hidden_size,
    uint32_t inter_size,
    float    outer_denom) {
    constexpr uint32_t BM         = 64u;
    constexpr uint32_t M_PER_WAVE = 32u;
    constexpr uint32_t M_TILES    = 2u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    if (nb * 64u >= hidden_size) return;

    alignas(16) __shared__ uint16_t s_m[2][BM][72]; // 18 KiB double-buffered -> 3 WGs/CU!
    __shared__ uint32_t s_pair[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;   // 0..7
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;  // 0..1 (32 M-rows/wave -> M_TILES=2!)
    const uint32_t n_wave = wave & 3u;  // 0..3 (16 N-cols/wave -> BN=64!)
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < BM) {
        s_pair[tid] = (tid < rows) ? static_cast<uint32_t>(pairs[s0 + tid]) : 0u;
    }
    __syncthreads();

    const uint32_t n_abs   = nb * 64u + n_wave * 16u + l_idx;
    const uint32_t n_cl    = (n_abs < hidden_size) ? n_abs : (hidden_size - 1u);
    const uint32_t nb16    = inter_size >> 4;
    const uint64_t row_w_b = static_cast<uint64_t>(nb16) * 8ULL;
    const uint64_t rn      = static_cast<uint64_t>(e) * hidden_size + n_cl;
    const uint8_t* __restrict__ w2_row = w2 + rn * row_w_b;
    const uint8_t* __restrict__ s2_row = s2 + rn * nb16;

    const bool w_a16  = ((reinterpret_cast<uintptr_t>(w2) & 15ULL) == 0ULL) && ((inter_size & 31u) == 0u);
    const bool s_even = ((reinterpret_cast<uintptr_t>(s2) & 1ULL) == 0ULL) && ((nb16 & 1u) == 0u);
    const bool m_a16  = ((reinterpret_cast<uintptr_t>(mid_sorted) & 15ULL) == 0ULL) && ((inter_size & 7u) == 0u);

    const uint32_t ld_ck   = (tid & 7u) << 3;
    const uint32_t ld_m0   = tid >> 3;
    const uint32_t m_base  = m_wave * M_PER_WAVE;
    const uint32_t m_slice = (rows > m_base)
                           ? ((rows - m_base < M_PER_WAVE) ? (rows - m_base) : M_PER_WAVE)
                           : 0u;

    auto load_m_tile = [&](uint32_t k0, uint32_t buf) {
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t m = ld_m0 + i * 32u;
            const bool ok = (m < rows) && (k0 + ld_ck < inter_size);
            *reinterpret_cast<uint4*>(&s_m[buf][m][ld_ck]) = ok
                ? bf_load8(mid_sorted + static_cast<uint64_t>(s0 + m) * inter_size + k0 + ld_ck, m_a16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc[M_TILES] = {z8, z8};

    if (inter_size > 0u) {
        uint4 w4{}, w4_n{};
        uint16_t s16 = 0u, s16_n = 0u;
        load_m_tile(0u, 0u);
        nv_load_w64_lane(w2_row, s2_row, 0u, inter_size, h_hlf, w_a16, s_even, w4, s16);
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t k0 = 0u; k0 < inter_size; k0 += 64u) {
            const uint32_t next_k   = k0 + 64u;
            const uint32_t next_buf = buf ^ 1u;
            if (next_k < inter_size) {
                load_m_tile(next_k, next_buf);
                nv_load_w64_lane(w2_row, s2_row, next_k, inter_size, h_hlf, w_a16, s_even, w4_n, s16_n);
            }
            if (m_slice > 0u) {
                nv_wmma_accum_k64<M_TILES>(w4, s16, &s_m[buf][m_base][0], m_slice, h_hlf, l_idx, acc);
            }
            w4  = w4_n;
            s16 = s16_n;
            __syncthreads();
            buf = next_buf;
        }
    }

    if (m_slice == 0u) return;
    const float    gs2  = nv_global_scale(amax2[e], outer_denom);
    const uint32_t col0 = nb * 64u + n_wave * 16u + h_hlf * 8u;
    if (col0 >= hidden_size) return;

    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t m_loc = m_base + ms * 16u + l_idx;
        if (m_loc < rows) {
            uint16_t* dst = y_pair + static_cast<uint64_t>(s_pair[m_loc]) * hidden_size + col0;
            if (col0 + 8u <= hidden_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                uint16_t o[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) o[j] = f2bf_rne(acc[ms][j] * gs2);
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                    static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                    static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                    static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < hidden_size) dst[j] = f2bf_rne(acc[ms][j] * gs2);
                }
            }
        }
    }
}

// ============================================================================
// 6b. Phase 3 Opt-In Grouped `gfx1201` FP8 WMMA NVFP4 MoE Prefill (`use_wmma_fp8=true`)
//     `v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` + `v_perm_b32` E2M1 -> E4M3FN pack!
// ============================================================================
__global__ __launch_bounds__(256) void nv_moe_wmma_w13_situ_fp8_kernel(
    const uint16_t* __restrict__ mlp_in,
    const float* __restrict__    expert_wts,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w13,
    const uint8_t* __restrict__  s13,
    const float* __restrict__    amax13,
    uint16_t* __restrict__       mid_sorted,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t topk,
    bool     amax_pair,
    float    outer_denom,
    float    gate_cap,
    float    up_cap) {
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    if (nb * 64u >= inter_size) return;

    alignas(16) __shared__ uint2 s_xf8[64][4]; // 2 KiB
    __shared__ float    s_xsc[64][2];          // 512 B
    __shared__ float    s_wsc_g[4][2][16];     // 512 B
    __shared__ float    s_wsc_u[4][2][16];     // 512 B
    __shared__ uint32_t s_tok[64];
    __shared__ float    s_wt[64];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < 64u) {
        if (tid < rows) {
            const uint32_t pr = static_cast<uint32_t>(pairs[s0 + tid]);
            s_tok[tid] = pr / topk;
            s_wt[tid]  = expert_wts[pr];
        } else {
            s_tok[tid] = 0u;
            s_wt[tid]  = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t n_row   = nb * 64u + n_wave * 16u + l_idx;
    const uint32_t n_cl    = (n_row < inter_size) ? n_row : (inter_size - 1u);
    const uint32_t nb16    = hidden_size >> 4;
    const uint64_t row_w_b = static_cast<uint64_t>(nb16) * 8ULL;
    const uint64_t rg      = static_cast<uint64_t>(e) * 2ULL * inter_size + n_cl;
    const uint8_t* __restrict__ wg_row = w13 + rg * row_w_b;
    const uint8_t* __restrict__ wu_row = w13 + (rg + inter_size) * row_w_b;
    const uint8_t* __restrict__ sg_row = s13 + rg * nb16;
    const uint8_t* __restrict__ su_row = s13 + (rg + inter_size) * nb16;

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 ag[2] = {z8, z8};
    v8f32 au[2] = {z8, z8};

    const uint32_t ld_m   = tid >> 2;
    const uint32_t ld_sub = tid & 3u;
    const uint32_t ld_ks  = ld_sub >> 1;
    const uint32_t ld_ck  = ld_sub << 3;
    const bool     ld_ok  = (ld_m < rows);
    const uint64_t ld_off = ld_ok ? (static_cast<uint64_t>(s_tok[ld_m]) * hidden_size + ld_ck) : 0ULL;
    const bool     x_a16  = ((reinterpret_cast<uintptr_t>(mlp_in) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u);
    const bool     w_a4   = ((reinterpret_cast<uintptr_t>(w13) & 3ULL) == 0ULL);
    const bool     m_act  = (m_wave * 32u < rows);

    for (uint32_t k0 = 0u; k0 < hidden_size; k0 += 32u) {
        float4 xa, xb;
        if (ld_ok) {
            bf_unpack8_f4(bf_load8(mlp_in + ld_off + k0, x_a16), xa, xb);
        } else {
            xa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            xb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float am = fmaxf(fmaxf(fabsf(xa.x), fabsf(xa.y)), fmaxf(fabsf(xa.z), fabsf(xa.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(xb.x), fabsf(xb.y)), fmaxf(fabsf(xb.z), fabsf(xb.w))));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        const float x_sc   = am * (1.0f / 448.0f);
        const float inv_sc = (am > 0.0f) ? (448.0f / am) : 0.0f;
        const uint32_t q0 = fp8_e4m3_encode_rne_dev(xa.x * inv_sc)
                          | (fp8_e4m3_encode_rne_dev(xa.y * inv_sc) << 8)
                          | (fp8_e4m3_encode_rne_dev(xa.z * inv_sc) << 16)
                          | (fp8_e4m3_encode_rne_dev(xa.w * inv_sc) << 24);
        const uint32_t q1 = fp8_e4m3_encode_rne_dev(xb.x * inv_sc)
                          | (fp8_e4m3_encode_rne_dev(xb.y * inv_sc) << 8)
                          | (fp8_e4m3_encode_rne_dev(xb.z * inv_sc) << 16)
                          | (fp8_e4m3_encode_rne_dev(xb.w * inv_sc) << 24);
        s_xf8[ld_m][ld_sub] = make_uint2(q0, q1);
        if ((ld_sub & 1u) == 0u) s_xsc[ld_m][ld_ks] = x_sc;

        const uint32_t u0 = k0 >> 4;
        if (m_wave == 0u && h_hlf == 0u) {
            s_wsc_g[n_wave][0][l_idx] = nv_fp8_e4m3_to_f32_perm(sg_row[u0]);
            s_wsc_g[n_wave][1][l_idx] = nv_fp8_e4m3_to_f32_perm(sg_row[u0 + 1u]);
            s_wsc_u[n_wave][0][l_idx] = nv_fp8_e4m3_to_f32_perm(su_row[u0]);
            s_wsc_u[n_wave][1][l_idx] = nv_fp8_e4m3_to_f32_perm(su_row[u0 + 1u]);
        }
        __syncthreads();

        if (m_act) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t u     = u0 + ks;
                const uint64_t w_off = static_cast<uint64_t>(u) * 8ULL + static_cast<uint64_t>(h_hlf) * 4ULL;
                const uint32_t wg_u  = w_a4 ? *reinterpret_cast<const uint32_t*>(wg_row + w_off)
                                            : (static_cast<uint32_t>(wg_row[w_off])
                                               | (static_cast<uint32_t>(wg_row[w_off + 1u]) << 8)
                                               | (static_cast<uint32_t>(wg_row[w_off + 2u]) << 16)
                                               | (static_cast<uint32_t>(wg_row[w_off + 3u]) << 24));
                const uint32_t wu_u  = w_a4 ? *reinterpret_cast<const uint32_t*>(wu_row + w_off)
                                            : (static_cast<uint32_t>(wu_row[w_off])
                                               | (static_cast<uint32_t>(wu_row[w_off + 1u]) << 8)
                                               | (static_cast<uint32_t>(wu_row[w_off + 2u]) << 16)
                                               | (static_cast<uint32_t>(wu_row[w_off + 3u]) << 24));
                const v2i32 wg_f = nv_decode8_to_v2i32_fp8(wg_u);
                const v2i32 wu_f = nv_decode8_to_v2i32_fp8(wu_u);

                float ws_g[8], ws_u[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    ws_g[j] = s_wsc_g[n_wave][ks][h_hlf * 8u + j];
                    ws_u[j] = s_wsc_u[n_wave][ks][h_hlf * 8u + j];
                }

                #pragma unroll
                for (uint32_t ms = 0u; ms < 2u; ++ms) {
                    const uint32_t m_loc = m_wave * 32u + ms * 16u + l_idx;
                    const v2i32 xf  = u2_to_v2i32(s_xf8[m_loc][ks * 2u + h_hlf]);
                    const float xsc = s_xsc[m_loc][ks];
                    const v8f32 dg  = wmma_fp8_16x16x16(wg_f, xf, z8);
                    const v8f32 du  = wmma_fp8_16x16x16(wu_f, xf, z8);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        ag[ms][j] = fmaf(dg[j], ws_g[j] * xsc, ag[ms][j]);
                        au[ms][j] = fmaf(du[j], ws_u[j] * xsc, au[ms][j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!m_act) return;

    const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], outer_denom);
    const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], outer_denom);
    const uint32_t col0 = nb * 64u + n_wave * 16u + h_hlf * 8u;
    if (col0 >= inter_size) return;

    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t m_loc = m_wave * 32u + ms * 16u + l_idx;
        if (m_loc < rows) {
            const float wt = s_wt[m_loc];
            uint16_t* dst = mid_sorted + static_cast<uint64_t>(s0 + m_loc) * inter_size + col0;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (col0 + j < inter_size) {
                    dst[j] = ink_situ_bf16(ag[ms][j] * gs_g, au[ms][j] * gs_u, wt, gate_cap, up_cap);
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void nv_moe_wmma_w2_scatter_fp8_kernel(
    const uint16_t* __restrict__ mid_sorted,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w2,
    const uint8_t* __restrict__  s2,
    const float* __restrict__    amax2,
    uint16_t* __restrict__       y_pair,
    uint32_t hidden_size,
    uint32_t inter_size,
    float    outer_denom) {
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    if (nb * 64u >= hidden_size) return;

    alignas(16) __shared__ uint2 s_mf8[64][4];
    __shared__ float    s_msc[64][2];
    __shared__ float    s_wsc[4][2][16];
    __shared__ uint32_t s_pair[64];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < 64u) {
        s_pair[tid] = (tid < rows) ? static_cast<uint32_t>(pairs[s0 + tid]) : 0u;
    }
    __syncthreads();

    const uint32_t n_row   = nb * 64u + n_wave * 16u + l_idx;
    const uint32_t n_cl    = (n_row < hidden_size) ? n_row : (hidden_size - 1u);
    const uint32_t nb16    = inter_size >> 4;
    const uint64_t row_w_b = static_cast<uint64_t>(nb16) * 8ULL;
    const uint64_t rn      = static_cast<uint64_t>(e) * hidden_size + n_cl;
    const uint8_t* __restrict__ w2_row = w2 + rn * row_w_b;
    const uint8_t* __restrict__ s2_row = s2 + rn * nb16;

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc[2] = {z8, z8};

    const uint32_t ld_m   = tid >> 2;
    const uint32_t ld_sub = tid & 3u;
    const uint32_t ld_ks  = ld_sub >> 1;
    const uint32_t ld_ck  = ld_sub << 3;
    const bool     ld_ok  = (ld_m < rows);
    const uint64_t ld_off = ld_ok ? (static_cast<uint64_t>(s0 + ld_m) * inter_size + ld_ck) : 0ULL;
    const bool     m_a16  = ((reinterpret_cast<uintptr_t>(mid_sorted) & 15ULL) == 0ULL) && ((inter_size & 7u) == 0u);
    const bool     w_a4   = ((reinterpret_cast<uintptr_t>(w2) & 3ULL) == 0ULL);
    const bool     m_act  = (m_wave * 32u < rows);

    for (uint32_t k0 = 0u; k0 < inter_size; k0 += 32u) {
        float4 ma, mb;
        if (ld_ok) {
            bf_unpack8_f4(bf_load8(mid_sorted + ld_off + k0, m_a16), ma, mb);
        } else {
            ma = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            mb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float am = fmaxf(fmaxf(fabsf(ma.x), fabsf(ma.y)), fmaxf(fabsf(ma.z), fabsf(ma.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(mb.x), fabsf(mb.y)), fmaxf(fabsf(mb.z), fabsf(mb.w))));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        const float m_sc   = am * (1.0f / 448.0f);
        const float inv_sc = (am > 0.0f) ? (448.0f / am) : 0.0f;
        const uint32_t q0 = fp8_e4m3_encode_rne_dev(ma.x * inv_sc)
                          | (fp8_e4m3_encode_rne_dev(ma.y * inv_sc) << 8)
                          | (fp8_e4m3_encode_rne_dev(ma.z * inv_sc) << 16)
                          | (fp8_e4m3_encode_rne_dev(ma.w * inv_sc) << 24);
        const uint32_t q1 = fp8_e4m3_encode_rne_dev(mb.x * inv_sc)
                          | (fp8_e4m3_encode_rne_dev(mb.y * inv_sc) << 8)
                          | (fp8_e4m3_encode_rne_dev(mb.z * inv_sc) << 16)
                          | (fp8_e4m3_encode_rne_dev(mb.w * inv_sc) << 24);
        s_mf8[ld_m][ld_sub] = make_uint2(q0, q1);
        if ((ld_sub & 1u) == 0u) s_msc[ld_m][ld_ks] = m_sc;

        const uint32_t u0 = k0 >> 4;
        if (m_wave == 0u && h_hlf == 0u) {
            s_wsc[n_wave][0][l_idx] = nv_fp8_e4m3_to_f32_perm(s2_row[u0]);
            s_wsc[n_wave][1][l_idx] = nv_fp8_e4m3_to_f32_perm(s2_row[u0 + 1u]);
        }
        __syncthreads();

        if (m_act) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t u     = u0 + ks;
                const uint64_t w_off = static_cast<uint64_t>(u) * 8ULL + static_cast<uint64_t>(h_hlf) * 4ULL;
                const uint32_t w2_u  = w_a4 ? *reinterpret_cast<const uint32_t*>(w2_row + w_off)
                                            : (static_cast<uint32_t>(w2_row[w_off])
                                               | (static_cast<uint32_t>(w2_row[w_off + 1u]) << 8)
                                               | (static_cast<uint32_t>(w2_row[w_off + 2u]) << 16)
                                               | (static_cast<uint32_t>(w2_row[w_off + 3u]) << 24));
                const v2i32 w2_f = nv_decode8_to_v2i32_fp8(w2_u);

                float ws[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) ws[j] = s_wsc[n_wave][ks][h_hlf * 8u + j];

                #pragma unroll
                for (uint32_t ms = 0u; ms < 2u; ++ms) {
                    const uint32_t m_loc = m_wave * 32u + ms * 16u + l_idx;
                    const v2i32 mf  = u2_to_v2i32(s_mf8[m_loc][ks * 2u + h_hlf]);
                    const float msc = s_msc[m_loc][ks];
                    const v8f32 d   = wmma_fp8_16x16x16(w2_f, mf, z8);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc[ms][j] = fmaf(d[j], ws[j] * msc, acc[ms][j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!m_act) return;

    const float gs2 = nv_global_scale(amax2[e], outer_denom);
    const uint32_t col0 = nb * 64u + n_wave * 16u + h_hlf * 8u;
    if (col0 >= hidden_size) return;

    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t m_loc = m_wave * 32u + ms * 16u + l_idx;
        if (m_loc < rows) {
            uint16_t* dst = y_pair + static_cast<uint64_t>(s_pair[m_loc]) * hidden_size + col0;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (col0 + j < hidden_size) dst[j] = f2bf_rne(acc[ms][j] * gs2);
            }
        }
    }
}

// ============================================================================
// 7. Legacy Phase 2 Prefill NVFP4 MoE Helpers (Retained for `MAGNETO_MOE_FORCE_BLASLT=1`)
// ============================================================================
__global__ void nv_moe_dequant_expert_unscaled_kernel(const uint8_t* w_nv,
                                                      const uint8_t* s_e4m3,
                                                      uint32_t expert_id,
                                                      uint32_t nrows_per_expert,
                                                      uint32_t cols,
                                                      uint16_t* out_bf16) {
    const uint32_t nb16    = cols >> 4;
    const uint64_t total_b = static_cast<uint64_t>(nrows_per_expert) * nb16;
    const uint64_t blk_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk_idx >= total_b) return;

    const uint32_t row = static_cast<uint32_t>(blk_idx / nb16);
    const uint32_t u   = static_cast<uint32_t>(blk_idx - static_cast<uint64_t>(row) * nb16);
    const uint64_t gr  = static_cast<uint64_t>(expert_id) * nrows_per_expert + row;
    const uint8_t* wp  = w_nv   + (gr * nb16 + u) * 8ULL;
    const float    sc  = nv_fp8_e4m3_to_f32_perm(s_e4m3[gr * nb16 + u]);
    const uint2    wv  = load_u2_bytes(wp, (reinterpret_cast<uintptr_t>(wp) & 7ULL) == 0ULL);

    uint16_t* dst = out_bf16 + static_cast<uint64_t>(row) * cols + static_cast<uint64_t>(u) * 16ULL;
    const uint4 q0 = nv_decode8_to_u4_bf16(wv.x, sc);
    const uint4 q1 = nv_decode8_to_u4_bf16(wv.y, sc);
    if ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
        reinterpret_cast<uint4*>(dst)[0] = q0;
        reinterpret_cast<uint4*>(dst)[1] = q1;
    } else {
        auto st4 = [](uint16_t* p, uint4 q) {
            p[0] = static_cast<uint16_t>(q.x); p[1] = static_cast<uint16_t>(q.x >> 16);
            p[2] = static_cast<uint16_t>(q.y); p[3] = static_cast<uint16_t>(q.y >> 16);
            p[4] = static_cast<uint16_t>(q.z); p[5] = static_cast<uint16_t>(q.z >> 16);
            p[6] = static_cast<uint16_t>(q.w); p[7] = static_cast<uint16_t>(q.w >> 16);
        };
        st4(dst, q0);
        st4(dst + 8u, q1);
    }
}

__global__ void nv_moe_prefill_situ_kernel(const float* gu_f32,
                                           const float* wts_sorted,
                                           const float* amax13,
                                           bool amax_pair,
                                           float outer_denom,
                                           uint32_t expert_id,
                                           uint32_t cnt,
                                           uint32_t inter_size,
                                           float gate_cap,
                                           float up_cap,
                                           uint16_t* mid_out) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(cnt) * inter_size;
    if (idx >= total) return;

    const uint32_t row = static_cast<uint32_t>(idx / inter_size);
    const uint32_t col = static_cast<uint32_t>(idx - static_cast<uint64_t>(row) * inter_size);
    const float gs_g   = nv_global_scale(amax13[amax_pair ? (2u * expert_id) : expert_id], outer_denom);
    const float gs_u   = nv_global_scale(amax13[amax_pair ? (2u * expert_id + 1u) : expert_id], outer_denom);

    const uint64_t base = static_cast<uint64_t>(row) * (2ULL * inter_size);
    const float g_val   = gu_f32[base + col] * gs_g;
    const float u_val   = gu_f32[base + inter_size + col] * gs_u;
    mid_out[idx]        = ink_situ_bf16(g_val, u_val, wts_sorted[row], gate_cap, up_cap);
}

__global__ void nv_moe_prefill_scatter_y_kernel(const float*   y_f32,
                                                const int32_t* pairs,
                                                const float*   amax2,
                                                float outer_denom,
                                                uint32_t expert_id,
                                                uint32_t cnt,
                                                uint32_t hidden_size,
                                                uint16_t* y_pair) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(cnt) * hidden_size;
    if (idx >= total) return;

    const uint32_t row = static_cast<uint32_t>(idx / hidden_size);
    const uint32_t col = static_cast<uint32_t>(idx - static_cast<uint64_t>(row) * hidden_size);
    const float    gs2 = nv_global_scale(amax2[expert_id], outer_denom);
    const uint64_t pr  = static_cast<uint64_t>(pairs[row]);
    y_pair[pr * hidden_size + col] = f2bf_rne(y_f32[idx] * gs2);
}

} // namespace

// ============================================================================
// 8. Host-Callable Launcher Wrappers
// ============================================================================
void launch_moe_build_union(void* stream, const void* expert_ids, void* union_buf, void* d_u_count,
                            uint32_t num_rows, uint32_t num_experts, uint32_t topk) {
    hipLaunchKernelGGL(moe_build_union_kernel, dim3(1u, 1u, 1u), dim3(128u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const int32_t*>(expert_ids),
                       static_cast<uint8_t*>(union_buf),
                       static_cast<uint32_t*>(d_u_count),
                       num_rows, num_experts, topk);
}

void launch_moe_group_pairs(void* stream, const void* expert_ids,
                            void* pairs_out, void* inv_perm_out, void* off_out,
                            uint32_t num_rows, uint32_t num_experts, uint32_t topk) {
    hipLaunchKernelGGL(moe_group_pairs_tiles_kernel, dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const int32_t*>(expert_ids),
                       static_cast<int32_t*>(pairs_out),
                       static_cast<int32_t*>(inv_perm_out),
                       static_cast<int32_t*>(off_out),
                       nullptr, nullptr,
                       num_rows, num_experts, topk, 0u, 0u);
}

void launch_moe_group_pairs_tiles(void* stream, const void* expert_ids,
                                  void* pairs_out, void* off_out,
                                  void* tile_map_out, void* d_num_tiles_out,
                                  uint32_t num_rows, uint32_t num_experts, uint32_t topk,
                                  uint32_t bm, uint32_t max_tiles) {
    hipLaunchKernelGGL(moe_group_pairs_tiles_kernel, dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const int32_t*>(expert_ids),
                       static_cast<int32_t*>(pairs_out),
                       nullptr,
                       static_cast<int32_t*>(off_out),
                       static_cast<uint2*>(tile_map_out),
                       static_cast<uint32_t*>(d_num_tiles_out),
                       num_rows, num_experts, topk, bm, max_tiles);
}

void launch_moe_gather_x_wts(void* stream, const void* mlp_in, const void* expert_wts,
                             const void* pairs, void* x_sorted, void* wts_sorted,
                             uint32_t total_pairs, uint32_t hidden_size, uint32_t topk) {
    if (total_pairs == 0u) return;
    hipLaunchKernelGGL(moe_gather_x_wts_kernel, dim3(total_pairs, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint16_t*>(mlp_in),
                       static_cast<const float*>(expert_wts),
                       static_cast<const int32_t*>(pairs),
                       static_cast<uint16_t*>(x_sorted),
                       static_cast<float*>(wts_sorted),
                       total_pairs, hidden_size, topk);
}

void launch_moe_gather_tail(void* stream, const void* y_pair, const void* expert_ids,
                            void* out_moe, const void* sconv_w, void* conv_ring,
                            const void* attn_out, void* blocks, void* partial,
                            const void* step_params, const MoeSimtParams& p) {
    const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(p.hidden_size, 64u), 1u, 64u);
    hipLaunchKernelGGL(moe_gather_tail_kernel, dim3(gx, 1u, 1u), dim3(64u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint16_t*>(y_pair),
                       static_cast<const int32_t*>(expert_ids),
                       static_cast<uint16_t*>(out_moe),
                       static_cast<const uint16_t*>(sconv_w),
                       static_cast<uint16_t*>(conv_ring),
                       static_cast<const uint16_t*>(attn_out),
                       static_cast<uint16_t*>(blocks),
                       static_cast<uint16_t*>(partial),
                       static_cast<const StepParams*>(step_params),
                       p);
}

void launch_moe_combine_prefill(void* stream, const void* y_pair, const void* expert_ids,
                                void* out_moe, uint32_t num_rows, uint32_t hidden_size,
                                uint32_t num_experts, uint32_t topk) {
    const uint64_t total = static_cast<uint64_t>(num_rows) * hidden_size;
    if (total == 0ULL) return;
    auto hs = static_cast<hipStream_t>(stream);
    const bool vec8_ok = ((hidden_size & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(y_pair) & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(out_moe) & 15ULL) == 0ULL);
    if (vec8_ok) {
        const uint64_t total_u4 = static_cast<uint64_t>(num_rows) * (hidden_size >> 3);
        const uint32_t gx = avoid_2048_wave_stall(static_cast<uint32_t>((total_u4 + 255ULL) / 256ULL), 1u, 256u);
        hipLaunchKernelGGL(moe_combine_prefill_vec8_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(y_pair),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<uint16_t*>(out_moe),
                           num_rows, hidden_size, num_experts, topk);
    } else {
        const uint32_t gx = avoid_2048_wave_stall(static_cast<uint32_t>((total + 255ULL) / 256ULL), 1u, 256u);
        hipLaunchKernelGGL(moe_combine_prefill_scalar_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(y_pair),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<uint16_t*>(out_moe),
                           num_rows, hidden_size, num_experts, topk);
    }
}

void launch_nv_moe_w13_r1(void* stream, const void* x, const void* expert_ids, const void* expert_wts,
                          const void* w13, const void* s13, const void* amax13,
                          void* mid_out, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.inter_size, 16u);
    const uint32_t gx = avoid_2048_wave_stall(p.topk, gy, 128u);
    const bool fast_aligned = ((p.hidden_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u) &&
                              ((reinterpret_cast<uintptr_t>(s13) & 1ULL) == 0ULL);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((nv_moe_w13_situ_r1_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<const float*>(amax13),
                           static_cast<uint16_t*>(mid_out), p);
    } else {
        hipLaunchKernelGGL((nv_moe_w13_situ_r1_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<const float*>(amax13),
                           static_cast<uint16_t*>(mid_out), p);
    }
}

void launch_nv_moe_w2_r1(void* stream, const void* mid_in, const void* expert_ids,
                         const void* w2, const void* s2, const void* amax2,
                         void* y_pair, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.hidden_size, 16u);
    const uint32_t gx = avoid_2048_wave_stall(p.topk, gy, 128u);
    const bool fast_aligned = ((p.inter_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u) &&
                              ((reinterpret_cast<uintptr_t>(s2) & 1ULL) == 0ULL);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((nv_moe_w2_r1_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<const float*>(amax2),
                           static_cast<uint16_t*>(y_pair), p);
    } else {
        hipLaunchKernelGGL((nv_moe_w2_r1_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<const float*>(amax2),
                           static_cast<uint16_t*>(y_pair), p);
    }
}

void launch_nv_moe_w13_union(void* stream, const void* x, const void* expert_wts,
                             const void* union_buf, const void* d_u_count,
                             const void* w13, const void* s13, const void* amax13,
                             void* mid_out, uint32_t u_max, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.inter_size, 16u);
    const uint32_t gx = avoid_2048_wave_stall(u_max, gy, 128u);
    const bool fast_aligned = ((p.hidden_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u) &&
                              ((reinterpret_cast<uintptr_t>(s13) & 1ULL) == 0ULL);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((nv_moe_w13_situ_union_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<const float*>(amax13),
                           static_cast<uint16_t*>(mid_out),
                           p);
    } else {
        hipLaunchKernelGGL((nv_moe_w13_situ_union_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<const float*>(amax13),
                           static_cast<uint16_t*>(mid_out),
                           p);
    }
}

void launch_nv_moe_w2_union(void* stream, const void* mid_in,
                            const void* union_buf, const void* d_u_count,
                            const void* w2, const void* s2, const void* amax2,
                            void* y_pair, uint32_t u_max, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.hidden_size, 16u);
    const uint32_t gx = avoid_2048_wave_stall(u_max, gy, 128u);
    const bool fast_aligned = ((p.inter_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u) &&
                              ((reinterpret_cast<uintptr_t>(s2) & 1ULL) == 0ULL);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((nv_moe_w2_union_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<const float*>(amax2),
                           static_cast<uint16_t*>(y_pair),
                           p);
    } else {
        hipLaunchKernelGGL((nv_moe_w2_union_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<const float*>(amax2),
                           static_cast<uint16_t*>(y_pair),
                           p);
    }
}

void launch_nv_moe_wmma_w13_situ(void* stream,
                                 const void* mlp_in, const void* expert_wts,
                                 const void* pairs, const void* tile_map, const void* d_num_tiles,
                                 const void* w13, const void* s13, const void* amax13,
                                 void* mid_sorted,
                                 uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                 uint32_t topk, bool amax_pair, float outer_denom,
                                 float gate_cap, float up_cap, bool use_fp8_wmma,
                                 uint32_t bm) {
    if (max_tiles == 0u || inter_size == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    if (use_fp8_wmma) {
        const uint32_t nb_cnt = ceil_div_u32(inter_size, 64u);
        const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, 256u);
        hipLaunchKernelGGL(nv_moe_wmma_w13_situ_fp8_kernel, dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mlp_in),
                           static_cast<const float*>(expert_wts),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<const float*>(amax13),
                           static_cast<uint16_t*>(mid_sorted),
                           hidden_size, inter_size, topk, amax_pair, outer_denom, gate_cap, up_cap);
        return;
    }
    if (bm == 128u || bm == 64u) {
        const uint32_t nb_cnt = ceil_div_u32(inter_size, 64u);
        const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, 256u);
        if (bm == 128u) {
            hipLaunchKernelGGL((nv_moe_wmma_w13_situ_2x4_kernel<128u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                               static_cast<const uint16_t*>(mlp_in),
                               static_cast<const float*>(expert_wts),
                               static_cast<const int32_t*>(pairs),
                               static_cast<const uint2*>(tile_map),
                               static_cast<const uint32_t*>(d_num_tiles),
                               static_cast<const uint8_t*>(w13),
                               static_cast<const uint8_t*>(s13),
                               static_cast<const float*>(amax13),
                               static_cast<uint16_t*>(mid_sorted),
                               hidden_size, inter_size, topk, amax_pair, outer_denom, gate_cap, up_cap);
        } else {
            hipLaunchKernelGGL((nv_moe_wmma_w13_situ_2x4_kernel<64u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                               static_cast<const uint16_t*>(mlp_in),
                               static_cast<const float*>(expert_wts),
                               static_cast<const int32_t*>(pairs),
                               static_cast<const uint2*>(tile_map),
                               static_cast<const uint32_t*>(d_num_tiles),
                               static_cast<const uint8_t*>(w13),
                               static_cast<const uint8_t*>(s13),
                               static_cast<const float*>(amax13),
                               static_cast<uint16_t*>(mid_sorted),
                               hidden_size, inter_size, topk, amax_pair, outer_denom, gate_cap, up_cap);
        }
        return;
    }
    const uint32_t nb_cnt = ceil_div_u32(inter_size, 128u);
    const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, 256u);
    if (bm == 16u) {
        hipLaunchKernelGGL((nv_moe_wmma_w13_situ_reg_kernel<16u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mlp_in),
                           static_cast<const float*>(expert_wts),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<const float*>(amax13),
                           static_cast<uint16_t*>(mid_sorted),
                           hidden_size, inter_size, topk, amax_pair, outer_denom, gate_cap, up_cap);
    } else {
        hipLaunchKernelGGL((nv_moe_wmma_w13_situ_reg_kernel<32u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mlp_in),
                           static_cast<const float*>(expert_wts),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<const float*>(amax13),
                           static_cast<uint16_t*>(mid_sorted),
                           hidden_size, inter_size, topk, amax_pair, outer_denom, gate_cap, up_cap);
    }
}

void launch_nv_moe_wmma_w2_scatter(void* stream,
                                   const void* mid_sorted, const void* pairs,
                                   const void* tile_map, const void* d_num_tiles,
                                   const void* w2, const void* s2, const void* amax2,
                                   void* y_pair,
                                   uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                   float outer_denom, bool use_fp8_wmma,
                                   uint32_t bm) {
    if (max_tiles == 0u || hidden_size == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    if (use_fp8_wmma) {
        const uint32_t nb_cnt = ceil_div_u32(hidden_size, 64u);
        const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, 256u);
        hipLaunchKernelGGL(nv_moe_wmma_w2_scatter_fp8_kernel, dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_sorted),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<const float*>(amax2),
                           static_cast<uint16_t*>(y_pair),
                           hidden_size, inter_size, outer_denom);
        return;
    }
    const uint32_t nb_cnt = ceil_div_u32(hidden_size, 128u);
    const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, 256u);
    if (bm == 16u) {
        hipLaunchKernelGGL((nv_moe_wmma_w2_scatter_reg_kernel<16u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_sorted),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<const float*>(amax2),
                           static_cast<uint16_t*>(y_pair),
                           hidden_size, inter_size, outer_denom);
    } else if (bm == 32u) {
        hipLaunchKernelGGL((nv_moe_wmma_w2_scatter_reg_kernel<32u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_sorted),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<const float*>(amax2),
                           static_cast<uint16_t*>(y_pair),
                           hidden_size, inter_size, outer_denom);
    } else if (bm == 128u) {
        hipLaunchKernelGGL((nv_moe_wmma_w2_scatter_reg_kernel<128u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_sorted),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<const float*>(amax2),
                           static_cast<uint16_t*>(y_pair),
                           hidden_size, inter_size, outer_denom);
    } else {
        const uint32_t nb_cnt64 = ceil_div_u32(hidden_size, 64u);
        const uint32_t gx64     = avoid_2048_wave_stall(nb_cnt64, max_tiles, 256u);
        hipLaunchKernelGGL(nv_moe_wmma_w2_scatter_2x4_kernel, dim3(gx64, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_sorted),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<const float*>(amax2),
                           static_cast<uint16_t*>(y_pair),
                           hidden_size, inter_size, outer_denom);
    }
}

void launch_nv_moe_dequant_expert_unscaled(void* stream, const void* w_nv, const void* s_e4m3,
                                           uint32_t expert_id, uint32_t nrows_per_expert, uint32_t cols,
                                           void* out_bf16) {
    const uint64_t total_b = static_cast<uint64_t>(nrows_per_expert) * (cols >> 4);
    if (total_b == 0ULL) return;
    const uint32_t gx = static_cast<uint32_t>((total_b + 255ULL) / 256ULL);
    hipLaunchKernelGGL(nv_moe_dequant_expert_unscaled_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(w_nv),
                       static_cast<const uint8_t*>(s_e4m3),
                       expert_id, nrows_per_expert, cols,
                       static_cast<uint16_t*>(out_bf16));
}

void launch_nv_moe_prefill_situ(void* stream, const void* gu_f32, const void* wts_sorted,
                                const void* amax13, bool amax_pair, float outer_denom,
                                uint32_t expert_id, uint32_t cnt, uint32_t inter_size,
                                float gate_cap, float up_cap, void* mid_out) {
    const uint64_t total = static_cast<uint64_t>(cnt) * inter_size;
    if (total == 0ULL) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255ULL) / 256ULL);
    hipLaunchKernelGGL(nv_moe_prefill_situ_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const float*>(gu_f32),
                       static_cast<const float*>(wts_sorted),
                       static_cast<const float*>(amax13),
                       amax_pair, outer_denom, expert_id, cnt, inter_size, gate_cap, up_cap,
                       static_cast<uint16_t*>(mid_out));
}

void launch_nv_moe_prefill_scatter_y(void* stream, const void* y_f32, const void* pairs,
                                     const void* amax2, float outer_denom,
                                     uint32_t expert_id, uint32_t cnt, uint32_t hidden_size,
                                     void* y_pair) {
    const uint64_t total = static_cast<uint64_t>(cnt) * hidden_size;
    if (total == 0ULL) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255ULL) / 256ULL);
    hipLaunchKernelGGL(nv_moe_prefill_scatter_y_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const float*>(y_f32),
                       static_cast<const int32_t*>(pairs),
                       static_cast<const float*>(amax2),
                       outer_denom, expert_id, cnt, hidden_size,
                       static_cast<uint16_t*>(y_pair));
}

} // namespace kernels
} // namespace magneto
