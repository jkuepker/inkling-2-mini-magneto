// kernels/moe_mxfp8.hip — IEEE-Strict (`-fno-fast-math -ffp-contract=off`) Wave32 MXFP8 MoE Kernels
// (E4M3FN x UE8M0 1x32 scales, anti-FTZ s==0 handling, s==255 & 0x7F/0xFF NaN guards)
// + Phase 3c High-Throughput Coalesced `gfx1201` BF16 WMMA MoE Prefill (Split-Gate/Up w13, BN=128 w2)
// + Phase 3c Zero-Spill Templated Union (`R=2..16`) & Zero-LDS L1-Direct Decode (`R=1`)
// targeting AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, wave32).

#include "common.cuh"

namespace magneto {
namespace kernels {

namespace {

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

constexpr uint32_t kMxLgW13 = 8u; // 8 lanes/row (H=2304 -> 72 chunks = 9 iters/lane)
constexpr uint32_t kMxLgW2  = 4u; // 4 lanes/row (I=1152 -> 36 chunks = 9 iters/lane)

// Hardware gfx1201 wave32 BF16 WMMA vector types & intrinsic (FP32 accumulation).
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));
typedef float  v2f32  __attribute__((ext_vector_type(2)));
typedef float  v8f32  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8bf16 mx_u4_to_v8bf16(uint4 x) {
    return __builtin_bit_cast(v8bf16, x);
}

__device__ __forceinline__ v8f32 mx_wmma_bf16_16x16x16(v8bf16 a, v8bf16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// Exact bit-lossless pack of two finite normal `e4m3 * 2^(s-127)` FP32 values into BF16x2
// in 1 hardware `v_perm_b32` cycle. E4M3FN has <= 4 significant bits (< 8 in BF16), so for
// normal FP32 products (s in [10, 246]) FP32 bits [15:0] are guaranteed 0x0000!
__device__ __forceinline__ uint32_t mx_pack_bf16x2_exact(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
#else
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xFFFF0000u);
#endif
}

// 100% branchless `v_perm_b32` E4M3FN -> 4x (value * 2^-8) FP32 decoder for finite codes.
// 0-bit-diff vs `fp8_unpack4_div256_finite` across ALL 254 finite bytes (incl. -0.0f & subnormals),
// eliminating 32 divergent `if (u < 8)` control-flow diamonds per `mx_dot32`!
__device__ __forceinline__ float4 mx_fp8_unpack4_div256_perm(uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sub_sel = w & 0x07070707u;
    const uint32_t sub_hi  = __builtin_amdgcn_perm(0x38383838u, 0x37373700u, sub_sel);
    const uint32_t sub_lo  = __builtin_amdgcn_perm(0x60402000u, 0xC0800000u, sub_sel);
    auto dec = [&](uint32_t idx, uint32_t b) -> float {
        const uint32_t u    = b & 0x7Fu;
        const uint32_t s    = (b & 0x80u) << 24;
        const uint32_t norm = (u << 20) + 0x38000000u;
        const uint32_t sub  = __builtin_amdgcn_perm(sub_hi, sub_lo, 0x04000C0Cu + idx * 0x01010000u);
        return __uint_as_float(s | ((u < 8u) ? sub : norm));
    };
    return make_float4(dec(0u, w), dec(1u, w >> 8), dec(2u, w >> 16), dec(3u, w >> 24));
#else
    return fp8_unpack4_div256_finite(w);
#endif
}

__device__ __forceinline__ bool mx_has_nan32(uint4 w0, uint4 w1) {
    const uint32_t m = fp8_word_nan_mask(w0.x) | fp8_word_nan_mask(w0.y)
                     | fp8_word_nan_mask(w0.z) | fp8_word_nan_mask(w0.w)
                     | fp8_word_nan_mask(w1.x) | fp8_word_nan_mask(w1.y)
                     | fp8_word_nan_mask(w1.z) | fp8_word_nan_mask(w1.w);
    return (m & 0x80808080u) != 0u;
}

__device__ __forceinline__ void mx_load_w32(const uint8_t* wp, bool w_a16, uint4& w0, uint4& w1) {
    w0 = load_u4_bytes(wp,       w_a16);
    w1 = load_u4_bytes(wp + 16u, w_a16);
}

__device__ __forceinline__ uint32_t mx_tie_after(uint32_t v, float dep) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v) : "v"(dep));
#else
    (void)dep;
#endif
    return v;
}

// Streaming 1-uint4-at-a-time MXFP8 32-elem dot (identical IEEE FMA order to `mx_dot32_u4`,
// 100% branchless `v_perm_b32` E4M3FN decode, 0-bit-diff!).
__device__ __forceinline__ float mx_dot32_stream_bf16(uint4 v0, uint4 v1, uint32_t s_u8, bool has_nan,
                                                      const uint16_t* __restrict__ xp, bool x_a16, float acc) {
    auto f4_dot = [](float4 w, float4 x, float4& p, bool first) {
        if (first) {
            p.x = w.x * x.x;
            p.y = w.y * x.y;
            p.z = w.z * x.z;
            p.w = w.w * x.w;
        } else {
            p.x = fmaf(w.x, x.x, p.x);
            p.y = fmaf(w.y, x.y, p.y);
            p.z = fmaf(w.z, x.z, p.z);
            p.w = fmaf(w.w, x.w, p.w);
        }
    };

    float4 xa0, xa1, p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    bf_unpack8_f4(bf_load8(xp +  0u, x_a16), xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.x, xa0.x)), xa0, p, true);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.y, p.x)),   xa1, p, false);

    bf_unpack8_f4(bf_load8(xp +  8u, x_a16), xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.z, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.w, p.x)), xa1, p, false);

    bf_unpack8_f4(bf_load8(xp + 16u, x_a16), xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.x, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.y, p.x)), xa1, p, false);

    bf_unpack8_f4(bf_load8(xp + 24u, x_a16), xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.z, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.w, p.x)), xa1, p, false);

    return mx_apply_ue8m0_fma((p.x + p.y) + (p.z + p.w), s_u8, has_nan, acc);
}

__device__ __forceinline__ float mx_dot32_stream_u4(uint4 v0, uint4 v1, uint32_t s_u8, bool has_nan,
                                                    const uint4* __restrict__ xp, float acc) {
    auto f4_dot = [](float4 w, float4 x, float4& p, bool first) {
        if (first) {
            p.x = w.x * x.x;
            p.y = w.y * x.y;
            p.z = w.z * x.z;
            p.w = w.w * x.w;
        } else {
            p.x = fmaf(w.x, x.x, p.x);
            p.y = fmaf(w.y, x.y, p.y);
            p.z = fmaf(w.z, x.z, p.z);
            p.w = fmaf(w.w, x.w, p.w);
        }
    };

    float4 xa0, xa1, p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    bf_unpack8_f4(xp[0], xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(v0.x), xa0, p, true);
    f4_dot(mx_fp8_unpack4_div256_perm(v0.y), xa1, p, false);

    bf_unpack8_f4(xp[1], xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.z, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.w, p.x)), xa1, p, false);

    bf_unpack8_f4(xp[2], xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.x, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.y, p.x)), xa1, p, false);

    bf_unpack8_f4(xp[3], xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.z, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.w, p.x)), xa1, p, false);

    return mx_apply_ue8m0_fma((p.x + p.y) + (p.z + p.w), s_u8, has_nan, acc);
}

// Multi-row MXFP8 32-elem dot: decodes each 4-byte E4M3FN word ONCE and reuses across all WIN rows!
// Strictly 0-bit-diff vs `mx_dot32_stream_bf16` / `mx_dot32_stream_u4` (identical FMA tree per row).
template <uint32_t WIN, uint32_t ROW_STRIDE>
__device__ __forceinline__ void mx_dot32_win_u4(uint4 v0, uint4 v1, uint32_t s_u8, bool has_nan,
                                                const uint4* __restrict__ s_buf, uint32_t c_loc,
                                                float (&acc)[WIN]) {
    float4 p[WIN];
    auto step_word = [&](uint32_t w_u32, uint32_t u4_idx, bool hi_half, bool first) {
        const uint32_t wt = first ? mx_tie_after(w_u32, acc[0]) : mx_tie_after(w_u32, p[WIN - 1u].x);
        const float4 w = mx_fp8_unpack4_div256_perm(wt);
        #pragma unroll
        for (uint32_t q = 0u; q < WIN; ++q) {
            const uint4 xv = s_buf[q * ROW_STRIDE + 4u * c_loc + u4_idx];
            const float x0 = hi_half ? bf_lo(xv.z) : bf_lo(xv.x);
            const float x1 = hi_half ? bf_hi(xv.z) : bf_hi(xv.x);
            const float x2 = hi_half ? bf_lo(xv.w) : bf_lo(xv.y);
            const float x3 = hi_half ? bf_hi(xv.w) : bf_hi(xv.y);
            if (first) {
                p[q].x = w.x * x0;
                p[q].y = w.y * x1;
                p[q].z = w.z * x2;
                p[q].w = w.w * x3;
            } else {
                p[q].x = fmaf(w.x, x0, p[q].x);
                p[q].y = fmaf(w.y, x1, p[q].y);
                p[q].z = fmaf(w.z, x2, p[q].z);
                p[q].w = fmaf(w.w, x3, p[q].w);
            }
        }
    };
    step_word(v0.x, 0u, false, true);
    step_word(v0.y, 0u, true,  false);
    step_word(v0.z, 1u, false, false);
    step_word(v0.w, 1u, true,  false);
    step_word(v1.x, 2u, false, false);
    step_word(v1.y, 2u, true,  false);
    step_word(v1.z, 3u, false, false);
    step_word(v1.w, 3u, true,  false);
    #pragma unroll
    for (uint32_t q = 0u; q < WIN; ++q) {
        acc[q] = mx_apply_ue8m0_fma((p[q].x + p[q].y) + (p[q].z + p[q].w), s_u8, has_nan, acc[q]);
    }
}

// Anti-FTZ, NaN-safe 8-byte MXFP8 (E4M3FN x UE8M0) -> uint4 (8 BF16s) decoder for gfx1201 BF16 WMMA.
// On gfx1201, uses hardware `v_cvt_pk_f32_fp8` (OCP E4M3FN) + 1-cycle `v_perm_b32` exact BF16 pack
// (0-bit-diff vs `f2bf_rne` across all 65,536 (e4m3, ue8m0) pairs, automatic 0x7F/0xFF -> qNaN!).
__device__ __forceinline__ uint4 mx_decode8_to_u4_bf16(uint2 w_u2, uint32_t s_u8) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    if (__builtin_expect(s_u8 == 255u, 0)) {
        return make_uint4(0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u);
    }
    const v2f32 a0 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.x, false);
    const v2f32 a1 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.x, true);
    const v2f32 b0 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.y, false);
    const v2f32 b1 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.y, true);
    if (__builtin_expect((s_u8 - 10u) <= 236u, 1)) {
        const float sc = __uint_as_float(s_u8 << 23);
        return make_uint4(
            mx_pack_bf16x2_exact(a0[0] * sc, a0[1] * sc),
            mx_pack_bf16x2_exact(a1[0] * sc, a1[1] * sc),
            mx_pack_bf16x2_exact(b0[0] * sc, b0[1] * sc),
            mx_pack_bf16x2_exact(b1[0] * sc, b1[1] * sc));
    }
    if (s_u8 == 0u) {
        const float sc = __uint_as_float(8u << 23);
        return make_uint4(
            bf_pack2((a0[0] * (1.0f / 256.0f)) * sc, (a0[1] * (1.0f / 256.0f)) * sc),
            bf_pack2((a1[0] * (1.0f / 256.0f)) * sc, (a1[1] * (1.0f / 256.0f)) * sc),
            bf_pack2((b0[0] * (1.0f / 256.0f)) * sc, (b0[1] * (1.0f / 256.0f)) * sc),
            bf_pack2((b1[0] * (1.0f / 256.0f)) * sc, (b1[1] * (1.0f / 256.0f)) * sc));
    }
    const float sc = __uint_as_float(s_u8 << 23);
    return make_uint4(
        bf_pack2(a0[0] * sc, a0[1] * sc),
        bf_pack2(a1[0] * sc, a1[1] * sc),
        bf_pack2(b0[0] * sc, b0[1] * sc),
        bf_pack2(b1[0] * sc, b1[1] * sc));
#else
    const bool any_nan = (s_u8 == 255u) || fp8_word_has_nan(w_u2.x) || fp8_word_has_nan(w_u2.y);
    if (__builtin_expect(!any_nan && ((s_u8 - 10u) <= 236u), 1)) {
        const float4 w0 = mx_fp8_unpack4_div256_perm(w_u2.x);
        const float4 w1 = mx_fp8_unpack4_div256_perm(w_u2.y);
        const float  sc = __uint_as_float((s_u8 + 8u) << 23);
        return make_uint4(
            mx_pack_bf16x2_exact(w0.x * sc, w0.y * sc),
            mx_pack_bf16x2_exact(w0.z * sc, w0.w * sc),
            mx_pack_bf16x2_exact(w1.x * sc, w1.y * sc),
            mx_pack_bf16x2_exact(w1.z * sc, w1.w * sc));
    }
    if (s_u8 == 255u) {
        return make_uint4(0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u);
    }
    if (any_nan) {
        const bool  hi_s = (s_u8 > 246u);
        const float sc   = hi_s ? __uint_as_float(s_u8 << 23) : __uint_as_float((s_u8 + 8u) << 23);
        auto dec1 = [sc, hi_s](uint32_t b) -> uint16_t {
            if ((b & 0x7Fu) == 0x7Fu) return 0x7FC0u;
            const float v = fp8_e4m3_div256_finite(b);
            return f2bf_rne(hi_s ? ((v * 256.0f) * sc) : (v * sc));
        };
        const uint32_t p0 = static_cast<uint32_t>(dec1(w_u2.x & 0xFFu))
                          | (static_cast<uint32_t>(dec1((w_u2.x >> 8) & 0xFFu)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(dec1((w_u2.x >> 16) & 0xFFu))
                          | (static_cast<uint32_t>(dec1(w_u2.x >> 24)) << 16);
        const uint32_t p2 = static_cast<uint32_t>(dec1(w_u2.y & 0xFFu))
                          | (static_cast<uint32_t>(dec1((w_u2.y >> 8) & 0xFFu)) << 16);
        const uint32_t p3 = static_cast<uint32_t>(dec1((w_u2.y >> 16) & 0xFFu))
                          | (static_cast<uint32_t>(dec1(w_u2.y >> 24)) << 16);
        return make_uint4(p0, p1, p2, p3);
    }
    const float4 w0 = mx_fp8_unpack4_div256_perm(w_u2.x);
    const float4 w1 = mx_fp8_unpack4_div256_perm(w_u2.y);
    if (s_u8 <= 246u) {
        const float sc = __uint_as_float((s_u8 + 8u) << 23);
        return make_uint4(
            bf_pack2(w0.x * sc, w0.y * sc),
            bf_pack2(w0.z * sc, w0.w * sc),
            bf_pack2(w1.x * sc, w1.y * sc),
            bf_pack2(w1.z * sc, w1.w * sc));
    }
    const float sc = __uint_as_float(s_u8 << 23);
    return make_uint4(
        bf_pack2((w0.x * 256.0f) * sc, (w0.y * 256.0f) * sc),
        bf_pack2((w0.z * 256.0f) * sc, (w0.w * 256.0f) * sc),
        bf_pack2((w1.x * 256.0f) * sc, (w1.y * 256.0f) * sc),
        bf_pack2((w1.z * 256.0f) * sc, (w1.w * 256.0f) * sc));
#endif
}

// ============================================================================
// 1. Wave32 SIMT MXFP8 Decode (`R = 1`) — Zero-LDS L1-Direct, Exact 9.0 WGs/CU Balance
//    - block=128 (4 waves = 16 rows/WG w13 & 32 rows/WG w2 -> 576 WGs = exact 9.0 WGs/CU!)
//    - Direct L1-cached x/mid_in (ZERO LDS, ZERO __syncthreads()!) + streaming 1-uint4 loads
//    - Ping-pong `uint4` weight prefetch -> < 96 VGPRs, 0 spills, 0-Bit-Diff Twin of `union`!
// ============================================================================
template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128) void mx_moe_w13_situ_r1_kernel(const uint16_t* __restrict__ x,
                                                                 const int32_t* __restrict__  expert_ids,
                                                                 const float* __restrict__    expert_wts,
                                                                 const uint8_t* __restrict__  w13,
                                                                 const uint8_t* __restrict__  s13,
                                                                 uint16_t* __restrict__       mid_out,
                                                                 MoeSimtParams                p) {
    const uint32_t slot = blockIdx.x;
    if (slot >= p.topk) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t li   = lane & 7u;
    const uint32_t r    = blockIdx.y * 16u + sg * 4u + (lane >> 3); // 128T = 4 waves = 16 rows/WG -> 576 WGs = 9.0/CU
    const uint32_t H    = p.hidden_size;
    const uint32_t I    = p.inter_size;
    if (r >= I) return;

    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) {
        if (li == 0u) mid_out[static_cast<uint64_t>(slot) * I + r] = 0u;
        return;
    }

    const uint32_t e    = static_cast<uint32_t>(eid);
    const uint32_t nc   = H >> 5;
    const uint64_t roww = static_cast<uint64_t>(nc) * 32ULL;
    const uint64_t rg   = static_cast<uint64_t>(e) * 2ULL * I + r;
    const uint8_t* __restrict__ wg  = w13 + rg * roww;
    const uint8_t* __restrict__ wu  = w13 + (rg + I) * roww;
    const uint8_t* __restrict__ sgp = s13 + rg * nc;
    const uint8_t* __restrict__ sup = s13 + (rg + I) * nc;

    float ag = 0.0f, au = 0.0f;
    if constexpr (FAST_ALIGNED) {
        const uint4* __restrict__ wg4 = reinterpret_cast<const uint4*>(wg);
        const uint4* __restrict__ wu4 = reinterpret_cast<const uint4*>(wu);
        const uint4* __restrict__ x4  = reinterpret_cast<const uint4*>(x);
        if (li < nc) {
            uint4    wgb0 = wg4[2u * li + 0u];
            uint4    wgb1 = wg4[2u * li + 1u];
            uint32_t sgv  = sgp[li];
            for (uint32_t c = li; c < nc; c += kMxLgW13) {
                const uint4    wub0 = wu4[2u * c + 0u];
                const uint4    wub1 = wu4[2u * c + 1u];
                const uint32_t suv  = sup[c];
                const uint4*   xp   = x4 + 4u * c;
                ag = mx_dot32_stream_u4(wgb0, wgb1, sgv, mx_has_nan32(wgb0, wgb1), xp, ag);

                const uint32_t cn = c + kMxLgW13;
                if (cn < nc) {
                    wgb0 = wg4[2u * cn + 0u];
                    wgb1 = wg4[2u * cn + 1u];
                    sgv  = sgp[cn];
                }
                au = mx_dot32_stream_u4(wub0, wub1, suv, mx_has_nan32(wub0, wub1), xp, au);
            }
        }
    } else {
        const bool x_a16 = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
        const bool w_a16 = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
        for (uint32_t c = li; c < nc; c += kMxLgW13) {
            uint4 wb0, wb1;
            const uint16_t* xp = x + static_cast<uint64_t>(c) * 32ULL;
            mx_load_w32(wg + static_cast<uint64_t>(c) * 32ULL, w_a16, wb0, wb1);
            ag = mx_dot32_stream_bf16(wb0, wb1, sgp[c], mx_has_nan32(wb0, wb1), xp, x_a16, ag);
            mx_load_w32(wu + static_cast<uint64_t>(c) * 32ULL, w_a16, wb0, wb1);
            au = mx_dot32_stream_bf16(wb0, wb1, sup[c], mx_has_nan32(wb0, wb1), xp, x_a16, au);
        }
    }

    ag = group8_sum(ag);
    au = group8_sum(au);
    if (li == 0u) {
        mid_out[static_cast<uint64_t>(slot) * I + r] = ink_situ_bf16(ag, au, expert_wts[slot], p.gate_cap, p.up_cap);
    }
}

template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128) void mx_moe_w2_r1_kernel(const uint16_t* __restrict__ mid_in,
                                                           const int32_t* __restrict__  expert_ids,
                                                           const uint8_t* __restrict__  w2,
                                                           const uint8_t* __restrict__  s2,
                                                           uint16_t* __restrict__       y_pair,
                                                           MoeSimtParams                p) {
    const uint32_t slot = blockIdx.x;
    if (slot >= p.topk) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t li   = lane & 3u;
    const uint32_t n    = blockIdx.y * 32u + sg * 8u + (lane >> 2); // 128T = 4 waves = 32 rows/WG -> 576 WGs = 9.0/CU
    const uint32_t H    = p.hidden_size;
    const uint32_t I    = p.inter_size;
    if (n >= H) return;

    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) {
        if (li == 0u) y_pair[static_cast<uint64_t>(slot) * H + n] = 0u;
        return;
    }

    const uint32_t e    = static_cast<uint32_t>(eid);
    const uint32_t nc   = I >> 5;
    const uint64_t roww = static_cast<uint64_t>(nc) * 32ULL;
    const uint64_t rn   = static_cast<uint64_t>(e) * H + n;
    const uint8_t* __restrict__ wr = w2 + rn * roww;
    const uint8_t* __restrict__ sr = s2 + rn * nc;
    const uint16_t* __restrict__ mr = mid_in + static_cast<uint64_t>(slot) * I;

    float acc = 0.0f;
    if constexpr (FAST_ALIGNED) {
        const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(wr);
        const uint4* __restrict__ m4 = reinterpret_cast<const uint4*>(mr);
        if (li < nc) {
            uint4    wb0 = w4[2u * li + 0u];
            uint4    wb1 = w4[2u * li + 1u];
            uint32_t sv  = sr[li];
            #pragma nounroll
            for (uint32_t c = li; c < nc; c += kMxLgW2) {
                const uint32_t cn = c + kMxLgW2;
                uint4    wb0_n{}, wb1_n{};
                uint32_t sv_n = 0u;
                if (cn < nc) {
                    wb0_n = w4[2u * cn + 0u];
                    wb1_n = w4[2u * cn + 1u];
                    sv_n  = sr[cn];
                }
                acc = mx_dot32_stream_u4(wb0, wb1, sv, mx_has_nan32(wb0, wb1), m4 + 4u * c, acc);
                wb0 = wb0_n; wb1 = wb1_n; sv = sv_n;
            }
        }
    } else {
        const bool m_a16 = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
        const bool w_a16 = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
        #pragma nounroll
        for (uint32_t c = li; c < nc; c += kMxLgW2) {
            uint4 wb0, wb1;
            mx_load_w32(wr + static_cast<uint64_t>(c) * 32ULL, w_a16, wb0, wb1);
            acc = mx_dot32_stream_bf16(wb0, wb1, sr[c], mx_has_nan32(wb0, wb1),
                                       mr + static_cast<uint64_t>(c) * 32ULL, m_a16, acc);
        }
    }

    acc = group4_sum(acc);
    if (li == 0u) {
        y_pair[static_cast<uint64_t>(slot) * H + n] = f2bf_rne(acc);
    }
}

// ============================================================================
// 2. Graph-Safe Zero-Spill Templated Union MXFP8 MoE (`R = 2..16`, fixed `U_max`,
//    0-Bit Diff vs `R = 1`!)
//    - Eliminates private scratch spill (`SPILL = 0`) via `__shared__ s_rows[4]/s_pairs[4]`
//      + compile-time templated `<uint32_t WIN>` (`1..4`)!
//    - Zero-barrier direct-L1 `WIN == 1` fast path!
// ============================================================================
template <uint32_t WIN, bool FAST_ALIGNED>
__device__ __forceinline__ void mx_w13_union_win(const uint16_t* __restrict__ x,
                                                 const float* __restrict__    expert_wts,
                                                 const uint8_t* __restrict__  wg,
                                                 const uint8_t* __restrict__  wu,
                                                 const uint8_t* __restrict__  sgp,
                                                 const uint8_t* __restrict__  sup,
                                                 uint16_t* __restrict__       mid_out,
                                                 uint4* __restrict__          s_buf,
                                                 const uint32_t* __restrict__ s_rows,
                                                 const uint32_t* __restrict__ s_pairs,
                                                 uint32_t tid,
                                                 uint32_t li,
                                                 uint32_t r,
                                                 bool     r_ok,
                                                 uint32_t H,
                                                 uint32_t I,
                                                 uint32_t nc,
                                                 bool     x_a16_rt,
                                                 bool     w_a16_rt,
                                                 float    gate_cap,
                                                 float    up_cap) {
    const bool x_a16 = FAST_ALIGNED ? true : x_a16_rt;
    const bool w_a16 = FAST_ALIGNED ? true : w_a16_rt;

    float ag[WIN], au[WIN];
    #pragma unroll
    for (uint32_t q = 0u; q < WIN; ++q) { ag[q] = 0.0f; au[q] = 0.0f; }

    if constexpr (WIN == 1u) {
        // Zero-barrier direct-L1 fast path!
        if (r_ok && li < nc) {
            const uint16_t* __restrict__ xr = x + static_cast<uint64_t>(s_rows[0]) * H;
            uint4    wgb0, wgb1;
            mx_load_w32(wg + static_cast<uint64_t>(li) * 32ULL, w_a16, wgb0, wgb1);
            uint32_t sgv = sgp[li];
            #pragma nounroll
            for (uint32_t c = li; c < nc; c += kMxLgW13) {
                uint4 wub0, wub1;
                mx_load_w32(wu + static_cast<uint64_t>(c) * 32ULL, w_a16, wub0, wub1);
                const uint32_t suv = sup[c];
                const uint16_t* xp = xr + static_cast<uint64_t>(c) * 32ULL;
                ag[0] = mx_dot32_stream_bf16(wgb0, wgb1, sgv, mx_has_nan32(wgb0, wgb1), xp, x_a16, ag[0]);

                const uint32_t cn = c + kMxLgW13;
                if (cn < nc) {
                    mx_load_w32(wg + static_cast<uint64_t>(cn) * 32ULL, w_a16, wgb0, wgb1);
                    sgv = sgp[cn];
                }
                au[0] = mx_dot32_stream_bf16(wub0, wub1, suv, mx_has_nan32(wub0, wub1), xp, x_a16, au[0]);
            }
        }
    } else {
        constexpr uint32_t STEP_C     = 16u; // multiple of kMxLgW13 = 8
        constexpr uint32_t ROW_STRIDE = STEP_C * 4u;
        #pragma nounroll
        for (uint32_t c0 = 0u; c0 < nc; c0 += STEP_C) {
            const uint32_t blk_c  = (nc - c0 < STEP_C) ? (nc - c0) : STEP_C;
            const uint32_t blk_u4 = blk_c * 4u;
            const uint32_t tot_u4 = WIN * blk_u4;
            for (uint32_t idx = tid; idx < tot_u4; idx += 128u) {
                const uint32_t q   = idx / blk_u4;
                const uint32_t u4i = idx - q * blk_u4;
                const uint32_t m   = s_rows[q];
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(
                    x + static_cast<uint64_t>(m) * H + static_cast<uint64_t>(c0 * 4u + u4i) * 8ULL, x_a16);
            }
            __syncthreads();

            if (r_ok && li < blk_c) {
                uint4    wgb0, wgb1;
                mx_load_w32(wg + static_cast<uint64_t>(c0 + li) * 32ULL, w_a16, wgb0, wgb1);
                uint32_t sgv = sgp[c0 + li];
                #pragma nounroll
                for (uint32_t c_loc = li; c_loc < blk_c; c_loc += kMxLgW13) {
                    uint4 wub0, wub1;
                    mx_load_w32(wu + static_cast<uint64_t>(c0 + c_loc) * 32ULL, w_a16, wub0, wub1);
                    const uint32_t suv   = sup[c0 + c_loc];
                    const bool     nan_g = mx_has_nan32(wgb0, wgb1);
                    mx_dot32_win_u4<WIN, ROW_STRIDE>(wgb0, wgb1, sgv, nan_g, s_buf, c_loc, ag);
                    const uint32_t c_loc_n = c_loc + kMxLgW13;
                    if (c_loc_n < blk_c) {
                        const uint32_t cn = c0 + c_loc_n;
                        mx_load_w32(wg + static_cast<uint64_t>(cn) * 32ULL, w_a16, wgb0, wgb1);
                        sgv = sgp[cn];
                    }
                    const bool nan_u = mx_has_nan32(wub0, wub1);
                    mx_dot32_win_u4<WIN, ROW_STRIDE>(wub0, wub1, suv, nan_u, s_buf, c_loc, au);
                }
            }
            __syncthreads();
        }
    }

    if (r_ok) {
        #pragma unroll
        for (uint32_t q = 0u; q < WIN; ++q) {
            const float g_tot = group8_sum(ag[q]);
            const float u_tot = group8_sum(au[q]);
            if (li == 0u) {
                const uint64_t pi = s_pairs[q];
                mid_out[pi * I + r] = ink_situ_bf16(g_tot, u_tot, expert_wts[pi], gate_cap, up_cap);
            }
        }
    }
}

template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128) void mx_moe_w13_situ_union_kernel(const uint16_t* __restrict__ x,
                                                                        const float* __restrict__    expert_wts,
                                                                        const uint8_t* __restrict__  union_buf,
                                                                        const uint32_t* __restrict__ d_u_count,
                                                                        const uint8_t* __restrict__  w13,
                                                                        const uint8_t* __restrict__  s13,
                                                                        uint16_t* __restrict__       mid_out,
                                                                        MoeSimtParams                p) {
    const uint32_t u_cnt = (d_u_count != nullptr)
                         ? d_u_count[0]
                         : reinterpret_cast<const UnionTableHeader*>(union_buf)->u_count;
    if (blockIdx.x >= u_cnt) return;

    alignas(16) __shared__ uint4 s_buf[128]; // 2 KiB = 2 rows * 16 chunks * 4 uint4
    __shared__ uint32_t          s_rows[2];
    __shared__ uint32_t          s_pairs[2];
    __shared__ uint32_t          s_wcnt;

    const uint8_t* ent_base   = union_buf + (((p.flags & 64u) != 0u) ? sizeof(UnionTableHeader) : 0ULL);
    const UnionEntry* ent_ptr = reinterpret_cast<const UnionEntry*>(ent_base) + blockIdx.x;
    const uint32_t e          = ent_ptr->expert_id;
    const uint32_t rmask      = (p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u);
    uint32_t m_rem            = ent_ptr->row_mask & rmask;
    const uint32_t H          = p.hidden_size;
    const uint32_t I          = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || blockIdx.y * 16u >= I) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t li    = lane & 7u;
    const uint32_t r     = blockIdx.y * 16u + sg * 4u + (lane >> 3);
    const bool     r_ok  = (r < I);
    const uint32_t nc    = H >> 5;
    const bool     x_a16 = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool     w_a16 = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);

    const uint32_t r_cl  = r_ok ? r : (I - 1u);
    const uint64_t rg    = static_cast<uint64_t>(e) * 2ULL * I + r_cl;
    const uint8_t* __restrict__ wg  = w13 + rg * (static_cast<uint64_t>(nc) * 32ULL);
    const uint8_t* __restrict__ wu  = w13 + (rg + I) * (static_cast<uint64_t>(nc) * 32ULL);
    const uint8_t* __restrict__ sgp = s13 + rg * nc;
    const uint8_t* __restrict__ sup = s13 + (rg + I) * nc;

    while (m_rem != 0u) {
        if (tid == 0u) {
            uint32_t rem = m_rem;
            uint32_t wc  = 0u;
            while (rem != 0u && wc < 2u) {
                const uint32_t m = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                rem &= (rem - 1u);
                s_rows[wc]  = m;
                s_pairs[wc] = m * p.topk + static_cast<uint32_t>(ent_ptr->slot_for_row[m]);
                ++wc;
            }
            s_wcnt = wc;
        }
        if (m_rem != 0u) m_rem &= (m_rem - 1u);
        if (m_rem != 0u) m_rem &= (m_rem - 1u);
        __syncthreads();

        if (s_wcnt == 1u) {
            mx_w13_union_win<1u, FAST_ALIGNED>(x, expert_wts, wg, wu, sgp, sup, mid_out, s_buf, s_rows, s_pairs,
                                               tid, li, r, r_ok, H, I, nc, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else {
            mx_w13_union_win<2u, FAST_ALIGNED>(x, expert_wts, wg, wu, sgp, sup, mid_out, s_buf, s_rows, s_pairs,
                                               tid, li, r, r_ok, H, I, nc, x_a16, w_a16, p.gate_cap, p.up_cap);
        }
        if (m_rem != 0u) __syncthreads();
    }
}

template <uint32_t WIN, bool FAST_ALIGNED>
__device__ __forceinline__ void mx_w2_union_win(const uint16_t* __restrict__ mid_in,
                                                const uint8_t* __restrict__  wr,
                                                const uint8_t* __restrict__  sr,
                                                uint16_t* __restrict__       y_pair,
                                                uint4* __restrict__          s_buf,
                                                const uint32_t* __restrict__ s_pairs,
                                                uint32_t tid,
                                                uint32_t li,
                                                uint32_t n,
                                                bool     n_ok,
                                                uint32_t H,
                                                uint32_t I,
                                                uint32_t nc,
                                                bool     m_a16_rt,
                                                bool     w_a16_rt) {
    const bool m_a16 = FAST_ALIGNED ? true : m_a16_rt;
    const bool w_a16 = FAST_ALIGNED ? true : w_a16_rt;

    float acc[WIN];
    #pragma unroll
    for (uint32_t q = 0u; q < WIN; ++q) acc[q] = 0.0f;

    if constexpr (WIN == 1u) {
        if (n_ok && li < nc) {
            const uint16_t* __restrict__ mr = mid_in + static_cast<uint64_t>(s_pairs[0]) * I;
            uint4    wb0, wb1;
            mx_load_w32(wr + static_cast<uint64_t>(li) * 32ULL, w_a16, wb0, wb1);
            uint32_t sv = sr[li];
            #pragma nounroll
            for (uint32_t c = li; c < nc; c += kMxLgW2) {
                const uint32_t cn = c + kMxLgW2;
                uint4    wb0_n{}, wb1_n{};
                uint32_t sv_n = 0u;
                if (cn < nc) {
                    mx_load_w32(wr + static_cast<uint64_t>(cn) * 32ULL, w_a16, wb0_n, wb1_n);
                    sv_n = sr[cn];
                }
                acc[0] = mx_dot32_stream_bf16(wb0, wb1, sv, mx_has_nan32(wb0, wb1),
                                              mr + static_cast<uint64_t>(c) * 32ULL, m_a16, acc[0]);
                wb0 = wb0_n; wb1 = wb1_n; sv = sv_n;
            }
        }
    } else {
        constexpr uint32_t STEP_C     = 16u; // multiple of kMxLgW2 = 4
        constexpr uint32_t ROW_STRIDE = STEP_C * 4u;
        #pragma nounroll
        for (uint32_t c0 = 0u; c0 < nc; c0 += STEP_C) {
            const uint32_t blk_c  = (nc - c0 < STEP_C) ? (nc - c0) : STEP_C;
            const uint32_t blk_u4 = blk_c * 4u;
            const uint32_t tot_u4 = WIN * blk_u4;
            for (uint32_t idx = tid; idx < tot_u4; idx += 128u) {
                const uint32_t q   = idx / blk_u4;
                const uint32_t u4i = idx - q * blk_u4;
                const uint32_t pr  = s_pairs[q];
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(
                    mid_in + static_cast<uint64_t>(pr) * I + static_cast<uint64_t>(c0 * 4u + u4i) * 8ULL, m_a16);
            }
            __syncthreads();

            if (n_ok && li < blk_c) {
                uint4    wb0, wb1;
                mx_load_w32(wr + static_cast<uint64_t>(c0 + li) * 32ULL, w_a16, wb0, wb1);
                uint32_t s_u8 = sr[c0 + li];
                #pragma nounroll
                for (uint32_t c_loc = li; c_loc < blk_c; c_loc += kMxLgW2) {
                    const uint32_t c_loc_n = c_loc + kMxLgW2;
                    uint4    wb0_n{}, wb1_n{};
                    uint32_t s_n = 0u;
                    if (c_loc_n < blk_c) {
                        const uint32_t cn = c0 + c_loc_n;
                        mx_load_w32(wr + static_cast<uint64_t>(cn) * 32ULL, w_a16, wb0_n, wb1_n);
                        s_n = sr[cn];
                    }
                    const bool has_n = mx_has_nan32(wb0, wb1);
                    mx_dot32_win_u4<WIN, ROW_STRIDE>(wb0, wb1, s_u8, has_n, s_buf, c_loc, acc);
                    wb0 = wb0_n; wb1 = wb1_n; s_u8 = s_n;
                }
            }
            __syncthreads();
        }
    }

    if (n_ok) {
        #pragma unroll
        for (uint32_t q = 0u; q < WIN; ++q) {
            const float tot = group4_sum(acc[q]);
            if (li == 0u) {
                y_pair[static_cast<uint64_t>(s_pairs[q]) * H + n] = f2bf_rne(tot);
            }
        }
    }
}

template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128) void mx_moe_w2_union_kernel(const uint16_t* __restrict__ mid_in,
                                                                  const uint8_t* __restrict__  union_buf,
                                                                  const uint32_t* __restrict__ d_u_count,
                                                                  const uint8_t* __restrict__  w2,
                                                                  const uint8_t* __restrict__  s2,
                                                                  uint16_t* __restrict__       y_pair,
                                                                  MoeSimtParams                p) {
    const uint32_t u_cnt = (d_u_count != nullptr)
                         ? d_u_count[0]
                         : reinterpret_cast<const UnionTableHeader*>(union_buf)->u_count;
    if (blockIdx.x >= u_cnt) return;

    alignas(16) __shared__ uint4 s_buf[128]; // 2 KiB = 2 rows * 16 chunks * 4 uint4
    __shared__ uint32_t          s_pairs[2];
    __shared__ uint32_t          s_wcnt;

    const uint8_t* ent_base   = union_buf + (((p.flags & 64u) != 0u) ? sizeof(UnionTableHeader) : 0ULL);
    const UnionEntry* ent_ptr = reinterpret_cast<const UnionEntry*>(ent_base) + blockIdx.x;
    const uint32_t e          = ent_ptr->expert_id;
    const uint32_t rmask      = (p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u);
    uint32_t m_rem            = ent_ptr->row_mask & rmask;
    const uint32_t H          = p.hidden_size;
    const uint32_t I          = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || blockIdx.y * 32u >= H) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t li    = lane & 3u;
    const uint32_t n     = blockIdx.y * 32u + sg * 8u + (lane >> 2); // 128T = 4 waves = 32 rows/WG
    const bool     n_ok  = (n < H);
    const uint32_t nc    = I >> 5;
    const bool     m_a16 = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
    const bool     w_a16 = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);

    const uint32_t n_cl  = n_ok ? n : (H - 1u);
    const uint64_t rn    = static_cast<uint64_t>(e) * H + n_cl;
    const uint8_t* __restrict__ wr = w2 + rn * (static_cast<uint64_t>(nc) * 32ULL);
    const uint8_t* __restrict__ sr = s2 + rn * nc;

    while (m_rem != 0u) {
        if (tid == 0u) {
            uint32_t rem = m_rem;
            uint32_t wc  = 0u;
            while (rem != 0u && wc < 2u) {
                const uint32_t m = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                rem &= (rem - 1u);
                s_pairs[wc] = m * p.topk + static_cast<uint32_t>(ent_ptr->slot_for_row[m]);
                ++wc;
            }
            s_wcnt = wc;
        }
        if (m_rem != 0u) m_rem &= (m_rem - 1u);
        if (m_rem != 0u) m_rem &= (m_rem - 1u);
        __syncthreads();

        if (s_wcnt == 1u) {
            mx_w2_union_win<1u, FAST_ALIGNED>(mid_in, wr, sr, y_pair, s_buf, s_pairs, tid, li, n, n_ok, H, I, nc, m_a16, w_a16);
        } else {
            mx_w2_union_win<2u, FAST_ALIGNED>(mid_in, wr, sr, y_pair, s_buf, s_pairs, tid, li, n, n_ok, H, I, nc, m_a16, w_a16);
        }
        if (m_rem != 0u) __syncthreads();
    }
}

// ============================================================================
// 3. Phase 4 Register-Direct Weight `gfx1201` BF16 WMMA MXFP8 MoE (`BM = 16/32/64/128`)
//    - ZERO weight LDS writes/reads, ZERO epilogue LDS/barriers (gate+up in same wave!),
//      2-shuffle 32B-sector coalesced `BK=32` register-direct hardware `v_cvt_pk_f32_fp8`
//      decode, double-buffered `x[2][BM][40]` for ALL BM incl. BM=128 (20 KiB -> 3 WGs/CU)!
//    - ONLY 1 `__syncthreads()` per 32 K (2x fewer barriers), adaptive BM=16/32/64/128!
// ============================================================================
template <uint32_t M_TILES>
__device__ __forceinline__ void mx_wmma_accum_k32(uint4 w4,
                                                  uint32_t s_u8,
                                                  const uint16_t* __restrict__ s_x_base,
                                                  uint32_t m_rows_in_slice,
                                                  uint32_t h_hlf,
                                                  uint32_t l_idx,
                                                  v8f32 (&acc)[M_TILES]) {
    const uint32_t p0 = __shfl_xor((h_hlf == 0u) ? w4.z : w4.x, 16, 32);
    const uint32_t p1 = __shfl_xor((h_hlf == 0u) ? w4.w : w4.y, 16, 32);
    const uint2 d[2] = {
        (h_hlf == 0u) ? make_uint2(w4.x, w4.y) : make_uint2(p0, p1),
        (h_hlf == 0u) ? make_uint2(p0, p1)     : make_uint2(w4.z, w4.w)
    };
    #pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
        uint2 dk = d[ks];
        uint32_t k_lds = ks * 16u + h_hlf * 8u;
        if constexpr (M_TILES >= 4u) {
            if (ks > 0u) {
                dk.x  = mx_tie_after(dk.x, acc[M_TILES - 1u][0]);
                dk.y  = mx_tie_after(dk.y, acc[M_TILES - 1u][0]);
                k_lds = mx_tie_after(k_lds, acc[M_TILES - 1u][0]);
            }
        }
        const v8bf16 wf = mx_u4_to_v8bf16(mx_decode8_to_u4_bf16(dk, s_u8));
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
            if (ms * 16u < m_rows_in_slice) {
                const v8bf16 xf = mx_u4_to_v8bf16(*reinterpret_cast<const uint4*>(
                    s_x_base + (ms * 16u + l_idx) * 40u + k_lds));
                acc[ms] = mx_wmma_bf16_16x16x16(wf, xf, acc[ms]);
            }
        }
    }
}

template <uint32_t BM>
__global__ __launch_bounds__(256) void mx_moe_wmma_w13_situ_reg_kernel(
    const uint16_t* __restrict__ mlp_in,
    const float* __restrict__    expert_wts,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w13,
    const uint8_t* __restrict__  s13,
    uint16_t* __restrict__       mid_sorted,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t topk,
    float    gate_cap,
    float    up_cap) {
    static_assert(BM == 16u || BM == 32u, "BM must be 16 or 32 for 1x8 topology");
    constexpr uint32_t M_TILES = BM / 16u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    if (nb * 128u >= inter_size) return;

    alignas(16) __shared__ uint16_t s_x[2][BM][40]; // 2.5 / 5 / 10 KiB double-buffered!
    __shared__ uint32_t s_tok[BM];
    __shared__ float    s_wt[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;   // 0..7 -> BN=128 (16 N-cols/wave, BOTH gate & up!)
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;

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

    const uint32_t n_abs = nb * 128u + wave * 16u + l_idx;
    const uint32_t n_cl  = (n_abs < inter_size) ? n_abs : (inter_size - 1u);
    const uint32_t nb32  = hidden_size >> 5;
    const uint64_t rg    = static_cast<uint64_t>(e) * 2ULL * inter_size + n_cl;
    const uint8_t* __restrict__ wg_row = w13 + rg * hidden_size + h_hlf * 16u;
    const uint8_t* __restrict__ wu_row = w13 + (rg + inter_size) * hidden_size + h_hlf * 16u;
    const uint8_t* __restrict__ sg_row = s13 + rg * nb32;
    const uint8_t* __restrict__ su_row = s13 + (rg + inter_size) * nb32;

    const bool w_a16 = ((reinterpret_cast<uintptr_t>(w13) & 15ULL) == 0ULL) && ((hidden_size & 15u) == 0u);
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(mlp_in) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u);

    const uint32_t ld_m  = tid >> 2;        // 0..63
    const uint32_t ld_ck = (tid & 3u) << 3; // 0, 8, 16, 24

    auto load_x_tile = [&](uint32_t k0, uint32_t buf) {
        if (ld_m < BM) {
            const bool ok = (ld_m < rows) && (k0 + ld_ck < hidden_size);
            *reinterpret_cast<uint4*>(&s_x[buf][ld_m][ld_ck]) = ok
                ? bf_load8(mlp_in + static_cast<uint64_t>(s_tok[ld_m]) * hidden_size + k0 + ld_ck, x_a16)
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
        load_x_tile(0u, 0u);
        uint4    wg4 = load_u4_bytes(wg_row, w_a16);
        uint32_t sg8 = sg_row[0];
        uint4    wu4{};
        uint32_t su8 = 0u;
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t k0 = 0u; k0 < hidden_size; k0 += 32u) {
            const uint32_t next_k   = k0 + 32u;
            const uint32_t next_buf = buf ^ 1u;

            wu4 = load_u4_bytes(wu_row + k0, w_a16);
            su8 = su_row[k0 >> 5];
            if (next_k < hidden_size) {
                load_x_tile(next_k, next_buf);
            }

            mx_wmma_accum_k32<M_TILES>(wg4, sg8, &s_x[buf][0][0], rows, h_hlf, l_idx, acc_g);

            if (next_k < hidden_size) {
                wg4 = load_u4_bytes(wg_row + next_k, w_a16);
                sg8 = sg_row[next_k >> 5];
            }

            mx_wmma_accum_k32<M_TILES>(wu4, su8, &s_x[buf][0][0], rows, h_hlf, l_idx, acc_u);

            __syncthreads();
            buf = next_buf;
        }
    }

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
                    o[j] = ink_situ_bf16(acc_g[ms][j], acc_u[ms][j], wt, gate_cap, up_cap);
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
                        dst[j] = ink_situ_bf16(acc_g[ms][j], acc_u[ms][j], wt, gate_cap, up_cap);
                    }
                }
            }
        }
    }
}

// Prefill `BM = 64` (double-buffered 10 KiB, `M_TILES=2` -> ~85 VGPRs, 0 SPILL!) &
// Single-pass `T=2048` `BM = 128` (double-buffered 20 KiB, `M_TILES=4` -> <= 128 VGPRs, 0 SPILL!):
// `2 M-waves x 4 N-waves` (`BN=64`), BOTH gate & up in same wave -> ZERO epilogue LDS/barriers!
template <uint32_t BM>
__global__ __launch_bounds__(256) void mx_moe_wmma_w13_situ_2x4_kernel(
    const uint16_t* __restrict__ mlp_in,
    const float* __restrict__    expert_wts,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w13,
    const uint8_t* __restrict__  s13,
    uint16_t* __restrict__       mid_sorted,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t topk,
    float    gate_cap,
    float    up_cap) {
    static_assert(BM == 64u || BM == 128u, "BM must be 64 or 128 for 2x4 topology");
    constexpr uint32_t M_PER_WAVE = BM / 2u;
    constexpr uint32_t M_TILES    = M_PER_WAVE / 16u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    if (nb * 64u >= inter_size) return;

    alignas(16) __shared__ uint16_t s_x[2][BM][40]; // 10 KiB / 20 KiB double-buffered -> 3 WGs/CU!
    __shared__ uint32_t s_tok[BM];
    __shared__ float    s_wt[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2; // 0..1 (`BM/2` M-rows/wave)
    const uint32_t n_wave = wave & 3u; // 0..3 (16 N-cols/wave -> BN=64)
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

    const uint32_t n_abs = nb * 64u + n_wave * 16u + l_idx;
    const uint32_t n_cl  = (n_abs < inter_size) ? n_abs : (inter_size - 1u);
    const uint32_t nb32  = hidden_size >> 5;
    const uint64_t rg    = static_cast<uint64_t>(e) * 2ULL * inter_size + n_cl;
    const uint8_t* __restrict__ wg_row = w13 + rg * hidden_size + h_hlf * 16u;
    const uint8_t* __restrict__ wu_row = w13 + (rg + inter_size) * hidden_size + h_hlf * 16u;
    const uint8_t* __restrict__ sg_row = s13 + rg * nb32;
    const uint8_t* __restrict__ su_row = s13 + (rg + inter_size) * nb32;

    const bool w_a16 = ((reinterpret_cast<uintptr_t>(w13) & 15ULL) == 0ULL) && ((hidden_size & 15u) == 0u);
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(mlp_in) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u);

    const uint32_t ld_m0   = tid >> 2;
    const uint32_t ld_ck   = (tid & 3u) << 3;
    const uint32_t m_base  = m_wave * M_PER_WAVE;
    const uint32_t m_slice = (rows > m_base)
                           ? ((rows - m_base < M_PER_WAVE) ? (rows - m_base) : M_PER_WAVE)
                           : 0u;

    auto load_x_tile = [&](uint32_t k0, uint32_t buf) {
        constexpr uint32_t ITERS = BM / 64u;
        #pragma unroll
        for (uint32_t i = 0u; i < ITERS; ++i) {
            const uint32_t m = ld_m0 + i * 64u;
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
        load_x_tile(0u, 0u);
        uint4    wg4 = load_u4_bytes(wg_row, w_a16);
        uint32_t sg8 = sg_row[0];
        uint4    wu4{};
        uint32_t su8 = 0u;
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t k0 = 0u; k0 < hidden_size; k0 += 32u) {
            const uint32_t next_k   = k0 + 32u;
            const uint32_t next_buf = buf ^ 1u;

            wu4 = load_u4_bytes(wu_row + k0, w_a16);
            su8 = su_row[k0 >> 5];
            if (next_k < hidden_size) {
                load_x_tile(next_k, next_buf);
            }

            if (m_slice > 0u) {
                mx_wmma_accum_k32<M_TILES>(wg4, sg8, &s_x[buf][m_base][0], m_slice, h_hlf, l_idx, acc_g);
            }
            if (next_k < hidden_size) {
                wg4 = load_u4_bytes(wg_row + next_k, w_a16);
                sg8 = sg_row[next_k >> 5];
            }
            if (m_slice > 0u) {
                mx_wmma_accum_k32<M_TILES>(wu4, su8, &s_x[buf][m_base][0], m_slice, h_hlf, l_idx, acc_u);
            }
            __syncthreads();
            buf = next_buf;
        }
    }

    if (m_slice == 0u) return;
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
                    o[j] = ink_situ_bf16(acc_g[ms][j], acc_u[ms][j], wt, gate_cap, up_cap);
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
                        dst[j] = ink_situ_bf16(acc_g[ms][j], acc_u[ms][j], wt, gate_cap, up_cap);
                    }
                }
            }
        }
    }
}

template <uint32_t BM>
__global__ __launch_bounds__(256) void mx_moe_wmma_w2_scatter_reg_kernel(
    const uint16_t* __restrict__ mid_sorted,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w2,
    const uint8_t* __restrict__  s2,
    uint16_t* __restrict__       y_pair,
    uint32_t hidden_size,
    uint32_t inter_size) {
    static_assert(BM == 16u || BM == 32u || BM == 128u, "BM must be 16, 32, or 128 for 1x8 w2 topology");
    constexpr uint32_t M_TILES = BM / 16u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    if (nb * 128u >= hidden_size) return;

    alignas(16) __shared__ uint16_t s_m[2][BM][40]; // 2.5 / 5 / 10 / 20 KiB double-buffered!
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

    const uint32_t n_abs = nb * 128u + wave * 16u + l_idx;
    const uint32_t n_cl  = (n_abs < hidden_size) ? n_abs : (hidden_size - 1u);
    const uint32_t nb32  = inter_size >> 5;
    const uint64_t rn    = static_cast<uint64_t>(e) * hidden_size + n_cl;
    const uint8_t* __restrict__ w2_row = w2 + rn * inter_size + h_hlf * 16u;
    const uint8_t* __restrict__ s2_row = s2 + rn * nb32;

    const bool w_a16 = ((reinterpret_cast<uintptr_t>(w2) & 15ULL) == 0ULL) && ((inter_size & 15u) == 0u);
    const bool m_a16 = ((reinterpret_cast<uintptr_t>(mid_sorted) & 15ULL) == 0ULL) && ((inter_size & 7u) == 0u);

    const uint32_t ld_m0 = tid >> 2;
    const uint32_t ld_ck = (tid & 3u) << 3;

    auto load_m_tile = [&](uint32_t k0, uint32_t buf) {
        constexpr uint32_t ITERS = (BM + 63u) / 64u;
        #pragma unroll
        for (uint32_t i = 0u; i < ITERS; ++i) {
            const uint32_t m = ld_m0 + i * 64u;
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
        load_m_tile(0u, 0u);
        uint4    w4   = load_u4_bytes(w2_row, w_a16);
        uint32_t s_u8 = s2_row[0];
        uint4    w4_n{};
        uint32_t s_n  = 0u;
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t k0 = 0u; k0 < inter_size; k0 += 32u) {
            const uint32_t next_k   = k0 + 32u;
            const uint32_t next_buf = buf ^ 1u;
            if (next_k < inter_size) {
                load_m_tile(next_k, next_buf);
                w4_n = load_u4_bytes(w2_row + next_k, w_a16);
                s_n  = s2_row[next_k >> 5];
            }
            mx_wmma_accum_k32<M_TILES>(w4, s_u8, &s_m[buf][0][0], rows, h_hlf, l_idx, acc);
            w4   = w4_n;
            s_u8 = s_n;
            __syncthreads();
            buf = next_buf;
        }
    }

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
                for (uint32_t j = 0u; j < 8u; ++j) o[j] = f2bf_rne(acc[ms][j]);
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                    static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                    static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                    static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < hidden_size) dst[j] = f2bf_rne(acc[ms][j]);
                }
            }
        }
    }
}

// Phase 4b: Low-VGPR `2 M-waves x 4 N-waves` (`BM=64, BN=64, M_TILES=2`) double-buffered MXFP8 `w2` scatter!
// Cuts `BM=64` `w2` VGPRs from 161 (1 wave/SIMD) -> ~58 VGPRs (5-6 waves/SIMD, 10 KiB LDS!).
__global__ __launch_bounds__(256) void mx_moe_wmma_w2_scatter_2x4_kernel(
    const uint16_t* __restrict__ mid_sorted,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w2,
    const uint8_t* __restrict__  s2,
    uint16_t* __restrict__       y_pair,
    uint32_t hidden_size,
    uint32_t inter_size) {
    constexpr uint32_t BM         = 64u;
    constexpr uint32_t M_PER_WAVE = 32u;
    constexpr uint32_t M_TILES    = 2u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    if (nb * 64u >= hidden_size) return;

    alignas(16) __shared__ uint16_t s_m[2][BM][40]; // 10 KiB double-buffered!
    __shared__ uint32_t s_pair[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;  // 0..1 (32 M-rows/wave -> M_TILES=2!)
    const uint32_t n_wave = wave & 3u;  // 0..3 (16 N-cols/wave -> BN=64!)
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < BM) {
        s_pair[tid] = (tid < rows) ? static_cast<uint32_t>(pairs[s0 + tid]) : 0u;
    }
    __syncthreads();

    const uint32_t n_abs = nb * 64u + n_wave * 16u + l_idx;
    const uint32_t n_cl  = (n_abs < hidden_size) ? n_abs : (hidden_size - 1u);
    const uint32_t nb32  = inter_size >> 5;
    const uint64_t rn    = static_cast<uint64_t>(e) * hidden_size + n_cl;
    const uint8_t* __restrict__ w2_row = w2 + rn * inter_size + h_hlf * 16u;
    const uint8_t* __restrict__ s2_row = s2 + rn * nb32;

    const bool w_a16 = ((reinterpret_cast<uintptr_t>(w2) & 15ULL) == 0ULL) && ((inter_size & 15u) == 0u);
    const bool m_a16 = ((reinterpret_cast<uintptr_t>(mid_sorted) & 15ULL) == 0ULL) && ((inter_size & 7u) == 0u);

    const uint32_t ld_m0   = tid >> 2;
    const uint32_t ld_ck   = (tid & 3u) << 3;
    const uint32_t m_base  = m_wave * M_PER_WAVE;
    const uint32_t m_slice = (rows > m_base)
                           ? ((rows - m_base < M_PER_WAVE) ? (rows - m_base) : M_PER_WAVE)
                           : 0u;

    auto load_m_tile = [&](uint32_t k0, uint32_t buf) {
        const bool ok = (ld_m0 < rows) && (k0 + ld_ck < inter_size);
        *reinterpret_cast<uint4*>(&s_m[buf][ld_m0][ld_ck]) = ok
            ? bf_load8(mid_sorted + static_cast<uint64_t>(s0 + ld_m0) * inter_size + k0 + ld_ck, m_a16)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc[M_TILES] = {z8, z8};

    if (inter_size > 0u) {
        load_m_tile(0u, 0u);
        uint4    w4   = load_u4_bytes(w2_row, w_a16);
        uint32_t s_u8 = s2_row[0];
        uint4    w4_n{};
        uint32_t s_n  = 0u;
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t k0 = 0u; k0 < inter_size; k0 += 32u) {
            const uint32_t next_k   = k0 + 32u;
            const uint32_t next_buf = buf ^ 1u;
            if (next_k < inter_size) {
                load_m_tile(next_k, next_buf);
                w4_n = load_u4_bytes(w2_row + next_k, w_a16);
                s_n  = s2_row[next_k >> 5];
            }
            if (m_slice > 0u) {
                mx_wmma_accum_k32<M_TILES>(w4, s_u8, &s_m[buf][m_base][0], m_slice, h_hlf, l_idx, acc);
            }
            w4   = w4_n;
            s_u8 = s_n;
            __syncthreads();
            buf = next_buf;
        }
    }

    if (m_slice == 0u) return;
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
                for (uint32_t j = 0u; j < 8u; ++j) o[j] = f2bf_rne(acc[ms][j]);
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                    static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                    static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                    static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < hidden_size) dst[j] = f2bf_rne(acc[ms][j]);
                }
            }
        }
    }
}

// ============================================================================
// 4. Legacy Phase 2 Prefill MXFP8 MoE Helpers (Retained for `MAGNETO_MOE_FORCE_BLASLT=1`)
// ============================================================================
__global__ void mx_moe_dequant_expert_kernel(const uint8_t* w_fp8,
                                             const uint8_t* s_ue8m0,
                                             uint32_t expert_id,
                                             uint32_t nrows_per_expert,
                                             uint32_t cols,
                                             uint16_t* out_bf16) {
    const uint64_t total = static_cast<uint64_t>(nrows_per_expert) * cols;
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t row  = static_cast<uint32_t>(idx / cols);
    const uint32_t col  = static_cast<uint32_t>(idx - static_cast<uint64_t>(row) * cols);
    const uint64_t gr   = static_cast<uint64_t>(expert_id) * nrows_per_expert + row;
    const uint32_t nb32 = cols >> 5;
    const uint32_t b    = w_fp8[gr * cols + col];
    const uint32_t s    = s_ue8m0[gr * nb32 + (col >> 5)];
    if ((b & 0x7Fu) == 0x7Fu || s == 255u) {
        out_bf16[idx] = 0x7FC0u;
        return;
    }
    const float w_div256 = fp8_e4m3_div256_finite(b);
    float val;
    if (s <= 246u) {
        val = w_div256 * __uint_as_float((s + 8u) << 23);
    } else {
        val = (w_div256 * 256.0f) * __uint_as_float(s << 23);
    }
    out_bf16[idx] = f2bf_rne(val);
}

__global__ void mx_moe_prefill_situ_kernel(const float* gu_f32,
                                           const float* wts_sorted,
                                           uint32_t cnt,
                                           uint32_t inter_size,
                                           float gate_cap,
                                           float up_cap,
                                           uint16_t* mid_out) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(cnt) * inter_size;
    if (idx >= total) return;

    const uint32_t row  = static_cast<uint32_t>(idx / inter_size);
    const uint32_t col  = static_cast<uint32_t>(idx - static_cast<uint64_t>(row) * inter_size);
    const uint64_t base = static_cast<uint64_t>(row) * (2ULL * inter_size);
    mid_out[idx] = ink_situ_bf16(gu_f32[base + col], gu_f32[base + inter_size + col],
                                 wts_sorted[row], gate_cap, up_cap);
}

__global__ void mx_moe_prefill_scatter_y_kernel(const float*   y_f32,
                                                const int32_t* pairs,
                                                uint32_t cnt,
                                                uint32_t hidden_size,
                                                uint16_t* y_pair) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(cnt) * hidden_size;
    if (idx >= total) return;

    const uint32_t row = static_cast<uint32_t>(idx / hidden_size);
    const uint32_t col = static_cast<uint32_t>(idx - static_cast<uint64_t>(row) * hidden_size);
    const uint64_t pr  = static_cast<uint64_t>(pairs[row]);
    y_pair[pr * hidden_size + col] = f2bf_rne(y_f32[idx]);
}

} // namespace

// ============================================================================
// 5. Host-Callable Launcher Wrappers
// ============================================================================
void launch_mx_moe_w13_r1(void* stream, const void* x, const void* expert_ids, const void* expert_wts,
                          const void* w13, const void* s13,
                          void* mid_out, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.inter_size, 16u);
    const uint32_t gx = avoid_2048_wave_stall(p.topk, gy, 128u);
    const bool fast_aligned = ((p.hidden_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((mx_moe_w13_situ_r1_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_out), p);
    } else {
        hipLaunchKernelGGL((mx_moe_w13_situ_r1_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_out), p);
    }
}

void launch_mx_moe_w2_r1(void* stream, const void* mid_in, const void* expert_ids,
                         const void* w2, const void* s2,
                         void* y_pair, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.hidden_size, 32u);
    const uint32_t gx = avoid_2048_wave_stall(p.topk, gy, 128u);
    const bool fast_aligned = ((p.inter_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((mx_moe_w2_r1_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair), p);
    } else {
        hipLaunchKernelGGL((mx_moe_w2_r1_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair), p);
    }
}

void launch_mx_moe_w13_union(void* stream, const void* x, const void* expert_wts,
                             const void* union_buf, const void* d_u_count,
                             const void* w13, const void* s13,
                             void* mid_out, uint32_t u_max, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.inter_size, 16u);
    const uint32_t gx = avoid_2048_wave_stall(u_max, gy, 128u);
    const bool fast_aligned = ((p.hidden_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((mx_moe_w13_situ_union_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_out),
                           p);
    } else {
        hipLaunchKernelGGL((mx_moe_w13_situ_union_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_out),
                           p);
    }
}

void launch_mx_moe_w2_union(void* stream, const void* mid_in,
                            const void* union_buf, const void* d_u_count,
                            const void* w2, const void* s2,
                            void* y_pair, uint32_t u_max, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.hidden_size, 32u);
    const uint32_t gx = avoid_2048_wave_stall(u_max, gy, 128u);
    const bool fast_aligned = ((p.inter_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((mx_moe_w2_union_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair),
                           p);
    } else {
        hipLaunchKernelGGL((mx_moe_w2_union_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair),
                           p);
    }
}

void launch_mx_moe_wmma_w13_situ(void* stream,
                                 const void* mlp_in, const void* expert_wts,
                                 const void* pairs, const void* tile_map, const void* d_num_tiles,
                                 const void* w13, const void* s13,
                                 void* mid_sorted,
                                 uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                 uint32_t topk, float gate_cap, float up_cap,
                                 uint32_t bm) {
    if (max_tiles == 0u || inter_size == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    if (bm == 128u || bm == 64u) {
        const uint32_t nb_cnt = ceil_div_u32(inter_size, 64u);
        const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, 256u);
        if (bm == 128u) {
            hipLaunchKernelGGL((mx_moe_wmma_w13_situ_2x4_kernel<128u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                               static_cast<const uint16_t*>(mlp_in),
                               static_cast<const float*>(expert_wts),
                               static_cast<const int32_t*>(pairs),
                               static_cast<const uint2*>(tile_map),
                               static_cast<const uint32_t*>(d_num_tiles),
                               static_cast<const uint8_t*>(w13),
                               static_cast<const uint8_t*>(s13),
                               static_cast<uint16_t*>(mid_sorted),
                               hidden_size, inter_size, topk, gate_cap, up_cap);
        } else {
            hipLaunchKernelGGL((mx_moe_wmma_w13_situ_2x4_kernel<64u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                               static_cast<const uint16_t*>(mlp_in),
                               static_cast<const float*>(expert_wts),
                               static_cast<const int32_t*>(pairs),
                               static_cast<const uint2*>(tile_map),
                               static_cast<const uint32_t*>(d_num_tiles),
                               static_cast<const uint8_t*>(w13),
                               static_cast<const uint8_t*>(s13),
                               static_cast<uint16_t*>(mid_sorted),
                               hidden_size, inter_size, topk, gate_cap, up_cap);
        }
        return;
    }
    const uint32_t nb_cnt = ceil_div_u32(inter_size, 128u);
    const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, 256u);
    if (bm == 16u) {
        hipLaunchKernelGGL((mx_moe_wmma_w13_situ_reg_kernel<16u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mlp_in),
                           static_cast<const float*>(expert_wts),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_sorted),
                           hidden_size, inter_size, topk, gate_cap, up_cap);
    } else {
        hipLaunchKernelGGL((mx_moe_wmma_w13_situ_reg_kernel<32u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mlp_in),
                           static_cast<const float*>(expert_wts),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_sorted),
                           hidden_size, inter_size, topk, gate_cap, up_cap);
    }
}

void launch_mx_moe_wmma_w2_scatter(void* stream,
                                   const void* mid_sorted, const void* pairs,
                                   const void* tile_map, const void* d_num_tiles,
                                   const void* w2, const void* s2,
                                   void* y_pair,
                                   uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                   uint32_t bm) {
    if (max_tiles == 0u || hidden_size == 0u) return;
    const uint32_t nb_cnt = ceil_div_u32(hidden_size, 128u);
    const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, 256u);
    auto hs = static_cast<hipStream_t>(stream);
    if (bm == 16u) {
        hipLaunchKernelGGL((mx_moe_wmma_w2_scatter_reg_kernel<16u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_sorted),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair),
                           hidden_size, inter_size);
    } else if (bm == 32u) {
        hipLaunchKernelGGL((mx_moe_wmma_w2_scatter_reg_kernel<32u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_sorted),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair),
                           hidden_size, inter_size);
    } else if (bm == 128u) {
        hipLaunchKernelGGL((mx_moe_wmma_w2_scatter_reg_kernel<128u>), dim3(gx, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_sorted),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair),
                           hidden_size, inter_size);
    } else {
        const uint32_t nb_cnt64 = ceil_div_u32(hidden_size, 64u);
        const uint32_t gx64     = avoid_2048_wave_stall(nb_cnt64, max_tiles, 256u);
        hipLaunchKernelGGL(mx_moe_wmma_w2_scatter_2x4_kernel, dim3(gx64, max_tiles, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_sorted),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair),
                           hidden_size, inter_size);
    }
}

void launch_mx_moe_dequant_expert(void* stream, const void* w_fp8, const void* s_ue8m0,
                                  uint32_t expert_id, uint32_t nrows_per_expert, uint32_t cols,
                                  void* out_bf16) {
    const uint64_t total = static_cast<uint64_t>(nrows_per_expert) * cols;
    if (total == 0ULL) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255ULL) / 256ULL);
    hipLaunchKernelGGL(mx_moe_dequant_expert_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(w_fp8),
                       static_cast<const uint8_t*>(s_ue8m0),
                       expert_id, nrows_per_expert, cols,
                       static_cast<uint16_t*>(out_bf16));
}

void launch_mx_moe_prefill_situ(void* stream, const void* gu_f32, const void* wts_sorted,
                                uint32_t cnt, uint32_t inter_size,
                                float gate_cap, float up_cap, void* mid_out) {
    const uint64_t total = static_cast<uint64_t>(cnt) * inter_size;
    if (total == 0ULL) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255ULL) / 256ULL);
    hipLaunchKernelGGL(mx_moe_prefill_situ_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const float*>(gu_f32),
                       static_cast<const float*>(wts_sorted),
                       cnt, inter_size, gate_cap, up_cap,
                       static_cast<uint16_t*>(mid_out));
}

void launch_mx_moe_prefill_scatter_y(void* stream, const void* y_f32, const void* pairs,
                                     uint32_t cnt, uint32_t hidden_size, void* y_pair) {
    const uint64_t total = static_cast<uint64_t>(cnt) * hidden_size;
    if (total == 0ULL) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255ULL) / 256ULL);
    hipLaunchKernelGGL(mx_moe_prefill_scatter_y_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const float*>(y_f32),
                       static_cast<const int32_t*>(pairs),
                       cnt, hidden_size,
                       static_cast<uint16_t*>(y_pair));
}

} // namespace kernels
} // namespace magneto
