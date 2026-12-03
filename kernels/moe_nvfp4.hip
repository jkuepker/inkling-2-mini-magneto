// kernels/moe_nvfp4.hip — IEEE-Strict (`-fno-fast-math -ffp-contract=off`) Wave32 NVFP4 MoE Kernels
// + Shared Union Builder, Zero-Sync Prefill Pair/Tile Scheduler, High-Throughput Coalesced
//   `gfx1201` BF16/FP8 WMMA MoE Prefill, Zero-Spill Templated Union (`R=2..16`),
//   and GDDR6-Saturating `v_perm_b32` Decode (`R=1`)
// targeting AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, wave32).

#include "common.cuh"

#include <type_traits>

namespace magneto {
namespace kernels {

namespace {

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

constexpr uint32_t kNvLg   = 8u; // 8 lanes/row, 4 rows/wave32 (72 = 8*9 exact on H=2304)
constexpr uint32_t kNvLgW2 = 4u; // 4 lanes/row, 8 rows/wave32 (36 = 4*9 exact on I=1152)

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
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    // Exact 0-bit-diff E2M1 -> OCP E4M3FN -> hardware `v_cvt_pk_f32_fp8` -> scale -> `v_perm_b32` BF16x2
    // (cuts VALU count & peak VGPRs vs FP32 perm unpack; exact across all 16 nibbles x 256 scales!).
    const uint32_t sel_e = w_u32 & 0x07070707u;
    const uint32_t sgn_e = (w_u32 & 0x08080808u) << 4;
    const uint32_t fp8_e = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_e) | sgn_e;

    const uint32_t w_odd = w_u32 >> 4;
    const uint32_t sel_o = w_odd & 0x07070707u;
    const uint32_t sgn_o = (w_odd & 0x08080808u) << 4;
    const uint32_t fp8_o = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_o) | sgn_o;

    const uint32_t p0 = __builtin_amdgcn_perm(fp8_o, fp8_e, 0x05010400u);
    const uint32_t p1 = __builtin_amdgcn_perm(fp8_o, fp8_e, 0x07030602u);

    const v2f32 a0 = __builtin_amdgcn_cvt_pk_f32_fp8(p0, false);
    const uint32_t b0 = pack_bf16x2_exact(a0[0] * sc, a0[1] * sc);
    const v2f32 a1 = __builtin_amdgcn_cvt_pk_f32_fp8(p0, true);
    const uint32_t b1 = pack_bf16x2_exact(a1[0] * sc, a1[1] * sc);
    const v2f32 a2 = __builtin_amdgcn_cvt_pk_f32_fp8(p1, false);
    const uint32_t b2 = pack_bf16x2_exact(a2[0] * sc, a2[1] * sc);
    const v2f32 a3 = __builtin_amdgcn_cvt_pk_f32_fp8(p1, true);
    const uint32_t b3 = pack_bf16x2_exact(a3[0] * sc, a3[1] * sc);
    return make_uint4(b0, b1, b2, b3);
#else
    float4 w0, w1;
    nv_unpack8_f4_perm(w_u32, w0, w1);
    return make_uint4(
        pack_bf16x2_exact(w0.x * sc, w0.y * sc),
        pack_bf16x2_exact(w0.z * sc, w0.w * sc),
        pack_bf16x2_exact(w1.x * sc, w1.y * sc),
        pack_bf16x2_exact(w1.z * sc, w1.w * sc));
#endif
}

// Pure workgroup LDS-only barrier on gfx1201 (`s_wait_dscnt 0` + `s_barrier_signal/wait`),
// avoiding `__syncthreads()`'s `global_inv scope:SCOPE_SE` L0/L1 cache invalidation and
// `s_wait_loadcnt` drain inside read-only global -> LDS double-buffered WMMA K-loops!
__device__ __forceinline__ void nv_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Reorder 8 BF16 elements (x0,x1,x2,x3,x4,x5,x6,x7) -> (x0,x2,x4,x6, x1,x3,x5,x7) ONCE on X/M load
// so NVFP4 decode skips BOTH interleave `v_perm_b32`s on every K-step (exact bijection for dot product!).
__device__ __forceinline__ uint4 nv_perm_bf16x8_evod(uint4 x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return make_uint4(
        __builtin_amdgcn_perm(x.y, x.x, 0x05040100u),
        __builtin_amdgcn_perm(x.w, x.z, 0x05040100u),
        __builtin_amdgcn_perm(x.y, x.x, 0x07060302u),
        __builtin_amdgcn_perm(x.w, x.z, 0x07060302u));
#else
    return make_uint4(
        (x.x & 0xFFFFu) | ((x.y & 0xFFFFu) << 16),
        (x.z & 0xFFFFu) | ((x.w & 0xFFFFu) << 16),
        (x.x >> 16) | (x.y & 0xFFFF0000u),
        (x.z >> 16) | (x.w & 0xFFFF0000u));
#endif
}

// Compact 100%-branchless hardware `v_exp_f32`/`v_rcp_f32` SiTU for non-exact prefill WMMA epilogues:
// max rel err 3.3e-5 (0 BF16 diffs across all normal floats, exact NaN/+-Inf/+-0) while shrinking
// epilogue ~10x so the entire WMMA kernel stays 100% resident in gfx1201's 32 KiB L0 I-cache!
__device__ __forceinline__ float nv_wmma_fast_tanh(float x) {
    const float ax  = fabsf(x);
    const float arg = -2.8853900817779268f * fminf(ax, 30.0f);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    float e, r;
    asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(arg));
    asm("v_rcp_f32 %0, %1" : "=v"(r) : "v"(1.0f + e));
    const float t = copysignf((1.0f - e) * r, x);
#else
    const float e = exp2f(arg);
    const float t = copysignf((1.0f - e) / (1.0f + e), x);
#endif
    return (ax >= 0.01f) ? t : x;
}

__device__ __forceinline__ uint16_t nv_wmma_situ_bf16(float g_in, float u_in, float wt,
                                                      float gcap, float inv_gcap,
                                                      float ucap, float inv_ucap) {
    const float g    = rA_f32(g_in);
    const float u    = rA_f32(u_in);
    const float gc   = (gcap > 0.0f) ? (gcap * nv_wmma_fast_tanh(g * inv_gcap)) : g;
    const float uc   = (ucap > 0.0f) ? (ucap * nv_wmma_fast_tanh(u * inv_ucap)) : u;
    const float sarg = -1.4426950408889634f * g;  // sigmoid of UNCAPPED g (matches ink_situ_bf16!)
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    float se, sig;
    asm("v_exp_f32 %0, %1" : "=v"(se) : "v"(sarg));
    asm("v_rcp_f32 %0, %1" : "=v"(sig) : "v"(1.0f + se));
#else
    const float sig = 1.0f / (1.0f + exp2f(sarg));
#endif
    return f2bf_rne((gc * sig) * uc * wt);
}

// Even/odd paired NVFP4 -> BF16x8 decode matching `nv_perm_bf16x8_evod` (skips both interleave perms!).
__device__ __forceinline__ uint4 nv_decode8_to_u4_bf16_evod(uint32_t w_u32, float sc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const uint32_t sel_e = w_u32 & 0x07070707u;
    const uint32_t sgn_e = (w_u32 & 0x08080808u) << 4;
    const uint32_t fp8_e = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_e) | sgn_e;

    const uint32_t w_odd = w_u32 >> 4;
    const uint32_t sel_o = w_odd & 0x07070707u;
    const uint32_t sgn_o = (w_odd & 0x08080808u) << 4;
    const uint32_t fp8_o = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_o) | sgn_o;

    const v2f32 a0 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8_e, false);
    const v2f32 a1 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8_e, true);
    const v2f32 a2 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8_o, false);
    const v2f32 a3 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8_o, true);
    return make_uint4(
        pack_bf16x2_exact(a0[0] * sc, a0[1] * sc),
        pack_bf16x2_exact(a1[0] * sc, a1[1] * sc),
        pack_bf16x2_exact(a2[0] * sc, a2[1] * sc),
        pack_bf16x2_exact(a3[0] * sc, a3[1] * sc));
#else
    float4 w0, w1;
    nv_unpack8_f4_perm(w_u32, w0, w1);
    return make_uint4(
        pack_bf16x2_exact(w0.x * sc, w0.z * sc),
        pack_bf16x2_exact(w1.x * sc, w1.z * sc),
        pack_bf16x2_exact(w0.y * sc, w0.w * sc),
        pack_bf16x2_exact(w1.y * sc, w1.w * sc));
#endif
}

// Hardware 2-cycle `v_cvt_pk_fp8_f32` pack of 4 finite FP32 values into 4 OCP E4M3FN bytes
// (clamped to [-448, 448] so rounding never produces 0x7F NaN on finite inputs).
__device__ __forceinline__ uint32_t nv_pack4_f32_to_fp8_u32(float a, float b, float c, float d);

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

__device__ __forceinline__ uint32_t nv_pack4_f32_to_fp8_u32(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const float ca = fminf(fmaxf(a, -448.0f), 448.0f);
    const float cb = fminf(fmaxf(b, -448.0f), 448.0f);
    const float cc = fminf(fmaxf(c, -448.0f), 448.0f);
    const float cd = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0u, false);
    pk          = __builtin_amdgcn_cvt_pk_fp8_f32(cc, cd, pk, true);
    return pk;
#else
    return fp8_e4m3_encode_rne_dev(a)
         | (fp8_e4m3_encode_rne_dev(b) << 8)
         | (fp8_e4m3_encode_rne_dev(c) << 16)
         | (fp8_e4m3_encode_rne_dev(d) << 24);
#endif
}

// ============================================================================
// 1. On-Device Unique Active Expert Union Builder (`R = 1..16`, Option A ABI)
//    Writes 16 B `UnionTableHeader` + `UnionEntry[u_count]` (24 B each) + `*d_u_count`.
// ============================================================================
__global__ __launch_bounds__(128) void moe_build_union_kernel(const int32_t* __restrict__ expert_ids,
                                                              uint8_t* __restrict__       union_buf,
                                                              uint32_t* __restrict__      d_u_count,
                                                              uint32_t num_rows,
                                                              uint32_t num_experts,
                                                              uint32_t topk) {
    __shared__ int32_t  s_ids[128];
    __shared__ uint32_t s_sg_sum[4];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t R    = (num_rows < 16u) ? num_rows : 16u;
    const uint32_t E    = (num_experts < 128u) ? num_experts : 128u;
    const uint32_t RK   = R * topk;
    const bool use_lds  = (RK <= 128u);

    if (use_lds && tid < RK) {
        s_ids[tid] = expert_ids[tid];
    }
    nv_lds_barrier();

    auto get_id = [&](uint32_t idx) -> int32_t {
        return use_lds ? s_ids[idx] : expert_ids[idx];
    };

    // Pass 1: compute max_dup AND capture occ==0 (row_mask0 + register-packed slots s0..s3, ZERO alloca!)
    uint32_t max_dup   = 0u;
    uint32_t row_mask0 = 0u;
    uint32_t s0 = 0xFFFFFFFFu, s1 = 0xFFFFFFFFu, s2 = 0xFFFFFFFFu, s3 = 0xFFFFFFFFu;
    if (tid < E) {
        const int32_t my_e = static_cast<int32_t>(tid);
        for (uint32_t r = 0u; r < R; ++r) {
            uint32_t dup = 0u;
            const uint32_t base = r * topk;
            for (uint32_t k = 0u; k < topk; ++k) {
                if (get_id(base + k) == my_e) {
                    if (dup == 0u) {
                        row_mask0 |= (1u << r);
                        const uint32_t sh  = (r & 3u) * 8u;
                        const uint32_t clr = ~(0xFFu << sh);
                        const uint32_t val = (k & 0xFFu) << sh;
                        if (r < 4u)       s0 = (s0 & clr) | val;
                        else if (r < 8u)  s1 = (s1 & clr) | val;
                        else if (r < 12u) s2 = (s2 & clr) | val;
                        else              s3 = (s3 & clr) | val;
                    }
                    ++dup;
                }
            }
            if (dup > max_dup) max_dup = dup;
        }
    }

    const uint32_t sg_pre = wave32_excl_scan_u32(max_dup, lane);
    const uint32_t sg_tot = wave32_sum_u32(max_dup);
    if (lane == 0u) s_sg_sum[sg] = sg_tot;
    nv_lds_barrier();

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
        if (out_idx < 128u) {
            UnionEntry& dst = entries[out_idx];
            dst.expert_id   = tid;
            dst.row_mask    = row_mask0;
            auto* sp        = reinterpret_cast<uint32_t*>(dst.slot_for_row);
            sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3;
        }
        ++out_idx;

        if (__builtin_expect(max_dup > 1u, 0)) {
            const int32_t my_e = static_cast<int32_t>(tid);
            for (uint32_t occ = 1u; occ < max_dup; ++occ) {
                uint32_t rm = 0u;
                uint32_t o0 = 0xFFFFFFFFu, o1 = 0xFFFFFFFFu, o2 = 0xFFFFFFFFu, o3 = 0xFFFFFFFFu;
                for (uint32_t r = 0u; r < R; ++r) {
                    uint32_t seen = 0u;
                    const uint32_t base = r * topk;
                    for (uint32_t k = 0u; k < topk; ++k) {
                        if (get_id(base + k) == my_e) {
                            if (seen == occ) {
                                rm |= (1u << r);
                                const uint32_t sh  = (r & 3u) * 8u;
                                const uint32_t clr = ~(0xFFu << sh);
                                const uint32_t val = (k & 0xFFu) << sh;
                                if (r < 4u)       o0 = (o0 & clr) | val;
                                else if (r < 8u)  o1 = (o1 & clr) | val;
                                else if (r < 12u) o2 = (o2 & clr) | val;
                                else              o3 = (o3 & clr) | val;
                                break;
                            }
                            ++seen;
                        }
                    }
                }
                if (out_idx < 128u) {
                    UnionEntry& dst = entries[out_idx];
                    dst.expert_id   = tid;
                    dst.row_mask    = rm;
                    auto* sp        = reinterpret_cast<uint32_t*>(dst.slot_for_row);
                    sp[0] = o0; sp[1] = o1; sp[2] = o2; sp[3] = o3;
                }
                ++out_idx;
            }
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
    nv_lds_barrier();

    const uint32_t i_start = static_cast<uint32_t>((static_cast<uint64_t>(sg) * P) / 8ULL);
    const uint32_t i_end   = static_cast<uint32_t>((static_cast<uint64_t>(sg + 1u) * P) / 8ULL);
    for (uint32_t i = i_start + lane; i < i_end; i += kWaveSize) {
        const int32_t id = expert_ids[i];
        if (id >= 0 && static_cast<uint32_t>(id) < E) {
            atomicAdd(&sg_cnt[sg][static_cast<uint32_t>(id)], 1u);
        }
    }
    nv_lds_barrier();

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
    nv_lds_barrier();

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
    nv_lds_barrier();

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

__global__ __launch_bounds__(32) void moe_gather_tail_kernel(const uint16_t* __restrict__   y_pair,
                                                             const int32_t* __restrict__    expert_ids,
                                                             uint16_t* __restrict__         out_moe,
                                                             const uint16_t* __restrict__   sconv_w,
                                                             uint16_t* __restrict__         conv_ring,
                                                             const uint16_t* __restrict__   attn_out,
                                                             uint16_t* __restrict__         blocks,
                                                             uint16_t* __restrict__         partial,
                                                             const StepParams* __restrict__ step_params,
                                                             MoeSimtParams                  p) {
    __shared__ int32_t s_ids[128];

    const uint32_t tid = threadIdx.x;
    const uint32_t c   = blockIdx.x * blockDim.x + tid;
    const uint32_t H   = p.hidden_size;
    const uint32_t R   = (p.num_rows < 16u) ? p.num_rows : 16u;
    const uint32_t K   = p.topk;
    const uint32_t RK  = R * K;
    const bool use_lds = (R > 1u) && (RK <= 128u);
    if (use_lds) {
        for (uint32_t i = tid; i < RK; i += 32u) {
            s_ids[i] = expert_ids[i];
        }
        nv_lds_barrier();
    }
    if (c >= H) return;

    const uint32_t E          = p.num_experts;
    const bool fuse_tail      = (p.flags & 1u) != 0u;
    const bool is_block_first = (p.flags & 2u) != 0u;
    const bool has_tree_conv  = (p.flags & 32u) != 0u;
    auto get_id = [&](uint32_t idx) -> int32_t {
        return use_lds ? s_ids[idx] : expert_ids[idx];
    };

    // Fast path for single-token decode (R == 1): zero moe_col[16] register pressure!
    if (R == 1u) {
        float sum_c = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            const int32_t id = get_id(k);
            if (id < 0 || static_cast<uint32_t>(id) >= E) continue;
            sum_c += bf2f(y_pair[static_cast<uint64_t>(k) * H + c]);
        }
        const uint16_t m_bf = f2bf_rne(sum_c);
        if (!fuse_tail) {
            out_moe[c] = m_bf;
            return;
        }
        const uint32_t pos0 = (step_params != nullptr) ? step_params->pos0 : p.pos0;
        const uint32_t Rr   = (p.ring_rows >= 4u) ? p.ring_rows : 19u;
        const int32_t  q1   = static_cast<int32_t>(pos0) - 1;
        const int32_t  q2   = static_cast<int32_t>(pos0) - 2;
        const int32_t  q3   = static_cast<int32_t>(pos0) - 3;
        const float    x0   = bf2f(m_bf);
        const float    x1   = (q1 >= 0) ? bf2f(conv_ring[static_cast<uint64_t>(static_cast<uint32_t>(q1) % Rr) * H + c]) : 0.0f;
        const float    x2   = (q2 >= 0) ? bf2f(conv_ring[static_cast<uint64_t>(static_cast<uint32_t>(q2) % Rr) * H + c]) : 0.0f;
        const float    x3   = (q3 >= 0) ? bf2f(conv_ring[static_cast<uint64_t>(static_cast<uint32_t>(q3) % Rr) * H + c]) : 0.0f;

        float conv_sum = fmaf(bf2f(sconv_w[0ULL * H + c]), x0, x0);
        conv_sum = fmaf(bf2f(sconv_w[1ULL * H + c]), x1, conv_sum);
        conv_sum = fmaf(bf2f(sconv_w[2ULL * H + c]), x2, conv_sum);
        conv_sum = fmaf(bf2f(sconv_w[3ULL * H + c]), x3, conv_sum);
        const uint16_t mc_bf = f2bf_rne(conv_sum * kInvSqrt5);
        const float    mc_f  = bf2f(mc_bf);

        conv_ring[static_cast<uint64_t>(pos0 % Rr) * H + c] = m_bf;
        const float    a_f   = bf2f(attn_out[c]);
        const uint16_t p_old = partial[c];
        if (is_block_first) {
            blocks[static_cast<uint64_t>(p.num_blocks) * H + c] = p_old;
            partial[c] = f2bf_rne(a_f + mc_f);
        } else {
            partial[c] = f2bf_rne((bf2f(p_old) + a_f) + mc_f);
        }
        return;
    }

    uint16_t moe_col[16];
    for (uint32_t r = 0u; r < R; ++r) {
        float sum_c = 0.0f;
        const uint32_t id_base = r * K;
        for (uint32_t k = 0u; k < K; ++k) {
            const int32_t id = get_id(id_base + k);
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
__global__ __launch_bounds__(128, 6) void nv_moe_w13_situ_r1_kernel(const uint16_t* __restrict__ x,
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

    const uint64_t e_row_base = static_cast<uint64_t>(e) * 2ULL * I;
    const uint8_t* __restrict__ wg_base = w13 + e_row_base * roww;
    const uint8_t* __restrict__ wu_base = w13 + (e_row_base + I) * roww;
    const uint8_t* __restrict__ sg_base = s13 + e_row_base * nb16;
    const uint8_t* __restrict__ su_base = s13 + (e_row_base + I) * nb16;
    const uint32_t r_w_off   = r * roww;
    const uint32_t r_s_off   = r * nb16;

    float ag = 0.0f, au = 0.0f;
    if constexpr (FAST_ALIGNED) {
        // Gate-then-Up ping-pong prefetch: 2x longer GDDR6 latency hiding for BOTH wu4 and wg4_n,
        // re-reading 4.5 KiB L1-resident x so live VGPRs drop 96 -> <= 64 (6 WGs/CU = 24 waves/CU!),
        // strictly 0-bit-diff vs union (identical c=li,li+8,... FMA order)!
        const uint4* __restrict__ x4p = reinterpret_cast<const uint4*>(x);
        if (li < nc32) {
            uint4    wg4 = *reinterpret_cast<const uint4*>(wg_base + r_w_off + li * 16u);
            uint16_t sg2 = *reinterpret_cast<const uint16_t*>(sg_base + r_s_off + li * 2u);
            #pragma nounroll
            for (uint32_t c = li; c < nc32; c += kNvLg) {
                const uint4    wu4 = *reinterpret_cast<const uint4*>(wu_base + r_w_off + c * 16u);
                const uint16_t su2 = *reinterpret_cast<const uint16_t*>(su_base + r_s_off + c * 2u);
                const float2   scg = nv_fp8_e4m3x2_to_f32x2(sg2);
                float4 w0, w1;
                {
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(wg4.x, w0, w1);
                    nv_dot8_init_u4(w0, w1, x4p[4u * c + 0u], p0, p1, p2, p3);
                    nv_unpack8_f4_perm(wg4.y, w0, w1);
                    ag = nv_dot8_finish_u4(w0, w1, x4p[4u * c + 1u], scg.x, p0, p1, p2, p3, ag);
                }
                {
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(nv_tie_after(wg4.z, ag), w0, w1);
                    nv_dot8_init_u4(w0, w1, x4p[4u * c + 2u], p0, p1, p2, p3);
                    nv_unpack8_f4_perm(nv_tie_after(wg4.w, ag), w0, w1);
                    ag = nv_dot8_finish_u4(w0, w1, x4p[4u * c + 3u], scg.y, p0, p1, p2, p3, ag);
                }
                const uint32_t c_nxt = c + kNvLg;
                uint4    wg4_n{};
                uint16_t sg2_n = 0u;
                if (c_nxt < nc32) {
                    wg4_n = *reinterpret_cast<const uint4*>(wg_base + r_w_off + c_nxt * 16u);
                    sg2_n = *reinterpret_cast<const uint16_t*>(sg_base + r_s_off + c_nxt * 2u);
                }
                const float2 scu = nv_fp8_e4m3x2_to_f32x2(nv_tie_after(su2, ag));
                {
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(nv_tie_after(wu4.x, ag), w0, w1);
                    nv_dot8_init_u4(w0, w1, x4p[4u * c + 0u], p0, p1, p2, p3);
                    nv_unpack8_f4_perm(nv_tie_after(wu4.y, ag), w0, w1);
                    au = nv_dot8_finish_u4(w0, w1, x4p[4u * c + 1u], scu.x, p0, p1, p2, p3, au);
                }
                {
                    float p0, p1, p2, p3;
                    nv_unpack8_f4_perm(nv_tie_after(wu4.z, au), w0, w1);
                    nv_dot8_init_u4(w0, w1, x4p[4u * c + 2u], p0, p1, p2, p3);
                    nv_unpack8_f4_perm(nv_tie_after(wu4.w, au), w0, w1);
                    au = nv_dot8_finish_u4(w0, w1, x4p[4u * c + 3u], scu.y, p0, p1, p2, p3, au);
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
__global__ __launch_bounds__(128, 6) void nv_moe_w2_r1_kernel(const uint16_t* __restrict__ mid_in,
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
    const uint32_t li   = lane & 3u;
    const uint32_t n    = blockIdx.y * 32u + sg * 8u + (lane >> 2); // 4 lanes/row, 32 rows/WG -> 576 WGs = 9.0/CU, 36/4 = 9 exact iters!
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
            for (uint32_t c = li; c < nc32; c += kNvLgW2) {
                const uint32_t c_nxt = c + kNvLgW2;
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
                    nv_unpack8_f4_perm(nv_tie_after(w4.z, acc), w0, w1);
                    nv_dot8_init_u4(w0, w1, m4p[4u * c + 2u], p0, p1, p2, p3);
                    nv_unpack8_f4_perm(nv_tie_after(w4.w, acc), w0, w1);
                    acc = nv_dot8_finish_u4(w0, w1, m4p[4u * c + 3u], sc.y, p0, p1, p2, p3, acc);
                }
                w4 = w4_n; s16 = s16_n;
            }
        }
    } else {
        for (uint32_t c = li; c < nc32; c += kNvLgW2) {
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

    acc = group4_sum(acc);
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
            for (uint32_t c = li; c < nc32; c += kNvLgW2) {
                const uint32_t cn = c + kNvLgW2;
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
            for (uint32_t c = li; c < nc32; c += kNvLgW2) {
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
        const float tot = group4_sum(acc[q]);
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
    if (m_rem == 0u || e >= p.num_experts || blockIdx.y * 32u >= H) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t sg     = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t li     = lane & 3u;
    const uint32_t n      = blockIdx.y * 32u + sg * 8u + (lane >> 2);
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
// 6. Phase 5b Pipelined Coalesced LDS-Staged `gfx1201` BF16 WMMA NVFP4 MoE (`BM = 16/32/64/128`)
//    - Register-staged async global->VGPR loads overlapped with ALL current-iteration WMMAs,
//      storing prefetched tiles to next LDS buffer only AFTER WMMAs (zero `s_wait_loadcnt` before compute!).
//    - Pure workgroup `nv_lds_barrier()` (`s_wait_dscnt 0` + `s_barrier`, zero `global_inv` L0/L1 flushes!).
//    - `M_TILES = 4` on `BM = 64` (128T) and `BM = 128` (256T) halves NVFP4 decode VALU per WMMA;
//      `w2<128>` uses `BN = 128` (`N_TILES = 2`) halving `mid_sorted` traffic & `s_m` LDS reads!
//    - Even/odd `s_x`/`s_m` permute removes 2 `v_perm_b32`/decode; zero `if (ms*16 < m_slice)` branches;
//      preloaded `xf[M_TILES]` hides `ds_load_b128` behind decode; compact hardware `nv_wmma_situ_bf16`
//      keeps the entire kernel inside `gfx1201`'s 32 KiB L0 I-cache!
// ============================================================================
__device__ __forceinline__ uint4 nv_load_w_k128_u4(const uint8_t* __restrict__ w_base,
                                                   uint64_t row_idx, uint64_t row_w_b,
                                                   uint32_t k_blk, uint32_t c4, uint32_t K, bool w_a16) {
    const uint32_t kc = k_blk + c4 * 32u;
    if (kc + 32u <= K) {
        return load_u4_bytes(w_base + row_idx * row_w_b + (static_cast<uint64_t>(kc) >> 1), w_a16);
    }
    if (kc < K) {
        const uint2 lo = load_u2_bytes(w_base + row_idx * row_w_b + (static_cast<uint64_t>(kc) >> 1), false);
        return make_uint4(lo.x, lo.y, 0u, 0u);
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ uint2 nv_load_s_k128_u2(const uint8_t* __restrict__ s_base,
                                                   uint64_t row_idx, uint32_t nb16,
                                                   uint32_t k_blk, bool s_a8) {
    const uint32_t u0 = k_blk >> 4;
    const uint8_t* sr = s_base + row_idx * nb16;
    if (u0 + 8u <= nb16) {
        return load_u2_bytes(sr + u0, s_a8);
    }
    uint32_t lo = 0u, hi = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (u0 + j < nb16) lo |= static_cast<uint32_t>(sr[u0 + j]) << (j * 8u);
        if (u0 + 4u + j < nb16) hi |= static_cast<uint32_t>(sr[u0 + 4u + j]) << (j * 8u);
    }
    return make_uint2(lo, hi);
}

__device__ __forceinline__ uint32_t nv_load_s_k64_u32(const uint8_t* __restrict__ s_base,
                                                      uint64_t row_idx, uint32_t nb16,
                                                      uint32_t k_blk, bool s_a4) {
    const uint32_t u0 = k_blk >> 4;
    const uint8_t* sr = s_base + row_idx * nb16;
    if (u0 + 4u <= nb16) {
        if (s_a4) return *reinterpret_cast<const uint32_t*>(sr + u0);
        return static_cast<uint32_t>(sr[u0]) |
               (static_cast<uint32_t>(sr[u0 + 1u]) << 8) |
               (static_cast<uint32_t>(sr[u0 + 2u]) << 16) |
               (static_cast<uint32_t>(sr[u0 + 3u]) << 24);
    }
    uint32_t lo = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (u0 + j < nb16) lo |= static_cast<uint32_t>(sr[u0 + j]) << (j * 8u);
    }
    return lo;
}

template <uint32_t BM>
__global__ __launch_bounds__((BM == 128u) ? 256u : 128u)
void nv_moe_wmma_w13_situ_coalesced_kernel(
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
    static_assert(BM == 16u || BM == 32u || BM == 64u || BM == 128u, "BM must be 16, 32, 64, or 128");
    constexpr uint32_t M_WAVES    = (BM == 128u) ? 2u : 1u;
    constexpr uint32_t N_WAVES    = 4u;
    constexpr uint32_t NTHREADS   = M_WAVES * N_WAVES * 32u;
    constexpr uint32_t M_PER_WAVE = BM / M_WAVES;
    constexpr uint32_t M_TILES    = M_PER_WAVE / 16u; // 1, 2, 4, 4!
    constexpr uint32_t X_STEP     = NTHREADS / 4u;    // 32 (128T) or 64 (256T)
    constexpr uint32_t X_ITERS    = (BM + X_STEP - 1u) / X_STEP; // 1 (16/32), 2 (64/128)

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    const uint32_t n0 = nb * 64u;
    if (n0 >= inter_size) return;

    alignas(16) __shared__ uint4    s_x[2][BM][4];   // 2/4/8/16 KiB double-buffered, XOR-swizzled, ev/od permuted
    alignas(16) __shared__ uint4    s_wg[2][64][2];  // 4 KiB double-buffered coalesced BK_W=64 gate weights
    alignas(16) __shared__ uint4    s_wu[2][64][2];  // 4 KiB double-buffered coalesced BK_W=64 up weights
    alignas(4)  __shared__ uint32_t s_sg[2][64];     // 0.5 KiB double-buffered gate scales (4/row)
    alignas(4)  __shared__ uint32_t s_su[2][64];     // 0.5 KiB double-buffered up scales (4/row)
    __shared__ uint32_t             s_tok[BM];
    __shared__ float                s_wt[BM];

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
    nv_lds_barrier();

    const uint32_t nb16    = hidden_size >> 4;
    const uint64_t row_w_b = static_cast<uint64_t>(nb16) * 8ULL;
    const uint64_t e_base  = static_cast<uint64_t>(e) * 2ULL * inter_size;
    const bool     w_a16   = ((reinterpret_cast<uintptr_t>(w13) & 15ULL) == 0ULL) && ((hidden_size & 31u) == 0u);
    const bool     s_a4    = ((reinterpret_cast<uintptr_t>(s13) & 3ULL) == 0ULL) && ((nb16 & 3u) == 0u);
    const bool     x_a16   = ((reinterpret_cast<uintptr_t>(mlp_in) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u);

    const uint32_t ld_m0  = tid >> 2;
    const uint32_t ld_c4  = tid & 3u;
    const uint32_t ld_ck  = ld_c4 << 3;
    const uint32_t m_base = m_wave * M_PER_WAVE;

    // Precompute token base pointers for X loads (avoids repeated s_tok LDS reads inside K-loop!)
    const uint16_t* x_ptrs[X_ITERS];
    bool            x_ok[X_ITERS];
    #pragma unroll
    for (uint32_t q = 0u; q < X_ITERS; ++q) {
        const uint32_t m = ld_m0 + q * X_STEP;
        x_ok[q]   = (m < rows) && (m < BM);
        x_ptrs[q] = x_ok[q] ? (mlp_in + static_cast<uint64_t>(s_tok[m]) * hidden_size + ld_ck) : mlp_in;
    }

    // Precompute weight & scale row pointers for BK_W=64 (256T: 1 uint4/thread; 128T: 2 uint4/thread)
    const uint32_t wr_loc = (NTHREADS == 256u) ? ((tid & 127u) >> 1) : (tid >> 1);
    const uint32_t wc2    = tid & 1u;
    const bool     w_is_u = (NTHREADS == 256u) && (wave >= 4u);
    const uint32_t wn_cl  = (n0 + wr_loc < inter_size) ? (n0 + wr_loc) : (inter_size - 1u);
    const uint64_t wg_rg  = e_base + (w_is_u ? static_cast<uint64_t>(inter_size) : 0ULL) + wn_cl;
    const uint64_t wu_rg  = e_base + static_cast<uint64_t>(inter_size) + wn_cl;

    const bool     s_is_u = (wave >= 2u);
    const uint32_t sr_loc = tid & 63u;
    const uint32_t sn_cl  = (n0 + sr_loc < inter_size) ? (n0 + sr_loc) : (inter_size - 1u);
    const uint64_t s_rg   = e_base + (s_is_u ? static_cast<uint64_t>(inter_size) : 0ULL) + sn_cl;

    const uint8_t* wg_ptr = w13 + wg_rg * row_w_b + static_cast<uint64_t>(wc2) * 16ULL;
    [[maybe_unused]] const uint8_t* wu_ptr = w13 + wu_rg * row_w_b + static_cast<uint64_t>(wc2) * 16ULL;
    const uint8_t* s_ptr  = s13 + s_rg * nb16;

    auto store_x_k32 = [&](const uint4 (&px)[X_ITERS], uint32_t buf) {
        #pragma unroll
        for (uint32_t q = 0u; q < X_ITERS; ++q) {
            const uint32_t m = ld_m0 + q * X_STEP;
            if (m < BM) {
                s_x[buf][m][ld_c4 ^ ((m >> 1) & 3u)] = nv_perm_bf16x8_evod(px[q]);
            }
        }
    };

    auto store_w_k64 = [&](uint4 pw0, uint4 pw1, uint32_t ps, uint32_t wb) {
        const uint32_t c_sw = wc2 ^ ((wr_loc >> 2) & 1u);
        if constexpr (NTHREADS == 256u) {
            if (!w_is_u) s_wg[wb][wr_loc][c_sw] = pw0;
            else         s_wu[wb][wr_loc][c_sw] = pw0;
        } else {
            s_wg[wb][wr_loc][c_sw] = pw0;
            s_wu[wb][wr_loc][c_sw] = pw1;
        }
        if (wave < 4u) {
            if (!s_is_u) s_sg[wb][sr_loc] = ps;
            else         s_su[wb][sr_loc] = ps;
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc_g[M_TILES], acc_u[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_g[ms] = z8;
        acc_u[ms] = z8;
    }

    auto run_k_loop = [&]<bool FAST_K>() {
        auto fetch_x = [&](uint32_t k_cur, uint4 (&px)[X_ITERS]) {
            if constexpr (FAST_K) {
                #pragma unroll
                for (uint32_t q = 0u; q < X_ITERS; ++q) {
                    px[q] = x_ok[q] ? *reinterpret_cast<const uint4*>(x_ptrs[q] + k_cur)
                                    : make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                const bool k_ok = (k_cur + ld_ck < hidden_size);
                #pragma unroll
                for (uint32_t q = 0u; q < X_ITERS; ++q) {
                    px[q] = (x_ok[q] && k_ok) ? bf_load8(x_ptrs[q] + k_cur, x_a16)
                                              : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto fetch_w = [&](uint32_t k_blk, uint4& pw0, uint4& pw1, uint32_t& ps) {
            if constexpr (FAST_K) {
                pw0 = *reinterpret_cast<const uint4*>(wg_ptr + (k_blk >> 1));
                if constexpr (NTHREADS == 128u) {
                    pw1 = *reinterpret_cast<const uint4*>(wu_ptr + (k_blk >> 1));
                }
                if (wave < 4u) {
                    ps = *reinterpret_cast<const uint32_t*>(s_ptr + (k_blk >> 4));
                }
            } else {
                pw0 = nv_load_w_k128_u4(w13, wg_rg, row_w_b, k_blk, wc2, hidden_size, w_a16);
                if constexpr (NTHREADS == 128u) {
                    pw1 = nv_load_w_k128_u4(w13, wu_rg, row_w_b, k_blk, wc2, hidden_size, w_a16);
                }
                if (wave < 4u) {
                    ps = nv_load_s_k64_u32(s13, s_rg, nb16, k_blk, s_a4);
                }
            }
        };

        uint4    px[X_ITERS];
        uint4    pw0{}, pw1{};
        uint32_t ps = 0u;
        fetch_w(0u, pw0, pw1, ps);
        fetch_x(0u, px);
        store_w_k64(pw0, pw1, ps, 0u);
        store_x_k32(px, 0u);
        nv_lds_barrier();

        uint32_t x_buf = 0u, w_buf = 0u;
        const uint32_t w_row = n_wave * 16u + l_idx;
        const uint32_t w_rsh = (w_row >> 2) & 1u;

        for (uint32_t k_blk = 0u; k_blk < hidden_size; k_blk += 64u) {
            const uint32_t next_k_blk = k_blk + 64u;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t k_cur = k_blk + sub * 32u;
                if constexpr (!FAST_K) {
                    if (k_cur >= hidden_size) break;
                }
                const uint32_t next_k   = k_cur + 32u;
                const uint32_t next_buf = x_buf ^ 1u;
                const bool     has_nx   = (next_k < hidden_size);
                const bool     has_nw   = (sub == 0u) && (next_k_blk < hidden_size);

                // 1. Issue async global loads into VGPRs BEFORE WMMAs (100% hidden behind compute!)
                if (has_nx) fetch_x(next_k, px);
                if (has_nw) fetch_w(next_k_blk, pw0, pw1, ps);

                // 2. Read current BK=32 weights + scales from LDS
                const uint32_t  c_swiz = sub ^ w_rsh;
                const uint32_t* wgp    = reinterpret_cast<const uint32_t*>(&s_wg[w_buf][w_row][c_swiz]);
                const uint32_t* wup    = reinterpret_cast<const uint32_t*>(&s_wu[w_buf][w_row][c_swiz]);
                const uint32_t  wg0    = wgp[h_hlf];
                const uint32_t  wg1    = wgp[2u + h_hlf];
                const uint32_t  wu0    = wup[h_hlf];
                const uint32_t  wu1    = wup[2u + h_hlf];
                const uint32_t  sgw    = s_sg[w_buf][w_row];
                const uint32_t  suw    = s_su[w_buf][w_row];
                const float2    scg    = nv_fp8_e4m3x2_to_f32x2((sub == 0u) ? (sgw & 0xFFFFu) : (sgw >> 16));
                const float2    scu    = nv_fp8_e4m3x2_to_f32x2((sub == 0u) ? (suw & 0xFFFFu) : (suw >> 16));

                // 3. ks = 0: issue all M_TILES ds_load_b128 BEFORE decode, then stream back-to-back WMMAs!
                {
                    v8bf16 xf[M_TILES];
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        const uint32_t mr = m_base + ms * 16u + l_idx;
                        xf[ms] = u4_to_v8bf16(s_x[x_buf][mr][h_hlf ^ ((mr >> 1) & 3u)]);
                    }
                    const v8bf16 wgf = u4_to_v8bf16(nv_decode8_to_u4_bf16_evod(wg0, scg.x));
                    const v8bf16 wuf = u4_to_v8bf16(nv_decode8_to_u4_bf16_evod(wu0, scu.x));
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        acc_g[ms] = wmma_bf16_16x16x16(wgf, xf[ms], acc_g[ms]);
                        acc_u[ms] = wmma_bf16_16x16x16(wuf, xf[ms], acc_u[ms]);
                    }
                }
                // 4. ks = 1:
                {
                    v8bf16 xf[M_TILES];
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        const uint32_t mr = m_base + ms * 16u + l_idx;
                        xf[ms] = u4_to_v8bf16(s_x[x_buf][mr][(2u + h_hlf) ^ ((mr >> 1) & 3u)]);
                    }
                    const v8bf16 wgf = u4_to_v8bf16(nv_decode8_to_u4_bf16_evod(wg1, scg.y));
                    const v8bf16 wuf = u4_to_v8bf16(nv_decode8_to_u4_bf16_evod(wu1, scu.y));
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        acc_g[ms] = wmma_bf16_16x16x16(wgf, xf[ms], acc_g[ms]);
                        acc_u[ms] = wmma_bf16_16x16x16(wuf, xf[ms], acc_u[ms]);
                    }
                }

                // 5. Commit prefetched VGPRs to next LDS buffer AFTER WMMAs & sync LDS only!
                if (has_nx) store_x_k32(px, next_buf);
                if (has_nw) store_w_k64(pw0, pw1, ps, w_buf ^ 1u);
                if (has_nx) {
                    nv_lds_barrier();
                    x_buf = next_buf;
                }
            }
            w_buf ^= 1u;
        }
    };

    if (hidden_size > 0u) {
        if (w_a16 && s_a4 && x_a16 && ((hidden_size & 63u) == 0u)) {
            run_k_loop.template operator()<true>();
        } else {
            run_k_loop.template operator()<false>();
        }
    }

    const float    gs_g     = nv_global_scale(amax13[amax_pair ? (2u * e) : e], outer_denom);
    const float    gs_u     = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], outer_denom);
    const float    inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
    const float    inv_ucap = (up_cap > 0.0f) ? (1.0f / up_cap) : 0.0f;
    const uint32_t col0     = n0 + n_wave * 16u + h_hlf * 8u;
    if (col0 >= inter_size) return;

    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t m_loc = m_base + ms * 16u + l_idx;
        if (m_loc < rows) {
            const float wt = s_wt[m_loc];
            uint16_t o[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                o[j] = nv_wmma_situ_bf16(acc_g[ms][j] * gs_g, acc_u[ms][j] * gs_u, wt,
                                         gate_cap, inv_gcap, up_cap, inv_ucap);
            }
            uint16_t* dst = mid_sorted + static_cast<uint64_t>(s0 + m_loc) * inter_size + col0;
            if (col0 + 8u <= inter_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                    static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                    static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                    static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < inter_size) dst[j] = o[j];
                }
            }
        }
    }
}

template <uint32_t BM>
__global__ __launch_bounds__((BM == 128u) ? 256u : 128u)
void nv_moe_wmma_w2_scatter_coalesced_kernel(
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
    static_assert(BM == 16u || BM == 32u || BM == 64u || BM == 128u, "BM must be 16, 32, 64, or 128");
    constexpr uint32_t M_WAVES    = (BM == 128u) ? 2u : 1u;
    constexpr uint32_t N_WAVES    = 4u;
    constexpr uint32_t N_TILES    = (BM == 128u) ? 2u : 1u; // BN=128 at BM=128 halves mid_sorted traffic!
    constexpr uint32_t BN         = N_WAVES * N_TILES * 16u;
    constexpr uint32_t NTHREADS   = M_WAVES * N_WAVES * 32u;
    constexpr uint32_t M_PER_WAVE = BM / M_WAVES;
    constexpr uint32_t M_TILES    = M_PER_WAVE / 16u;
    constexpr uint32_t M_STEP     = NTHREADS / 4u;
    constexpr uint32_t M_ITERS    = (BM + M_STEP - 1u) / M_STEP;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    const uint32_t n0 = nb * BN;
    if (n0 >= hidden_size) return;

    alignas(16) __shared__ uint4    s_m[2][BM][4];   // 2/4/8/16 KiB double-buffered, XOR-swizzled, ev/od permuted
    alignas(16) __shared__ uint4    s_w[2][BN][2];   // 4/8 KiB double-buffered coalesced BK_W=64 weights
    alignas(4)  __shared__ uint32_t s_s[2][BN];      // 0.5/1 KiB double-buffered E4M3 scales (4/row)
    __shared__ uint32_t             s_pair[BM];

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

    if (tid < BM) {
        s_pair[tid] = (tid < rows) ? static_cast<uint32_t>(pairs[s0 + tid]) : 0u;
    }
    nv_lds_barrier();

    const uint32_t nb16    = inter_size >> 4;
    const uint64_t row_w_b = static_cast<uint64_t>(nb16) * 8ULL;
    const uint64_t e_base  = static_cast<uint64_t>(e) * hidden_size;
    const bool     w_a16   = ((reinterpret_cast<uintptr_t>(w2) & 15ULL) == 0ULL) && ((inter_size & 31u) == 0u);
    const bool     s_a4    = ((reinterpret_cast<uintptr_t>(s2) & 3ULL) == 0ULL) && ((nb16 & 3u) == 0u);
    const bool     m_a16   = ((reinterpret_cast<uintptr_t>(mid_sorted) & 15ULL) == 0ULL) && ((inter_size & 7u) == 0u);

    const uint32_t ld_m0  = tid >> 2;
    const uint32_t ld_c4  = tid & 3u;
    const uint32_t ld_ck  = ld_c4 << 3;
    const uint32_t m_base = m_wave * M_PER_WAVE;

    // 1 uint4/thread for BOTH 256T (BN=128 -> 256 uint4) and 128T (BN=64 -> 128 uint4)!
    const uint32_t wr_loc = tid >> 1;
    const uint32_t wc2    = tid & 1u;
    const uint32_t wn_cl  = (n0 + wr_loc < hidden_size) ? (n0 + wr_loc) : (hidden_size - 1u);
    const uint64_t w_rg   = e_base + wn_cl;
    const uint32_t sn_cl  = (n0 + tid < hidden_size) ? (n0 + tid) : (hidden_size - 1u);
    const uint64_t s_rg   = e_base + sn_cl;

    const uint8_t* w_ptr = w2 + w_rg * row_w_b + static_cast<uint64_t>(wc2) * 16ULL;
    const uint8_t* s_ptr = s2 + s_rg * nb16;
    const uint16_t* m_ptrs[M_ITERS];
    bool            m_ok[M_ITERS];
    #pragma unroll
    for (uint32_t q = 0u; q < M_ITERS; ++q) {
        const uint32_t m = ld_m0 + q * M_STEP;
        m_ok[q]   = (m < rows) && (m < BM);
        m_ptrs[q] = m_ok[q] ? (mid_sorted + static_cast<uint64_t>(s0 + m) * inter_size + ld_ck) : mid_sorted;
    }

    auto store_m_k32 = [&](const uint4 (&pm)[M_ITERS], uint32_t buf) {
        #pragma unroll
        for (uint32_t q = 0u; q < M_ITERS; ++q) {
            const uint32_t m = ld_m0 + q * M_STEP;
            if (m < BM) {
                s_m[buf][m][ld_c4 ^ ((m >> 1) & 3u)] = nv_perm_bf16x8_evod(pm[q]);
            }
        }
    };

    constexpr uint32_t S_WAVES = BN / 32u;
    auto store_w_k64 = [&](uint4 pw, uint32_t ps, uint32_t wb) {
        s_w[wb][wr_loc][wc2 ^ ((wr_loc >> 2) & 1u)] = pw;
        if (wave < S_WAVES) {
            s_s[wb][tid] = ps;
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc[N_TILES][M_TILES];
    #pragma unroll
    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) acc[nt][ms] = z8;
    }

    auto run_k_loop = [&]<bool FAST_K>() {
        auto fetch_m = [&](uint32_t k_cur, uint4 (&pm)[M_ITERS]) {
            if constexpr (FAST_K) {
                #pragma unroll
                for (uint32_t q = 0u; q < M_ITERS; ++q) {
                    pm[q] = m_ok[q] ? *reinterpret_cast<const uint4*>(m_ptrs[q] + k_cur)
                                    : make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                const bool k_ok = (k_cur + ld_ck < inter_size);
                #pragma unroll
                for (uint32_t q = 0u; q < M_ITERS; ++q) {
                    pm[q] = (m_ok[q] && k_ok) ? bf_load8(m_ptrs[q] + k_cur, m_a16)
                                              : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto fetch_w = [&](uint32_t k_blk, uint4& pw, uint32_t& ps) {
            if constexpr (FAST_K) {
                pw = *reinterpret_cast<const uint4*>(w_ptr + (k_blk >> 1));
                if (wave < S_WAVES) {
                    ps = *reinterpret_cast<const uint32_t*>(s_ptr + (k_blk >> 4));
                }
            } else {
                pw = nv_load_w_k128_u4(w2, w_rg, row_w_b, k_blk, wc2, inter_size, w_a16);
                if (wave < S_WAVES) {
                    ps = nv_load_s_k64_u32(s2, s_rg, nb16, k_blk, s_a4);
                }
            }
        };

        uint4    pm[M_ITERS];
        uint4    pw{};
        uint32_t ps = 0u;
        fetch_w(0u, pw, ps);
        fetch_m(0u, pm);
        store_w_k64(pw, ps, 0u);
        store_m_k32(pm, 0u);
        nv_lds_barrier();

        uint32_t m_buf = 0u, w_buf = 0u;
        const uint32_t w_row0 = n_wave * 16u + l_idx;
        const uint32_t w_rsh  = (w_row0 >> 2) & 1u;

        for (uint32_t k_blk = 0u; k_blk < inter_size; k_blk += 64u) {
            const uint32_t next_k_blk = k_blk + 64u;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t k_cur = k_blk + sub * 32u;
                if constexpr (!FAST_K) {
                    if (k_cur >= inter_size) break;
                }
                const uint32_t next_k     = k_cur + 32u;
                const uint32_t next_m_buf = m_buf ^ 1u;
                const bool     has_nm     = (next_k < inter_size);
                const bool     has_nw     = (sub == 0u) && (next_k_blk < inter_size);

                // 1. Issue async global loads into VGPRs BEFORE WMMAs
                if (has_nm) fetch_m(next_k, pm);
                if (has_nw) fetch_w(next_k_blk, pw, ps);

                // 2. Read BK=32 weights + scales for all N_TILES
                const uint32_t c_swiz = sub ^ w_rsh;
                uint32_t w0_arr[N_TILES], w1_arr[N_TILES];
                float2   sc_arr[N_TILES];
                #pragma unroll
                for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                    const uint32_t  wr = nt * 64u + w_row0;
                    const uint32_t* wp = reinterpret_cast<const uint32_t*>(&s_w[w_buf][wr][c_swiz]);
                    w0_arr[nt]         = wp[h_hlf];
                    w1_arr[nt]         = wp[2u + h_hlf];
                    const uint32_t sw  = s_s[w_buf][wr];
                    sc_arr[nt]         = nv_fp8_e4m3x2_to_f32x2((sub == 0u) ? (sw & 0xFFFFu) : (sw >> 16));
                }

                // 3. ks = 0: preload mf[M_TILES], decode wf[N_TILES], stream N_TILES * M_TILES WMMAs!
                {
                    v8bf16 mf[M_TILES];
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        const uint32_t mr = m_base + ms * 16u + l_idx;
                        mf[ms] = u4_to_v8bf16(s_m[m_buf][mr][h_hlf ^ ((mr >> 1) & 3u)]);
                    }
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                        const v8bf16 wf = u4_to_v8bf16(nv_decode8_to_u4_bf16_evod(w0_arr[nt], sc_arr[nt].x));
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            acc[nt][ms] = wmma_bf16_16x16x16(wf, mf[ms], acc[nt][ms]);
                        }
                    }
                }
                // 4. ks = 1:
                {
                    v8bf16 mf[M_TILES];
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        const uint32_t mr = m_base + ms * 16u + l_idx;
                        mf[ms] = u4_to_v8bf16(s_m[m_buf][mr][(2u + h_hlf) ^ ((mr >> 1) & 3u)]);
                    }
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                        const v8bf16 wf = u4_to_v8bf16(nv_decode8_to_u4_bf16_evod(w1_arr[nt], sc_arr[nt].y));
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            acc[nt][ms] = wmma_bf16_16x16x16(wf, mf[ms], acc[nt][ms]);
                        }
                    }
                }

                // 5. Commit prefetched VGPRs to next LDS buffer AFTER WMMAs & sync LDS only!
                if (has_nm) store_m_k32(pm, next_m_buf);
                if (has_nw) store_w_k64(pw, ps, w_buf ^ 1u);
                if (has_nm) {
                    nv_lds_barrier();
                    m_buf = next_m_buf;
                }
            }
            w_buf ^= 1u;
        }
    };

    if (inter_size > 0u) {
        if (w_a16 && s_a4 && m_a16 && ((inter_size & 63u) == 0u)) {
            run_k_loop.template operator()<true>();
        } else {
            run_k_loop.template operator()<false>();
        }
    }

    const float gs2 = nv_global_scale(amax2[e], outer_denom);
    #pragma unroll
    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
        const uint32_t col0 = n0 + nt * 64u + n_wave * 16u + h_hlf * 8u;
        if (col0 >= hidden_size) continue;
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
            const uint32_t m_loc = m_base + ms * 16u + l_idx;
            if (m_loc < rows) {
                uint16_t* dst = y_pair + static_cast<uint64_t>(s_pair[m_loc]) * hidden_size + col0;
                if (col0 + 8u <= hidden_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                    uint16_t o[8];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) o[j] = f2bf_rne(acc[nt][ms][j] * gs2);
                    *reinterpret_cast<uint4*>(dst) = make_uint4(
                        static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                        static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                        static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                        static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        if (col0 + j < hidden_size) dst[j] = f2bf_rne(acc[nt][ms][j] * gs2);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 6b. Phase 5 Coalesced LDS-Staged `gfx1201` FP8 WMMA NVFP4 MoE (`383 TF/s`, `BM = 16/32/64/128`)
//     - Gated by `p.use_wmma_fp8` or env `MAGNETO_MOE_FP8=1` (default-off until G3 verified).
//     - Hardware `v_cvt_pk_fp8_f32` per-16 activation quant (clamped to [-448, 448]),
//       coalesced double-buffered `BK_W=128` weights + transposed `s_s_t[2][8][64]` scale broadcast,
//       `v_perm_b32` E2M1 -> OCP E4M3FN, `v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`!
// ============================================================================
__device__ __forceinline__ void nv_store_s8_transposed(uint8_t (&s_t)[2][8][64], uint32_t wb, uint32_t r, uint2 s8) {
    s_t[wb][0][r] = static_cast<uint8_t>(s8.x);
    s_t[wb][1][r] = static_cast<uint8_t>(s8.x >> 8);
    s_t[wb][2][r] = static_cast<uint8_t>(s8.x >> 16);
    s_t[wb][3][r] = static_cast<uint8_t>(s8.x >> 24);
    s_t[wb][4][r] = static_cast<uint8_t>(s8.y);
    s_t[wb][5][r] = static_cast<uint8_t>(s8.y >> 8);
    s_t[wb][6][r] = static_cast<uint8_t>(s8.y >> 16);
    s_t[wb][7][r] = static_cast<uint8_t>(s8.y >> 24);
}

__device__ __forceinline__ void nv_load_wsc8_from_t(const uint8_t (&s_t)[2][8][64], uint32_t wb, uint32_t u,
                                                    uint32_t col_off, float (&ws)[8]) {
    const uint2  s8  = *reinterpret_cast<const uint2*>(&s_t[wb][u][col_off]);
    const float2 p01 = nv_fp8_e4m3x2_to_f32x2(s8.x & 0xFFFFu);
    const float2 p23 = nv_fp8_e4m3x2_to_f32x2(s8.x >> 16);
    const float2 p45 = nv_fp8_e4m3x2_to_f32x2(s8.y & 0xFFFFu);
    const float2 p67 = nv_fp8_e4m3x2_to_f32x2(s8.y >> 16);
    ws[0] = p01.x; ws[1] = p01.y; ws[2] = p23.x; ws[3] = p23.y;
    ws[4] = p45.x; ws[5] = p45.y; ws[6] = p67.x; ws[7] = p67.y;
}

template <uint32_t BM>
__global__ __launch_bounds__((BM == 128u) ? 512u : ((BM == 64u) ? 256u : 128u))
void nv_moe_wmma_w13_situ_fp8_kernel(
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
    static_assert(BM == 16u || BM == 32u || BM == 64u || BM == 128u, "BM must be 16, 32, 64, or 128");
    constexpr uint32_t M_WAVES    = (BM == 128u) ? 4u : ((BM == 64u) ? 2u : 1u);
    constexpr uint32_t N_WAVES    = 4u;
    constexpr uint32_t NTHREADS   = M_WAVES * N_WAVES * 32u;
    constexpr uint32_t M_PER_WAVE = BM / M_WAVES;
    constexpr uint32_t M_TILES    = M_PER_WAVE / 16u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    const uint32_t n0 = nb * 64u;
    if (n0 >= inter_size) return;

    alignas(16) __shared__ uint2   s_xf8[2][BM][4];   // 1/2/4/8 KiB double-buffered FP8 acts, 0-bank-conflict XOR!
    alignas(8)  __shared__ float   s_xsc[2][BM][2];   // 0.25/0.5/1/2 KiB per-16 act scales
    alignas(16) __shared__ uint4   s_wg[2][64][4];    // 8 KiB double-buffered coalesced gate weights
    alignas(16) __shared__ uint4   s_wu[2][64][4];    // 8 KiB double-buffered coalesced up weights
    alignas(8)  __shared__ uint8_t s_sg_t[2][8][64];  // 1 KiB transposed gate scales (1-load broadcast!)
    alignas(8)  __shared__ uint8_t s_su_t[2][8][64];  // 1 KiB transposed up scales
    __shared__ uint32_t            s_tok[BM];
    __shared__ float               s_wt[BM];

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

    const uint32_t nb16    = hidden_size >> 4;
    const uint64_t row_w_b = static_cast<uint64_t>(nb16) * 8ULL;
    const uint64_t e_base  = static_cast<uint64_t>(e) * 2ULL * inter_size;
    const bool     w_a16   = ((reinterpret_cast<uintptr_t>(w13) & 15ULL) == 0ULL) && ((hidden_size & 31u) == 0u);
    const bool     s_a8    = ((reinterpret_cast<uintptr_t>(s13) & 7ULL) == 0ULL) && ((nb16 & 7u) == 0u);
    const bool     x_a16   = ((reinterpret_cast<uintptr_t>(mlp_in) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u);

    const uint32_t ld_m    = tid >> 2;
    const uint32_t ld_c4   = tid & 3u;
    const uint32_t ld_ks   = ld_c4 >> 1;
    const uint32_t ld_ck   = ld_c4 << 3;
    const uint32_t m_base  = m_wave * M_PER_WAVE;
    const uint32_t m_slice = (rows > m_base)
                           ? ((rows - m_base < M_PER_WAVE) ? (rows - m_base) : M_PER_WAVE)
                           : 0u;

    auto load_x_fp8_k32 = [&](uint32_t k_cur, uint32_t buf) {
        float4 xa, xb;
        const bool ok = (ld_m < rows) && (ld_m < BM) && (k_cur + ld_ck < hidden_size);
        if (ok) {
            bf_unpack8_f4(bf_load8(mlp_in + static_cast<uint64_t>(s_tok[ld_m]) * hidden_size + k_cur + ld_ck, x_a16), xa, xb);
        } else {
            xa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            xb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float am = fmaxf(fmaxf(fabsf(xa.x), fabsf(xa.y)), fmaxf(fabsf(xa.z), fabsf(xa.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(xb.x), fabsf(xb.y)), fmaxf(fabsf(xb.z), fabsf(xb.w))));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        if (ld_m < BM) {
            const float x_sc   = am * (1.0f / 448.0f);
            const float inv_sc = (am > 0.0f) ? (448.0f / am) : 0.0f;
            const uint32_t q0  = nv_pack4_f32_to_fp8_u32(xa.x * inv_sc, xa.y * inv_sc, xa.z * inv_sc, xa.w * inv_sc);
            const uint32_t q1  = nv_pack4_f32_to_fp8_u32(xb.x * inv_sc, xb.y * inv_sc, xb.z * inv_sc, xb.w * inv_sc);
            s_xf8[buf][ld_m][ld_c4 ^ ((ld_m >> 2) & 3u)] = make_uint2(q0, q1);
            if ((ld_c4 & 1u) == 0u) s_xsc[buf][ld_m][ld_ks] = x_sc;
        }
    };

    auto load_w_k128 = [&](uint32_t k_blk, uint32_t wb) {
        if constexpr (NTHREADS == 512u) {
            const bool     is_u = (tid >= 256u);
            const uint32_t r    = (tid & 255u) >> 2;
            const uint32_t c4   = tid & 3u;
            const uint32_t n_cl = (n0 + r < inter_size) ? (n0 + r) : (inter_size - 1u);
            const uint64_t rg   = e_base + (is_u ? static_cast<uint64_t>(inter_size) : 0ULL) + n_cl;
            const uint4    wv   = nv_load_w_k128_u4(w13, rg, row_w_b, k_blk, c4, hidden_size, w_a16);
            if (!is_u) s_wg[wb][r][c4 ^ ((r >> 1) & 3u)] = wv;
            else       s_wu[wb][r][c4 ^ ((r >> 1) & 3u)] = wv;
        } else if constexpr (NTHREADS == 256u) {
            const uint32_t r    = tid >> 2;
            const uint32_t c4   = tid & 3u;
            const uint32_t n_cl = (n0 + r < inter_size) ? (n0 + r) : (inter_size - 1u);
            const uint64_t rg   = e_base + n_cl;
            s_wg[wb][r][c4 ^ ((r >> 1) & 3u)] = nv_load_w_k128_u4(w13, rg, row_w_b, k_blk, c4, hidden_size, w_a16);
            s_wu[wb][r][c4 ^ ((r >> 1) & 3u)] = nv_load_w_k128_u4(w13, rg + inter_size, row_w_b, k_blk, c4, hidden_size, w_a16);
        } else {
            const uint32_t r0 = tid >> 2;
            const uint32_t c4 = tid & 3u;
            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint32_t r    = r0 + q * 32u;
                const uint32_t n_cl = (n0 + r < inter_size) ? (n0 + r) : (inter_size - 1u);
                const uint64_t rg   = e_base + n_cl;
                s_wg[wb][r][c4 ^ ((r >> 1) & 3u)] = nv_load_w_k128_u4(w13, rg, row_w_b, k_blk, c4, hidden_size, w_a16);
                s_wu[wb][r][c4 ^ ((r >> 1) & 3u)] = nv_load_w_k128_u4(w13, rg + inter_size, row_w_b, k_blk, c4, hidden_size, w_a16);
            }
        }
        if (tid < 128u) {
            const bool     is_u = (tid >= 64u);
            const uint32_t sr   = tid & 63u;
            const uint32_t n_cl = (n0 + sr < inter_size) ? (n0 + sr) : (inter_size - 1u);
            const uint64_t rg   = e_base + (is_u ? static_cast<uint64_t>(inter_size) : 0ULL) + n_cl;
            const uint2    s8   = nv_load_s_k128_u2(s13, rg, nb16, k_blk, s_a8);
            if (!is_u) nv_store_s8_transposed(s_sg_t, wb, sr, s8);
            else       nv_store_s8_transposed(s_su_t, wb, sr, s8);
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 ag[M_TILES], au[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        ag[ms] = z8;
        au[ms] = z8;
    }

    if (hidden_size > 0u) {
        load_w_k128(0u, 0u);
        load_x_fp8_k32(0u, 0u);
        nv_lds_barrier();

        uint32_t x_buf = 0u, w_buf = 0u;
        const uint32_t w_row     = n_wave * 16u + l_idx;
        const uint32_t w_rsh     = (w_row >> 1) & 3u;
        const uint32_t sc_coloff = n_wave * 16u + h_hlf * 8u;

        for (uint32_t k_blk = 0u; k_blk < hidden_size; k_blk += 128u) {
            const uint32_t next_k_blk = k_blk + 128u;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t k_cur = k_blk + sub * 32u;
                if (k_cur >= hidden_size) break;
                const uint32_t next_k   = k_cur + 32u;
                const uint32_t next_buf = x_buf ^ 1u;

                if (next_k < hidden_size) {
                    load_x_fp8_k32(next_k, next_buf);
                }
                if (sub == 0u && next_k_blk < hidden_size) {
                    load_w_k128(next_k_blk, w_buf ^ 1u);
                }

                if (m_slice > 0u) {
                    const uint32_t  c_swiz = sub ^ w_rsh;
                    const uint32_t* wgp    = reinterpret_cast<const uint32_t*>(&s_wg[w_buf][w_row][c_swiz]);
                    const uint32_t* wup    = reinterpret_cast<const uint32_t*>(&s_wu[w_buf][w_row][c_swiz]);

                    #pragma unroll
                    for (uint32_t ks = 0u; ks < 2u; ++ks) {
                        {
                            const v2i32 wg_f = nv_decode8_to_v2i32_fp8(wgp[ks * 2u + h_hlf]);
                            float ws[8];
                            nv_load_wsc8_from_t(s_sg_t, w_buf, sub * 2u + ks, sc_coloff, ws);
                            #pragma unroll
                            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                                if (ms * 16u < m_slice) {
                                    const uint32_t mr  = m_base + ms * 16u + l_idx;
                                    const v2i32    xf  = u2_to_v2i32(s_xf8[x_buf][mr][(ks * 2u + h_hlf) ^ ((mr >> 2) & 3u)]);
                                    const float    xsc = s_xsc[x_buf][mr][ks];
                                    const v8f32    dg  = wmma_fp8_16x16x16(wg_f, xf, z8);
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        ag[ms][j] = fmaf(dg[j] * xsc, ws[j], ag[ms][j]);
                                    }
                                }
                            }
                        }
                        {
                            const v2i32 wu_f = nv_decode8_to_v2i32_fp8(wup[ks * 2u + h_hlf]);
                            float ws[8];
                            nv_load_wsc8_from_t(s_su_t, w_buf, sub * 2u + ks, sc_coloff, ws);
                            #pragma unroll
                            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                                if (ms * 16u < m_slice) {
                                    const uint32_t mr  = m_base + ms * 16u + l_idx;
                                    const v2i32    xf  = u2_to_v2i32(s_xf8[x_buf][mr][(ks * 2u + h_hlf) ^ ((mr >> 2) & 3u)]);
                                    const float    xsc = s_xsc[x_buf][mr][ks];
                                    const v8f32    du  = wmma_fp8_16x16x16(wu_f, xf, z8);
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        au[ms][j] = fmaf(du[j] * xsc, ws[j], au[ms][j]);
                                    }
                                }
                            }
                        }
                    }
                }

                if (next_k < hidden_size) {
                    nv_lds_barrier();
                    x_buf = next_buf;
                }
            }
            w_buf ^= 1u;
        }
    }

    if (m_slice == 0u) return;
    const float    gs_g     = nv_global_scale(amax13[amax_pair ? (2u * e) : e], outer_denom);
    const float    gs_u     = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], outer_denom);
    const float    inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
    const float    inv_ucap = (up_cap > 0.0f)   ? (1.0f / up_cap)   : 0.0f;
    const uint32_t col0     = n0 + n_wave * 16u + h_hlf * 8u;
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
                    o[j] = nv_wmma_situ_bf16(ag[ms][j] * gs_g, au[ms][j] * gs_u, wt, gate_cap, inv_gcap, up_cap, inv_ucap);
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
                        dst[j] = nv_wmma_situ_bf16(ag[ms][j] * gs_g, au[ms][j] * gs_u, wt, gate_cap, inv_gcap, up_cap, inv_ucap);
                    }
                }
            }
        }
    }
}

template <uint32_t BM>
__global__ __launch_bounds__((BM == 128u) ? 512u : ((BM == 64u) ? 256u : 128u))
void nv_moe_wmma_w2_scatter_fp8_kernel(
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
    static_assert(BM == 16u || BM == 32u || BM == 64u || BM == 128u, "BM must be 16, 32, 64, or 128");
    constexpr uint32_t M_WAVES    = (BM == 128u) ? 4u : ((BM == 64u) ? 2u : 1u);
    constexpr uint32_t N_WAVES    = 4u;
    constexpr uint32_t NTHREADS   = M_WAVES * N_WAVES * 32u;
    constexpr uint32_t M_PER_WAVE = BM / M_WAVES;
    constexpr uint32_t M_TILES    = M_PER_WAVE / 16u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    const uint32_t n0 = nb * 64u;
    if (n0 >= hidden_size) return;

    alignas(16) __shared__ uint2   s_mf8[2][BM][4];  // 1/2/4/8 KiB
    alignas(8)  __shared__ float   s_msc[2][BM][2];  // 0.25/0.5/1/2 KiB
    alignas(16) __shared__ uint4   s_w[2][64][4];    // 8 KiB
    alignas(8)  __shared__ uint8_t s_s_t[2][8][64];  // 1 KiB
    __shared__ uint32_t            s_pair[BM];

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

    if (tid < BM) {
        s_pair[tid] = (tid < rows) ? static_cast<uint32_t>(pairs[s0 + tid]) : 0u;
    }
    __syncthreads();

    const uint32_t nb16    = inter_size >> 4;
    const uint64_t row_w_b = static_cast<uint64_t>(nb16) * 8ULL;
    const uint64_t e_base  = static_cast<uint64_t>(e) * hidden_size;
    const bool     w_a16   = ((reinterpret_cast<uintptr_t>(w2) & 15ULL) == 0ULL) && ((inter_size & 31u) == 0u);
    const bool     s_a8    = ((reinterpret_cast<uintptr_t>(s2) & 7ULL) == 0ULL) && ((nb16 & 7u) == 0u);
    const bool     m_a16   = ((reinterpret_cast<uintptr_t>(mid_sorted) & 15ULL) == 0ULL) && ((inter_size & 7u) == 0u);

    const uint32_t ld_m    = tid >> 2;
    const uint32_t ld_c4   = tid & 3u;
    const uint32_t ld_ks   = ld_c4 >> 1;
    const uint32_t ld_ck   = ld_c4 << 3;
    const uint32_t m_base  = m_wave * M_PER_WAVE;
    const uint32_t m_slice = (rows > m_base)
                           ? ((rows - m_base < M_PER_WAVE) ? (rows - m_base) : M_PER_WAVE)
                           : 0u;

    auto load_m_fp8_k32 = [&](uint32_t k_cur, uint32_t buf) {
        float4 ma, mb;
        const bool ok = (ld_m < rows) && (ld_m < BM) && (k_cur + ld_ck < inter_size);
        if (ok) {
            bf_unpack8_f4(bf_load8(mid_sorted + static_cast<uint64_t>(s0 + ld_m) * inter_size + k_cur + ld_ck, m_a16), ma, mb);
        } else {
            ma = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            mb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float am = fmaxf(fmaxf(fabsf(ma.x), fabsf(ma.y)), fmaxf(fabsf(ma.z), fabsf(ma.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(mb.x), fabsf(mb.y)), fmaxf(fabsf(mb.z), fabsf(mb.w))));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        if (ld_m < BM) {
            const float m_sc   = am * (1.0f / 448.0f);
            const float inv_sc = (am > 0.0f) ? (448.0f / am) : 0.0f;
            const uint32_t q0  = nv_pack4_f32_to_fp8_u32(ma.x * inv_sc, ma.y * inv_sc, ma.z * inv_sc, ma.w * inv_sc);
            const uint32_t q1  = nv_pack4_f32_to_fp8_u32(mb.x * inv_sc, mb.y * inv_sc, mb.z * inv_sc, mb.w * inv_sc);
            s_mf8[buf][ld_m][ld_c4 ^ ((ld_m >> 2) & 3u)] = make_uint2(q0, q1);
            if ((ld_c4 & 1u) == 0u) s_msc[buf][ld_m][ld_ks] = m_sc;
        }
    };

    auto load_w_k128 = [&](uint32_t k_blk, uint32_t wb) {
        if constexpr (NTHREADS >= 256u) {
            if (tid < 256u) {
                const uint32_t r    = tid >> 2;
                const uint32_t c4   = tid & 3u;
                const uint32_t n_cl = (n0 + r < hidden_size) ? (n0 + r) : (hidden_size - 1u);
                s_w[wb][r][c4 ^ ((r >> 1) & 3u)] = nv_load_w_k128_u4(w2, e_base + n_cl, row_w_b, k_blk, c4, inter_size, w_a16);
            }
            if constexpr (NTHREADS == 512u) {
                if (tid >= 256u && tid < 320u) {
                    const uint32_t sr   = tid - 256u;
                    const uint32_t n_cl = (n0 + sr < hidden_size) ? (n0 + sr) : (hidden_size - 1u);
                    nv_store_s8_transposed(s_s_t, wb, sr, nv_load_s_k128_u2(s2, e_base + n_cl, nb16, k_blk, s_a8));
                }
            } else {
                if (tid < 64u) {
                    const uint32_t n_cl = (n0 + tid < hidden_size) ? (n0 + tid) : (hidden_size - 1u);
                    nv_store_s8_transposed(s_s_t, wb, tid, nv_load_s_k128_u2(s2, e_base + n_cl, nb16, k_blk, s_a8));
                }
            }
        } else {
            const uint32_t r0 = tid >> 2;
            const uint32_t c4 = tid & 3u;
            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint32_t r    = r0 + q * 32u;
                const uint32_t n_cl = (n0 + r < hidden_size) ? (n0 + r) : (hidden_size - 1u);
                s_w[wb][r][c4 ^ ((r >> 1) & 3u)] = nv_load_w_k128_u4(w2, e_base + n_cl, row_w_b, k_blk, c4, inter_size, w_a16);
            }
            if (tid < 64u) {
                const uint32_t n_cl = (n0 + tid < hidden_size) ? (n0 + tid) : (hidden_size - 1u);
                nv_store_s8_transposed(s_s_t, wb, tid, nv_load_s_k128_u2(s2, e_base + n_cl, nb16, k_blk, s_a8));
            }
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) acc[ms] = z8;

    if (inter_size > 0u) {
        load_w_k128(0u, 0u);
        load_m_fp8_k32(0u, 0u);
        nv_lds_barrier();

        uint32_t m_buf = 0u, w_buf = 0u;
        const uint32_t w_row     = n_wave * 16u + l_idx;
        const uint32_t w_rsh     = (w_row >> 1) & 3u;
        const uint32_t sc_coloff = n_wave * 16u + h_hlf * 8u;

        for (uint32_t k_blk = 0u; k_blk < inter_size; k_blk += 128u) {
            const uint32_t next_k_blk = k_blk + 128u;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t k_cur = k_blk + sub * 32u;
                if (k_cur >= inter_size) break;
                const uint32_t next_k     = k_cur + 32u;
                const uint32_t next_m_buf = m_buf ^ 1u;

                if (next_k < inter_size) {
                    load_m_fp8_k32(next_k, next_m_buf);
                }
                if (sub == 0u && next_k_blk < inter_size) {
                    load_w_k128(next_k_blk, w_buf ^ 1u);
                }

                if (m_slice > 0u) {
                    const uint32_t  c_swiz = sub ^ w_rsh;
                    const uint32_t* wp     = reinterpret_cast<const uint32_t*>(&s_w[w_buf][w_row][c_swiz]);

                    #pragma unroll
                    for (uint32_t ks = 0u; ks < 2u; ++ks) {
                        const v2i32 w2_f = nv_decode8_to_v2i32_fp8(wp[ks * 2u + h_hlf]);
                        float ws[8];
                        nv_load_wsc8_from_t(s_s_t, w_buf, sub * 2u + ks, sc_coloff, ws);

                        #pragma unroll
                        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                            if (ms * 16u < m_slice) {
                                const uint32_t mr  = m_base + ms * 16u + l_idx;
                                const v2i32    mf  = u2_to_v2i32(s_mf8[m_buf][mr][(ks * 2u + h_hlf) ^ ((mr >> 2) & 3u)]);
                                const float    msc = s_msc[m_buf][mr][ks];
                                const v8f32    d   = wmma_fp8_16x16x16(w2_f, mf, z8);
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    acc[ms][j] = fmaf(d[j] * msc, ws[j], acc[ms][j]);
                                }
                            }
                        }
                    }
                }

                if (next_k < inter_size) {
                    nv_lds_barrier();
                    m_buf = next_m_buf;
                }
            }
            w_buf ^= 1u;
        }
    }

    if (m_slice == 0u) return;
    const float    gs2  = nv_global_scale(amax2[e], outer_denom);
    const uint32_t col0 = n0 + n_wave * 16u + h_hlf * 8u;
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
        const uint32_t blk = (total_u4 <= 16384ULL) ? 64u : 256u;
        const uint32_t gx  = avoid_2048_wave_stall(static_cast<uint32_t>((total_u4 + blk - 1ULL) / blk), 1u, blk);
        hipLaunchKernelGGL(moe_combine_prefill_vec8_kernel, dim3(gx, 1u, 1u), dim3(blk, 1u, 1u), 0, hs,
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

void launch_moe_gather_tail(void* stream, const void* y_pair, const void* expert_ids,
                            void* out_moe, const void* sconv_w, void* conv_ring,
                            const void* attn_out, void* blocks, void* partial,
                            const void* step_params, const MoeSimtParams& p) {
    if ((p.flags & 1u) == 0u) {
        const uint32_t R = (p.num_rows < 16u) ? p.num_rows : 16u;
        launch_moe_combine_prefill(stream, y_pair, expert_ids, out_moe, R, p.hidden_size, p.num_experts, p.topk);
        return;
    }
    const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(p.hidden_size, 32u), 1u, 32u);
    hipLaunchKernelGGL(moe_gather_tail_kernel, dim3(gx, 1u, 1u), dim3(32u, 1u, 1u), 0,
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
    const uint32_t gy = ceil_div_u32(p.hidden_size, 32u);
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
    const uint32_t gy = ceil_div_u32(p.hidden_size, 32u);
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
    const uint32_t nb_cnt   = ceil_div_u32(inter_size, 64u);
    const uint32_t nthreads = use_fp8_wmma
                            ? ((bm == 128u) ? 512u : ((bm == 64u) ? 256u : 128u))
                            : ((bm == 128u) ? 256u : 128u);
    const uint32_t gx       = avoid_2048_wave_stall(nb_cnt, max_tiles, nthreads);
    const dim3     grid(gx, max_tiles, 1u), block(nthreads, 1u, 1u);

    auto launch_bf16 = [&](auto bm_tag) {
        constexpr uint32_t B = decltype(bm_tag)::value;
        hipLaunchKernelGGL((nv_moe_wmma_w13_situ_coalesced_kernel<B>), grid, block, 0, hs,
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
    };
    auto launch_fp8 = [&](auto bm_tag) {
        constexpr uint32_t B = decltype(bm_tag)::value;
        hipLaunchKernelGGL((nv_moe_wmma_w13_situ_fp8_kernel<B>), grid, block, 0, hs,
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
    };

    if (use_fp8_wmma) {
        if (bm == 128u)     launch_fp8(std::integral_constant<uint32_t, 128u>{});
        else if (bm == 64u) launch_fp8(std::integral_constant<uint32_t, 64u>{});
        else if (bm == 32u) launch_fp8(std::integral_constant<uint32_t, 32u>{});
        else                launch_fp8(std::integral_constant<uint32_t, 16u>{});
    } else {
        if (bm == 128u)     launch_bf16(std::integral_constant<uint32_t, 128u>{});
        else if (bm == 64u) launch_bf16(std::integral_constant<uint32_t, 64u>{});
        else if (bm == 32u) launch_bf16(std::integral_constant<uint32_t, 32u>{});
        else                launch_bf16(std::integral_constant<uint32_t, 16u>{});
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
    const uint32_t bn       = (!use_fp8_wmma && bm == 128u) ? 128u : 64u;
    const uint32_t nb_cnt   = ceil_div_u32(hidden_size, bn);
    const uint32_t nthreads = use_fp8_wmma
                            ? ((bm == 128u) ? 512u : ((bm == 64u) ? 256u : 128u))
                            : ((bm == 128u) ? 256u : 128u);
    const uint32_t gx       = avoid_2048_wave_stall(nb_cnt, max_tiles, nthreads);
    const dim3     grid(gx, max_tiles, 1u), block(nthreads, 1u, 1u);

    auto launch_bf16 = [&](auto bm_tag) {
        constexpr uint32_t B = decltype(bm_tag)::value;
        hipLaunchKernelGGL((nv_moe_wmma_w2_scatter_coalesced_kernel<B>), grid, block, 0, hs,
                           static_cast<const uint16_t*>(mid_sorted),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<const float*>(amax2),
                           static_cast<uint16_t*>(y_pair),
                           hidden_size, inter_size, outer_denom);
    };
    auto launch_fp8 = [&](auto bm_tag) {
        constexpr uint32_t B = decltype(bm_tag)::value;
        hipLaunchKernelGGL((nv_moe_wmma_w2_scatter_fp8_kernel<B>), grid, block, 0, hs,
                           static_cast<const uint16_t*>(mid_sorted),
                           static_cast<const int32_t*>(pairs),
                           static_cast<const uint2*>(tile_map),
                           static_cast<const uint32_t*>(d_num_tiles),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<const float*>(amax2),
                           static_cast<uint16_t*>(y_pair),
                           hidden_size, inter_size, outer_denom);
    };

    if (use_fp8_wmma) {
        if (bm == 128u)     launch_fp8(std::integral_constant<uint32_t, 128u>{});
        else if (bm == 64u) launch_fp8(std::integral_constant<uint32_t, 64u>{});
        else if (bm == 32u) launch_fp8(std::integral_constant<uint32_t, 32u>{});
        else                launch_fp8(std::integral_constant<uint32_t, 16u>{});
    } else {
        if (bm == 128u)     launch_bf16(std::integral_constant<uint32_t, 128u>{});
        else if (bm == 64u) launch_bf16(std::integral_constant<uint32_t, 64u>{});
        else if (bm == 32u) launch_bf16(std::integral_constant<uint32_t, 32u>{});
        else                launch_bf16(std::integral_constant<uint32_t, 16u>{});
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
