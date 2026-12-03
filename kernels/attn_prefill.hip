// kernels/attn_prefill.hip — Chunked & Packed Multi-Request Prefill (T = 17..2048, up to 16 Seqs):
// Deferred-Ring-Safe K/V Short-Conv, Q/K/V/R Postproc, Deferred KV/Ring Write, and Double-Buffered
// BF16 Online-Softmax FlashAttention with LDS-Cached On-The-Fly Rank-16 `r @ rel_proj_t`,
// Per-Token Sink, Log-Pos tau(pos), Causal + SWA-1024 Mask, and Vectorized Fused Sigmoid Output Gate!
//
// STRICT gfx1201 NUMERICS GUARDRAIL:
//   Uses BF16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`) + FP32 accumulation
//   (or wave32 SIMT BF16 fallback when `!use_wmma_bf16`). NEVER uses FP8 WMMA for attention!
//
// NOTE: Compiled with `-O3 -ffast-math -ffp-contract=fast` via `cmake/HipR9700.cmake`:
//   Every mask/exp2/norm uses finite sentinels (-1e30f) and explicit boolean visibility guards
//   so `-ffast-math` can NEVER produce NaN or division-by-zero artifacts.

#include "attn_common.cuh"
#include "attn_launchers.hpp"

namespace magneto::k_attn {

namespace {

typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));
typedef float  v8f32  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8bf16 u4_to_v8bf16(uint4 x) {
    return __builtin_bit_cast(v8bf16, x);
}

__device__ __forceinline__ uint16_t f32_to_bf16_fast_finite(float x) {
    uint32_t bits = __float_as_uint(x);
    bits += 0x00007FFFu + ((bits >> 16u) & 1u);
    return static_cast<uint16_t>(bits >> 16u);
}

__device__ __forceinline__ uint32_t pack_bf16x2_fast(float lo, float hi) {
    return static_cast<uint32_t>(f32_to_bf16_fast_finite(lo)) |
           (static_cast<uint32_t>(f32_to_bf16_fast_finite(hi)) << 16u);
}

// Hardware gfx1201 wave32 BF16 WMMA (16x16x16, FP32 accumulation).
__device__ __forceinline__ v8f32 wmma_bf16_16x16x16(v8bf16 a, v8bf16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

inline bool prefill_hits_2048_stall(uint32_t total_waves) noexcept {
    if (total_waves < 1984u) return false;
    const uint32_t rem = total_waves & 2047u;
    return (rem <= 64u) || (rem >= 1984u);
}

inline uint32_t prefill_pad_grid_avoid_2048(uint32_t g, uint32_t fixed_other, uint32_t waves_per_wg) noexcept {
    if (g == 0u) return 0u;
    while (prefill_hits_2048_stall(g * fixed_other * waves_per_wg)) {
        ++g;
    }
    return g;
}

// Unified per-sequence view shared verbatim by BOTH single-sequence AND packed multi-request
// prefill kernels so packed execution is mathematically guaranteed 0-bit-diff vs sequential!
struct PrefillSeqParams {
    const uint16_t* q_raw;          // [num_tokens, 3072] BF16 (shifted by tok_offset)
    const uint16_t* r_raw;          // [num_tokens, 384]  BF16
    const uint16_t* gate;           // [num_tokens, 3072] BF16
    const uint16_t* sink;           // [num_tokens, 24]   BF16
    const uint16_t* k_raw;          // [num_tokens, 1024] BF16
    const uint16_t* v_raw;          // [num_tokens, 1024] BF16
    const uint16_t* k_taps;         // [num_tokens, 32]   BF16 (or nullptr)
    const uint16_t* v_taps;         // [num_tokens, 32]   BF16 (or nullptr)
    const uint16_t* q_l2_scale;     // [24, 128] BF16
    const uint16_t* rel_l2_scale;   // [24, 16]  BF16
    const uint16_t* rel_proj_t;     // [1024, 16] BF16
    const uint16_t* k_sconv_w;      // [4, 1024] BF16
    const uint16_t* v_sconv_w;      // [4, 1024] BF16
    uint16_t*       conv_ring_k;    // [19, 1024] BF16
    uint16_t*       conv_ring_v;    // [19, 1024] BF16
    void*           kv_cache_k;
    void*           kv_cache_v;
    void*           kv_scales_k;
    void*           kv_scales_v;
    uint16_t*       kv_hot_bf16;
    const int32_t*  page_table;
    uint16_t*       out_gated;      // [num_tokens, 3072] BF16 (shifted by tok_offset)
    uint16_t*       scratch_q;      // [24, scratch_stride, 128] BF16
    uint16_t*       scratch_r;      // [24, scratch_stride, 16]  BF16
    uint16_t*       scratch_k;      // [8,  scratch_stride, 128] BF16
    uint16_t*       scratch_v;      // [8,  scratch_stride, 128] BF16
    uint16_t*       scratch_rel;    // Optional [num_tokens, 24, 1024] BF16 (shifted by tok_offset)
    uint32_t        pos0;
    uint32_t        num_tokens;
    uint32_t        scratch_stride; // T_pad (single) or total_t_pad (packed)
    uint32_t        scratch_off;    // 0 (single) or pad_off[seq] (packed)
    uint32_t        ring_capacity;
    uint32_t        page_tokens;
    uint32_t        kv_dtype;
    bool            is_full_visit;
    bool            rel_on_the_fly;
    bool            has_hot_bf16;
};

__device__ __forceinline__ PrefillSeqParams make_single_seq_params(const AttnPrefillLaunchArgs& a) {
    PrefillSeqParams sp;
    sp.q_raw          = static_cast<const uint16_t*>(a.q_raw);
    sp.r_raw          = static_cast<const uint16_t*>(a.r_raw);
    sp.gate           = static_cast<const uint16_t*>(a.gate);
    sp.sink           = static_cast<const uint16_t*>(a.sink);
    sp.k_raw          = static_cast<const uint16_t*>(a.k_raw);
    sp.v_raw          = static_cast<const uint16_t*>(a.v_raw);
    sp.k_taps         = static_cast<const uint16_t*>(a.k_taps);
    sp.v_taps         = static_cast<const uint16_t*>(a.v_taps);
    sp.q_l2_scale     = static_cast<const uint16_t*>(a.q_l2_scale);
    sp.rel_l2_scale   = static_cast<const uint16_t*>(a.rel_l2_scale);
    sp.rel_proj_t     = static_cast<const uint16_t*>(a.rel_proj_t);
    sp.k_sconv_w      = static_cast<const uint16_t*>(a.k_sconv_w);
    sp.v_sconv_w      = static_cast<const uint16_t*>(a.v_sconv_w);
    sp.conv_ring_k    = static_cast<uint16_t*>(a.conv_ring_k);
    sp.conv_ring_v    = static_cast<uint16_t*>(a.conv_ring_v);
    sp.kv_cache_k     = a.kv_cache_k;
    sp.kv_cache_v     = a.kv_cache_v;
    sp.kv_scales_k    = a.kv_scales_k;
    sp.kv_scales_v    = a.kv_scales_v;
    sp.kv_hot_bf16    = static_cast<uint16_t*>(a.kv_hot_bf16);
    sp.page_table     = static_cast<const int32_t*>(a.page_table);
    sp.out_gated      = static_cast<uint16_t*>(a.out_gated);
    sp.scratch_q      = static_cast<uint16_t*>(a.scratch_q);
    sp.scratch_r      = static_cast<uint16_t*>(a.scratch_r);
    sp.scratch_k      = static_cast<uint16_t*>(a.scratch_k);
    sp.scratch_v      = static_cast<uint16_t*>(a.scratch_v);
    sp.scratch_rel    = static_cast<uint16_t*>(a.scratch_rel);
    sp.pos0           = a.pos0;
    sp.num_tokens     = a.num_tokens;
    sp.scratch_stride = (a.num_tokens + 31u) & ~31u;
    sp.scratch_off    = 0u;
    sp.ring_capacity  = a.ring_capacity;
    sp.page_tokens    = a.page_tokens;
    sp.kv_dtype       = a.kv_dtype;
    sp.is_full_visit  = a.is_full_visit;
    sp.rel_on_the_fly = a.rel_on_the_fly;
    sp.has_hot_bf16   = a.has_hot_bf16;
    return sp;
}

__device__ __forceinline__ PrefillSeqParams make_packed_seq_params(const AttnPrefillPackedLaunchArgs& a,
                                                                   uint32_t seq_idx) {
    const PackedPrefillSeqDescDev& sd = a.seqs[seq_idx];
    const uint64_t off = static_cast<uint64_t>(sd.tok_offset);

    PrefillSeqParams sp;
    sp.q_raw          = static_cast<const uint16_t*>(a.q_raw) + off * kQDim;
    sp.r_raw          = static_cast<const uint16_t*>(a.r_raw) + off * (kNumQHeads * kDRel);
    sp.gate           = static_cast<const uint16_t*>(a.gate)  + off * kQDim;
    sp.sink           = static_cast<const uint16_t*>(a.sink)  + off * kNumQHeads;
    sp.k_raw          = static_cast<const uint16_t*>(a.k_raw) + off * kKVDim;
    sp.v_raw          = static_cast<const uint16_t*>(a.v_raw) + off * kKVDim;
    sp.k_taps         = (a.k_taps != nullptr)
                          ? (static_cast<const uint16_t*>(a.k_taps) + off * (kNumKVHeads * kSConvKernel))
                          : nullptr;
    sp.v_taps         = (a.v_taps != nullptr)
                          ? (static_cast<const uint16_t*>(a.v_taps) + off * (kNumKVHeads * kSConvKernel))
                          : nullptr;
    sp.q_l2_scale     = static_cast<const uint16_t*>(a.q_l2_scale);
    sp.rel_l2_scale   = static_cast<const uint16_t*>(a.rel_l2_scale);
    sp.rel_proj_t     = static_cast<const uint16_t*>(a.rel_proj_t);
    sp.k_sconv_w      = static_cast<const uint16_t*>(a.k_sconv_w);
    sp.v_sconv_w      = static_cast<const uint16_t*>(a.v_sconv_w);
    sp.conv_ring_k    = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(sd.conv_ring_k_ptr));
    sp.conv_ring_v    = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(sd.conv_ring_v_ptr));
    sp.kv_cache_k     = reinterpret_cast<void*>(static_cast<uintptr_t>(sd.kv_cache_k_ptr));
    sp.kv_cache_v     = reinterpret_cast<void*>(static_cast<uintptr_t>(sd.kv_cache_v_ptr));
    sp.kv_scales_k    = reinterpret_cast<void*>(static_cast<uintptr_t>(sd.kv_scales_k_ptr));
    sp.kv_scales_v    = reinterpret_cast<void*>(static_cast<uintptr_t>(sd.kv_scales_v_ptr));
    sp.kv_hot_bf16    = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(sd.kv_hot_bf16_ptr));
    sp.page_table     = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(sd.page_table_ptr));
    sp.out_gated      = static_cast<uint16_t*>(a.out_gated) + off * kQDim;
    sp.scratch_q      = static_cast<uint16_t*>(a.scratch_q);
    sp.scratch_r      = static_cast<uint16_t*>(a.scratch_r);
    sp.scratch_k      = static_cast<uint16_t*>(a.scratch_k);
    sp.scratch_v      = static_cast<uint16_t*>(a.scratch_v);
    sp.scratch_rel    = (a.scratch_rel != nullptr)
                          ? (static_cast<uint16_t*>(a.scratch_rel) + off * (kNumQHeads * kRelExtent))
                          : nullptr;
    sp.pos0           = sd.pos0;
    sp.num_tokens     = sd.tok_len;
    sp.scratch_stride = a.total_t_pad;
    sp.scratch_off    = a.pad_off[seq_idx];
    sp.ring_capacity  = sd.ring_capacity;
    sp.page_tokens    = sd.page_tokens;
    sp.kv_dtype       = a.kv_dtype;
    sp.is_full_visit  = a.is_full_visit;
    sp.rel_on_the_fly = a.rel_on_the_fly;
    sp.has_hot_bf16   = (sd.kv_hot_bf16_ptr != 0ULL);
    return sp;
}

// Fast direct-BF16 KV loader (zero F32->BF16 roundtrip for chunk-local, BF16 cache, and hot BF16).
__device__ __forceinline__ void load_prefill_kv_bf16_u2(uint32_t pos,
                                                        uint32_t kvh,
                                                        uint32_t lane,
                                                        const PrefillSeqParams& sp,
                                                        uint2& out_k2,
                                                        uint2& out_v2) {
    const uint32_t d4 = lane * 4u;
    if (pos >= sp.pos0) {
        const uint64_t off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                              sp.scratch_off + (pos - sp.pos0)) * kHeadDim + d4;
        out_k2 = *reinterpret_cast<const uint2*>(sp.scratch_k + off);
        out_v2 = *reinterpret_cast<const uint2*>(sp.scratch_v + off);
        return;
    }
    if (sp.kv_dtype == 0u) {
        const uint64_t row = kv_row_index(pos, kvh, sp.is_full_visit, kNumKVHeads,
                                          sp.ring_capacity, sp.page_tokens, sp.page_table);
        const uint64_t off = row * kHeadDim + d4;
        out_k2 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(sp.kv_cache_k) + off);
        out_v2 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(sp.kv_cache_v) + off);
        return;
    }
    if (key_is_in_hot_slab(pos, sp.pos0, sp.has_hot_bf16, sp.kv_dtype) && sp.kv_hot_bf16 != nullptr) {
        const uint32_t slot = (pos < 4u) ? pos : (4u + (pos & 63u));
        out_k2 = *reinterpret_cast<const uint2*>(
            sp.kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4);
        out_v2 = *reinterpret_cast<const uint2*>(
            sp.kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4);
        return;
    }
    float4 k4, v4;
    bool is_wht = false;
    load_committed_kv(pos, kvh, lane, sp.pos0,
                      sp.is_full_visit, sp.has_hot_bf16, sp.kv_dtype,
                      kNumKVHeads, kHeadDim, sp.ring_capacity, sp.page_tokens,
                      static_cast<const uint16_t*>(sp.kv_cache_k),
                      static_cast<const uint16_t*>(sp.kv_cache_v),
                      static_cast<const __half*>(sp.kv_scales_k),
                      static_cast<const __half*>(sp.kv_scales_v),
                      sp.kv_hot_bf16, sp.page_table,
                      k4, v4, is_wht);
    if (is_wht) {
        k4 = wht128_wave32(k4, lane); // Self-inverse H_128 recovers unrotated BF16 domain
    }
    out_k2 = make_uint2(pack_bf16x2(k4.x, k4.y), pack_bf16x2(k4.z, k4.w));
    out_v2 = make_uint2(pack_bf16x2(v4.x, v4.y), pack_bf16x2(v4.z, v4.w));
}

// Unrotated FP32 KV loader for SIMT fallback path.
__device__ __forceinline__ void load_prefill_kv_unrotated_f4(uint32_t pos,
                                                             uint32_t kvh,
                                                             uint32_t lane,
                                                             const PrefillSeqParams& sp,
                                                             float4& out_k,
                                                             float4& out_v) {
    const uint32_t d4 = lane * 4u;
    if (pos >= sp.pos0) {
        const uint64_t off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                              sp.scratch_off + (pos - sp.pos0)) * kHeadDim + d4;
        out_k = ld_bf4(sp.scratch_k + off);
        out_v = ld_bf4(sp.scratch_v + off);
        return;
    }
    bool is_wht = false;
    load_committed_kv(pos, kvh, lane, sp.pos0,
                      sp.is_full_visit, sp.has_hot_bf16, sp.kv_dtype,
                      kNumKVHeads, kHeadDim, sp.ring_capacity, sp.page_tokens,
                      static_cast<const uint16_t*>(sp.kv_cache_k),
                      static_cast<const uint16_t*>(sp.kv_cache_v),
                      static_cast<const __half*>(sp.kv_scales_k),
                      static_cast<const __half*>(sp.kv_scales_v),
                      sp.kv_hot_bf16, sp.page_table,
                      out_k, out_v, is_wht);
    if (is_wht) {
        out_k = wht128_wave32(out_k, lane);
    }
}

// ============================================================================
// 1. Shared Deferred-Ring-Safe Prefill Prologue Body
// ============================================================================
__device__ __forceinline__ void prefill_prologue_body(const PrefillSeqParams& sp,
                                                      uint32_t h,
                                                      uint32_t t,
                                                      uint32_t lane) {
    const uint32_t d4        = lane * 4u;
    const uint64_t st_idx    = static_cast<uint64_t>(sp.scratch_off) + t;
    const uint64_t q_dst_off = (static_cast<uint64_t>(h) * sp.scratch_stride + st_idx) * kHeadDim + d4;
    const uint64_t r_dst_off = (static_cast<uint64_t>(h) * sp.scratch_stride + st_idx) * kDRel;

    if (t >= sp.num_tokens) {
        if (h < kNumKVHeads) {
            const uint64_t kv_off = (static_cast<uint64_t>(h) * sp.scratch_stride + st_idx) * kHeadDim + d4;
            *reinterpret_cast<uint2*>(sp.scratch_k + kv_off) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(sp.scratch_v + kv_off) = make_uint2(0u, 0u);
        }
        *reinterpret_cast<uint2*>(sp.scratch_q + q_dst_off) = make_uint2(0u, 0u);
        if (lane < kDRel) {
            sp.scratch_r[r_dst_off + lane] = 0u;
        }
        return;
    }

    const uint32_t pos = sp.pos0 + t;

    if (h < kNumKVHeads) {
        const uint32_t kvh    = h;
        const uint32_t kv_c   = kKVDim;
        const uint32_t kvh_of = kvh * kHeadDim + d4;
        const float    cscale = sp.is_full_visit ? kInvSqrt9 : kInvSqrt5;

        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (sp.is_full_visit && sp.k_taps != nullptr && sp.v_taps != nullptr) {
            const uint64_t toff = (static_cast<uint64_t>(t) * kNumKVHeads + kvh) * kSConvKernel;
            #pragma unroll
            for (uint32_t l = 0u; l < kSConvKernel; ++l) {
                dt_k[l] = bf16_to_f32(sp.k_taps[toff + l]);
                dt_v[l] = bf16_to_f32(sp.v_taps[toff + l]);
            }
        }

        float4 k_sum = ld_bf4(sp.k_raw + static_cast<uint64_t>(t) * kv_c + kvh_of);
        float4 v_sum = ld_bf4(sp.v_raw + static_cast<uint64_t>(t) * kv_c + kvh_of);

        #pragma unroll
        for (uint32_t l = 0u; l < kSConvKernel; ++l) {
            const int64_t src_p = static_cast<int64_t>(pos) - static_cast<int64_t>(l);
            float4 xk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (src_p >= 0) {
                if (static_cast<uint32_t>(src_p) < sp.pos0) {
                    const uint32_t rp = static_cast<uint32_t>(src_p) % kConvRingRows;
                    xk = ld_bf4(sp.conv_ring_k + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                    xv = ld_bf4(sp.conv_ring_v + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                } else {
                    const uint32_t tr = static_cast<uint32_t>(src_p) - sp.pos0;
                    xk = ld_bf4(sp.k_raw + static_cast<uint64_t>(tr) * kv_c + kvh_of);
                    xv = ld_bf4(sp.v_raw + static_cast<uint64_t>(tr) * kv_c + kvh_of);
                }
            }
            const float4 wk0 = ld_bf4(sp.k_sconv_w + static_cast<uint64_t>(l) * kv_c + kvh_of);
            const float4 wv0 = ld_bf4(sp.v_sconv_w + static_cast<uint64_t>(l) * kv_c + kvh_of);
            k_sum.x = fmaf(wk0.x + dt_k[l], xk.x, k_sum.x);
            k_sum.y = fmaf(wk0.y + dt_k[l], xk.y, k_sum.y);
            k_sum.z = fmaf(wk0.z + dt_k[l], xk.z, k_sum.z);
            k_sum.w = fmaf(wk0.w + dt_k[l], xk.w, k_sum.w);
            v_sum.x = fmaf(wv0.x + dt_v[l], xv.x, v_sum.x);
            v_sum.y = fmaf(wv0.y + dt_v[l], xv.y, v_sum.y);
            v_sum.z = fmaf(wv0.z + dt_v[l], xv.z, v_sum.z);
            v_sum.w = fmaf(wv0.w + dt_v[l], xv.w, v_sum.w);
        }

        const float4 kc    = rA4_f32(make_float4(k_sum.x * cscale, k_sum.y * cscale,
                                                 k_sum.z * cscale, k_sum.w * cscale));
        const float4 vc    = rA4_f32(make_float4(v_sum.x * cscale, v_sum.y * cscale,
                                                 v_sum.z * cscale, v_sum.w * cscale));
        const float  k_ss  = wave_sum_f32(dot4_f32(kc, kc));
        const float  k_mul = fminf(kQkL2Clip / (sqrtf(k_ss) + kSrcEps), 1.0f);
        const float4 k_fin = rA4_f32(make_float4(kc.x * k_mul, kc.y * k_mul, kc.z * k_mul, kc.w * k_mul));

        const float  v_ss  = wave_sum_f32(dot4_f32(vc, vc));
        const float  v_inv = 1.0f / sqrtf(v_ss * (1.0f / static_cast<float>(kHeadDim)) + kRmsNormEps);
        const float4 v_fin = rA4_f32(make_float4(vc.x * v_inv, vc.y * v_inv, vc.z * v_inv, vc.w * v_inv));

        const uint64_t kv_off = (static_cast<uint64_t>(kvh) * sp.scratch_stride + st_idx) * kHeadDim + d4;
        st_bf4(sp.scratch_k + kv_off, k_fin);
        st_bf4(sp.scratch_v + kv_off, v_fin);
    }

    // Q scale + L2-clip
    const uint64_t q_in   = (static_cast<uint64_t>(t) * kNumQHeads + h) * kHeadDim + d4;
    const float4   q_raw4 = ld_bf4(sp.q_raw + q_in);
    const float4   q_sc4  = ld_bf4(sp.q_l2_scale + h * kHeadDim + d4);
    const float4   qs4    = make_float4(q_raw4.x * q_sc4.x, q_raw4.y * q_sc4.y,
                                        q_raw4.z * q_sc4.z, q_raw4.w * q_sc4.w);
    const float    q_ss   = wave_sum_f32(dot4_f32(qs4, qs4));
    const float    q_mul  = fminf(kQkL2Clip / (sqrtf(q_ss) + kSrcEps), 1.0f);
    float4         q_fin  = rA4_f32(make_float4(qs4.x * q_mul, qs4.y * q_mul,
                                                qs4.z * q_mul, qs4.w * q_mul));

    // R scale + L2-clip
    float r_el = 0.0f;
    if (lane < kDRel) {
        const uint64_t r_in = (static_cast<uint64_t>(t) * kNumQHeads + h) * kDRel + lane;
        r_el = bf16_to_f32(sp.r_raw[r_in]) * bf16_to_f32(sp.rel_l2_scale[h * kDRel + lane]);
    }
    const float r_ss  = wave_sum_f32(r_el * r_el);
    const float r_mul = fminf(kRelL2Clip / (sqrtf(r_ss) + kSrcEps), 1.0f);
    float       r_fin = rA_f32(r_el * r_mul);

    // Log-pos tau(pos) on FULL visits ONLY (NEVER applied to K!)
    if (sp.is_full_visit && pos + 1u > kLogScalingNFloor) {
        const float ratio = static_cast<float>(pos + 1u) / static_cast<float>(kLogScalingNFloor);
        const float tau   = 1.0f + kLogScalingAlpha * logf(ratio);
        q_fin = rA4_f32(make_float4(q_fin.x * tau, q_fin.y * tau, q_fin.z * tau, q_fin.w * tau));
        r_fin = rA_f32(r_fin * tau);
    }

    st_bf4(sp.scratch_q + q_dst_off, q_fin);
    if (lane < kDRel) {
        sp.scratch_r[r_dst_off + lane] = f32_to_bf16(r_fin);
    }

    // Optional materialized rel_buf ONLY when !rel_on_the_fly
    if (!sp.rel_on_the_fly && sp.scratch_rel != nullptr) {
        float rv[kDRel];
        #pragma unroll
        for (uint32_t j = 0u; j < kDRel; ++j) {
            rv[j] = __shfl(r_fin, static_cast<int>(j), 32);
        }
        uint16_t* rel_dst = sp.scratch_rel + (static_cast<uint64_t>(t) * kNumQHeads + h) * kRelExtent;
        for (uint32_t d = lane; d < kRelExtent; d += 32u) {
            const uint16_t* rp  = sp.rel_proj_t + static_cast<uint64_t>(d) * kDRel;
            float           acc = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kDRel; ++j) {
                acc = fmaf(rv[j], bf16_to_f32(rp[j]), acc);
            }
            rel_dst[d] = f32_to_bf16(acc);
        }
    }
}

__global__ void __launch_bounds__(256) k_prefill_prologue(AttnPrefillLaunchArgs a) {
    const uint32_t h     = blockIdx.x;
    const uint32_t wave  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t t     = blockIdx.y * 8u + wave;
    const uint32_t T_pad = (a.num_tokens + 31u) & ~31u;
    if (h >= kNumQHeads || t >= T_pad) return;
    const PrefillSeqParams sp = make_single_seq_params(a);
    prefill_prologue_body(sp, h, t, lane);
}

__global__ void __launch_bounds__(256) k_prefill_prologue_packed(AttnPrefillPackedLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t tile = blockIdx.y >> 2u;
    const uint32_t sub  = blockIdx.y & 3u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (h >= kNumQHeads || tile >= a.num_tiles) return;
    const uint32_t seq_idx = static_cast<uint32_t>(a.tile_seq[tile]);
    const uint32_t qb      = static_cast<uint32_t>(a.tile_qb[tile]);
    const uint32_t t       = qb * 32u + sub * 8u + wave;
    const PrefillSeqParams sp = make_packed_seq_params(a, seq_idx);
    prefill_prologue_body(sp, h, t, lane);
}

// ============================================================================
// 2. Optimized Double-Buffered BF16 WMMA FlashAttention Prefill
//    (`v_wmma_f32_16x16x16_bf16`, FP32 Acc, ZERO FP8 WMMA!)
//
// Optimizations vs Phase 3c:
//   - Double-buffered bank-conflict-free LDS: s_k[2][16][136] + s_vt[2][128][24] + s_rp[2][48][24]
//     (25.0 KB total -> 2 WGs/CU, 1 __syncthreads()/tile instead of 2, 0-conflict ds_read_b128!)
//   - Cooperative uint4 LDS caching of the <=48 active rel_proj_t rows (eliminates 128 scalar global
//     loads/thread/tile!), completely skipped on Full tiles with dist >= 1024 (>66% of Full 4K)!
//   - Compact uint4 r_lo/r_hi query rel-pos storage (saves 8 VGPRs vs float rv[16] -> SPILL=0!)
//   - Direct uint2 BF16 KV copy fast path (eliminates BF16->F32->BF16 roundtrip)
//   - Fast interior-tile path (zero causal/SWA masks) + wave_any(alpha != 1.0f) & empty-tile WMMA skip
//   - Reverse causal qb scheduling (longest K-scans launch first) + vectorized uint4 gated epilogue
// ============================================================================
template <bool IS_QUANT>
__device__ __forceinline__ void prefill_wmma_bf16_tile_body(const PrefillSeqParams& sp,
                                                            uint32_t qb,
                                                            uint32_t kvh,
                                                            uint32_t tid) {
    const uint32_t wave = tid >> 5u; // 0..5
    const uint32_t lane = tid & 31u; // 0..31

    const uint32_t T     = sp.num_tokens;
    const uint32_t pos0  = sp.pos0;
    const uint32_t q_blk = qb * 32u;
    if (q_blk >= T) return;

    const uint32_t hg    = wave >> 1u; // 0..2 (GQA head within KV group)
    const uint32_t qt    = wave & 1u;  // 0..1 (16-row query subtile)
    const uint32_t head  = kvh * kGqaRatio + hg;
    const uint32_t h_hlf = lane >> 4u; // 0..1
    const uint32_t n_row = lane & 15u; // 0..15

    const uint32_t q_tok   = q_blk + qt * 16u + n_row;
    const uint32_t q_abs   = pos0 + q_tok;
    const bool     q_valid = (q_tok < T);

    // Load Q fragment for this wave: 8 steps of 8 contiguous bf16 (64*h_hlf + 8*ks .. +7)
    v8bf16 qf[8];
    const uint64_t q_st_tok = static_cast<uint64_t>(sp.scratch_off) + (q_valid ? q_tok : 0u);
    const uint16_t* q_base  = sp.scratch_q +
                              (static_cast<uint64_t>(head) * sp.scratch_stride + q_st_tok) * kHeadDim +
                              64u * h_hlf;
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const uint4 raw = q_valid ? ld_bf8_u4(q_base + 8u * ks) : make_uint4(0u, 0u, 0u, 0u);
        qf[ks] = u4_to_v8bf16(raw);
    }

    // Load compact BF16 R vector [16] into 2x uint4 (8 VGPRs instead of 16 float VGPRs!)
    uint4 r_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 r_hi = make_uint4(0u, 0u, 0u, 0u);
    if (q_valid && sp.rel_on_the_fly) {
        const uint16_t* r_ptr = sp.scratch_r +
                                (static_cast<uint64_t>(head) * sp.scratch_stride + q_st_tok) * kDRel;
        r_lo = ld_bf8_u4(r_ptr);
        r_hi = ld_bf8_u4(r_ptr + 8u);
    }

    // Key tile range visible to ANY query in [q_blk .. min(T, q_blk + 32) - 1]
    const uint32_t first_abs = pos0 + q_blk;
    const uint32_t last_abs  = pos0 + min(T, q_blk + 32u) - 1u;
    const uint32_t k_lo_abs  = (sp.is_full_visit || first_abs + 1u <= kSlidingWindow)
                                 ? 0u : (first_abs + 1u - kSlidingWindow);
    const uint32_t kt_lo     = k_lo_abs >> 4u;
    const uint32_t kt_hi     = (last_abs + 16u) >> 4u; // exclusive 16-key tile count

    // Double-buffered bank-conflict-free LDS (total 25,600 B -> 2 WGs/CU on gfx1201 64 KB LDS).
    __shared__ alignas(16) uint16_t s_k[2][16][136];   // stride 272 B = 68 banks -> 0-conflict ds_read_b128
    __shared__ alignas(16) uint16_t s_vt[2][128][24];  // stride  48 B = 12 banks -> 0-conflict ds_read_b128
    __shared__ alignas(16) uint16_t s_rp[2][48][24];   // stride  48 B = 12 banks -> 0-conflict ds_read_b128

    float m_val  = -1e30f;
    float l_val  = 0.0f;
    bool  has_kv = false;
    v8f32 o_acc[8];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o_acc[dt] = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint16_t* rel_proj_p = sp.rel_proj_t;
    const uint16_t* rel_buf_p  = sp.scratch_rel;
    const float     sc2        = kInvSqrt128 * kLog2E;

    // WHT-domain cold range (compiled ONLY in `IS_QUANT == true` specialization -> BF16 has 0 WHT/scale regs!).
    const bool     can_wht_cold = IS_QUANT && kv_uses_wht(sp.kv_dtype) && (sp.pos0 > 0u) &&
                                  (!sp.is_full_visit || sp.page_tokens == 256u);
    const uint32_t cold_limit   = sp.has_hot_bf16 ? ((sp.pos0 > 48u) ? (sp.pos0 - 48u) : 0u) : sp.pos0;
    const uint32_t cold_kt_lo   = can_wht_cold ? max((k_lo_abs + 15u) >> 4u, sp.has_hot_bf16 ? 1u : 0u) : kt_hi;
    const uint32_t cold_kt_hi   = can_wht_cold ? min(kt_hi, cold_limit >> 4u) : kt_hi;
    const bool     has_wht_cold = can_wht_cold && (cold_kt_lo < cold_kt_hi);

    // Direct double-buffered tile loader (emitted ONCE inside the loop -> PRIV=0, VSP=0, SSP=0!).
    auto load_tile = [&](uint32_t kt, uint32_t buf, bool use_cold_wht) {
        const uint32_t k_start = kt << 4u;
        const uint32_t d4      = lane * 4u;

        if constexpr (IS_QUANT) {
            if (use_cold_wht) {
                const bool     is_vq4    = (sp.kv_dtype == 3u);
                const uint32_t k_blk_idx = lane >> 2u;
                const uint32_t v_blk_idx = lane >> 3u;

                const int8_t*  pk_base  = nullptr;
                const uint8_t* pv_base  = nullptr;
                const __half*  sk_base  = nullptr;
                const __half*  sv_base  = nullptr;
                uint32_t       base_tok = 0u;
                if (sp.is_full_visit) {
                    const uint32_t pg          = static_cast<uint32_t>(sp.page_table[k_start >> 8u]);
                    const uint64_t pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                    pk_base  = static_cast<const int8_t*>(sp.kv_cache_k) + pg_row_base * kHeadDim;
                    pv_base  = static_cast<const uint8_t*>(sp.kv_cache_v) + pg_row_base * (is_vq4 ? 64ULL : 128ULL);
                    sk_base  = static_cast<const __half*>(sp.kv_scales_k) + pg_row_base * 8ULL;
                    sv_base  = static_cast<const __half*>(sp.kv_scales_v) + pg_row_base * 4ULL;
                    base_tok = k_start & 255u;
                } else {
                    const uint64_t head_row_base = static_cast<uint64_t>(kvh) * sp.ring_capacity;
                    pk_base  = static_cast<const int8_t*>(sp.kv_cache_k) + head_row_base * kHeadDim;
                    pv_base  = static_cast<const uint8_t*>(sp.kv_cache_v) + head_row_base * (is_vq4 ? 64ULL : 128ULL);
                    sk_base  = static_cast<const __half*>(sp.kv_scales_k) + head_row_base * 8ULL;
                    sv_base  = static_cast<const __half*>(sp.kv_scales_v) + head_row_base * 4ULL;
                    base_tok = k_start % sp.ring_capacity;
                }

                for (uint32_t tk = wave; tk < 16u; tk += 6u) {
                    uint32_t tok = base_tok + tk;
                    if (!sp.is_full_visit && tok >= sp.ring_capacity) tok -= sp.ring_capacity;
                    const char4 kq   = *reinterpret_cast<const char4*>(pk_base + static_cast<uint64_t>(tok) * kHeadDim + d4);
                    const float sk_l = (lane < 8u) ? __half2float(sk_base[static_cast<uint64_t>(tok) * 8u + lane]) : 0.0f;
                    const float sv_l = (lane < 4u) ? __half2float(sv_base[static_cast<uint64_t>(tok) * 4u + lane]) : 0.0f;
                    const float sk   = __shfl(sk_l, static_cast<int>(k_blk_idx), 32);
                    const float sv   = __shfl(sv_l, static_cast<int>(v_blk_idx), 32);
                    const uint2 k2   = make_uint2(
                        pack_bf16x2_fast(static_cast<float>(kq.x) * sk, static_cast<float>(kq.y) * sk),
                        pack_bf16x2_fast(static_cast<float>(kq.z) * sk, static_cast<float>(kq.w) * sk));
                    uint2 v2;
                    if (is_vq4) {
                        const uchar2 vp = *reinterpret_cast<const uchar2*>(pv_base + static_cast<uint64_t>(tok) * 64u + lane * 2u);
                        v2 = make_uint2(
                            pack_bf16x2_fast(static_cast<float>(static_cast<int>(vp.x & 15u) - 8) * sv,
                                             static_cast<float>(static_cast<int>(vp.x >> 4u) - 8) * sv),
                            pack_bf16x2_fast(static_cast<float>(static_cast<int>(vp.y & 15u) - 8) * sv,
                                             static_cast<float>(static_cast<int>(vp.y >> 4u) - 8) * sv));
                    } else {
                        const char4 vq = *reinterpret_cast<const char4*>(
                            reinterpret_cast<const int8_t*>(pv_base) + static_cast<uint64_t>(tok) * kHeadDim + d4);
                        v2 = make_uint2(
                            pack_bf16x2_fast(static_cast<float>(vq.x) * sv, static_cast<float>(vq.y) * sv),
                            pack_bf16x2_fast(static_cast<float>(vq.z) * sv, static_cast<float>(vq.w) * sv));
                    }
                    *reinterpret_cast<uint2*>(&s_k[buf][tk][d4]) = k2;
                    s_vt[buf][d4 + 0u][tk] = static_cast<uint16_t>(v2.x & 0xFFFFu);
                    s_vt[buf][d4 + 1u][tk] = static_cast<uint16_t>(v2.x >> 16u);
                    s_vt[buf][d4 + 2u][tk] = static_cast<uint16_t>(v2.y & 0xFFFFu);
                    s_vt[buf][d4 + 3u][tk] = static_cast<uint16_t>(v2.y >> 16u);
                }
            } else if (k_start >= pos0 && k_start + 15u < pos0 + T) {
                const uint64_t  base_off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                                            sp.scratch_off + (k_start - pos0)) * kHeadDim + d4;
                const uint16_t* sk_p     = sp.scratch_k + base_off;
                const uint16_t* sv_p     = sp.scratch_v + base_off;
                for (uint32_t tk = wave; tk < 16u; tk += 6u) {
                    const uint2 k2 = *reinterpret_cast<const uint2*>(sk_p + static_cast<uint64_t>(tk) * kHeadDim);
                    const uint2 v2 = *reinterpret_cast<const uint2*>(sv_p + static_cast<uint64_t>(tk) * kHeadDim);
                    *reinterpret_cast<uint2*>(&s_k[buf][tk][d4]) = k2;
                    s_vt[buf][d4 + 0u][tk] = static_cast<uint16_t>(v2.x & 0xFFFFu);
                    s_vt[buf][d4 + 1u][tk] = static_cast<uint16_t>(v2.x >> 16u);
                    s_vt[buf][d4 + 2u][tk] = static_cast<uint16_t>(v2.y & 0xFFFFu);
                    s_vt[buf][d4 + 3u][tk] = static_cast<uint16_t>(v2.y >> 16u);
                }
            } else {
                for (uint32_t tk = wave; tk < 16u; tk += 6u) {
                    const uint32_t kpos = k_start + tk;
                    uint2 k2 = make_uint2(0u, 0u);
                    uint2 v2 = make_uint2(0u, 0u);
                    if (kpos >= k_lo_abs && kpos < pos0 + T) {
                        load_prefill_kv_bf16_u2(kpos, kvh, lane, sp, k2, v2);
                    }
                    *reinterpret_cast<uint2*>(&s_k[buf][tk][d4]) = k2;
                    s_vt[buf][d4 + 0u][tk] = static_cast<uint16_t>(v2.x & 0xFFFFu);
                    s_vt[buf][d4 + 1u][tk] = static_cast<uint16_t>(v2.x >> 16u);
                    s_vt[buf][d4 + 2u][tk] = static_cast<uint16_t>(v2.y & 0xFFFFu);
                    s_vt[buf][d4 + 3u][tk] = static_cast<uint16_t>(v2.y >> 16u);
                }
            }
        } else {
            (void)use_cold_wht;
            if (k_start >= pos0 && k_start + 15u < pos0 + T) {
                const uint64_t  base_off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                                            sp.scratch_off + (k_start - pos0)) * kHeadDim + d4;
                const uint16_t* sk_p     = sp.scratch_k + base_off;
                const uint16_t* sv_p     = sp.scratch_v + base_off;
                for (uint32_t tk = wave; tk < 16u; tk += 6u) {
                    const uint2 k2 = *reinterpret_cast<const uint2*>(sk_p + static_cast<uint64_t>(tk) * kHeadDim);
                    const uint2 v2 = *reinterpret_cast<const uint2*>(sv_p + static_cast<uint64_t>(tk) * kHeadDim);
                    *reinterpret_cast<uint2*>(&s_k[buf][tk][d4]) = k2;
                    s_vt[buf][d4 + 0u][tk] = static_cast<uint16_t>(v2.x & 0xFFFFu);
                    s_vt[buf][d4 + 1u][tk] = static_cast<uint16_t>(v2.x >> 16u);
                    s_vt[buf][d4 + 2u][tk] = static_cast<uint16_t>(v2.y & 0xFFFFu);
                    s_vt[buf][d4 + 3u][tk] = static_cast<uint16_t>(v2.y >> 16u);
                }
            } else if (k_start >= k_lo_abs && k_start + 15u < pos0 && (!sp.is_full_visit || sp.page_tokens == 256u)) {
                const uint16_t* pk_base  = nullptr;
                const uint16_t* pv_base  = nullptr;
                uint32_t        base_tok = 0u;
                if (sp.is_full_visit) {
                    const uint32_t pg          = static_cast<uint32_t>(sp.page_table[k_start >> 8u]);
                    const uint64_t pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                    pk_base  = static_cast<const uint16_t*>(sp.kv_cache_k) + pg_row_base * kHeadDim + d4;
                    pv_base  = static_cast<const uint16_t*>(sp.kv_cache_v) + pg_row_base * kHeadDim + d4;
                    base_tok = k_start & 255u;
                } else {
                    const uint64_t head_row_base = static_cast<uint64_t>(kvh) * sp.ring_capacity;
                    pk_base  = static_cast<const uint16_t*>(sp.kv_cache_k) + head_row_base * kHeadDim + d4;
                    pv_base  = static_cast<const uint16_t*>(sp.kv_cache_v) + head_row_base * kHeadDim + d4;
                    base_tok = k_start % sp.ring_capacity;
                }
                for (uint32_t tk = wave; tk < 16u; tk += 6u) {
                    uint32_t tok = base_tok + tk;
                    if (!sp.is_full_visit && tok >= sp.ring_capacity) tok -= sp.ring_capacity;
                    const uint2 k2 = *reinterpret_cast<const uint2*>(pk_base + static_cast<uint64_t>(tok) * kHeadDim);
                    const uint2 v2 = *reinterpret_cast<const uint2*>(pv_base + static_cast<uint64_t>(tok) * kHeadDim);
                    *reinterpret_cast<uint2*>(&s_k[buf][tk][d4]) = k2;
                    s_vt[buf][d4 + 0u][tk] = static_cast<uint16_t>(v2.x & 0xFFFFu);
                    s_vt[buf][d4 + 1u][tk] = static_cast<uint16_t>(v2.x >> 16u);
                    s_vt[buf][d4 + 2u][tk] = static_cast<uint16_t>(v2.y & 0xFFFFu);
                    s_vt[buf][d4 + 3u][tk] = static_cast<uint16_t>(v2.y >> 16u);
                }
            } else {
                for (uint32_t tk = wave; tk < 16u; tk += 6u) {
                    const uint32_t kpos = k_start + tk;
                    uint2 k2 = make_uint2(0u, 0u);
                    uint2 v2 = make_uint2(0u, 0u);
                    if (kpos >= k_lo_abs && kpos < pos0 + T) {
                        if (kpos >= pos0) {
                            const uint64_t off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                                                  sp.scratch_off + (kpos - pos0)) * kHeadDim + d4;
                            k2 = *reinterpret_cast<const uint2*>(sp.scratch_k + off);
                            v2 = *reinterpret_cast<const uint2*>(sp.scratch_v + off);
                        } else {
                            const uint64_t row = kv_row_index(kpos, kvh, sp.is_full_visit, kNumKVHeads,
                                                              sp.ring_capacity, sp.page_tokens, sp.page_table);
                            k2 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(sp.kv_cache_k) + row * kHeadDim + d4);
                            v2 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(sp.kv_cache_v) + row * kHeadDim + d4);
                        }
                    }
                    *reinterpret_cast<uint2*>(&s_k[buf][tk][d4]) = k2;
                    s_vt[buf][d4 + 0u][tk] = static_cast<uint16_t>(v2.x & 0xFFFFu);
                    s_vt[buf][d4 + 1u][tk] = static_cast<uint16_t>(v2.x >> 16u);
                    s_vt[buf][d4 + 2u][tk] = static_cast<uint16_t>(v2.y & 0xFFFFu);
                    s_vt[buf][d4 + 3u][tk] = static_cast<uint16_t>(v2.y >> 16u);
                }
            }
        }

        if (sp.rel_on_the_fly && (first_abs < k_start + 15u + kRelExtent)) {
            if (tid < 96u) {
                const uint32_t d_base = (first_abs > k_start + 15u) ? (first_abs - (k_start + 15u)) : 0u;
                const uint32_t r_idx  = tid >> 1u;
                const uint32_t h8     = tid & 1u;
                const uint32_t d      = d_base + r_idx;
                uint4 rp_u4 = make_uint4(0u, 0u, 0u, 0u);
                if (d < kRelExtent) {
                    rp_u4 = ld_bf8_u4(rel_proj_p + static_cast<uint64_t>(d) * kDRel + h8 * 8u);
                }
                *reinterpret_cast<uint4*>(&s_rp[buf][r_idx][h8 * 8u]) = rp_u4;
            }
        }
    };

    // Unified single-instance tile runner (BF16 runs 1 phase; Quant/WHT runs up to 3 phases with WHT(Q) cold path).
    const uint32_t rem_lo   = has_wht_cold ? cold_kt_hi : kt_lo;
    const uint32_t n_phases = IS_QUANT ? 3u : 1u;

    for (uint32_t ph = 0u; ph < n_phases; ++ph) {
        uint32_t ph_lo = kt_hi;
        uint32_t ph_hi = kt_hi;
        bool     use_cold_wht = false;

        if constexpr (!IS_QUANT) {
            ph_lo = kt_lo;
            ph_hi = kt_hi;
        } else {
            if (ph == 0u) {
                if (has_wht_cold && kt_lo < cold_kt_lo) {
                    ph_lo = kt_lo;
                    ph_hi = cold_kt_lo;
                }
            } else if (ph == 1u) {
                if (has_wht_cold) {
                    if (kt_lo < cold_kt_lo) __syncthreads();
                    const uint32_t d4 = lane * 4u;
                    for (uint32_t h_i = 0u; h_i < kGqaRatio; ++h_i) {
                        const uint32_t h_abs = kvh * kGqaRatio + h_i;
                        for (uint32_t r = wave; r < 32u; r += 6u) {
                            const uint32_t qr = q_blk + r;
                            uint2 qw2 = make_uint2(0u, 0u);
                            if (qr < T) {
                                const uint64_t qoff = (static_cast<uint64_t>(h_abs) * sp.scratch_stride +
                                                       sp.scratch_off + qr) * kHeadDim + d4;
                                const float4 qw4 = wht128_wave32(ld_bf4(sp.scratch_q + qoff), lane);
                                qw2 = make_uint2(pack_bf16x2_fast(qw4.x, qw4.y), pack_bf16x2_fast(qw4.z, qw4.w));
                            }
                            *reinterpret_cast<uint2*>(&s_k[r >> 4u][r & 15u][d4]) = qw2;
                        }
                        __syncthreads();
                        if (hg == h_i) {
                            #pragma unroll
                            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                                const uint4 qw_raw = *reinterpret_cast<const uint4*>(&s_k[qt][n_row][64u * h_hlf + 8u * ks]);
                                qf[ks] = u4_to_v8bf16(qw_raw);
                            }
                        }
                        __syncthreads();
                    }
                    ph_lo        = cold_kt_lo;
                    ph_hi        = cold_kt_hi;
                    use_cold_wht = true;
                }
            } else {
                if (rem_lo < kt_hi) {
                    if (has_wht_cold) {
                        const uint16_t* q_reload = sp.scratch_q +
                            (static_cast<uint64_t>(head) * sp.scratch_stride + q_st_tok) * kHeadDim +
                            64u * h_hlf;
                        #pragma unroll
                        for (uint32_t ks = 0u; ks < 8u; ++ks) {
                            const uint4 raw = q_valid ? ld_bf8_u4(q_reload + 8u * ks) : make_uint4(0u, 0u, 0u, 0u);
                            qf[ks] = u4_to_v8bf16(raw);
                        }
                        __syncthreads();
                    }
                    ph_lo = rem_lo;
                    ph_hi = kt_hi;
                }
            }
        }

        if (ph_lo >= ph_hi) continue;

        for (uint32_t kt = ph_lo; kt <= ph_hi; ++kt) {
            if (kt > ph_lo) {
                const uint32_t kt_c    = kt - 1u;
                const uint32_t cur     = (kt_c - ph_lo) & 1u;
                const uint32_t k_start = kt_c << 4u;

                // S^T = K @ Q^T via gfx1201 BF16 WMMA (FP32 acc; full unroll keeps qf[8] in VGPRs -> PRIV=0!)
                v8f32 sacc = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const uint4 kf_raw = *reinterpret_cast<const uint4*>(&s_k[cur][n_row][64u * h_hlf + 8u * ks]);
                    sacc = wmma_bf16_16x16x16(u4_to_v8bf16(kf_raw), qf[ks], sacc);
                }

                const bool tile_all_vis = (k_start + 15u <= first_abs) &&
                                          (sp.is_full_visit || (last_abs < k_start + kSlidingWindow));
                const bool tile_has_rel = (first_abs < k_start + 15u + kRelExtent);

                float alpha    = 1.0f;
                uint4 pb       = make_uint4(0u, 0u, 0u, 0u);
                bool  tile_vis = false;

                if (tile_all_vis) {
                    float sv[8];
                    float mx_local = -1e30f;
                    if (!tile_has_rel) {
                        #pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) {
                            const float sc = sacc[e] * sc2;
                            sv[e]    = sc;
                            mx_local = fmaxf(mx_local, sc);
                        }
                    } else {
                        const uint32_t d_base = (first_abs > k_start + 15u) ? (first_abs - (k_start + 15u)) : 0u;
                        #pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) {
                            const uint32_t kpos = k_start + 8u * h_hlf + e;
                            float          sc   = sacc[e] * sc2;
                            const uint32_t dist = q_abs - kpos;
                            if (q_valid && dist < kRelExtent) {
                                if (sp.rel_on_the_fly) {
                                    const uint16_t* rp  = &s_rp[cur][dist - d_base][0];
                                    const uint4     rp0 = *reinterpret_cast<const uint4*>(rp);
                                    const uint4     rp1 = *reinterpret_cast<const uint4*>(rp + 8u);
                                    const float     rb  = dot8_bf16(r_lo, rp0) + dot8_bf16(r_hi, rp1);
                                    sc += bf16_to_f32(f32_to_bf16(rb)) * kLog2E;
                                } else if (rel_buf_p != nullptr) {
                                    sc += bf16_to_f32(rel_buf_p[(static_cast<uint64_t>(q_tok) * kNumQHeads + head) * kRelExtent + dist]) * kLog2E;
                                }
                            }
                            sv[e]    = sc;
                            mx_local = fmaxf(mx_local, sc);
                        }
                    }

                    const float mx_tile = fmaxf(mx_local, __shfl_xor(mx_local, 16, 32));
                    const float mn      = has_kv ? fmaxf(m_val, mx_tile) : mx_tile;
                    alpha = has_kv ? exp2f(m_val - mn) : 0.0f;
                    const float w0 = exp2f(sv[0] - mn), w1 = exp2f(sv[1] - mn);
                    const float w2 = exp2f(sv[2] - mn), w3 = exp2f(sv[3] - mn);
                    const float w4 = exp2f(sv[4] - mn), w5 = exp2f(sv[5] - mn);
                    const float w6 = exp2f(sv[6] - mn), w7 = exp2f(sv[7] - mn);
                    float rs = ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7));
                    rs    += __shfl_xor(rs, 16, 32);
                    l_val  = l_val * alpha + rs;
                    m_val  = mn;
                    has_kv = true;
                    pb     = make_uint4(pack_bf16x2_fast(w0, w1), pack_bf16x2_fast(w2, w3),
                                        pack_bf16x2_fast(w4, w5), pack_bf16x2_fast(w6, w7));
                    tile_vis = true;
                } else {
                    float    sv[8];
                    uint32_t vis_mask = 0u;
                    float    mx_local = -1e30f;
                    const uint32_t d_base = (first_abs > k_start + 15u) ? (first_abs - (k_start + 15u)) : 0u;
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t kpos = k_start + 8u * h_hlf + e;
                        const bool     vis  = q_valid && (kpos < pos0 + T) && (kpos <= q_abs) &&
                                              (sp.is_full_visit || (q_abs - kpos < kSlidingWindow));
                        if (vis) {
                            float sc = sacc[e] * sc2;
                            if (tile_has_rel) {
                                const uint32_t dist = q_abs - kpos;
                                if (dist < kRelExtent) {
                                    if (sp.rel_on_the_fly) {
                                        const uint16_t* rp  = &s_rp[cur][dist - d_base][0];
                                        const uint4     rp0 = *reinterpret_cast<const uint4*>(rp);
                                        const uint4     rp1 = *reinterpret_cast<const uint4*>(rp + 8u);
                                        const float     rb  = dot8_bf16(r_lo, rp0) + dot8_bf16(r_hi, rp1);
                                        sc += bf16_to_f32(f32_to_bf16(rb)) * kLog2E;
                                    } else if (rel_buf_p != nullptr) {
                                        sc += bf16_to_f32(rel_buf_p[(static_cast<uint64_t>(q_tok) * kNumQHeads + head) * kRelExtent + dist]) * kLog2E;
                                    }
                                }
                            }
                            sv[e]     = sc;
                            mx_local  = fmaxf(mx_local, sc);
                            vis_mask |= (1u << e);
                        } else {
                            sv[e] = -1e30f;
                        }
                    }

                    const float mx_peer  = __shfl_xor(mx_local, 16, 32);
                    const bool  any_peer = (__shfl_xor((vis_mask != 0u) ? 1 : 0, 16, 32) != 0);
                    tile_vis             = (vis_mask != 0u) || any_peer;
                    const float mx_tile  = fmaxf(mx_local, mx_peer);

                    if (tile_vis) {
                        const float mn = has_kv ? fmaxf(m_val, mx_tile) : mx_tile;
                        alpha = has_kv ? exp2f(m_val - mn) : 0.0f;
                        const float w0 = ((vis_mask &   1u) != 0u) ? exp2f(sv[0] - mn) : 0.0f;
                        const float w1 = ((vis_mask &   2u) != 0u) ? exp2f(sv[1] - mn) : 0.0f;
                        const float w2 = ((vis_mask &   4u) != 0u) ? exp2f(sv[2] - mn) : 0.0f;
                        const float w3 = ((vis_mask &   8u) != 0u) ? exp2f(sv[3] - mn) : 0.0f;
                        const float w4 = ((vis_mask &  16u) != 0u) ? exp2f(sv[4] - mn) : 0.0f;
                        const float w5 = ((vis_mask &  32u) != 0u) ? exp2f(sv[5] - mn) : 0.0f;
                        const float w6 = ((vis_mask &  64u) != 0u) ? exp2f(sv[6] - mn) : 0.0f;
                        const float w7 = ((vis_mask & 128u) != 0u) ? exp2f(sv[7] - mn) : 0.0f;
                        float rs = ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7));
                        rs     += __shfl_xor(rs, 16, 32);
                        l_val   = l_val * alpha + rs;
                        m_val   = mn;
                        has_kv  = true;
                        pb      = make_uint4(pack_bf16x2_fast(w0, w1), pack_bf16x2_fast(w2, w3),
                                             pack_bf16x2_fast(w4, w5), pack_bf16x2_fast(w6, w7));
                    }
                }

                // O^T = V^T @ P^T via gfx1201 BF16 WMMA (FP32 acc; full unroll keeps o_acc[8] in VGPRs -> PRIV=0!)
                if (wave_any(tile_vis)) {
                    const v8bf16 p_frag   = u4_to_v8bf16(pb);
                    const bool   do_scale = wave_any(alpha != 1.0f);
                    if (do_scale) {
                        #pragma unroll
                        for (uint32_t dt = 0u; dt < 8u; ++dt) {
                            const uint4 va_raw = *reinterpret_cast<const uint4*>(&s_vt[cur][dt * 16u + n_row][8u * h_hlf]);
                            o_acc[dt] = wmma_bf16_16x16x16(u4_to_v8bf16(va_raw), p_frag, o_acc[dt] * alpha);
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t dt = 0u; dt < 8u; ++dt) {
                            const uint4 va_raw = *reinterpret_cast<const uint4*>(&s_vt[cur][dt * 16u + n_row][8u * h_hlf]);
                            o_acc[dt] = wmma_bf16_16x16x16(u4_to_v8bf16(va_raw), p_frag, o_acc[dt]);
                        }
                    }
                }
            }

            if (kt < ph_hi) {
                load_tile(kt, (kt - ph_lo) & 1u, use_cold_wht);
                __syncthreads();
            }
        }
    }

    // Per-token sink integration + vectorized uint4 fused sigmoid output gate
    if (q_valid) {
        const float sink_s = bf16_to_f32(sp.sink[static_cast<uint64_t>(q_tok) * kNumQHeads + head]) * kLog2E;
        const float m_tot  = has_kv ? fmaxf(m_val, sink_s) : sink_s;
        const float s_kv   = has_kv ? exp2f(m_val - m_tot) : 0.0f;
        const float s_snk  = exp2f(sink_s - m_tot);
        const float denom  = l_val * s_kv + s_snk;
        const float o_sc   = (has_kv && denom > 0.0f) ? (s_kv / denom) : 0.0f;

        const uint64_t  row_off  = (static_cast<uint64_t>(q_tok) * kNumQHeads + head) * kHeadDim + 8u * h_hlf;
        const uint16_t* gate_row = sp.gate + row_off;
        uint16_t*       out_row  = sp.out_gated + row_off;

        #pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const v8f32 ov  = o_acc[dt] * o_sc;
            const uint4 g8  = ld_bf8_u4(gate_row + dt * 16u);
            const float y0  = ov[0] * (1.0f / (1.0f + expf(-bf_lo(g8.x))));
            const float y1  = ov[1] * (1.0f / (1.0f + expf(-bf_hi(g8.x))));
            const float y2  = ov[2] * (1.0f / (1.0f + expf(-bf_lo(g8.y))));
            const float y3  = ov[3] * (1.0f / (1.0f + expf(-bf_hi(g8.y))));
            const float y4  = ov[4] * (1.0f / (1.0f + expf(-bf_lo(g8.z))));
            const float y5  = ov[5] * (1.0f / (1.0f + expf(-bf_hi(g8.z))));
            const float y6  = ov[6] * (1.0f / (1.0f + expf(-bf_lo(g8.w))));
            const float y7  = ov[7] * (1.0f / (1.0f + expf(-bf_hi(g8.w))));
            *reinterpret_cast<uint4*>(out_row + dt * 16u) = make_uint4(
                pack_bf16x2(y0, y1), pack_bf16x2(y2, y3),
                pack_bf16x2(y4, y5), pack_bf16x2(y6, y7));
        }
    }
}

template <bool IS_QUANT>
__global__ void __launch_bounds__(192, 2) k_attn_prefill_wmma_bf16(AttnPrefillLaunchArgs a) {
    const uint32_t num_qb = (a.num_tokens + 31u) >> 5u;
    const uint32_t kvh    = blockIdx.y;
    if (blockIdx.x >= num_qb || kvh >= kNumKVHeads) return;
    // Reverse causal scheduling: heaviest causal Q-blocks launch first to eliminate CU tail imbalance!
    const uint32_t qb = (num_qb - 1u) - blockIdx.x;
    const PrefillSeqParams sp = make_single_seq_params(a);
    prefill_wmma_bf16_tile_body<IS_QUANT>(sp, qb, kvh, threadIdx.x);
}

template <bool IS_QUANT>
__global__ void __launch_bounds__(192, 2) k_attn_prefill_wmma_bf16_packed(AttnPrefillPackedLaunchArgs a) {
    const uint32_t tile = blockIdx.x;
    const uint32_t kvh  = blockIdx.y;
    if (tile >= a.num_tiles || kvh >= kNumKVHeads) return;
    const uint32_t seq_idx = static_cast<uint32_t>(a.tile_seq[tile]);
    const uint32_t qb      = static_cast<uint32_t>(a.tile_qb[tile]);
    const PrefillSeqParams sp = make_packed_seq_params(a, seq_idx);
    prefill_wmma_bf16_tile_body<IS_QUANT>(sp, qb, kvh, threadIdx.x);
}

// ============================================================================
// 2b. Reference Wave32 SIMT BF16 FlashAttention Prefill (`use_wmma_bf16 = false`)
// ============================================================================
__device__ __forceinline__ void prefill_simt_bf16_tok_body(const PrefillSeqParams& sp,
                                                           uint32_t t,
                                                           uint32_t kvh,
                                                           uint32_t tid) {
    if (t >= sp.num_tokens) return;
    const uint32_t wave  = tid >> 5u; // 0..2 (GQA head)
    const uint32_t lane  = tid & 31u; // 0..31 (4 dims/lane)
    const uint32_t q_abs = sp.pos0 + t;
    const uint32_t head  = kvh * kGqaRatio + wave;
    const uint32_t d4    = lane * 4u;
    const uint64_t st_i  = static_cast<uint64_t>(sp.scratch_off) + t;

    const float  sc2 = kInvSqrt128 * kLog2E;
    const float4 q0  = ld_bf4(sp.scratch_q + (static_cast<uint64_t>(head) * sp.scratch_stride + st_i) * kHeadDim + d4);
    const float4 q_s = make_float4(q0.x * sc2, q0.y * sc2, q0.z * sc2, q0.w * sc2);

    float rv[kDRel];
    if (sp.rel_on_the_fly) {
        const uint16_t* rp = sp.scratch_r + (static_cast<uint64_t>(head) * sp.scratch_stride + st_i) * kDRel;
        #pragma unroll
        for (uint32_t j = 0u; j < kDRel; ++j) rv[j] = bf16_to_f32(rp[j]);
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < kDRel; ++j) rv[j] = 0.0f;
    }

    const uint32_t k_lo = (sp.is_full_visit || q_abs + 1u <= kSlidingWindow)
                            ? 0u : (q_abs + 1u - kSlidingWindow);
    const uint32_t k_hi = q_abs + 1u;

    __shared__ float s_k[16][kHeadDim];
    __shared__ float s_v[16][kHeadDim];

    float  m_val  = -1e30f;
    float  l_val  = 0.0f;
    bool   has_kv = false;
    float4 o_acc  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const uint16_t* rel_proj_p = sp.rel_proj_t;
    const uint16_t* rel_buf_p  = sp.scratch_rel;

    for (uint32_t base = k_lo; base < k_hi; base += 16u) {
        const uint32_t n_valid = min(16u, k_hi - base);
        for (uint32_t tk = wave; tk < n_valid; tk += 3u) {
            float4 k4, v4;
            load_prefill_kv_unrotated_f4(base + tk, kvh, lane, sp, k4, v4);
            *reinterpret_cast<float4*>(&s_k[tk][d4]) = k4;
            *reinterpret_cast<float4*>(&s_v[tk][d4]) = v4;
        }
        __syncthreads();

        for (uint32_t tk = 0u; tk < n_valid; ++tk) {
            const uint32_t kpos = base + tk;
            const float4   k4   = *reinterpret_cast<const float4*>(&s_k[tk][d4]);
            const float4   v4   = *reinterpret_cast<const float4*>(&s_v[tk][d4]);
            float          sc   = wave_sum_f32(dot4_f32(q_s, k4));
            const uint32_t dist = q_abs - kpos;
            if (dist < kRelExtent) {
                if (sp.rel_on_the_fly) {
                    const uint16_t* rp = rel_proj_p + static_cast<uint64_t>(dist) * kDRel;
                    float rb = 0.0f;
                    #pragma unroll
                    for (uint32_t j = 0u; j < kDRel; ++j) rb = fmaf(rv[j], bf16_to_f32(rp[j]), rb);
                    sc += bf16_to_f32(f32_to_bf16(rb)) * kLog2E;
                } else if (rel_buf_p != nullptr) {
                    sc += bf16_to_f32(rel_buf_p[(static_cast<uint64_t>(t) * kNumQHeads + head) * kRelExtent + dist]) * kLog2E;
                }
            }
            if (!has_kv || sc > m_val) {
                const float fac = has_kv ? exp2f(m_val - sc) : 0.0f;
                l_val *= fac;
                o_acc.x *= fac; o_acc.y *= fac; o_acc.z *= fac; o_acc.w *= fac;
                m_val  = sc;
                has_kv = true;
            }
            const float w = exp2f(sc - m_val);
            l_val += w;
            o_acc.x = fmaf(w, v4.x, o_acc.x);
            o_acc.y = fmaf(w, v4.y, o_acc.y);
            o_acc.z = fmaf(w, v4.z, o_acc.z);
            o_acc.w = fmaf(w, v4.w, o_acc.w);
        }
        __syncthreads();
    }

    const float sink_s = bf16_to_f32(sp.sink[static_cast<uint64_t>(t) * kNumQHeads + head]) * kLog2E;
    const float m_tot  = has_kv ? fmaxf(m_val, sink_s) : sink_s;
    const float s_kv   = has_kv ? exp2f(m_val - m_tot) : 0.0f;
    const float s_snk  = exp2f(sink_s - m_tot);
    const float denom  = l_val * s_kv + s_snk;
    const float o_sc   = (has_kv && denom > 0.0f) ? (s_kv / denom) : 0.0f;

    const uint64_t out_off = (static_cast<uint64_t>(t) * kNumQHeads + head) * kHeadDim + d4;
    const float4   g4      = ld_bf4(sp.gate + out_off);
    const float4   gated   = make_float4((o_acc.x * o_sc) * (1.0f / (1.0f + expf(-g4.x))),
                                         (o_acc.y * o_sc) * (1.0f / (1.0f + expf(-g4.y))),
                                         (o_acc.z * o_sc) * (1.0f / (1.0f + expf(-g4.z))),
                                         (o_acc.w * o_sc) * (1.0f / (1.0f + expf(-g4.w))));
    st_bf4(sp.out_gated + out_off, gated);
}

__global__ void __launch_bounds__(96) k_attn_prefill_simt_bf16(AttnPrefillLaunchArgs a) {
    const uint32_t t   = blockIdx.x;
    const uint32_t kvh = blockIdx.y;
    if (t >= a.num_tokens || kvh >= kNumKVHeads) return;
    const PrefillSeqParams sp = make_single_seq_params(a);
    prefill_simt_bf16_tok_body(sp, t, kvh, threadIdx.x);
}

__global__ void __launch_bounds__(96) k_attn_prefill_simt_bf16_packed(AttnPrefillPackedLaunchArgs a) {
    const uint32_t tile = blockIdx.x >> 5u;
    const uint32_t sub  = blockIdx.x & 31u;
    const uint32_t kvh  = blockIdx.y;
    if (tile >= a.num_tiles || kvh >= kNumKVHeads) return;
    const uint32_t seq_idx = static_cast<uint32_t>(a.tile_seq[tile]);
    const uint32_t qb      = static_cast<uint32_t>(a.tile_qb[tile]);
    const uint32_t t       = qb * 32u + sub;
    const PrefillSeqParams sp = make_packed_seq_params(a, seq_idx);
    prefill_simt_bf16_tok_body(sp, t, kvh, threadIdx.x);
}

// ============================================================================
// 3. Deferred KV Cache + Hot Slab + Conv Ring Write Epilogue (Safe for T > 16!)
// ============================================================================
__device__ __forceinline__ void prefill_kv_write_body(const PrefillSeqParams& sp,
                                                      uint32_t t,
                                                      uint32_t kvh,
                                                      uint32_t lane) {
    if (t >= sp.num_tokens) return;

    const uint32_t T          = sp.num_tokens;
    const uint32_t pos        = sp.pos0 + t;
    const uint32_t d4         = lane * 4u;
    const bool     is_ring    = !sp.is_full_visit;
    const uint32_t kv_start   = (is_ring && T > sp.ring_capacity) ? (T - sp.ring_capacity) : 0u;
    const uint32_t ring_start = (T > kConvRingRows) ? (T - kConvRingRows) : 0u;

    const uint64_t src_off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                              sp.scratch_off + t) * kHeadDim + d4;
    const uint2 k2 = *reinterpret_cast<const uint2*>(sp.scratch_k + src_off);
    const uint2 v2 = *reinterpret_cast<const uint2*>(sp.scratch_v + src_off);

    if (t >= kv_start && sp.kv_cache_k != nullptr && sp.kv_cache_v != nullptr) {
        const uint64_t row = kv_row_index(pos, kvh, sp.is_full_visit, kNumKVHeads,
                                          sp.ring_capacity, sp.page_tokens, sp.page_table);
        if (sp.kv_dtype == 0u) {
            *reinterpret_cast<uint2*>(static_cast<uint16_t*>(sp.kv_cache_k) + row * kHeadDim + d4) = k2;
            *reinterpret_cast<uint2*>(static_cast<uint16_t*>(sp.kv_cache_v) + row * kHeadDim + d4) = v2;
        } else {
            const float4 k4 = make_float4(bf_lo(k2.x), bf_hi(k2.x), bf_lo(k2.y), bf_hi(k2.y));
            const float4 v4 = make_float4(bf_lo(v2.x), bf_hi(v2.x), bf_lo(v2.y), bf_hi(v2.y));
            if (kv_uses_wht(sp.kv_dtype)) {
                quant_store_q8(wht128_wave32(k4, lane), 16u, row, kHeadDim, lane,
                               static_cast<int8_t*>(sp.kv_cache_k),
                               static_cast<__half*>(sp.kv_scales_k));
            } else {
                quant_store_q8(k4, 32u, row, kHeadDim, lane,
                               static_cast<int8_t*>(sp.kv_cache_k),
                               static_cast<__half*>(sp.kv_scales_k));
            }
            if (sp.kv_dtype == 3u) {
                quant_store_v_q4(v4, row, kHeadDim, lane,
                                 static_cast<uint8_t*>(sp.kv_cache_v),
                                 static_cast<__half*>(sp.kv_scales_v));
            } else {
                quant_store_q8(v4, 32u, row, kHeadDim, lane,
                               static_cast<int8_t*>(sp.kv_cache_v),
                               static_cast<__half*>(sp.kv_scales_v));
            }
        }
    }

    const uint32_t hot_N = sp.pos0 + T;
    if (sp.has_hot_bf16 && sp.kv_dtype != 0u && sp.kv_hot_bf16 != nullptr &&
        (pos < 4u || pos + 64u >= hot_N)) {
        const uint32_t slot = (pos < 4u) ? pos : (4u + (pos & 63u));
        *reinterpret_cast<uint2*>(sp.kv_hot_bf16 +
            hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4) = k2;
        *reinterpret_cast<uint2*>(sp.kv_hot_bf16 +
            hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4) = v2;
    }

    if (t >= ring_start && sp.conv_ring_k != nullptr && sp.conv_ring_v != nullptr) {
        const uint32_t rp     = pos % kConvRingRows;
        const uint32_t kvh_of = kvh * kHeadDim + d4;
        *reinterpret_cast<uint2*>(sp.conv_ring_k + static_cast<uint64_t>(rp) * kKVDim + kvh_of) =
            *reinterpret_cast<const uint2*>(sp.k_raw + static_cast<uint64_t>(t) * kKVDim + kvh_of);
        *reinterpret_cast<uint2*>(sp.conv_ring_v + static_cast<uint64_t>(rp) * kKVDim + kvh_of) =
            *reinterpret_cast<const uint2*>(sp.v_raw + static_cast<uint64_t>(t) * kKVDim + kvh_of);
    }
}

__global__ void __launch_bounds__(128) k_prefill_kv_write(AttnPrefillLaunchArgs a) {
    const uint32_t kvh  = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.x * 4u + wave;
    if (t >= a.num_tokens || kvh >= kNumKVHeads) return;
    const PrefillSeqParams sp = make_single_seq_params(a);
    prefill_kv_write_body(sp, t, kvh, lane);
}

__global__ void __launch_bounds__(128) k_prefill_kv_write_packed(AttnPrefillPackedLaunchArgs a) {
    const uint32_t tile = blockIdx.x >> 3u;
    const uint32_t sub  = blockIdx.x & 7u;
    const uint32_t kvh  = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (tile >= a.num_tiles || kvh >= kNumKVHeads) return;
    const uint32_t seq_idx = static_cast<uint32_t>(a.tile_seq[tile]);
    const uint32_t qb      = static_cast<uint32_t>(a.tile_qb[tile]);
    const uint32_t t       = qb * 32u + sub * 4u + wave;
    const PrefillSeqParams sp = make_packed_seq_params(a, seq_idx);
    prefill_kv_write_body(sp, t, kvh, lane);
}

} // namespace

void hip_launch_attn_prefill(void* hip_stream, const AttnPrefillLaunchArgs& a) {
    if (a.num_tokens == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    const uint32_t T_pad = (a.num_tokens + 31u) & ~31u;

    // 1. Deferred-ring-safe prologue (K/V sconv + Q/K/V/R clip/norm/tau)
    const uint32_t gy_pro = prefill_pad_grid_avoid_2048((T_pad + 7u) >> 3u, kNumQHeads, 8u);
    hipLaunchKernelGGL(k_prefill_prologue,
                       dim3(kNumQHeads, gy_pro, 1u), dim3(256u, 1u, 1u), 0, st, a);

    // 2. BF16 FlashAttention (WMMA BF16 or reference SIMT BF16 — NEVER FP8!)
    if (a.use_wmma_bf16) {
        const uint32_t gx_wmma = prefill_pad_grid_avoid_2048((a.num_tokens + 31u) >> 5u, kNumKVHeads, 6u);
        if (a.kv_dtype == 0u) {
            hipLaunchKernelGGL((k_attn_prefill_wmma_bf16<false>),
                               dim3(gx_wmma, kNumKVHeads, 1u), dim3(192u, 1u, 1u), 0, st, a);
        } else {
            hipLaunchKernelGGL((k_attn_prefill_wmma_bf16<true>),
                               dim3(gx_wmma, kNumKVHeads, 1u), dim3(192u, 1u, 1u), 0, st, a);
        }
    } else {
        const uint32_t gx_simt = prefill_pad_grid_avoid_2048(a.num_tokens, kNumKVHeads, 3u);
        hipLaunchKernelGGL(k_attn_prefill_simt_bf16,
                           dim3(gx_simt, kNumKVHeads, 1u), dim3(96u, 1u, 1u), 0, st, a);
    }

    // 3. Deferred KV cache + hot slab + conv ring write (runs strictly AFTER attention reads old cache/ring!)
    const uint32_t gx_kv = prefill_pad_grid_avoid_2048((a.num_tokens + 3u) >> 2u, kNumKVHeads, 4u);
    hipLaunchKernelGGL(k_prefill_kv_write,
                       dim3(gx_kv, kNumKVHeads, 1u), dim3(128u, 1u, 1u), 0, st, a);
}

void hip_launch_attn_prefill_packed(void* hip_stream, const AttnPrefillPackedLaunchArgs& a) {
    if (a.num_seqs == 0u || a.num_tiles == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    // 1. Packed deferred-ring-safe prologue (4 WGs of 8 waves per 32-token tile)
    const uint32_t gy_pro = prefill_pad_grid_avoid_2048(a.num_tiles * 4u, kNumQHeads, 8u);
    hipLaunchKernelGGL(k_prefill_prologue_packed,
                       dim3(kNumQHeads, gy_pro, 1u), dim3(256u, 1u, 1u), 0, st, a);

    // 2. Packed BF16 FlashAttention across all <=16 requests in ONE launch (NEVER FP8!)
    if (a.use_wmma_bf16) {
        const uint32_t gx_wmma = prefill_pad_grid_avoid_2048(a.num_tiles, kNumKVHeads, 6u);
        if (a.kv_dtype == 0u) {
            hipLaunchKernelGGL((k_attn_prefill_wmma_bf16_packed<false>),
                               dim3(gx_wmma, kNumKVHeads, 1u), dim3(192u, 1u, 1u), 0, st, a);
        } else {
            hipLaunchKernelGGL((k_attn_prefill_wmma_bf16_packed<true>),
                               dim3(gx_wmma, kNumKVHeads, 1u), dim3(192u, 1u, 1u), 0, st, a);
        }
    } else {
        const uint32_t gx_simt = prefill_pad_grid_avoid_2048(a.num_tiles * 32u, kNumKVHeads, 3u);
        hipLaunchKernelGGL(k_attn_prefill_simt_bf16_packed,
                           dim3(gx_simt, kNumKVHeads, 1u), dim3(96u, 1u, 1u), 0, st, a);
    }

    // 3. Packed deferred KV cache + hot slab + conv ring write (8 WGs of 4 waves per 32-token tile)
    const uint32_t gx_kv = prefill_pad_grid_avoid_2048(a.num_tiles * 8u, kNumKVHeads, 4u);
    hipLaunchKernelGGL(k_prefill_kv_write_packed,
                       dim3(gx_kv, kNumKVHeads, 1u), dim3(128u, 1u, 1u), 0, st, a);
}

} // namespace magneto::k_attn
