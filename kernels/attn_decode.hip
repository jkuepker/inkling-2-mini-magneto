// kernels/attn_decode.hip — IEEE-Strict High-Occupancy Wave32 GQA-3 Split-K Decode & Verify Attention
//
// Target: AMD Radeon AI PRO R9700 (gfx1201, wave32). Compiled IEEE-strict (`-fno-fast-math -ffp-contract=off`).
// Exact Inkling-2-Mini contracts:
//   - K/V K=4 short conv (static 5^-0.5 on 40 SWA visits, dynamic 9^-0.5 on 8 full visits) -> BF16
//   - K L2-clip (theta_qk = 22.627416997969522f, src_eps = 1e-6f, NO learned scale)
//   - V unit RMSNorm (rms_norm_eps = 1e-6f, NO gamma)
//   - Q scale + L2-clip, R scale + L2-clip (theta_rel = 8.0f)
//   - Log-pos scaling tau(pos) = 1.0f + 0.1f * logf((pos + 1) / 8192.0f) for pos + 1 > 8192 on FULL visits ONLY,
//     applied to Q and R (NEVER K!), rounded to BF16 after clip AND after *tau!
//   - KV cache write into SWA ring (pos % ring_capacity) or paged full KV slab via page_table[pos / page_tokens]
//     across all 4 KVDtypes (BF16, Q8_B32, WHT_KQ8B16_VQ8B32, WHT_KQ8B16_VQ4B32) + hot BF16 slab
//   - Wave32 Split-K GQA-3 (H=24, Hk=8, G=3, Dh=128, scale=1/sqrt(128)) + coalesced dynamic-extent rel_proj_t +
//     exact per-query sink + fused sigmoid output gate + strict ascending split combine (0-bit-diff exact_rows R=1..16!)
//   - Fixed-address StepParams support for HIP Graph invariance.
//
// Phase 3 gfx1201 Optimizations:
//   - Prologue BIAS_PRE: dynamic extent `max_rel = min(1024, pos_r + 1)` + 2-lanes/row 100% coalesced `uint4` loads
//     (cuts `rv` VGPRs 16->8 and memory instructions up to 128x at short seqlen).
//   - `k_attn_decode_exact_s1`: 64-key sub-chunks (16 keys/wave -> lights up all 4 waves even at seqlen 48!),
//     zero-division BF16 SWA-ring / Full-paged 4-key software-pipelined unroll (`global_load_b64`, 0-bit-diff!),
//     and single-split fused sink + sigmoid(gate) epilogue (skips `k_attn_decode_combine` when `num_splits == 1`).
//   - `k_attn_decode_gqa_splitk`: LDS score buffer (0 B private scratch) + fast early exit on empty splits.

#include "attn_common.cuh"
#include "attn_launchers.hpp"

namespace magneto::k_attn {

namespace {

// Direct 8-byte aligned BF16x4 load/store (zero runtime alignment branch; all KV/Q/gate rows are 256B-aligned
// and `d4 = lane * 4` is 8B-aligned).
__device__ __forceinline__ float4 u2_to_bf4(uint2 p) {
    return make_float4(bf_lo(p.x), bf_hi(p.x), bf_lo(p.y), bf_hi(p.y));
}

__device__ __forceinline__ float4 ld_bf4_u2(const uint16_t* ptr) {
    return u2_to_bf4(*reinterpret_cast<const uint2*>(ptr));
}

__device__ __forceinline__ void st_bf4_u2(uint16_t* ptr, float4 v) {
    *reinterpret_cast<uint2*>(ptr) = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__device__ __forceinline__ uint4 ld_bf8_u4_aligned(const uint16_t* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

// Deterministic balanced Split-K stride for `exact_rows` (pure function of `n_vis = hi - lo` ONLY!).
// Eliminates the 69x split-59 tail stall at 32K (`n_vis=32769` -> 57 balanced splits of 576 keys vs
// 59x256 + 1x17665!) while keeping <= 58 active splits for ALL n_vis so `R=1` == `R=2..16` and
// `batch` == sequential `R=1` remain 100% 0-bit-diff (even when R=16 nudges num_splits 60 -> 59).
__device__ __forceinline__ uint32_t decode_exact_split_stride(uint32_t n_vis) {
    if (n_vis <= 14848u) return kSplitKExact; // <= 58 * 256  (0..14.5K: unchanged)
    if (n_vis <= 33408u) return 576u;         // <= 58 * 576  (14.5K..32.6K: 57 balanced splits @ 32K!)
    if (n_vis <= 66816u) return 1152u;        // <= 58 * 1152 (32.6K..65.2K: 57 balanced splits @ 64K!)
    if (n_vis <= 133632u) return 2304u;
    return 4608u;
}

__device__ __forceinline__ void decode_step_f4(float4 q4,
                                               float4 k4,
                                               float4 v4,
                                               float rel_bias_log2,
                                               bool has_rel,
                                               float& m_sg,
                                               float& l_sg,
                                               float4& o_sg) {
    float score = wave_sum_f32(dot4_f32(q4, k4));
    if (has_rel) score += rel_bias_log2;
    if (score > m_sg) {
        const float fac = (m_sg == -INFINITY) ? 0.0f : exp2f(m_sg - score);
        l_sg *= fac;
        o_sg.x *= fac; o_sg.y *= fac; o_sg.z *= fac; o_sg.w *= fac;
        m_sg = score;
    }
    const float w = exp2f(score - m_sg);
    l_sg += w;
    o_sg.x = fmaf(w, v4.x, o_sg.x);
    o_sg.y = fmaf(w, v4.y, o_sg.y);
    o_sg.z = fmaf(w, v4.z, o_sg.z);
    o_sg.w = fmaf(w, v4.w, o_sg.w);
}

// Fast 0-bit-diff cold-region quantized KV inner loop (`WHT_KQ8B16_VQ4B32` when IS_Q4=true,
// or `Q8_B32` / `WHT_KQ8B16_VQ8B32` when IS_Q4=false):
//   - Zero hot-slab checks, zero candidate checks, zero integer divisions in hot loop
//   - Hoists `page_table[j >> 8]` once per 256-token page (Full) or `j % ring_cap` once per wave (SWA)
//   - 4-key unrolled prefetch of `char4` K + `uchar2`/`char4` V + 1 coalesced wave32 `__half` scale load!
//   - Advances `j` to `cold_hi` (on Full with non-256 `page_tokens`, returns without advancing `j`).
template <bool IS_FULL, bool IS_Q4>
__device__ __forceinline__ void decode_cold_quant_range(uint32_t&       j,
                                                        uint32_t        cold_hi,
                                                        uint32_t        ref_pos,
                                                        uint32_t        kvh,
                                                        uint32_t        lane,
                                                        uint32_t        ring_cap,
                                                        uint32_t        page_tokens,
                                                        uint32_t        kv_dtype,
                                                        const void*     kv_cache_k,
                                                        const void*     kv_cache_v,
                                                        const __half*   kv_scales_k,
                                                        const __half*   kv_scales_v,
                                                        const int32_t*  page_table,
                                                        float4          q_use,
                                                        const uint16_t* rel_row,
                                                        float&          m_sg,
                                                        float&          l_sg,
                                                        float4&         o_sg) {
    if (j >= cold_hi) return;
    if constexpr (IS_FULL) {
        if (page_tokens != 256u) return;
    }

    const uint32_t d4        = lane * 4u;
    const uint32_t knb       = IS_Q4 ? 8u : ((kv_dtype == 1u) ? 4u : 8u);
    const uint32_t k_blk_idx = IS_Q4 ? (lane >> 2u) : ((kv_dtype == 1u) ? (lane >> 3u) : (lane >> 2u));
    const uint32_t v_blk_idx = lane >> 3u;

    auto run_contig_4x = [&](const int8_t*  pk_base,
                             const uint8_t* pv_base,
                             const __half*  sk_base,
                             const __half*  sv_base,
                             uint32_t&      tok,
                             uint32_t       seg_end) {
        while (j + 4u <= seg_end) {
            const uint64_t k_off0 = static_cast<uint64_t>(tok) * kHeadDim + d4;
            const char4 kq0 = *reinterpret_cast<const char4*>(pk_base + k_off0);
            const char4 kq1 = *reinterpret_cast<const char4*>(pk_base + k_off0 + 128u);
            const char4 kq2 = *reinterpret_cast<const char4*>(pk_base + k_off0 + 256u);
            const char4 kq3 = *reinterpret_cast<const char4*>(pk_base + k_off0 + 384u);

            // Coalesced wave32 K-scale load (32 __half = 64B for knb=8, or 16 __half = 32B for knb=4)
            const uint64_t sk_off0 = static_cast<uint64_t>(tok) * knb;
            const float sk_lane = (lane < 4u * knb) ? __half2float(sk_base[sk_off0 + lane]) : 0.0f;

            // Coalesced 16-lane V-scale load (4 keys x 4 blocks = 16 __half = 32B)
            const uint64_t sv_off0 = static_cast<uint64_t>(tok) * 4u;
            const float sv_lane = (lane < 16u) ? __half2float(sv_base[sv_off0 + lane]) : 0.0f;

            const uint32_t d0 = ref_pos - j;
            auto get_rel = [&](uint32_t dist, bool& hr) -> float {
                hr = (dist < kRelExtent);
                return hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
            };

            if constexpr (IS_Q4) {
                const uint64_t v_off0 = static_cast<uint64_t>(tok) * 64u + lane * 2u;
                const uchar2 vp0 = *reinterpret_cast<const uchar2*>(pv_base + v_off0);
                const uchar2 vp1 = *reinterpret_cast<const uchar2*>(pv_base + v_off0 + 64u);
                const uchar2 vp2 = *reinterpret_cast<const uchar2*>(pv_base + v_off0 + 128u);
                const uchar2 vp3 = *reinterpret_cast<const uchar2*>(pv_base + v_off0 + 192u);

                bool hr = false;
                const float sk0 = __shfl(sk_lane, static_cast<int>(0u * 8u + k_blk_idx), 32);
                const float sv0 = __shfl(sv_lane, static_cast<int>(0u * 4u + v_blk_idx), 32);
                const float rb0 = get_rel(d0, hr);
                decode_step_f4(
                    q_use,
                    make_float4(static_cast<float>(kq0.x) * sk0, static_cast<float>(kq0.y) * sk0,
                                static_cast<float>(kq0.z) * sk0, static_cast<float>(kq0.w) * sk0),
                    make_float4(static_cast<float>(static_cast<int>(vp0.x & 15u) - 8) * sv0,
                                static_cast<float>(static_cast<int>(vp0.x >> 4u) - 8) * sv0,
                                static_cast<float>(static_cast<int>(vp0.y & 15u) - 8) * sv0,
                                static_cast<float>(static_cast<int>(vp0.y >> 4u) - 8) * sv0),
                    rb0, hr, m_sg, l_sg, o_sg);

                const float sk1 = __shfl(sk_lane, static_cast<int>(1u * 8u + k_blk_idx), 32);
                const float sv1 = __shfl(sv_lane, static_cast<int>(1u * 4u + v_blk_idx), 32);
                const float rb1 = get_rel(d0 - 1u, hr);
                decode_step_f4(
                    q_use,
                    make_float4(static_cast<float>(kq1.x) * sk1, static_cast<float>(kq1.y) * sk1,
                                static_cast<float>(kq1.z) * sk1, static_cast<float>(kq1.w) * sk1),
                    make_float4(static_cast<float>(static_cast<int>(vp1.x & 15u) - 8) * sv1,
                                static_cast<float>(static_cast<int>(vp1.x >> 4u) - 8) * sv1,
                                static_cast<float>(static_cast<int>(vp1.y & 15u) - 8) * sv1,
                                static_cast<float>(static_cast<int>(vp1.y >> 4u) - 8) * sv1),
                    rb1, hr, m_sg, l_sg, o_sg);

                const float sk2 = __shfl(sk_lane, static_cast<int>(2u * 8u + k_blk_idx), 32);
                const float sv2 = __shfl(sv_lane, static_cast<int>(2u * 4u + v_blk_idx), 32);
                const float rb2 = get_rel(d0 - 2u, hr);
                decode_step_f4(
                    q_use,
                    make_float4(static_cast<float>(kq2.x) * sk2, static_cast<float>(kq2.y) * sk2,
                                static_cast<float>(kq2.z) * sk2, static_cast<float>(kq2.w) * sk2),
                    make_float4(static_cast<float>(static_cast<int>(vp2.x & 15u) - 8) * sv2,
                                static_cast<float>(static_cast<int>(vp2.x >> 4u) - 8) * sv2,
                                static_cast<float>(static_cast<int>(vp2.y & 15u) - 8) * sv2,
                                static_cast<float>(static_cast<int>(vp2.y >> 4u) - 8) * sv2),
                    rb2, hr, m_sg, l_sg, o_sg);

                const float sk3 = __shfl(sk_lane, static_cast<int>(3u * 8u + k_blk_idx), 32);
                const float sv3 = __shfl(sv_lane, static_cast<int>(3u * 4u + v_blk_idx), 32);
                const float rb3 = get_rel(d0 - 3u, hr);
                decode_step_f4(
                    q_use,
                    make_float4(static_cast<float>(kq3.x) * sk3, static_cast<float>(kq3.y) * sk3,
                                static_cast<float>(kq3.z) * sk3, static_cast<float>(kq3.w) * sk3),
                    make_float4(static_cast<float>(static_cast<int>(vp3.x & 15u) - 8) * sv3,
                                static_cast<float>(static_cast<int>(vp3.x >> 4u) - 8) * sv3,
                                static_cast<float>(static_cast<int>(vp3.y & 15u) - 8) * sv3,
                                static_cast<float>(static_cast<int>(vp3.y >> 4u) - 8) * sv3),
                    rb3, hr, m_sg, l_sg, o_sg);
            } else {
                const int8_t* pv8 = reinterpret_cast<const int8_t*>(pv_base);
                const char4 vq0 = *reinterpret_cast<const char4*>(pv8 + k_off0);
                const char4 vq1 = *reinterpret_cast<const char4*>(pv8 + k_off0 + 128u);
                const char4 vq2 = *reinterpret_cast<const char4*>(pv8 + k_off0 + 256u);
                const char4 vq3 = *reinterpret_cast<const char4*>(pv8 + k_off0 + 384u);

                bool hr = false;
                const float sk0 = __shfl(sk_lane, static_cast<int>(0u * knb + k_blk_idx), 32);
                const float sv0 = __shfl(sv_lane, static_cast<int>(0u * 4u + v_blk_idx), 32);
                const float rb0 = get_rel(d0, hr);
                decode_step_f4(
                    q_use,
                    make_float4(static_cast<float>(kq0.x) * sk0, static_cast<float>(kq0.y) * sk0,
                                static_cast<float>(kq0.z) * sk0, static_cast<float>(kq0.w) * sk0),
                    make_float4(static_cast<float>(vq0.x) * sv0, static_cast<float>(vq0.y) * sv0,
                                static_cast<float>(vq0.z) * sv0, static_cast<float>(vq0.w) * sv0),
                    rb0, hr, m_sg, l_sg, o_sg);

                const float sk1 = __shfl(sk_lane, static_cast<int>(1u * knb + k_blk_idx), 32);
                const float sv1 = __shfl(sv_lane, static_cast<int>(1u * 4u + v_blk_idx), 32);
                const float rb1 = get_rel(d0 - 1u, hr);
                decode_step_f4(
                    q_use,
                    make_float4(static_cast<float>(kq1.x) * sk1, static_cast<float>(kq1.y) * sk1,
                                static_cast<float>(kq1.z) * sk1, static_cast<float>(kq1.w) * sk1),
                    make_float4(static_cast<float>(vq1.x) * sv1, static_cast<float>(vq1.y) * sv1,
                                static_cast<float>(vq1.z) * sv1, static_cast<float>(vq1.w) * sv1),
                    rb1, hr, m_sg, l_sg, o_sg);

                const float sk2 = __shfl(sk_lane, static_cast<int>(2u * knb + k_blk_idx), 32);
                const float sv2 = __shfl(sv_lane, static_cast<int>(2u * 4u + v_blk_idx), 32);
                const float rb2 = get_rel(d0 - 2u, hr);
                decode_step_f4(
                    q_use,
                    make_float4(static_cast<float>(kq2.x) * sk2, static_cast<float>(kq2.y) * sk2,
                                static_cast<float>(kq2.z) * sk2, static_cast<float>(kq2.w) * sk2),
                    make_float4(static_cast<float>(vq2.x) * sv2, static_cast<float>(vq2.y) * sv2,
                                static_cast<float>(vq2.z) * sv2, static_cast<float>(vq2.w) * sv2),
                    rb2, hr, m_sg, l_sg, o_sg);

                const float sk3 = __shfl(sk_lane, static_cast<int>(3u * knb + k_blk_idx), 32);
                const float sv3 = __shfl(sv_lane, static_cast<int>(3u * 4u + v_blk_idx), 32);
                const float rb3 = get_rel(d0 - 3u, hr);
                decode_step_f4(
                    q_use,
                    make_float4(static_cast<float>(kq3.x) * sk3, static_cast<float>(kq3.y) * sk3,
                                static_cast<float>(kq3.z) * sk3, static_cast<float>(kq3.w) * sk3),
                    make_float4(static_cast<float>(vq3.x) * sv3, static_cast<float>(vq3.y) * sv3,
                                static_cast<float>(vq3.z) * sv3, static_cast<float>(vq3.w) * sv3),
                    rb3, hr, m_sg, l_sg, o_sg);
            }
            j   += 4u;
            tok += 4u;
        }
        for (; j < seg_end; ++j, ++tok) {
            const float sk = __half2float(sk_base[static_cast<uint64_t>(tok) * knb + k_blk_idx]);
            const char4 kq = *reinterpret_cast<const char4*>(pk_base + static_cast<uint64_t>(tok) * kHeadDim + d4);
            const float sv = __half2float(sv_base[static_cast<uint64_t>(tok) * 4u + v_blk_idx]);
            float4 v4;
            if constexpr (IS_Q4) {
                const uchar2 vp = *reinterpret_cast<const uchar2*>(pv_base + static_cast<uint64_t>(tok) * 64u + lane * 2u);
                v4 = make_float4(static_cast<float>(static_cast<int>(vp.x & 15u) - 8) * sv,
                                 static_cast<float>(static_cast<int>(vp.x >> 4u) - 8) * sv,
                                 static_cast<float>(static_cast<int>(vp.y & 15u) - 8) * sv,
                                 static_cast<float>(static_cast<int>(vp.y >> 4u) - 8) * sv);
            } else {
                const char4 vq = *reinterpret_cast<const char4*>(
                    reinterpret_cast<const int8_t*>(pv_base) + static_cast<uint64_t>(tok) * kHeadDim + d4);
                v4 = make_float4(static_cast<float>(vq.x) * sv, static_cast<float>(vq.y) * sv,
                                 static_cast<float>(vq.z) * sv, static_cast<float>(vq.w) * sv);
            }
            const uint32_t dist = ref_pos - j;
            const bool     hr   = (dist < kRelExtent);
            const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
            decode_step_f4(
                q_use,
                make_float4(static_cast<float>(kq.x) * sk, static_cast<float>(kq.y) * sk,
                            static_cast<float>(kq.z) * sk, static_cast<float>(kq.w) * sk),
                v4, rb, hr, m_sg, l_sg, o_sg);
        }
    };

    if constexpr (IS_FULL) {
        while (j < cold_hi) {
            const uint32_t pg_i        = j >> 8u;
            const uint32_t pg          = static_cast<uint32_t>(page_table[pg_i]);
            const uint32_t pg_end      = min(cold_hi, (pg_i + 1u) << 8u);
            const uint64_t pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
            const int8_t*  pk_base     = static_cast<const int8_t*>(kv_cache_k) + pg_row_base * kHeadDim;
            const uint8_t* pv_base     = static_cast<const uint8_t*>(kv_cache_v) + pg_row_base * (IS_Q4 ? 64ULL : 128ULL);
            const __half*  sk_base     = kv_scales_k + pg_row_base * knb;
            const __half*  sv_base     = kv_scales_v + pg_row_base * 4ULL;
            uint32_t tok = j & 255u;
            run_contig_4x(pk_base, pv_base, sk_base, sv_base, tok, pg_end);
        }
    } else {
        const uint64_t head_row_base = static_cast<uint64_t>(kvh) * ring_cap;
        const int8_t*  pk_base       = static_cast<const int8_t*>(kv_cache_k) + head_row_base * kHeadDim;
        const uint8_t* pv_base       = static_cast<const uint8_t*>(kv_cache_v) + head_row_base * (IS_Q4 ? 64ULL : 128ULL);
        const __half*  sk_base       = kv_scales_k + head_row_base * knb;
        const __half*  sv_base       = kv_scales_v + head_row_base * 4ULL;
        uint32_t slot = j % ring_cap;
        while (j < cold_hi) {
            const uint32_t seg_end = min(cold_hi, j + (ring_cap - slot));
            run_contig_4x(pk_base, pv_base, sk_base, sv_base, slot, seg_end);
            if (slot == ring_cap) slot = 0u;
        }
    }
}

struct DecodePosInfo {
    uint32_t pos0;
    uint32_t pos_r;
    uint32_t amask_r;
};

__device__ __forceinline__ DecodePosInfo resolve_pos(const AttnDecodeLaunchArgs& a, uint32_t r) {
    DecodePosInfo info{};
    const StepParams* sp = static_cast<const StepParams*>(a.step_params);
    if (sp != nullptr) {
        info.pos0    = sp->pos0;
        const uint32_t pl = sp->pos_lane[r];
        const uint32_t am = sp->ancestor_mask[r];
        info.pos_r   = (pl != 0u) ? pl : (info.pos0 + r);
        info.amask_r = (am != 0u) ? am : ((1u << (r + 1u)) - 1u);
    } else {
        info.pos0    = a.pos0;
        const uint32_t pl = a.pos_lane[r];
        const uint32_t am = a.ancestor_mask[r];
        info.pos_r   = (pl != 0u) ? pl : (info.pos0 + r);
        info.amask_r = (am != 0u) ? am : ((1u << (r + 1u)) - 1u);
    }
    return info;
}

__device__ __forceinline__ int find_cand_lane(uint32_t target_pos,
                                              uint32_t amask,
                                              uint32_t pos0,
                                              uint32_t R,
                                              const AttnDecodeLaunchArgs& a) {
    const StepParams* sp = static_cast<const StepParams*>(a.step_params);
    uint32_t m = amask & ((R >= 16u) ? 0xFFFFu : ((1u << R) - 1u));
    while (m != 0u) {
        const uint32_t j = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
        m &= (m - 1u);
        const uint32_t pl = (sp != nullptr) ? sp->pos_lane[j] : a.pos_lane[j];
        const uint32_t pj = (pl != 0u) ? pl : (pos0 + j);
        if (pj == target_pos) return static_cast<int>(j);
    }
    return -1;
}

__device__ __forceinline__ void load_any_kv_row(uint32_t cand_lane,
                                                uint32_t key_pos,
                                                bool is_cand,
                                                uint32_t kvh,
                                                uint32_t lane,
                                                uint32_t ref_pos0,
                                                const AttnDecodeLaunchArgs& a,
                                                float4& out_k,
                                                float4& out_v,
                                                bool& out_is_wht) {
    if (is_cand) {
        const uint64_t off = (static_cast<uint64_t>(cand_lane) * kNumKVHeads + kvh) * kHeadDim + lane * 4u;
        out_k = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_k_proc) + off);
        out_v = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_v_proc) + off);
        out_is_wht = false;
        return;
    }
    load_committed_kv(key_pos, kvh, lane, ref_pos0,
                      a.is_full_visit, a.has_hot_bf16, a.kv_dtype,
                      kNumKVHeads, kHeadDim, a.ring_capacity, a.page_tokens,
                      static_cast<const uint16_t*>(a.kv_cache_k),
                      static_cast<const uint16_t*>(a.kv_cache_v),
                      static_cast<const __half*>(a.kv_scales_k),
                      static_cast<const __half*>(a.kv_scales_v),
                      static_cast<const uint16_t*>(a.kv_hot_bf16),
                      static_cast<const int32_t*>(a.page_table),
                      out_k, out_v, out_is_wht);
}

// ============================================================================
// 1. 4-Wave Overlapped Decode / Verify Prologue:
//    - Wave 0: Q/R Scale+Clip+tau(pos) + Optional WHT(Q) -> s_r[16]
//    - Wave 1 (h < 8): IN PARALLEL with Wave 0! K/V Short-Conv + K Clip + V Unit RMS +
//      WHT(K) + Coalesced Q8/Q4 + Hot-BF16 + Conv Ring Write
//    - Waves 0..3 (128 threads): 4x parallel coalesced `uint4` BIAS_PRE with packed 32-bit
//      aligned BF16x2 stores (slashes 32K WHT-Q4 prologue 1,178 us -> ~300 us/step!).
// Grid: (H=24, R, 1), Block: (128, 1, 1)
// ============================================================================
__device__ __forceinline__ void decode_bias_pre_4wave(const float      (&s_r)[16],
                                                      const uint16_t*  rel_proj_p,
                                                      uint16_t*        rel_dst,
                                                      uint32_t         max_rel,
                                                      uint32_t         wave,
                                                      uint32_t         lane) {
    const uint32_t sub    = lane & 1u;
    const uint32_t base_j = sub * 8u;
    const float rv0 = s_r[base_j + 0u];
    const float rv1 = s_r[base_j + 1u];
    const float rv2 = s_r[base_j + 2u];
    const float rv3 = s_r[base_j + 3u];
    const float rv4 = s_r[base_j + 4u];
    const float rv5 = s_r[base_j + 5u];
    const float rv6 = s_r[base_j + 6u];
    const float rv7 = s_r[base_j + 7u];

    const uint32_t d0 = wave * 16u + (lane >> 1u);
    for (uint32_t d = d0; d < max_rel; d += 64u) {
        const uint4 wp = ld_bf8_u4_aligned(rel_proj_p + static_cast<uint64_t>(d) * kDRel + base_j);
        float acc = rv0 * bf_lo(wp.x);
        acc = fmaf(rv1, bf_hi(wp.x), acc);
        acc = fmaf(rv2, bf_lo(wp.y), acc);
        acc = fmaf(rv3, bf_hi(wp.y), acc);
        acc = fmaf(rv4, bf_lo(wp.z), acc);
        acc = fmaf(rv5, bf_hi(wp.z), acc);
        acc = fmaf(rv6, bf_lo(wp.w), acc);
        acc = fmaf(rv7, bf_hi(wp.w), acc);
        acc += __shfl_xor(acc, 1, 32);
        const uint32_t bf_self = static_cast<uint32_t>(f32_to_bf16(acc));
        const uint32_t bf_peer = __shfl_xor(bf_self, 2, 32);
        if ((lane & 3u) == 0u) {
            if (d + 1u < max_rel) {
                *reinterpret_cast<uint32_t*>(rel_dst + d) = bf_self | (bf_peer << 16u);
            } else {
                rel_dst[d] = static_cast<uint16_t>(bf_self);
            }
        }
    }
}

__global__ __launch_bounds__(128, 4) void k_attn_decode_prologue(AttnDecodeLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u; // 0..3
    const uint32_t lane = tid & 31u;
    if (h >= kNumQHeads || r >= a.num_rows) return;

    const DecodePosInfo pi = resolve_pos(a, r);
    const uint32_t      d4 = lane * 4u;

    __shared__ float s_r[16];

    // Wave 1 (h < Hk = 8): CONV_PRE + K/V clip/norm + WHT(K) + coalesced quant_store + hot/ring write
    if (wave == 1u && h < kNumKVHeads) {
        const uint32_t  kvh    = h;
        const uint32_t  kv_c   = kKVDim; // 1024
        const uint32_t  kvh_of = kvh * kHeadDim + d4;
        const float     cscale = a.is_full_visit ? kInvSqrt9 : kInvSqrt5;

        const uint16_t* k_raw_p   = static_cast<const uint16_t*>(a.k_raw);
        const uint16_t* v_raw_p   = static_cast<const uint16_t*>(a.v_raw);
        const uint16_t* k_w_p     = static_cast<const uint16_t*>(a.k_sconv_w);
        const uint16_t* v_w_p     = static_cast<const uint16_t*>(a.v_sconv_w);
        uint16_t*       ring_k_p  = static_cast<uint16_t*>(a.conv_ring_k);
        uint16_t*       ring_v_p  = static_cast<uint16_t*>(a.conv_ring_v);

        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (a.is_full_visit && a.k_taps != nullptr && a.v_taps != nullptr) {
            const uint16_t* kt_p = static_cast<const uint16_t*>(a.k_taps);
            const uint16_t* vt_p = static_cast<const uint16_t*>(a.v_taps);
            const uint64_t  toff = (static_cast<uint64_t>(r) * kNumKVHeads + kvh) * kSConvKernel;
            #pragma unroll
            for (uint32_t l = 0u; l < kSConvKernel; ++l) {
                dt_k[l] = bf16_to_f32(kt_p[toff + l]);
                dt_v[l] = bf16_to_f32(vt_p[toff + l]);
            }
        }

        const float4 xk_cur = ld_bf4_u2(k_raw_p + static_cast<uint64_t>(r) * kv_c + kvh_of);
        const float4 xv_cur = ld_bf4_u2(v_raw_p + static_cast<uint64_t>(r) * kv_c + kvh_of);
        float4 k_sum = xk_cur;
        float4 v_sum = xv_cur;

        #pragma unroll
        for (uint32_t l = 0u; l < kSConvKernel; ++l) {
            const int64_t src_p = static_cast<int64_t>(pi.pos_r) - static_cast<int64_t>(l);
            float4 xk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (src_p >= 0) {
                if (l == 0u) {
                    xk = xk_cur;
                    xv = xv_cur;
                } else if (static_cast<uint32_t>(src_p) < pi.pos0) {
                    const uint32_t rp = static_cast<uint32_t>(src_p) % kConvRingRows;
                    xk = ld_bf4_u2(ring_k_p + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                    xv = ld_bf4_u2(ring_v_p + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                } else {
                    const int j = find_cand_lane(static_cast<uint32_t>(src_p), pi.amask_r, pi.pos0, a.num_rows, a);
                    if (j >= 0) {
                        xk = ld_bf4_u2(k_raw_p + static_cast<uint64_t>(j) * kv_c + kvh_of);
                        xv = ld_bf4_u2(v_raw_p + static_cast<uint64_t>(j) * kv_c + kvh_of);
                    }
                }
            }
            const float4 wk0 = ld_bf4_u2(k_w_p + static_cast<uint64_t>(l) * kv_c + kvh_of);
            const float4 wv0 = ld_bf4_u2(v_w_p + static_cast<uint64_t>(l) * kv_c + kvh_of);
            const float4 wk  = make_float4(wk0.x + dt_k[l], wk0.y + dt_k[l], wk0.z + dt_k[l], wk0.w + dt_k[l]);
            const float4 wv  = make_float4(wv0.x + dt_v[l], wv0.y + dt_v[l], wv0.z + dt_v[l], wv0.w + dt_v[l]);
            k_sum.x = fmaf(wk.x, xk.x, k_sum.x);
            k_sum.y = fmaf(wk.y, xk.y, k_sum.y);
            k_sum.z = fmaf(wk.z, xk.z, k_sum.z);
            k_sum.w = fmaf(wk.w, xk.w, k_sum.w);
            v_sum.x = fmaf(wv.x, xv.x, v_sum.x);
            v_sum.y = fmaf(wv.y, xv.y, v_sum.y);
            v_sum.z = fmaf(wv.z, xv.z, v_sum.z);
            v_sum.w = fmaf(wv.w, xv.w, v_sum.w);
        }

        const float4 kc = rA4_f32(make_float4(k_sum.x * cscale, k_sum.y * cscale,
                                              k_sum.z * cscale, k_sum.w * cscale));
        const float4 vc = rA4_f32(make_float4(v_sum.x * cscale, v_sum.y * cscale,
                                              v_sum.z * cscale, v_sum.w * cscale));

        const float  k_ss  = wave_sum_f32(dot4_f32(kc, kc));
        const float  k_mul = fminf(kQkL2Clip / (sqrtf(k_ss) + kSrcEps), 1.0f);
        const float4 k_fin = rA4_f32(make_float4(kc.x * k_mul, kc.y * k_mul, kc.z * k_mul, kc.w * k_mul));

        const float  v_ss  = wave_sum_f32(dot4_f32(vc, vc));
        const float  v_inv = rsqrtf(v_ss * (1.0f / static_cast<float>(kHeadDim)) + kRmsNormEps);
        const float4 v_fin = rA4_f32(make_float4(vc.x * v_inv, vc.y * v_inv, vc.z * v_inv, vc.w * v_inv));

        const uint64_t cand_off = (static_cast<uint64_t>(r) * kNumKVHeads + kvh) * kHeadDim + d4;
        st_bf4_u2(static_cast<uint16_t*>(a.scratch_k_proc) + cand_off, k_fin);
        st_bf4_u2(static_cast<uint16_t*>(a.scratch_v_proc) + cand_off, v_fin);

        const uint32_t pj = pi.pos0 + r;
        if (a.kv_cache_k != nullptr && a.kv_cache_v != nullptr) {
            const uint64_t row = kv_row_index(pj, kvh, a.is_full_visit, kNumKVHeads,
                                              a.ring_capacity, a.page_tokens,
                                              static_cast<const int32_t*>(a.page_table));
            if (a.kv_dtype == 0u) {
                st_bf4_u2(static_cast<uint16_t*>(a.kv_cache_k) + row * kHeadDim + d4, k_fin);
                st_bf4_u2(static_cast<uint16_t*>(a.kv_cache_v) + row * kHeadDim + d4, v_fin);
            } else {
                if (kv_uses_wht(a.kv_dtype)) {
                    const float4 kw = wht128_wave32(k_fin, lane);
                    quant_store_q8(kw, 16u, row, kHeadDim, lane,
                                   static_cast<int8_t*>(a.kv_cache_k),
                                   static_cast<__half*>(a.kv_scales_k));
                } else {
                    quant_store_q8(k_fin, 32u, row, kHeadDim, lane,
                                   static_cast<int8_t*>(a.kv_cache_k),
                                   static_cast<__half*>(a.kv_scales_k));
                }
                if (a.kv_dtype == 3u) {
                    quant_store_v_q4(v_fin, row, kHeadDim, lane,
                                     static_cast<uint8_t*>(a.kv_cache_v),
                                     static_cast<__half*>(a.kv_scales_v));
                } else {
                    quant_store_q8(v_fin, 32u, row, kHeadDim, lane,
                                   static_cast<int8_t*>(a.kv_cache_v),
                                   static_cast<__half*>(a.kv_scales_v));
                }
                if (a.has_hot_bf16 && a.kv_hot_bf16 != nullptr) {
                    const uint32_t slot = (pj < 4u) ? pj : (4u + (pj & 63u));
                    st_bf4_u2(static_cast<uint16_t*>(a.kv_hot_bf16) +
                                  hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4, k_fin);
                    st_bf4_u2(static_cast<uint16_t*>(a.kv_hot_bf16) +
                                  hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4, v_fin);
                }
            }
        }
        if (ring_k_p != nullptr && ring_v_p != nullptr) {
            const uint32_t rp = pj % kConvRingRows;
            st_bf4_u2(ring_k_p + static_cast<uint64_t>(rp) * kv_c + kvh_of, xk_cur);
            st_bf4_u2(ring_v_p + static_cast<uint64_t>(rp) * kv_c + kvh_of, xv_cur);
        }
    }

    // Wave 0: Q scale + L2-clip, R scale + L2-clip, tau(pos), optional WHT(Q), publish s_r[16]
    if (wave == 0u) {
        const uint64_t  q_off  = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + d4;
        const float4    q_raw4 = ld_bf4_u2(static_cast<const uint16_t*>(a.q_raw) + q_off);
        const float4    q_sc4  = ld_bf4_u2(static_cast<const uint16_t*>(a.q_l2_scale) + h * kHeadDim + d4);
        const float4    qs4    = make_float4(q_raw4.x * q_sc4.x, q_raw4.y * q_sc4.y,
                                             q_raw4.z * q_sc4.z, q_raw4.w * q_sc4.w);
        const float     q_ss   = wave_sum_f32(dot4_f32(qs4, qs4));
        const float     q_mul  = fminf(kQkL2Clip / (sqrtf(q_ss) + kSrcEps), 1.0f);
        float4          q_fin  = rA4_f32(make_float4(qs4.x * q_mul, qs4.y * q_mul,
                                                     qs4.z * q_mul, qs4.w * q_mul));

        float r_el = 0.0f;
        if (lane < kDRel) {
            const uint64_t r_off = (static_cast<uint64_t>(r) * kNumQHeads + h) * kDRel + lane;
            const float    rr    = bf16_to_f32(static_cast<const uint16_t*>(a.r_raw)[r_off]);
            const float    rs    = bf16_to_f32(static_cast<const uint16_t*>(a.rel_l2_scale)[h * kDRel + lane]);
            r_el = rr * rs;
        }
        const float r_ss  = wave_sum_f32(r_el * r_el);
        const float r_mul = fminf(kRelL2Clip / (sqrtf(r_ss) + kSrcEps), 1.0f);
        float       r_fin = rA_f32(r_el * r_mul);

        if (a.is_full_visit && pi.pos_r + 1u > kLogScalingNFloor) {
            const float ratio = static_cast<float>(pi.pos_r + 1u) / static_cast<float>(kLogScalingNFloor);
            const float tau   = 1.0f + kLogScalingAlpha * logf(ratio);
            q_fin = rA4_f32(make_float4(q_fin.x * tau, q_fin.y * tau, q_fin.z * tau, q_fin.w * tau));
            r_fin = rA_f32(r_fin * tau);
        }

        st_bf4_u2(static_cast<uint16_t*>(a.scratch_q) + q_off, q_fin);
        if (lane < kDRel) s_r[lane] = r_fin;

        if (kv_uses_wht(a.kv_dtype) && a.scratch_qwht != nullptr) {
            const float4 qw = wht128_wave32(q_fin, lane);
            *reinterpret_cast<float4*>(static_cast<float*>(a.scratch_qwht) + q_off) = qw;
        }
    }
    __syncthreads();

    // All 4 waves (128 threads): 4x parallel coalesced BIAS_PRE with aligned uint32_t stores!
    const uint32_t  max_rel    = min(kRelExtent, pi.pos_r + 1u);
    const uint16_t* rel_proj_p = static_cast<const uint16_t*>(a.rel_proj_t);
    uint16_t*       rel_dst    = static_cast<uint16_t*>(a.scratch_rel) +
                                 (static_cast<uint64_t>(r) * kNumQHeads + h) * kRelExtent;
    decode_bias_pre_4wave(s_r, rel_proj_p, rel_dst, max_rel, wave, lane);
}

// ============================================================================
// 2a. Strict Rows-Exact Split-K Stage 1 (`exact_rows = true`, 0-bit-diff R=1..16)
//     - 64-key sub-chunks (16 keys/wave) light up all 4 waves even at seqlen 48!
//     - Zero-division BF16 SWA-ring & Full-paged 4-key software-pipelined unroll!
//     - Fused single-split sink + sigmoid(gate) epilogue when `a.num_splits == 1`.
// Grid: (H=24, num_splits, R), Block: (128, 1, 1) (4 waves = 16 keys/wave/sub-chunk)
// ============================================================================
// KV_MODE: 0 = BF16, 1 = WHT_KQ8B16_VQ4B32 (32K flagship fast path), 2 = Q8_B32 / WHT_KQ8B16_VQ8B32.
template <bool IS_FULL, uint32_t KV_MODE>
__global__ __launch_bounds__(128, 4) void k_attn_decode_exact_s1(AttnDecodeLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t r    = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (h >= kNumQHeads || r >= a.num_rows || sp >= a.num_splits) return;

    const DecodePosInfo pi  = resolve_pos(a, r);
    const uint32_t      kvh = h / kGqaRatio;
    const uint32_t      d4  = lane * 4u;
    const uint32_t      lo  = (IS_FULL || pi.pos_r + 1u <= kSlidingWindow)
                                ? 0u : (pi.pos_r + 1u - kSlidingWindow);
    const uint32_t      hi  = pi.pos_r + 1u;

    const uint64_t out_ml_idx  = (static_cast<uint64_t>(r) * kNumQHeads + h) * a.num_splits + sp;
    const uint64_t out_acc_off = out_ml_idx * kHeadDim + d4;

    float2* split_ml  = static_cast<float2*>(a.scratch_ml);
    float*  split_acc = static_cast<float*>(a.scratch_acc);

    const uint32_t n_vis     = hi - lo;
    const uint32_t sp_stride = decode_exact_split_stride(n_vis);
    const uint32_t sp_lo     = lo + sp * sp_stride;
    if (sp_lo >= hi) {
        if (a.num_splits == 1u) {
            if (wave == 0u) {
                const uint64_t out_off = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + d4;
                st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            }
        } else if (tid == 0u) {
            split_ml[out_ml_idx] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }
    // If HIP Graph replay advanced pos0 past a.num_splits * sp_stride, the last split covers the tail.
    const uint32_t sp_end = (sp + 1u == a.num_splits) ? hi : min(hi, sp_lo + sp_stride);

    const uint64_t  q_off   = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + d4;
    const float     q_sc    = kInvSqrt128 * kLog2E;
    const float4    q_raw0  = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_q) + q_off);
    const float4    q_raw_s = make_float4(q_raw0.x * q_sc, q_raw0.y * q_sc, q_raw0.z * q_sc, q_raw0.w * q_sc);
    float4          q_wht_s = q_raw_s;
    if constexpr (KV_MODE != 0u) {
        if (kv_uses_wht(a.kv_dtype) && a.scratch_qwht != nullptr) {
            const float4 qw0 = *reinterpret_cast<const float4*>(static_cast<const float*>(a.scratch_qwht) + q_off);
            q_wht_s = make_float4(qw0.x * q_sc, qw0.y * q_sc, qw0.z * q_sc, qw0.w * q_sc);
        }
    }
    const uint16_t* rel_row = static_cast<const uint16_t*>(a.scratch_rel) +
                              (static_cast<uint64_t>(r) * kNumQHeads + h) * kRelExtent;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][kHeadDim];

    float  m_acc = -INFINITY;
    float  l_acc = 0.0f;
    float4 a_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // 64-key sub-chunks (16 keys/wave) saturate all 4 waves at short seqlen while remaining 100% 0-bit-diff!
    for (uint32_t chunk_lo = sp_lo; chunk_lo < sp_end; chunk_lo += 64u) {
        const uint32_t chunk_hi = min(sp_end, chunk_lo + 64u);
        const uint32_t sg_lo    = chunk_lo + wave * 16u;
        const uint32_t sg_hi    = min(chunk_hi, sg_lo + 16u);

        float  m_sg = -INFINITY;
        float  l_sg = 0.0f;
        float4 o_sg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        auto step_bf16_u2 = [&](uint2 ku, uint2 vu, float rel_bias_log2, bool has_rel) {
            const float4 k4 = u2_to_bf4(ku);
            const float4 v4 = u2_to_bf4(vu);
            float score = wave_sum_f32(dot4_f32(q_raw_s, k4));
            if (has_rel) score += rel_bias_log2;
            if (score > m_sg) {
                const float fac = (m_sg == -INFINITY) ? 0.0f : exp2f(m_sg - score);
                l_sg *= fac;
                o_sg.x *= fac; o_sg.y *= fac; o_sg.z *= fac; o_sg.w *= fac;
                m_sg = score;
            }
            const float w = exp2f(score - m_sg);
            l_sg += w;
            o_sg.x = fmaf(w, v4.x, o_sg.x);
            o_sg.y = fmaf(w, v4.y, o_sg.y);
            o_sg.z = fmaf(w, v4.z, o_sg.z);
            o_sg.w = fmaf(w, v4.w, o_sg.w);
        };

        uint32_t j = sg_lo;
        if constexpr (KV_MODE == 0u) {
            if (j < sg_hi) {
                const uint32_t comm_hi = min(sg_hi, pi.pos0);
                if (j < comm_hi) {
                    if constexpr (!IS_FULL) {
                        // Fast BF16 SWA ring path: 1 modulo per wave + 4-key software-pipelined unroll!
                        const uint32_t  ring_cap = a.ring_capacity;
                        const uint16_t* kv_k_h   = static_cast<const uint16_t*>(a.kv_cache_k) +
                                                   static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                        const uint16_t* kv_v_h   = static_cast<const uint16_t*>(a.kv_cache_v) +
                                                   static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                        uint32_t slot = j % ring_cap;
                        while (j + 4u <= comm_hi && slot + 4u <= ring_cap) {
                            const uint64_t off0 = static_cast<uint64_t>(slot) * kHeadDim;
                            const uint2 k0u = *reinterpret_cast<const uint2*>(kv_k_h + off0);
                            const uint2 v0u = *reinterpret_cast<const uint2*>(kv_v_h + off0);
                            const uint2 k1u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 128u);
                            const uint2 v1u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 128u);
                            const uint2 k2u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 256u);
                            const uint2 v2u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 256u);
                            const uint2 k3u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 384u);
                            const uint2 v3u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 384u);
                            const uint32_t d0 = pi.pos_r - j;
                            const bool h0 = (d0      < kRelExtent);
                            const bool h1 = (d0 - 1u < kRelExtent);
                            const bool h2 = (d0 - 2u < kRelExtent);
                            const bool h3 = (d0 - 3u < kRelExtent);
                            const float rb0 = h0 ? (bf16_to_f32(rel_row[d0     ]) * kLog2E) : 0.0f;
                            const float rb1 = h1 ? (bf16_to_f32(rel_row[d0 - 1u]) * kLog2E) : 0.0f;
                            const float rb2 = h2 ? (bf16_to_f32(rel_row[d0 - 2u]) * kLog2E) : 0.0f;
                            const float rb3 = h3 ? (bf16_to_f32(rel_row[d0 - 3u]) * kLog2E) : 0.0f;
                            step_bf16_u2(k0u, v0u, rb0, h0);
                            step_bf16_u2(k1u, v1u, rb1, h1);
                            step_bf16_u2(k2u, v2u, rb2, h2);
                            step_bf16_u2(k3u, v3u, rb3, h3);
                            j    += 4u;
                            slot += 4u;
                            if (slot == ring_cap) slot = 0u;
                        }
                        for (; j < comm_hi; ++j) {
                            const uint64_t off  = static_cast<uint64_t>(slot) * kHeadDim;
                            const uint2    ku   = *reinterpret_cast<const uint2*>(kv_k_h + off);
                            const uint2    vu   = *reinterpret_cast<const uint2*>(kv_v_h + off);
                            const uint32_t dist = pi.pos_r - j;
                            const bool     hr   = (dist < kRelExtent);
                            const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                            step_bf16_u2(ku, vu, rb, hr);
                            if (++slot == ring_cap) slot = 0u;
                        }
                    } else if (a.page_tokens == 256u) {
                        // Fast BF16 Full paged path: cached page_table[j >> 8] + 4-key software-pipelined unroll!
                        const int32_t*  pt     = static_cast<const int32_t*>(a.page_table);
                        const uint16_t* kv_k_p = static_cast<const uint16_t*>(a.kv_cache_k) + d4;
                        const uint16_t* kv_v_p = static_cast<const uint16_t*>(a.kv_cache_v) + d4;
                        while (j < comm_hi) {
                            const uint32_t  pg_i        = j >> 8u;
                            const uint32_t  pg          = static_cast<uint32_t>(pt[pg_i]);
                            const uint32_t  pg_end      = min(comm_hi, (pg_i + 1u) << 8u);
                            const uint64_t  pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                            const uint16_t* pk          = kv_k_p + pg_row_base * kHeadDim;
                            const uint16_t* pv          = kv_v_p + pg_row_base * kHeadDim;
                            uint32_t tok = j & 255u;
                            while (j + 4u <= pg_end) {
                                const uint64_t off0 = static_cast<uint64_t>(tok) * kHeadDim;
                                const uint2 k0u = *reinterpret_cast<const uint2*>(pk + off0);
                                const uint2 v0u = *reinterpret_cast<const uint2*>(pv + off0);
                                const uint2 k1u = *reinterpret_cast<const uint2*>(pk + off0 + 128u);
                                const uint2 v1u = *reinterpret_cast<const uint2*>(pv + off0 + 128u);
                                const uint2 k2u = *reinterpret_cast<const uint2*>(pk + off0 + 256u);
                                const uint2 v2u = *reinterpret_cast<const uint2*>(pv + off0 + 256u);
                                const uint2 k3u = *reinterpret_cast<const uint2*>(pk + off0 + 384u);
                                const uint2 v3u = *reinterpret_cast<const uint2*>(pv + off0 + 384u);
                                const uint32_t d0 = pi.pos_r - j;
                                const bool h0 = (d0      < kRelExtent);
                                const bool h1 = (d0 - 1u < kRelExtent);
                                const bool h2 = (d0 - 2u < kRelExtent);
                                const bool h3 = (d0 - 3u < kRelExtent);
                                const float rb0 = h0 ? (bf16_to_f32(rel_row[d0     ]) * kLog2E) : 0.0f;
                                const float rb1 = h1 ? (bf16_to_f32(rel_row[d0 - 1u]) * kLog2E) : 0.0f;
                                const float rb2 = h2 ? (bf16_to_f32(rel_row[d0 - 2u]) * kLog2E) : 0.0f;
                                const float rb3 = h3 ? (bf16_to_f32(rel_row[d0 - 3u]) * kLog2E) : 0.0f;
                                step_bf16_u2(k0u, v0u, rb0, h0);
                                step_bf16_u2(k1u, v1u, rb1, h1);
                                step_bf16_u2(k2u, v2u, rb2, h2);
                                step_bf16_u2(k3u, v3u, rb3, h3);
                                j   += 4u;
                                tok += 4u;
                            }
                            for (; j < pg_end; ++j, ++tok) {
                                const uint64_t off  = static_cast<uint64_t>(tok) * kHeadDim;
                                const uint2    ku   = *reinterpret_cast<const uint2*>(pk + off);
                                const uint2    vu   = *reinterpret_cast<const uint2*>(pv + off);
                                const uint32_t dist = pi.pos_r - j;
                                const bool     hr   = (dist < kRelExtent);
                                const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                                step_bf16_u2(ku, vu, rb, hr);
                            }
                        }
                    }
                }
                // Candidate rows [max(sg_lo, pi.pos0) .. sg_hi) or non-256 page_tokens fallback
                for (; j < sg_hi; ++j) {
                    const bool is_cand = (j >= pi.pos0);
                    if (is_cand) {
                        const int cand_lane = find_cand_lane(j, pi.amask_r, pi.pos0, a.num_rows, a);
                        if (cand_lane < 0) continue;
                        const uint64_t off  = (static_cast<uint64_t>(cand_lane) * kNumKVHeads + kvh) * kHeadDim + d4;
                        const uint2    ku   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.scratch_k_proc) + off);
                        const uint2    vu   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.scratch_v_proc) + off);
                        const uint32_t dist = pi.pos_r - j;
                        const bool     hr   = (dist < kRelExtent);
                        const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                        step_bf16_u2(ku, vu, rb, hr);
                    } else if constexpr (IS_FULL) {
                        const uint64_t row  = kv_row_index(j, kvh, true, kNumKVHeads,
                                                           a.ring_capacity, a.page_tokens,
                                                           static_cast<const int32_t*>(a.page_table));
                        const uint2    ku   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.kv_cache_k) + row * kHeadDim + d4);
                        const uint2    vu   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.kv_cache_v) + row * kHeadDim + d4);
                        const uint32_t dist = pi.pos_r - j;
                        const bool     hr   = (dist < kRelExtent);
                        const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                        step_bf16_u2(ku, vu, rb, hr);
                    }
                }
            }
        } else {
            // Fast 32K Quantized KV (WHT_KQ8B16_VQ4B32 / Q8_B32 / WHT_KQ8B16_VQ8B32 + Hot BF16) exact path!
            // Splits [sg_lo, sg_hi) into:
            //   1. Prefix hot anchors (< 4, at most 4 keys)
            //   2. Cold quantized bulk (99.8% of 32K keys): cached page table + 4-key unroll + coalesced scales!
            //   3. Suffix hot tail (>= ref_pos - 48) + candidate rows (>= pi.pos0)
            if (j < sg_hi) {
                const uint32_t comm_hi = min(sg_hi, pi.pos0);
                const bool     has_hot = a.has_hot_bf16 && (a.kv_hot_bf16 != nullptr);
                const uint32_t cold_lo = has_hot ? max(j, 4u) : j;
                const uint32_t cold_hi = has_hot ? ((pi.pos_r > 48u) ? min(comm_hi, pi.pos_r - 48u) : 0u) : comm_hi;
                const uint32_t pre_hi  = min(comm_hi, cold_lo);

                for (; j < pre_hi; ++j) {
                    float4 k4, v4;
                    bool   use_wht = false;
                    load_any_kv_row(0u, j, false, kvh, lane, pi.pos_r, a, k4, v4, use_wht);
                    const uint32_t dist = pi.pos_r - j;
                    const bool     hr   = (dist < kRelExtent);
                    const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                    decode_step_f4(use_wht ? q_wht_s : q_raw_s, k4, v4, rb, hr, m_sg, l_sg, o_sg);
                }

                if (j < cold_hi) {
                    const float4 q_cold = (KV_MODE == 1u || kv_uses_wht(a.kv_dtype)) ? q_wht_s : q_raw_s;
                    decode_cold_quant_range<IS_FULL, (KV_MODE == 1u)>(
                        j, cold_hi, pi.pos_r, kvh, lane, a.ring_capacity, a.page_tokens, a.kv_dtype,
                        a.kv_cache_k, a.kv_cache_v,
                        static_cast<const __half*>(a.kv_scales_k),
                        static_cast<const __half*>(a.kv_scales_v),
                        static_cast<const int32_t*>(a.page_table),
                        q_cold, rel_row, m_sg, l_sg, o_sg);
                }

                for (; j < sg_hi; ++j) {
                    const bool is_cand   = (j >= pi.pos0);
                    int        cand_lane = 0;
                    if (is_cand) {
                        cand_lane = find_cand_lane(j, pi.amask_r, pi.pos0, a.num_rows, a);
                        if (cand_lane < 0) continue;
                    }
                    float4 k4, v4;
                    bool   use_wht = false;
                    load_any_kv_row(static_cast<uint32_t>(cand_lane), j, is_cand, kvh, lane, pi.pos_r, a, k4, v4, use_wht);
                    const uint32_t dist = pi.pos_r - j;
                    const bool     hr   = (dist < kRelExtent);
                    const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                    decode_step_f4(use_wht ? q_wht_s : q_raw_s, k4, v4, rb, hr, m_sg, l_sg, o_sg);
                }
            }
        }

        if (lane == 0u) {
            s_m[wave] = m_sg;
            s_l[wave] = l_sg;
        }
        *reinterpret_cast<float4*>(&s_acc[wave][d4]) = o_sg;
        __syncthreads();

        if (wave == 0u) {
            float  mc = -INFINITY;
            float  lc = 0.0f;
            float4 ac = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const float ls = s_l[s];
                if (ls <= 0.0f) continue;
                const float  ms  = s_m[s];
                const float4 as4 = *reinterpret_cast<const float4*>(&s_acc[s][d4]);
                if (lc <= 0.0f) {
                    mc = ms;
                    lc = ls;
                    ac = as4;
                } else {
                    const float mn = fmaxf(mc, ms);
                    const float fa = exp2f(mc - mn);
                    const float fb = exp2f(ms - mn);
                    lc   = lc * fa + ls * fb;
                    ac.x = ac.x * fa + as4.x * fb;
                    ac.y = ac.y * fa + as4.y * fb;
                    ac.z = ac.z * fa + as4.z * fb;
                    ac.w = ac.w * fa + as4.w * fb;
                    mc   = mn;
                }
            }
            if (lc > 0.0f) {
                if (l_acc <= 0.0f) {
                    m_acc = mc;
                    l_acc = lc;
                    a_acc = ac;
                } else {
                    const float mn = fmaxf(m_acc, mc);
                    const float fa = exp2f(m_acc - mn);
                    const float fb = exp2f(mc - mn);
                    l_acc   = l_acc * fa + lc * fb;
                    a_acc.x = a_acc.x * fa + ac.x * fb;
                    a_acc.y = a_acc.y * fa + ac.y * fb;
                    a_acc.z = a_acc.z * fa + ac.z * fb;
                    a_acc.w = a_acc.w * fa + ac.w * fb;
                    m_acc   = mn;
                }
            }
        }
        __syncthreads();
    }

    if (wave == 0u) {
        if (a.num_splits == 1u) {
            // Single-split fast path: fuse exact per-query sink + sigmoid(gate) directly (0-bit-diff!).
            const float sink_s = bf16_to_f32(static_cast<const uint16_t*>(a.sink)[static_cast<uint64_t>(r) * kNumQHeads + h]) * kLog2E;
            float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (l_acc > 0.0f) {
                const float m_fin = fmaxf(m_acc, sink_s);
                const float s_kv  = exp2f(m_acc - m_fin);
                const float s_snk = exp2f(sink_s - m_fin);
                const float denom = l_acc * s_kv + s_snk;
                const float inv   = s_kv / denom;
                o4 = make_float4(a_acc.x * inv, a_acc.y * inv, a_acc.z * inv, a_acc.w * inv);
            }
            const uint64_t out_off = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + d4;
            const float4   g4      = ld_bf4_u2(static_cast<const uint16_t*>(a.gate) + out_off);
            const float4   gated   = make_float4(o4.x * sigmoid_f32(g4.x), o4.y * sigmoid_f32(g4.y),
                                                 o4.z * sigmoid_f32(g4.z), o4.w * sigmoid_f32(g4.w));
            st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, gated);
        } else {
            if (lane == 0u) split_ml[out_ml_idx] = make_float2(m_acc, l_acc);
            *reinterpret_cast<float4*>(split_acc + out_acc_off) = a_acc;
        }
    }
}

// ============================================================================
// 2a-bis. Unified KV-Sharing Exact Split-K Core (`RB in {1, 2}` rows x `G = 3` GQA heads)
//         - Shares EVERY KV load + WHT-Q4/Q8 dequant across `RB * 3` queries (up to 6x in-WG
//           plus L2-paired `r_tiles` grid order -> effective 12x KV sharing at <=128 VGPRs!)
//         - Preserves 100.000% 0-bit-diff `rows_exact` vs sequential `R = 1` for:
//           * BF16, WHT_KQ8B16_VQ4B32, WHT_KQ8B16_VQ8B32, Q8_B32
//           * SWA-1024 (including shifted `lo_r = lo_0 + r`!) and Full Paged-256
//           * Hot-BF16/Cold-WHT boundary (`pos_r - 48`), prefix hot anchors (`< 4`),
//             and candidate rows (`>= pos0`)
//         - Zero private scratch (`PRIV=0, VSP=0, SSP=0`), <=128 VGPRs, <=15.5 KB LDS -> 4 WGs/CU!
// ============================================================================
struct SharedSlotView {
    const void*     kv_cache_k;
    const void*     kv_cache_v;
    const __half*   kv_scales_k;
    const __half*   kv_scales_v;
    const uint16_t* kv_hot_bf16;
    const int32_t*  page_table;
    const uint16_t* scratch_q;
    const float*    scratch_qwht;
    const uint16_t* scratch_k_proc;
    const uint16_t* scratch_v_proc;
    const uint16_t* scratch_rel;
    const uint16_t* sink;
    const uint16_t* gate;
    uint16_t*       out_gated;
    float2*         scratch_ml;
    float*          scratch_acc;
    uint32_t        ring_cap;
    uint32_t        page_tokens;
    uint32_t        kv_dtype;
    uint32_t        num_splits;
    bool            has_hot;
};

template <bool IS_FULL, uint32_t KV_MODE, uint32_t RB>
__device__ __forceinline__ void decode_exact_shared_core(const SharedSlotView& sv,
                                                         uint32_t              kvh,
                                                         uint32_t              sp,
                                                         uint32_t              pos0,
                                                         uint32_t              slot_row_base,
                                                         uint32_t              r_local_base,
                                                         uint32_t              r_cnt) {
    static_assert(RB == 1u || RB == 2u, "decode_exact_shared_core targets RB in {1, 2} for high occupancy");
    constexpr uint32_t Q_M       = RB * kGqaRatio; // 3 or 6
    constexpr uint32_t WHT_SLOTS = (KV_MODE != 0u) ? Q_M : 1u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u; // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t d4   = lane * 4u;

    uint32_t pos_r[RB];
    uint32_t sp_lo[RB];
    uint32_t sp_end[RB];
    uint32_t max_chunks = 0u;
    bool     any_active = false;

    #pragma unroll
    for (uint32_t ri = 0u; ri < RB; ++ri) {
        if (ri < r_cnt) {
            const uint32_t pr        = pos0 + r_local_base + ri;
            const uint32_t lo        = (IS_FULL || pr + 1u <= kSlidingWindow) ? 0u : (pr + 1u - kSlidingWindow);
            const uint32_t hi        = pr + 1u;
            const uint32_t n_vis     = hi - lo;
            const uint32_t sp_stride = decode_exact_split_stride(n_vis);
            const uint32_t slo       = lo + sp * sp_stride;
            const uint32_t send      = (sp + 1u == sv.num_splits) ? hi : min(hi, slo + sp_stride);
            pos_r[ri]  = pr;
            sp_lo[ri]  = slo;
            sp_end[ri] = send;
            if (slo < send) {
                any_active = true;
                const uint32_t ch = (send - slo + 63u) >> 6u;
                if (ch > max_chunks) max_chunks = ch;
            }
        } else {
            pos_r[ri]  = pos0;
            sp_lo[ri]  = 1u;
            sp_end[ri] = 0u;
        }
    }

    if (!any_active) {
        if (sv.num_splits == 1u) {
            if (wave < kGqaRatio) {
                const uint32_t h = kvh * kGqaRatio + wave;
                #pragma unroll
                for (uint32_t ri = 0u; ri < RB; ++ri) {
                    if (ri < r_cnt) {
                        const uint32_t ridx    = slot_row_base + r_local_base + ri;
                        const uint64_t out_off = (static_cast<uint64_t>(ridx) * kNumQHeads + h) * kHeadDim + d4;
                        st_bf4_u2(sv.out_gated + out_off, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
                    }
                }
            }
        } else if (wave < kGqaRatio && lane == 0u) {
            const uint32_t h = kvh * kGqaRatio + wave;
            #pragma unroll
            for (uint32_t ri = 0u; ri < RB; ++ri) {
                if (ri < r_cnt) {
                    const uint32_t ridx       = slot_row_base + r_local_base + ri;
                    const uint64_t out_ml_idx = (static_cast<uint64_t>(ridx) * kNumQHeads + h) * sv.num_splits + sp;
                    sv.scratch_ml[out_ml_idx] = make_float2(-INFINITY, 0.0f);
                }
            }
        }
        return;
    }

    __shared__ float s_q_raw[Q_M][kHeadDim];
    __shared__ float s_q_wht[WHT_SLOTS][kHeadDim];
    __shared__ float s_tot_m[Q_M];
    __shared__ float s_tot_l[Q_M];
    __shared__ float s_tot_acc[Q_M][kHeadDim];
    __shared__ float s_wave_m[kGqaRatio][4];
    __shared__ float s_wave_l[kGqaRatio][4];
    __shared__ float s_wave_acc[kGqaRatio][4][kHeadDim];

    const float q_sc = kInvSqrt128 * kLog2E;
    const bool  use_wht_cold = (KV_MODE != 0u) && ((KV_MODE == 1u) || kv_uses_wht(sv.kv_dtype));

    // Cooperatively load scaled Q (and Q_wht for quantized KV) into LDS + zero running totals.
    if (wave < kGqaRatio) {
        const uint32_t g = wave;
        const uint32_t h = kvh * kGqaRatio + g;
        #pragma unroll
        for (uint32_t ri = 0u; ri < RB; ++ri) {
            if (ri < r_cnt) {
                const uint32_t qi    = ri * kGqaRatio + g;
                const uint32_t ridx  = slot_row_base + r_local_base + ri;
                const uint64_t q_off = (static_cast<uint64_t>(ridx) * kNumQHeads + h) * kHeadDim + d4;
                const float4   qr0   = ld_bf4_u2(sv.scratch_q + q_off);
                const float4   qrs   = make_float4(qr0.x * q_sc, qr0.y * q_sc, qr0.z * q_sc, qr0.w * q_sc);
                *reinterpret_cast<float4*>(&s_q_raw[qi][d4]) = qrs;
                if constexpr (KV_MODE != 0u) {
                    float4 qws = qrs;
                    if (kv_uses_wht(sv.kv_dtype) && sv.scratch_qwht != nullptr) {
                        const float4 qw0 = *reinterpret_cast<const float4*>(sv.scratch_qwht + q_off);
                        qws = make_float4(qw0.x * q_sc, qw0.y * q_sc, qw0.z * q_sc, qw0.w * q_sc);
                    }
                    *reinterpret_cast<float4*>(&s_q_wht[qi][d4]) = qws;
                }
                if (lane == 0u) {
                    s_tot_m[qi] = -INFINITY;
                    s_tot_l[qi] = 0.0f;
                }
                *reinterpret_cast<float4*>(&s_tot_acc[qi][d4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
    __syncthreads();

    const uint32_t knb       = (KV_MODE == 1u) ? 8u : ((sv.kv_dtype == 1u) ? 4u : 8u);
    const uint32_t k_blk_idx = (KV_MODE == 1u) ? (lane >> 2u) : ((sv.kv_dtype == 1u) ? (lane >> 3u) : (lane >> 2u));
    const uint32_t v_blk_idx = lane >> 3u;
    const uint32_t pos_first = pos_r[0];

    for (uint32_t ci = 0u; ci < max_chunks; ++ci) {
        uint32_t sg_lo[RB];
        uint32_t sg_hi[RB];
        uint32_t u_lo = 0xFFFFFFFFu;
        uint32_t u_hi = 0u;

        #pragma unroll
        for (uint32_t ri = 0u; ri < RB; ++ri) {
            if (ri < r_cnt && sp_lo[ri] < sp_end[ri]) {
                const uint32_t lo_i = sp_lo[ri] + ci * 64u + wave * 16u;
                const uint32_t hi_i = min(sp_end[ri], lo_i + 16u);
                sg_lo[ri] = lo_i;
                sg_hi[ri] = hi_i;
                if (lo_i < hi_i) {
                    if (lo_i < u_lo) u_lo = lo_i;
                    if (hi_i > u_hi) u_hi = hi_i;
                }
            } else {
                sg_lo[ri] = 1u;
                sg_hi[ri] = 0u;
            }
        }

        float  m_sg[Q_M];
        float  l_sg[Q_M];
        float4 o_sg[Q_M];
        #pragma unroll
        for (uint32_t qi = 0u; qi < Q_M; ++qi) {
            m_sg[qi] = -INFINITY;
            l_sg[qi] = 0.0f;
            o_sg[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        auto load_q = [&](uint32_t qi, bool use_wht) -> float4 {
            if constexpr (KV_MODE != 0u) {
                return *reinterpret_cast<const float4*>(use_wht ? &s_q_wht[qi][d4] : &s_q_raw[qi][d4]);
            } else {
                (void)use_wht;
                return *reinterpret_cast<const float4*>(&s_q_raw[qi][d4]);
            }
        };

        // Single wave-uniform step helper (no duplicated all-active branch -> 1/2 code size & <=128 VGPRs!).
        auto step_key = [&](uint32_t j_key, float4 k4, float4 v4, bool use_wht) {
            #pragma unroll
            for (uint32_t ri = 0u; ri < RB; ++ri) {
                if (ri < r_cnt && j_key >= sg_lo[ri] && j_key < sg_hi[ri]) {
                    const uint32_t dist = pos_r[ri] - j_key;
                    const bool     hr   = (dist < kRelExtent);
                    const uint32_t ridx = slot_row_base + r_local_base + ri;
                    #pragma unroll
                    for (uint32_t g = 0u; g < kGqaRatio; ++g) {
                        const uint32_t qi = ri * kGqaRatio + g;
                        const uint32_t h  = kvh * kGqaRatio + g;
                        const float    rb = hr ? (bf16_to_f32(sv.scratch_rel[(static_cast<uint64_t>(ridx) * kNumQHeads + h) * kRelExtent + dist]) * kLog2E) : 0.0f;
                        decode_step_f4(load_q(qi, use_wht), k4, v4, rb, hr, m_sg[qi], l_sg[qi], o_sg[qi]);
                    }
                }
            }
        };

        if (u_lo < u_hi) {
            uint32_t j = u_lo;
            if constexpr (KV_MODE == 0u) {
                const uint32_t comm_hi = min(u_hi, pos0);
                if (j < comm_hi) {
                    if constexpr (!IS_FULL) {
                        const uint32_t  ring_cap = sv.ring_cap;
                        const uint16_t* kv_k_h   = static_cast<const uint16_t*>(sv.kv_cache_k) +
                                                   static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                        const uint16_t* kv_v_h   = static_cast<const uint16_t*>(sv.kv_cache_v) +
                                                   static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                        uint32_t slot = j % ring_cap;
                        #pragma nounroll
                        while (j + 2u <= comm_hi && slot + 2u <= ring_cap) {
                            const uint32_t off0 = slot * kHeadDim;
                            const uint2    k0u  = *reinterpret_cast<const uint2*>(kv_k_h + off0);
                            const uint2    v0u  = *reinterpret_cast<const uint2*>(kv_v_h + off0);
                            const uint2    k1u  = *reinterpret_cast<const uint2*>(kv_k_h + off0 + kHeadDim);
                            const uint2    v1u  = *reinterpret_cast<const uint2*>(kv_v_h + off0 + kHeadDim);
                            step_key(j + 0u, u2_to_bf4(k0u), u2_to_bf4(v0u), false);
                            step_key(j + 1u, u2_to_bf4(k1u), u2_to_bf4(v1u), false);
                            j    += 2u;
                            slot += 2u;
                            if (slot == ring_cap) slot = 0u;
                        }
                        #pragma nounroll
                        for (; j < comm_hi; ++j) {
                            const uint32_t off = slot * kHeadDim;
                            const uint2    ku  = *reinterpret_cast<const uint2*>(kv_k_h + off);
                            const uint2    vu  = *reinterpret_cast<const uint2*>(kv_v_h + off);
                            step_key(j, u2_to_bf4(ku), u2_to_bf4(vu), false);
                            if (++slot == ring_cap) slot = 0u;
                        }
                    } else if (sv.page_tokens == 256u) {
                        const uint16_t* kv_k_p = static_cast<const uint16_t*>(sv.kv_cache_k) + d4;
                        const uint16_t* kv_v_p = static_cast<const uint16_t*>(sv.kv_cache_v) + d4;
                        while (j < comm_hi) {
                            const uint32_t  pg_i        = j >> 8u;
                            const uint32_t  pg          = static_cast<uint32_t>(sv.page_table[pg_i]);
                            const uint32_t  pg_end      = min(comm_hi, (pg_i + 1u) << 8u);
                            const uint64_t  pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                            const uint16_t* pk          = kv_k_p + pg_row_base * kHeadDim;
                            const uint16_t* pv          = kv_v_p + pg_row_base * kHeadDim;
                            uint32_t tok = j & 255u;
                            #pragma nounroll
                            while (j + 2u <= pg_end) {
                                const uint32_t off0 = tok * kHeadDim;
                                const uint2    k0u  = *reinterpret_cast<const uint2*>(pk + off0);
                                const uint2    v0u  = *reinterpret_cast<const uint2*>(pv + off0);
                                const uint2    k1u  = *reinterpret_cast<const uint2*>(pk + off0 + kHeadDim);
                                const uint2    v1u  = *reinterpret_cast<const uint2*>(pv + off0 + kHeadDim);
                                step_key(j + 0u, u2_to_bf4(k0u), u2_to_bf4(v0u), false);
                                step_key(j + 1u, u2_to_bf4(k1u), u2_to_bf4(v1u), false);
                                j   += 2u;
                                tok += 2u;
                            }
                            #pragma nounroll
                            for (; j < pg_end; ++j, ++tok) {
                                const uint32_t off = tok * kHeadDim;
                                const uint2    ku  = *reinterpret_cast<const uint2*>(pk + off);
                                const uint2    vu  = *reinterpret_cast<const uint2*>(pv + off);
                                step_key(j, u2_to_bf4(ku), u2_to_bf4(vu), false);
                            }
                        }
                    }
                }
                #pragma nounroll
                for (; j < u_hi; ++j) {
                    if (j >= pos0) {
                        const uint32_t cand_row = slot_row_base + (j - pos0);
                        const uint64_t off      = (static_cast<uint64_t>(cand_row) * kNumKVHeads + kvh) * kHeadDim + d4;
                        const uint2    ku       = *reinterpret_cast<const uint2*>(sv.scratch_k_proc + off);
                        const uint2    vu       = *reinterpret_cast<const uint2*>(sv.scratch_v_proc + off);
                        step_key(j, u2_to_bf4(ku), u2_to_bf4(vu), false);
                    } else if constexpr (IS_FULL) {
                        const uint64_t row = kv_row_index(j, kvh, true, kNumKVHeads,
                                                          sv.ring_cap, sv.page_tokens, sv.page_table);
                        const uint2    ku  = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(sv.kv_cache_k) + row * kHeadDim + d4);
                        const uint2    vu  = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(sv.kv_cache_v) + row * kHeadDim + d4);
                        step_key(j, u2_to_bf4(ku), u2_to_bf4(vu), false);
                    }
                }
            } else {
                // Quantized KV (WHT_KQ8B16_VQ4B32 / Q8_B32 / WHT_KQ8B16_VQ8B32 + Hot BF16):
                // Coalesced 4-key scale fetch + compact 1-key-at-a-time `#pragma nounroll` loop
                // -> <=128 VGPRs, tiny L1 I-cache footprint, 4 WGs/CU (16 waves/CU)!
                const uint32_t comm_hi = min(u_hi, pos0);
                const uint32_t cold_lo = sv.has_hot ? max(j, 4u) : j;
                const uint32_t cold_hi = sv.has_hot ? ((pos_first > 48u) ? min(comm_hi, pos_first - 48u) : 0u) : comm_hi;
                const uint32_t pre_hi  = min(comm_hi, cold_lo);

                #pragma nounroll
                for (; j < pre_hi; ++j) {
                    const uint32_t slot = (j < 4u) ? j : (4u + (j & 63u));
                    const float4   k4   = ld_bf4_u2(sv.kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4);
                    const float4   v4   = ld_bf4_u2(sv.kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4);
                    step_key(j, k4, v4, false);
                }

                if (j < cold_hi && (!IS_FULL || sv.page_tokens == 256u)) {
                    auto run_cold_contig = [&](const int8_t*  pk_base,
                                               const uint8_t* pv_base,
                                               const __half*  sk_base,
                                               const __half*  sv_base,
                                               uint32_t&      tok,
                                               uint32_t       seg_end) {
                        while (j + 4u <= seg_end) {
                            const float sk_lane = (lane < 4u * knb) ? __half2float(sk_base[tok * knb + lane]) : 0.0f;
                            const float sv_lane = (lane < 16u)      ? __half2float(sv_base[tok * 4u  + lane]) : 0.0f;
                            #pragma nounroll
                            for (uint32_t kk = 0u; kk < 4u; kk += 2u) {
                                const uint32_t tk0  = tok + kk;
                                const char4    kq0  = *reinterpret_cast<const char4*>(pk_base + tk0 * kHeadDim + d4);
                                const char4    kq1  = *reinterpret_cast<const char4*>(pk_base + (tk0 + 1u) * kHeadDim + d4);
                                const float    sk0  = __shfl(sk_lane, static_cast<int>(kk * knb + k_blk_idx), 32);
                                const float    svf0 = __shfl(sv_lane, static_cast<int>(kk * 4u  + v_blk_idx), 32);
                                const float    sk1  = __shfl(sk_lane, static_cast<int>((kk + 1u) * knb + k_blk_idx), 32);
                                const float    svf1 = __shfl(sv_lane, static_cast<int>((kk + 1u) * 4u  + v_blk_idx), 32);
                                if constexpr (KV_MODE == 1u) {
                                    const uchar2 vp0 = *reinterpret_cast<const uchar2*>(pv_base + tk0 * 64u + lane * 2u);
                                    const uchar2 vp1 = *reinterpret_cast<const uchar2*>(pv_base + (tk0 + 1u) * 64u + lane * 2u);
                                    const float4 k40 = make_float4(static_cast<float>(kq0.x) * sk0, static_cast<float>(kq0.y) * sk0,
                                                                   static_cast<float>(kq0.z) * sk0, static_cast<float>(kq0.w) * sk0);
                                    const float4 v40 = make_float4(static_cast<float>(static_cast<int>(vp0.x & 15u) - 8) * svf0,
                                                                   static_cast<float>(static_cast<int>(vp0.x >> 4u) - 8) * svf0,
                                                                   static_cast<float>(static_cast<int>(vp0.y & 15u) - 8) * svf0,
                                                                   static_cast<float>(static_cast<int>(vp0.y >> 4u) - 8) * svf0);
                                    step_key(j + kk, k40, v40, use_wht_cold);
                                    const float4 k41 = make_float4(static_cast<float>(kq1.x) * sk1, static_cast<float>(kq1.y) * sk1,
                                                                   static_cast<float>(kq1.z) * sk1, static_cast<float>(kq1.w) * sk1);
                                    const float4 v41 = make_float4(static_cast<float>(static_cast<int>(vp1.x & 15u) - 8) * svf1,
                                                                   static_cast<float>(static_cast<int>(vp1.x >> 4u) - 8) * svf1,
                                                                   static_cast<float>(static_cast<int>(vp1.y & 15u) - 8) * svf1,
                                                                   static_cast<float>(static_cast<int>(vp1.y >> 4u) - 8) * svf1);
                                    step_key(j + kk + 1u, k41, v41, use_wht_cold);
                                } else {
                                    const int8_t* pv8 = reinterpret_cast<const int8_t*>(pv_base);
                                    const char4   vq0 = *reinterpret_cast<const char4*>(pv8 + tk0 * kHeadDim + d4);
                                    const char4   vq1 = *reinterpret_cast<const char4*>(pv8 + (tk0 + 1u) * kHeadDim + d4);
                                    const float4  k40 = make_float4(static_cast<float>(kq0.x) * sk0, static_cast<float>(kq0.y) * sk0,
                                                                    static_cast<float>(kq0.z) * sk0, static_cast<float>(kq0.w) * sk0);
                                    const float4  v40 = make_float4(static_cast<float>(vq0.x) * svf0, static_cast<float>(vq0.y) * svf0,
                                                                    static_cast<float>(vq0.z) * svf0, static_cast<float>(vq0.w) * svf0);
                                    step_key(j + kk, k40, v40, use_wht_cold);
                                    const float4  k41 = make_float4(static_cast<float>(kq1.x) * sk1, static_cast<float>(kq1.y) * sk1,
                                                                    static_cast<float>(kq1.z) * sk1, static_cast<float>(kq1.w) * sk1);
                                    const float4  v41 = make_float4(static_cast<float>(vq1.x) * svf1, static_cast<float>(vq1.y) * svf1,
                                                                    static_cast<float>(vq1.z) * svf1, static_cast<float>(vq1.w) * svf1);
                                    step_key(j + kk + 1u, k41, v41, use_wht_cold);
                                }
                            }
                            j   += 4u;
                            tok += 4u;
                        }
                        #pragma nounroll
                        for (; j < seg_end; ++j, ++tok) {
                            const float sk  = __half2float(sk_base[tok * knb + k_blk_idx]);
                            const char4 kq  = *reinterpret_cast<const char4*>(pk_base + tok * kHeadDim + d4);
                            const float svf = __half2float(sv_base[tok * 4u + v_blk_idx]);
                            float4 v4;
                            if constexpr (KV_MODE == 1u) {
                                const uchar2 vp = *reinterpret_cast<const uchar2*>(pv_base + tok * 64u + lane * 2u);
                                v4 = make_float4(static_cast<float>(static_cast<int>(vp.x & 15u) - 8) * svf,
                                                 static_cast<float>(static_cast<int>(vp.x >> 4u) - 8) * svf,
                                                 static_cast<float>(static_cast<int>(vp.y & 15u) - 8) * svf,
                                                 static_cast<float>(static_cast<int>(vp.y >> 4u) - 8) * svf);
                            } else {
                                const char4 vq = *reinterpret_cast<const char4*>(
                                    reinterpret_cast<const int8_t*>(pv_base) + tok * kHeadDim + d4);
                                v4 = make_float4(static_cast<float>(vq.x) * svf, static_cast<float>(vq.y) * svf,
                                                 static_cast<float>(vq.z) * svf, static_cast<float>(vq.w) * svf);
                            }
                            const float4 k4 = make_float4(static_cast<float>(kq.x) * sk, static_cast<float>(kq.y) * sk,
                                                          static_cast<float>(kq.z) * sk, static_cast<float>(kq.w) * sk);
                            step_key(j, k4, v4, use_wht_cold);
                        }
                    };

                    if constexpr (IS_FULL) {
                        while (j < cold_hi) {
                            const uint32_t pg_i        = j >> 8u;
                            const uint32_t pg          = static_cast<uint32_t>(sv.page_table[pg_i]);
                            const uint32_t pg_end      = min(cold_hi, (pg_i + 1u) << 8u);
                            const uint64_t pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                            const int8_t*  pk_base     = static_cast<const int8_t*>(sv.kv_cache_k) + pg_row_base * kHeadDim;
                            const uint8_t* pv_base     = static_cast<const uint8_t*>(sv.kv_cache_v) + pg_row_base * ((KV_MODE == 1u) ? 64ULL : 128ULL);
                            const __half*  sk_base     = sv.kv_scales_k + pg_row_base * knb;
                            const __half*  sv_base     = sv.kv_scales_v + pg_row_base * 4ULL;
                            uint32_t tok = j & 255u;
                            run_cold_contig(pk_base, pv_base, sk_base, sv_base, tok, pg_end);
                        }
                    } else {
                        const uint64_t head_row_base = static_cast<uint64_t>(kvh) * sv.ring_cap;
                        const int8_t*  pk_base       = static_cast<const int8_t*>(sv.kv_cache_k) + head_row_base * kHeadDim;
                        const uint8_t* pv_base       = static_cast<const uint8_t*>(sv.kv_cache_v) + head_row_base * ((KV_MODE == 1u) ? 64ULL : 128ULL);
                        const __half*  sk_base       = sv.kv_scales_k + head_row_base * knb;
                        const __half*  sv_base       = sv.kv_scales_v + head_row_base * 4ULL;
                        uint32_t slot = j % sv.ring_cap;
                        while (j < cold_hi) {
                            const uint32_t seg_end = min(cold_hi, j + (sv.ring_cap - slot));
                            run_cold_contig(pk_base, pv_base, sk_base, sv_base, slot, seg_end);
                            if (slot == sv.ring_cap) slot = 0u;
                        }
                    }
                }

                // Compact single-key cold loader for suffix boundary / non-256 page fallback (0 dead branches!).
                auto load_cold_one = [&](uint32_t j_pos, float4& out_k, float4& out_v) {
                    const uint64_t row = kv_row_index(j_pos, kvh, IS_FULL, kNumKVHeads,
                                                      sv.ring_cap, sv.page_tokens, sv.page_table);
                    const float sk  = __half2float(sv.kv_scales_k[row * knb + k_blk_idx]);
                    const char4 kq  = *reinterpret_cast<const char4*>(
                        static_cast<const int8_t*>(sv.kv_cache_k) + row * kHeadDim + d4);
                    out_k = make_float4(static_cast<float>(kq.x) * sk, static_cast<float>(kq.y) * sk,
                                        static_cast<float>(kq.z) * sk, static_cast<float>(kq.w) * sk);
                    const float svf = __half2float(sv.kv_scales_v[row * 4ULL + v_blk_idx]);
                    if constexpr (KV_MODE == 1u) {
                        const uchar2 vp = *reinterpret_cast<const uchar2*>(
                            static_cast<const uint8_t*>(sv.kv_cache_v) + row * 64ULL + lane * 2u);
                        out_v = make_float4(static_cast<float>(static_cast<int>(vp.x & 15u) - 8) * svf,
                                            static_cast<float>(static_cast<int>(vp.x >> 4u) - 8) * svf,
                                            static_cast<float>(static_cast<int>(vp.y & 15u) - 8) * svf,
                                            static_cast<float>(static_cast<int>(vp.y >> 4u) - 8) * svf);
                    } else {
                        const char4 vq = *reinterpret_cast<const char4*>(
                            static_cast<const int8_t*>(sv.kv_cache_v) + row * kHeadDim + d4);
                        out_v = make_float4(static_cast<float>(vq.x) * svf, static_cast<float>(vq.y) * svf,
                                            static_cast<float>(vq.z) * svf, static_cast<float>(vq.w) * svf);
                    }
                };

                // Suffix: hot/cold transition boundary (<= 1 key for RB=2!) + hot tail + candidate rows!
                const uint32_t pos_last = pos0 + r_local_base + (r_cnt - 1u);
                #pragma nounroll
                for (; j < u_hi; ++j) {
                    if (j >= pos0) {
                        const uint32_t cand_row = slot_row_base + (j - pos0);
                        const uint64_t off      = (static_cast<uint64_t>(cand_row) * kNumKVHeads + kvh) * kHeadDim + d4;
                        const float4   k4       = ld_bf4_u2(sv.scratch_k_proc + off);
                        const float4   v4       = ld_bf4_u2(sv.scratch_v_proc + off);
                        step_key(j, k4, v4, false);
                    } else if (sv.has_hot && sv.kv_hot_bf16 != nullptr &&
                               (j < 4u || (j + 48u >= pos_last))) {
                        const uint32_t slot = (j < 4u) ? j : (4u + (j & 63u));
                        const float4   k4   = ld_bf4_u2(sv.kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4);
                        const float4   v4   = ld_bf4_u2(sv.kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4);
                        step_key(j, k4, v4, false);
                    } else if (!sv.has_hot || sv.kv_hot_bf16 == nullptr || (pos_first > 48u && j < pos_first - 48u)) {
                        float4 k4, v4;
                        load_cold_one(j, k4, v4);
                        step_key(j, k4, v4, use_wht_cold);
                    } else {
                        // Exact <=1-key hot/cold boundary between row 0 (hot) and row 1 (cold)!
                        const uint32_t slot  = (j < 4u) ? j : (4u + (j & 63u));
                        const float4   k_hot = ld_bf4_u2(sv.kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4);
                        const float4   v_hot = ld_bf4_u2(sv.kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4);
                        float4 k_cold, v_cold;
                        load_cold_one(j, k_cold, v_cold);
                        #pragma unroll
                        for (uint32_t ri = 0u; ri < RB; ++ri) {
                            if (ri < r_cnt && j >= sg_lo[ri] && j < sg_hi[ri]) {
                                const bool     is_h = key_is_in_hot_slab(j, pos_r[ri], true, sv.kv_dtype);
                                const float4   k_u  = is_h ? k_hot : k_cold;
                                const float4   v_u  = is_h ? v_hot : v_cold;
                                const bool     u_w  = (!is_h) && use_wht_cold;
                                const uint32_t dist = pos_r[ri] - j;
                                const bool     hr   = (dist < kRelExtent);
                                const uint32_t ridx = slot_row_base + r_local_base + ri;
                                #pragma unroll
                                for (uint32_t g = 0u; g < kGqaRatio; ++g) {
                                    const uint32_t qi = ri * kGqaRatio + g;
                                    const uint32_t h  = kvh * kGqaRatio + g;
                                    const float    rb = hr ? (bf16_to_f32(sv.scratch_rel[(static_cast<uint64_t>(ridx) * kNumQHeads + h) * kRelExtent + dist]) * kLog2E) : 0.0f;
                                    decode_step_f4(load_q(qi, u_w), k_u, v_u, rb, hr, m_sg[qi], l_sg[qi], o_sg[qi]);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Exact ascending 4-wave merge: all 3 GQA heads of row `ri` merge in parallel across waves 0..2!
        #pragma unroll
        for (uint32_t ri = 0u; ri < RB; ++ri) {
            if (ri < r_cnt) {
                #pragma unroll
                for (uint32_t g = 0u; g < kGqaRatio; ++g) {
                    const uint32_t qi = ri * kGqaRatio + g;
                    if (lane == 0u) {
                        s_wave_m[g][wave] = m_sg[qi];
                        s_wave_l[g][wave] = l_sg[qi];
                    }
                    *reinterpret_cast<float4*>(&s_wave_acc[g][wave][d4]) = o_sg[qi];
                }
                __syncthreads();

                if (wave < kGqaRatio) {
                    const uint32_t g  = wave;
                    const uint32_t qi = ri * kGqaRatio + g;
                    float  mc = -INFINITY;
                    float  lc = 0.0f;
                    float4 ac = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    #pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const float ls = s_wave_l[g][s];
                        if (ls <= 0.0f) continue;
                        const float  ms  = s_wave_m[g][s];
                        const float4 as4 = *reinterpret_cast<const float4*>(&s_wave_acc[g][s][d4]);
                        if (lc <= 0.0f) {
                            mc = ms; lc = ls; ac = as4;
                        } else {
                            const float mn = fmaxf(mc, ms);
                            const float fa = exp2f(mc - mn);
                            const float fb = exp2f(ms - mn);
                            lc   = lc * fa + ls * fb;
                            ac.x = ac.x * fa + as4.x * fb;
                            ac.y = ac.y * fa + as4.y * fb;
                            ac.z = ac.z * fa + as4.z * fb;
                            ac.w = ac.w * fa + as4.w * fb;
                            mc   = mn;
                        }
                    }
                    if (lc > 0.0f) {
                        float  m_acc = s_tot_m[qi];
                        float  l_acc = s_tot_l[qi];
                        float4 a_acc = *reinterpret_cast<const float4*>(&s_tot_acc[qi][d4]);
                        if (l_acc <= 0.0f) {
                            m_acc = mc; l_acc = lc; a_acc = ac;
                        } else {
                            const float mn = fmaxf(m_acc, mc);
                            const float fa = exp2f(m_acc - mn);
                            const float fb = exp2f(mc - mn);
                            l_acc   = l_acc * fa + lc * fb;
                            a_acc.x = a_acc.x * fa + ac.x * fb;
                            a_acc.y = a_acc.y * fa + ac.y * fb;
                            a_acc.z = a_acc.z * fa + ac.z * fb;
                            a_acc.w = a_acc.w * fa + ac.w * fb;
                            m_acc   = mn;
                        }
                        if (lane == 0u) {
                            s_tot_m[qi] = m_acc;
                            s_tot_l[qi] = l_acc;
                        }
                        *reinterpret_cast<float4*>(&s_tot_acc[qi][d4]) = a_acc;
                    }
                }
                __syncthreads();
            }
        }
    }

    // Final write / single-split fused sink + sigmoid(gate) across waves 0..2 in parallel!
    if (wave < kGqaRatio) {
        const uint32_t g = wave;
        const uint32_t h = kvh * kGqaRatio + g;
        #pragma unroll
        for (uint32_t ri = 0u; ri < RB; ++ri) {
            if (ri < r_cnt) {
                const uint32_t qi    = ri * kGqaRatio + g;
                const uint32_t ridx  = slot_row_base + r_local_base + ri;
                const float    m_acc = s_tot_m[qi];
                const float    l_acc = s_tot_l[qi];
                const float4   a_acc = *reinterpret_cast<const float4*>(&s_tot_acc[qi][d4]);
                if (sv.num_splits == 1u) {
                    const float sink_s = bf16_to_f32(sv.sink[static_cast<uint64_t>(ridx) * kNumQHeads + h]) * kLog2E;
                    float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (l_acc > 0.0f) {
                        const float m_fin = fmaxf(m_acc, sink_s);
                        const float s_kv  = exp2f(m_acc - m_fin);
                        const float s_snk = exp2f(sink_s - m_fin);
                        const float denom = l_acc * s_kv + s_snk;
                        const float inv   = s_kv / denom;
                        o4 = make_float4(a_acc.x * inv, a_acc.y * inv, a_acc.z * inv, a_acc.w * inv);
                    }
                    const uint64_t out_off = (static_cast<uint64_t>(ridx) * kNumQHeads + h) * kHeadDim + d4;
                    const float4   g4      = ld_bf4_u2(sv.gate + out_off);
                    const float4   gated   = make_float4(o4.x * sigmoid_f32(g4.x), o4.y * sigmoid_f32(g4.y),
                                                         o4.z * sigmoid_f32(g4.z), o4.w * sigmoid_f32(g4.w));
                    st_bf4_u2(sv.out_gated + out_off, gated);
                } else {
                    const uint64_t out_ml_idx = (static_cast<uint64_t>(ridx) * kNumQHeads + h) * sv.num_splits + sp;
                    if (lane == 0u) sv.scratch_ml[out_ml_idx] = make_float2(m_acc, l_acc);
                    *reinterpret_cast<float4*>(sv.scratch_acc + out_ml_idx * kHeadDim + d4) = a_acc;
                }
            }
        }
    }
}

// Grid: (ceil(R / RB), Hk=8, num_splits), Block: (128, 1, 1)
// Pairing `r_tiles` in `blockIdx.x` schedules row tiles of the same `(kvh, sp)` concurrently for L2 KV reuse!
// Tree verify (`pos_lane`/`ancestor_mask` non-zero) routes to `k_attn_decode_exact_s1` -> guaranteed PRIV=0!
template <bool IS_FULL, uint32_t KV_MODE, uint32_t RB, uint32_t MIN_WG>
__global__ __launch_bounds__(128, MIN_WG) void k_attn_decode_exact_s1_shared(AttnDecodeLaunchArgs a) {
    const uint32_t r_base = blockIdx.x * RB;
    const uint32_t kvh    = blockIdx.y;
    const uint32_t sp     = blockIdx.z;
    if (kvh >= kNumKVHeads || sp >= a.num_splits || r_base >= a.num_rows) return;
    const uint32_t      r_cnt = min(RB, a.num_rows - r_base);
    const DecodePosInfo pi0   = resolve_pos(a, r_base);

    SharedSlotView sv{};
    sv.kv_cache_k     = a.kv_cache_k;
    sv.kv_cache_v     = a.kv_cache_v;
    sv.kv_scales_k    = static_cast<const __half*>(a.kv_scales_k);
    sv.kv_scales_v    = static_cast<const __half*>(a.kv_scales_v);
    sv.kv_hot_bf16    = static_cast<const uint16_t*>(a.kv_hot_bf16);
    sv.page_table     = static_cast<const int32_t*>(a.page_table);
    sv.scratch_q      = static_cast<const uint16_t*>(a.scratch_q);
    sv.scratch_qwht   = static_cast<const float*>(a.scratch_qwht);
    sv.scratch_k_proc = static_cast<const uint16_t*>(a.scratch_k_proc);
    sv.scratch_v_proc = static_cast<const uint16_t*>(a.scratch_v_proc);
    sv.scratch_rel    = static_cast<const uint16_t*>(a.scratch_rel);
    sv.sink           = static_cast<const uint16_t*>(a.sink);
    sv.gate           = static_cast<const uint16_t*>(a.gate);
    sv.out_gated      = static_cast<uint16_t*>(a.out_gated);
    sv.scratch_ml     = static_cast<float2*>(a.scratch_ml);
    sv.scratch_acc    = static_cast<float*>(a.scratch_acc);
    sv.ring_cap       = a.ring_capacity;
    sv.page_tokens    = a.page_tokens;
    sv.kv_dtype       = a.kv_dtype;
    sv.num_splits     = a.num_splits;
    sv.has_hot        = a.has_hot_bf16 && (a.kv_hot_bf16 != nullptr);

    decode_exact_shared_core<IS_FULL, KV_MODE, RB>(sv, kvh, sp, pi0.pos0, 0u, r_base, r_cnt);
}

// ============================================================================
// 2b. Fast KV-Sharing GQA-3 Split-K (`exact_rows = false`, shares each [16, 128]
//     KV tile ONCE across all 3 * R queries of a KV head, 0 B private scratch!)
// Grid: (Hk=8, num_splits, 1), Block: (128, 1, 1) (4 waves)
// ============================================================================
__global__ void k_attn_decode_gqa_splitk(AttnDecodeLaunchArgs a) {
    const uint32_t kvh  = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (kvh >= kNumKVHeads || sp >= a.num_splits) return;

    const uint32_t R    = a.num_rows;
    const uint32_t Q_M  = kGqaRatio * R; // <= 48
    const float    q_sc = kInvSqrt128 * kLog2E;

    const DecodePosInfo p0_info = resolve_pos(a, 0u);
    const uint32_t pos0 = p0_info.pos0;

    uint32_t k_min = pos0;
    for (uint32_t r = 0u; r < R; ++r) {
        const DecodePosInfo pr = resolve_pos(a, r);
        const uint32_t lor = (a.is_full_visit || pr.pos_r + 1u <= kSlidingWindow)
                               ? 0u : (pr.pos_r + 1u - kSlidingWindow);
        k_min = min(k_min, lor);
    }
    const uint32_t n_comm = (pos0 > k_min) ? (pos0 - k_min) : 0u;
    const uint32_t per_sp = (n_comm == 0u) ? 0u : (((n_comm + a.num_splits - 1u) / a.num_splits + 15u) & ~15u);
    const uint32_t sp_lo  = k_min + sp * per_sp;
    const uint32_t sp_hi  = min(pos0, sp_lo + per_sp);

    float2* split_ml = static_cast<float2*>(a.scratch_ml);
    float*  split_ac = static_cast<float*>(a.scratch_acc);

    // Fast early exit on empty non-zero splits!
    if (sp > 0u && sp_lo >= sp_hi) {
        for (uint32_t idx = tid; idx < Q_M; idx += 128u) {
            const uint32_t r      = idx / kGqaRatio;
            const uint32_t h      = kvh * kGqaRatio + (idx % kGqaRatio);
            const uint64_t idx_ml = (static_cast<uint64_t>(r) * kNumQHeads + h) * a.num_splits + sp;
            split_ml[idx_ml] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }

    __shared__ float    s_tile[16][132];
    __shared__ float    s_scores[16][16]; // 1 KB LDS: eliminates 256 B private scratch spill!
    __shared__ uint32_t s_pos[16];
    __shared__ uint32_t s_wht[16];

    const uint16_t* rel_all = static_cast<const uint16_t*>(a.scratch_rel);

    for (uint32_t q_chunk = 0u; q_chunk < Q_M; q_chunk += 16u) {
        uint32_t q_idx[4];
        uint32_t q_pos[4];
        uint32_t q_lo[4];
        uint32_t q_mask[4];
        bool     q_live[4];
        float4   q_raw[4];
        float4   q_wht_v[4];
        float    m_st[4];
        float    l_st[4];
        float4   a_st[4];

        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint32_t idx = q_chunk + wave + 4u * m;
            q_idx[m]  = idx;
            q_live[m] = (idx < Q_M) && (idx < q_chunk + 16u);
            if (q_live[m]) {
                const uint32_t      r  = idx / kGqaRatio;
                const uint32_t      g  = idx % kGqaRatio;
                const uint32_t      h  = kvh * kGqaRatio + g;
                const DecodePosInfo pi = resolve_pos(a, r);
                q_pos[m]  = pi.pos_r;
                q_mask[m] = pi.amask_r;
                q_lo[m]   = (a.is_full_visit || pi.pos_r + 1u <= kSlidingWindow)
                              ? 0u : (pi.pos_r + 1u - kSlidingWindow);
                const uint64_t qoff = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + lane * 4u;
                const float4   qr0  = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_q) + qoff);
                q_raw[m]   = make_float4(qr0.x * q_sc, qr0.y * q_sc, qr0.z * q_sc, qr0.w * q_sc);
                if (kv_uses_wht(a.kv_dtype) && a.scratch_qwht != nullptr) {
                    const float4 qw0 = *reinterpret_cast<const float4*>(static_cast<const float*>(a.scratch_qwht) + qoff);
                    q_wht_v[m] = make_float4(qw0.x * q_sc, qw0.y * q_sc, qw0.z * q_sc, qw0.w * q_sc);
                } else {
                    q_wht_v[m] = q_raw[m];
                }
            } else {
                q_pos[m] = 0u; q_mask[m] = 0u; q_lo[m] = 0u;
                q_raw[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                q_wht_v[m] = q_raw[m];
            }
            m_st[m] = -INFINITY;
            l_st[m] = 0.0f;
            a_st[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        // Phase A: Committed prefix [sp_lo .. sp_hi) in tiles of BK = 16
        for (uint32_t base = sp_lo; base < sp_hi; base += 16u) {
            const uint32_t n_valid = min(16u, sp_hi - base);
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t tk = wave + 4u * step;
                if (tk < n_valid) {
                    const uint32_t kpos = base + tk;
                    float4 k4, v4_unused;
                    bool   is_w = false;
                    load_committed_kv(kpos, kvh, lane, pos0,
                                      a.is_full_visit, a.has_hot_bf16, a.kv_dtype,
                                      kNumKVHeads, kHeadDim, a.ring_capacity, a.page_tokens,
                                      static_cast<const uint16_t*>(a.kv_cache_k),
                                      static_cast<const uint16_t*>(a.kv_cache_v),
                                      static_cast<const __half*>(a.kv_scales_k),
                                      static_cast<const __half*>(a.kv_scales_v),
                                      static_cast<const uint16_t*>(a.kv_hot_bf16),
                                      static_cast<const int32_t*>(a.page_table),
                                      k4, v4_unused, is_w);
                    *reinterpret_cast<float4*>(&s_tile[tk][lane * 4u]) = k4;
                    if (lane == 0u) {
                        s_pos[tk] = kpos;
                        s_wht[tk] = is_w ? 1u : 0u;
                    }
                }
            }
            __syncthreads();

            for (uint32_t tk = 0u; tk < n_valid; ++tk) {
                const float4   k4    = *reinterpret_cast<const float4*>(&s_tile[tk][lane * 4u]);
                const bool     use_w = (s_wht[tk] != 0u);
                const uint32_t kpos  = s_pos[tk];
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    const uint32_t qslot = wave + 4u * m;
                    if (!q_live[m]) {
                        if (lane == 0u) s_scores[qslot][tk] = -INFINITY;
                        continue;
                    }
                    const float4 q4 = use_w ? q_wht_v[m] : q_raw[m];
                    float sc = wave_sum_f32(dot4_f32(q4, k4));
                    if (lane == 0u) {
                        if (kpos >= q_lo[m] && kpos <= q_pos[m]) {
                            const uint32_t dist = q_pos[m] - kpos;
                            if (dist < kRelExtent) {
                                const uint32_t r = q_idx[m] / kGqaRatio;
                                const uint32_t h = kvh * kGqaRatio + (q_idx[m] % kGqaRatio);
                                sc += bf16_to_f32(rel_all[(static_cast<uint64_t>(r) * kNumQHeads + h) * kRelExtent + dist]) * kLog2E;
                            }
                            s_scores[qslot][tk] = sc;
                        } else {
                            s_scores[qslot][tk] = -INFINITY;
                        }
                    }
                }
            }
            __syncthreads();

            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t tk = wave + 4u * step;
                if (tk < n_valid) {
                    const uint32_t kpos = base + tk;
                    float4 k4_unused, v4;
                    bool   is_w = false;
                    load_committed_kv(kpos, kvh, lane, pos0,
                                      a.is_full_visit, a.has_hot_bf16, a.kv_dtype,
                                      kNumKVHeads, kHeadDim, a.ring_capacity, a.page_tokens,
                                      static_cast<const uint16_t*>(a.kv_cache_k),
                                      static_cast<const uint16_t*>(a.kv_cache_v),
                                      static_cast<const __half*>(a.kv_scales_k),
                                      static_cast<const __half*>(a.kv_scales_v),
                                      static_cast<const uint16_t*>(a.kv_hot_bf16),
                                      static_cast<const int32_t*>(a.page_table),
                                      k4_unused, v4, is_w);
                    *reinterpret_cast<float4*>(&s_tile[tk][lane * 4u]) = v4;
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                if (!q_live[m]) continue;
                const uint32_t qslot = wave + 4u * m;
                float mx = -INFINITY;
                for (uint32_t tk = 0u; tk < n_valid; ++tk) mx = fmaxf(mx, s_scores[qslot][tk]);
                if (mx == -INFINITY) continue;
                const float mn  = fmaxf(m_st[m], mx);
                const float fac = (m_st[m] == -INFINITY) ? 0.0f : exp2f(m_st[m] - mn);
                l_st[m] *= fac;
                a_st[m].x *= fac; a_st[m].y *= fac; a_st[m].z *= fac; a_st[m].w *= fac;
                m_st[m] = mn;
                for (uint32_t tk = 0u; tk < n_valid; ++tk) {
                    const float sc = s_scores[qslot][tk];
                    if (sc == -INFINITY) continue;
                    const float  w  = exp2f(sc - mn);
                    const float4 v4 = *reinterpret_cast<const float4*>(&s_tile[tk][lane * 4u]);
                    l_st[m] += w;
                    a_st[m].x = fmaf(w, v4.x, a_st[m].x);
                    a_st[m].y = fmaf(w, v4.y, a_st[m].y);
                    a_st[m].z = fmaf(w, v4.z, a_st[m].z);
                    a_st[m].w = fmaf(w, v4.w, a_st[m].w);
                }
            }
            __syncthreads();
        }

        // Phase B: Split 0 processes candidate rows [0..R-1] directly from k_proc / v_proc
        if (sp == 0u && R > 0u) {
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t cj = wave + 4u * step;
                if (cj < R) {
                    const float4 k4 = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_k_proc) +
                                                (static_cast<uint64_t>(cj) * kNumKVHeads + kvh) * kHeadDim + lane * 4u);
                    *reinterpret_cast<float4*>(&s_tile[cj][lane * 4u]) = k4;
                    if (lane == 0u) s_pos[cj] = resolve_pos(a, cj).pos_r;
                }
            }
            __syncthreads();

            for (uint32_t cj = 0u; cj < R; ++cj) {
                const float4   k4   = *reinterpret_cast<const float4*>(&s_tile[cj][lane * 4u]);
                const uint32_t kpos = s_pos[cj];
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    const uint32_t qslot = wave + 4u * m;
                    if (!q_live[m]) {
                        if (lane == 0u) s_scores[qslot][cj] = -INFINITY;
                        continue;
                    }
                    float sc = wave_sum_f32(dot4_f32(q_raw[m], k4));
                    if (lane == 0u) {
                        const bool is_anc = ((q_mask[m] >> cj) & 1u) != 0u;
                        if (is_anc && kpos >= q_lo[m] && kpos <= q_pos[m]) {
                            const uint32_t dist = q_pos[m] - kpos;
                            if (dist < kRelExtent) {
                                const uint32_t r = q_idx[m] / kGqaRatio;
                                const uint32_t h = kvh * kGqaRatio + (q_idx[m] % kGqaRatio);
                                sc += bf16_to_f32(rel_all[(static_cast<uint64_t>(r) * kNumQHeads + h) * kRelExtent + dist]) * kLog2E;
                            }
                            s_scores[qslot][cj] = sc;
                        } else {
                            s_scores[qslot][cj] = -INFINITY;
                        }
                    }
                }
            }
            __syncthreads();

            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t cj = wave + 4u * step;
                if (cj < R) {
                    const float4 v4 = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_v_proc) +
                                                (static_cast<uint64_t>(cj) * kNumKVHeads + kvh) * kHeadDim + lane * 4u);
                    *reinterpret_cast<float4*>(&s_tile[cj][lane * 4u]) = v4;
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                if (!q_live[m]) continue;
                const uint32_t qslot = wave + 4u * m;
                float mx = -INFINITY;
                for (uint32_t cj = 0u; cj < R; ++cj) mx = fmaxf(mx, s_scores[qslot][cj]);
                if (mx == -INFINITY) continue;
                const float mn  = fmaxf(m_st[m], mx);
                const float fac = (m_st[m] == -INFINITY) ? 0.0f : exp2f(m_st[m] - mn);
                l_st[m] *= fac;
                a_st[m].x *= fac; a_st[m].y *= fac; a_st[m].z *= fac; a_st[m].w *= fac;
                m_st[m] = mn;
                for (uint32_t cj = 0u; cj < R; ++cj) {
                    const float sc = s_scores[qslot][cj];
                    if (sc == -INFINITY) continue;
                    const float  w  = exp2f(sc - mn);
                    const float4 v4 = *reinterpret_cast<const float4*>(&s_tile[cj][lane * 4u]);
                    l_st[m] += w;
                    a_st[m].x = fmaf(w, v4.x, a_st[m].x);
                    a_st[m].y = fmaf(w, v4.y, a_st[m].y);
                    a_st[m].z = fmaf(w, v4.z, a_st[m].z);
                    a_st[m].w = fmaf(w, v4.w, a_st[m].w);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            if (!q_live[m]) continue;
            const uint32_t r      = q_idx[m] / kGqaRatio;
            const uint32_t h      = kvh * kGqaRatio + (q_idx[m] % kGqaRatio);
            const uint64_t idx_ml = (static_cast<uint64_t>(r) * kNumQHeads + h) * a.num_splits + sp;
            if (lane == 0u) split_ml[idx_ml] = make_float2(m_st[m], l_st[m]);
            *reinterpret_cast<float4*>(split_ac + idx_ml * kHeadDim + lane * 4u) = a_st[m];
        }
    }
}

// ============================================================================
// 3. Ascending Split Combine + Exact Per-Query Sink + Fused Sigmoid Output Gate
// Grid: (H=24, R, 1), Block: (32, 1, 1)
// ============================================================================
__global__ void k_attn_decode_combine(AttnDecodeLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (h >= kNumQHeads || r >= a.num_rows) return;

    uint32_t num_sp = a.num_splits;
    if (a.exact_rows) {
        const DecodePosInfo pi = resolve_pos(a, r);
        const uint32_t lo      = (a.is_full_visit || pi.pos_r + 1u <= kSlidingWindow)
                                   ? 0u : (pi.pos_r + 1u - kSlidingWindow);
        const uint32_t n_vis     = pi.pos_r - lo + 1u;
        const uint32_t sp_stride = decode_exact_split_stride(n_vis);
        num_sp = min(a.num_splits, (n_vis + sp_stride - 1u) / sp_stride);
    }

    const float2*  split_ml  = static_cast<const float2*>(a.scratch_ml);
    const float*   split_acc = static_cast<const float*>(a.scratch_acc);
    const uint64_t base_ml   = (static_cast<uint64_t>(r) * kNumQHeads + h) * a.num_splits;
    const uint32_t d4        = lane * 4u;

    float  m_tot = -INFINITY;
    float  l_tot = 0.0f;
    float4 a_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (num_sp == 1u) {
        const float2 ml = split_ml[base_ml];
        if (ml.y > 0.0f) {
            m_tot = ml.x;
            l_tot = ml.y;
            a_tot = *reinterpret_cast<const float4*>(split_acc + base_ml * kHeadDim + d4);
        }
    } else {
        // Strictly ascending split order 0 .. num_sp-1 for 0-bit-diff rows_exact!
        for (uint32_t sp = 0u; sp < num_sp; ++sp) {
            const float2 ml = split_ml[base_ml + sp];
            if (ml.y <= 0.0f) continue;
            const float4 as4 = *reinterpret_cast<const float4*>(split_acc + (base_ml + sp) * kHeadDim + d4);
            if (l_tot <= 0.0f) {
                m_tot = ml.x;
                l_tot = ml.y;
                a_tot = as4;
            } else {
                const float mn = fmaxf(m_tot, ml.x);
                const float fa = exp2f(m_tot - mn);
                const float fb = exp2f(ml.x - mn);
                l_tot   = l_tot * fa + ml.y * fb;
                a_tot.x = a_tot.x * fa + as4.x * fb;
                a_tot.y = a_tot.y * fa + as4.y * fb;
                a_tot.z = a_tot.z * fa + as4.z * fb;
                a_tot.w = a_tot.w * fa + as4.w * fb;
                m_tot   = mn;
            }
        }
    }

    // Exact per-query sink integration
    const float sink_s = bf16_to_f32(static_cast<const uint16_t*>(a.sink)[static_cast<uint64_t>(r) * kNumQHeads + h]) * kLog2E;
    float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (l_tot > 0.0f) {
        const float m_fin = fmaxf(m_tot, sink_s);
        const float s_kv  = exp2f(m_tot - m_fin);
        const float s_snk = exp2f(sink_s - m_fin);
        const float denom = l_tot * s_kv + s_snk;
        const float inv   = s_kv / denom;
        o4 = make_float4(a_tot.x * inv, a_tot.y * inv, a_tot.z * inv, a_tot.w * inv);
    }

    // Fused sigmoid output gate: bf16(o * sigmoid(gate))
    const uint64_t out_off = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + d4;
    const float4   g4      = ld_bf4_u2(static_cast<const uint16_t*>(a.gate) + out_off);
    const float4   gated   = make_float4(o4.x * sigmoid_f32(g4.x), o4.y * sigmoid_f32(g4.y),
                                         o4.z * sigmoid_f32(g4.z), o4.w * sigmoid_f32(g4.w));
    st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, gated);
}

// ============================================================================
// 4. Batched Multi-Slot Decode Attention (`B = 1..16` independent slots,
//    `grid.z = B`, heterogeneous `pos[b]`, 100% 0-bit-diff vs sequential R=1!)
// ============================================================================
__device__ __forceinline__ BatchSlotDescDev get_batch_slot(const AttnDecodeBatchLaunchArgs& a, uint32_t b) {
    if (a.slots_dev != nullptr) {
        return static_cast<const BatchSlotDescDev*>(a.slots_dev)[b];
    }
    return a.inline_slots[b];
}


// Grid: (H=24, R_s, B), Block: (128, 1, 1) — 4-wave overlapped multi-row batched prologue!
// Supports `rows_per_slot = R_s (1..16)` & `open_verify = true` with zero ring/hot hazards:
// row `row_idx = b * R_s + r` at `pos_r = sd.pos + r` reads lags `l <= r` from `k_raw/v_raw`
// and lags `l > r` from `conv_ring`, writes KV/hot/ring safely into `[sd.pos .. sd.pos + R_s)`!
__global__ __launch_bounds__(128, 4) void k_attn_decode_batch_prologue(AttnDecodeBatchLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t b    = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u; // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t R_s  = (a.rows_per_slot > 0u) ? a.rows_per_slot : 1u;
    if (h >= kNumQHeads || r >= R_s || b >= a.batch_size) return;

    const BatchSlotDescDev sd      = get_batch_slot(a, b);
    const uint32_t         pos     = sd.pos + r;
    const uint32_t         row_idx = b * R_s + r;
    const uint32_t         d4      = lane * 4u;

    __shared__ float s_r[16];

    // Wave 1 (h < Hk = 8): CONV_PRE + K/V clip/norm + WHT(K) + coalesced quant_store + hot/ring write
    if (wave == 1u && h < kNumKVHeads) {
        const uint32_t  kvh      = h;
        const uint32_t  kv_c     = kKVDim;
        const uint32_t  kvh_of   = kvh * kHeadDim + d4;
        const float     cscale   = a.is_full_visit ? kInvSqrt9 : kInvSqrt5;

        const uint16_t* k_raw_p  = static_cast<const uint16_t*>(a.k_raw);
        const uint16_t* v_raw_p  = static_cast<const uint16_t*>(a.v_raw);
        const uint16_t* k_w_p    = static_cast<const uint16_t*>(a.k_sconv_w);
        const uint16_t* v_w_p    = static_cast<const uint16_t*>(a.v_sconv_w);
        uint16_t*       ring_k_p = reinterpret_cast<uint16_t*>(sd.conv_k_ptr);
        uint16_t*       ring_v_p = reinterpret_cast<uint16_t*>(sd.conv_v_ptr);

        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (a.is_full_visit && a.k_taps != nullptr && a.v_taps != nullptr) {
            const uint16_t* kt_p = static_cast<const uint16_t*>(a.k_taps);
            const uint16_t* vt_p = static_cast<const uint16_t*>(a.v_taps);
            const uint64_t  toff = (static_cast<uint64_t>(row_idx) * kNumKVHeads + kvh) * kSConvKernel;
            #pragma unroll
            for (uint32_t l = 0u; l < kSConvKernel; ++l) {
                dt_k[l] = bf16_to_f32(kt_p[toff + l]);
                dt_v[l] = bf16_to_f32(vt_p[toff + l]);
            }
        }

        const float4 xk_cur = ld_bf4_u2(k_raw_p + static_cast<uint64_t>(row_idx) * kv_c + kvh_of);
        const float4 xv_cur = ld_bf4_u2(v_raw_p + static_cast<uint64_t>(row_idx) * kv_c + kvh_of);
        float4 k_sum = xk_cur;
        float4 v_sum = xv_cur;

        #pragma unroll
        for (uint32_t l = 0u; l < kSConvKernel; ++l) {
            const int64_t src_p = static_cast<int64_t>(pos) - static_cast<int64_t>(l);
            float4 xk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (src_p >= 0) {
                if (l == 0u) {
                    xk = xk_cur;
                    xv = xv_cur;
                } else if (l <= r) {
                    xk = ld_bf4_u2(k_raw_p + static_cast<uint64_t>(row_idx - l) * kv_c + kvh_of);
                    xv = ld_bf4_u2(v_raw_p + static_cast<uint64_t>(row_idx - l) * kv_c + kvh_of);
                } else {
                    const uint32_t rp = static_cast<uint32_t>(src_p) % kConvRingRows;
                    xk = ld_bf4_u2(ring_k_p + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                    xv = ld_bf4_u2(ring_v_p + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                }
            }
            const float4 wk0 = ld_bf4_u2(k_w_p + static_cast<uint64_t>(l) * kv_c + kvh_of);
            const float4 wv0 = ld_bf4_u2(v_w_p + static_cast<uint64_t>(l) * kv_c + kvh_of);
            const float4 wk  = make_float4(wk0.x + dt_k[l], wk0.y + dt_k[l], wk0.z + dt_k[l], wk0.w + dt_k[l]);
            const float4 wv  = make_float4(wv0.x + dt_v[l], wv0.y + dt_v[l], wv0.z + dt_v[l], wv0.w + dt_v[l]);
            k_sum.x = fmaf(wk.x, xk.x, k_sum.x);
            k_sum.y = fmaf(wk.y, xk.y, k_sum.y);
            k_sum.z = fmaf(wk.z, xk.z, k_sum.z);
            k_sum.w = fmaf(wk.w, xk.w, k_sum.w);
            v_sum.x = fmaf(wv.x, xv.x, v_sum.x);
            v_sum.y = fmaf(wv.y, xv.y, v_sum.y);
            v_sum.z = fmaf(wv.z, xv.z, v_sum.z);
            v_sum.w = fmaf(wv.w, xv.w, v_sum.w);
        }

        const float4 kc = rA4_f32(make_float4(k_sum.x * cscale, k_sum.y * cscale,
                                              k_sum.z * cscale, k_sum.w * cscale));
        const float4 vc = rA4_f32(make_float4(v_sum.x * cscale, v_sum.y * cscale,
                                              v_sum.z * cscale, v_sum.w * cscale));

        const float  k_ss  = wave_sum_f32(dot4_f32(kc, kc));
        const float  k_mul = fminf(kQkL2Clip / (sqrtf(k_ss) + kSrcEps), 1.0f);
        const float4 k_fin = rA4_f32(make_float4(kc.x * k_mul, kc.y * k_mul, kc.z * k_mul, kc.w * k_mul));

        const float  v_ss  = wave_sum_f32(dot4_f32(vc, vc));
        const float  v_inv = rsqrtf(v_ss * (1.0f / static_cast<float>(kHeadDim)) + kRmsNormEps);
        const float4 v_fin = rA4_f32(make_float4(vc.x * v_inv, vc.y * v_inv, vc.z * v_inv, vc.w * v_inv));

        const uint64_t cand_off = (static_cast<uint64_t>(row_idx) * kNumKVHeads + kvh) * kHeadDim + d4;
        st_bf4_u2(static_cast<uint16_t*>(a.scratch_k_proc) + cand_off, k_fin);
        st_bf4_u2(static_cast<uint16_t*>(a.scratch_v_proc) + cand_off, v_fin);

        if (sd.swa_k_ptr != 0ULL && sd.swa_v_ptr != 0ULL) {
            const uint64_t row = kv_row_index(pos, kvh, a.is_full_visit, kNumKVHeads,
                                              sd.ring_cap, sd.page_tokens,
                                              reinterpret_cast<const int32_t*>(sd.page_table_ptr));
            if (a.kv_dtype == 0u) {
                st_bf4_u2(reinterpret_cast<uint16_t*>(sd.swa_k_ptr) + row * kHeadDim + d4, k_fin);
                st_bf4_u2(reinterpret_cast<uint16_t*>(sd.swa_v_ptr) + row * kHeadDim + d4, v_fin);
            } else {
                if (kv_uses_wht(a.kv_dtype)) {
                    const float4 kw = wht128_wave32(k_fin, lane);
                    quant_store_q8(kw, 16u, row, kHeadDim, lane,
                                   reinterpret_cast<int8_t*>(sd.swa_k_ptr),
                                   reinterpret_cast<__half*>(sd.scales_k_ptr));
                } else {
                    quant_store_q8(k_fin, 32u, row, kHeadDim, lane,
                                   reinterpret_cast<int8_t*>(sd.swa_k_ptr),
                                   reinterpret_cast<__half*>(sd.scales_k_ptr));
                }
                if (a.kv_dtype == 3u) {
                    quant_store_v_q4(v_fin, row, kHeadDim, lane,
                                     reinterpret_cast<uint8_t*>(sd.swa_v_ptr),
                                     reinterpret_cast<__half*>(sd.scales_v_ptr));
                } else {
                    quant_store_q8(v_fin, 32u, row, kHeadDim, lane,
                                   reinterpret_cast<int8_t*>(sd.swa_v_ptr),
                                   reinterpret_cast<__half*>(sd.scales_v_ptr));
                }
                if (sd.hot_ptr != 0ULL) {
                    const uint32_t slot = (pos < 4u) ? pos : (4u + (pos & 63u));
                    st_bf4_u2(reinterpret_cast<uint16_t*>(sd.hot_ptr) +
                                  hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4, k_fin);
                    st_bf4_u2(reinterpret_cast<uint16_t*>(sd.hot_ptr) +
                                  hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4, v_fin);
                }
            }
        }
        if (ring_k_p != nullptr && ring_v_p != nullptr) {
            const uint32_t rp = pos % kConvRingRows;
            st_bf4_u2(ring_k_p + static_cast<uint64_t>(rp) * kv_c + kvh_of, xk_cur);
            st_bf4_u2(ring_v_p + static_cast<uint64_t>(rp) * kv_c + kvh_of, xv_cur);
        }
    }

    // Wave 0: Q/R scale + L2-clip + log-pos tau(pos) + optional WHT(Q)
    if (wave == 0u) {
        const uint64_t q_off  = (static_cast<uint64_t>(row_idx) * kNumQHeads + h) * kHeadDim + d4;
        const float4   q_raw4 = ld_bf4_u2(static_cast<const uint16_t*>(a.q_raw) + q_off);
        const float4   q_sc4  = ld_bf4_u2(static_cast<const uint16_t*>(a.q_l2_scale) + h * kHeadDim + d4);
        const float4   qs4    = make_float4(q_raw4.x * q_sc4.x, q_raw4.y * q_sc4.y,
                                            q_raw4.z * q_sc4.z, q_raw4.w * q_sc4.w);
        const float    q_ss   = wave_sum_f32(dot4_f32(qs4, qs4));
        const float    q_mul  = fminf(kQkL2Clip / (sqrtf(q_ss) + kSrcEps), 1.0f);
        float4         q_fin  = rA4_f32(make_float4(qs4.x * q_mul, qs4.y * q_mul,
                                                    qs4.z * q_mul, qs4.w * q_mul));

        float r_el = 0.0f;
        if (lane < kDRel) {
            const uint64_t r_off = (static_cast<uint64_t>(row_idx) * kNumQHeads + h) * kDRel + lane;
            const float    rr    = bf16_to_f32(static_cast<const uint16_t*>(a.r_raw)[r_off]);
            const float    rs    = bf16_to_f32(static_cast<const uint16_t*>(a.rel_l2_scale)[h * kDRel + lane]);
            r_el = rr * rs;
        }
        const float r_ss  = wave_sum_f32(r_el * r_el);
        const float r_mul = fminf(kRelL2Clip / (sqrtf(r_ss) + kSrcEps), 1.0f);
        float       r_fin = rA_f32(r_el * r_mul);

        if (a.is_full_visit && pos + 1u > kLogScalingNFloor) {
            const float ratio = static_cast<float>(pos + 1u) / static_cast<float>(kLogScalingNFloor);
            const float tau   = 1.0f + kLogScalingAlpha * logf(ratio);
            q_fin = rA4_f32(make_float4(q_fin.x * tau, q_fin.y * tau, q_fin.z * tau, q_fin.w * tau));
            r_fin = rA_f32(r_fin * tau);
        }

        st_bf4_u2(static_cast<uint16_t*>(a.scratch_q) + q_off, q_fin);
        if (lane < kDRel) s_r[lane] = r_fin;

        if (kv_uses_wht(a.kv_dtype) && a.scratch_qwht != nullptr) {
            const float4 qw = wht128_wave32(q_fin, lane);
            *reinterpret_cast<float4*>(static_cast<float*>(a.scratch_qwht) + q_off) = qw;
        }
    }
    __syncthreads();

    const uint32_t  max_rel    = min(kRelExtent, pos + 1u);
    const uint16_t* rel_proj_p = static_cast<const uint16_t*>(a.rel_proj_t);
    uint16_t*       rel_dst    = static_cast<uint16_t*>(a.scratch_rel) +
                                 (static_cast<uint64_t>(row_idx) * kNumQHeads + h) * kRelExtent;
    decode_bias_pre_4wave(s_r, rel_proj_p, rel_dst, max_rel, wave, lane);
}

// Grid: (H=24, num_splits, B), Block: (128, 1, 1) — fast 24-WG/slot 4-key-unrolled batch decode (`R_s == 1`)!
// 100.000% 0-bit-diff vs sequential R=1 `k_attn_decode_exact_s1`, ~64 VGPRs, 2 KB LDS -> max GPU occupancy!
template <bool IS_FULL, uint32_t KV_MODE>
__global__ __launch_bounds__(128, 4) void k_attn_decode_batch_exact_s1(AttnDecodeBatchLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t b    = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (h >= kNumQHeads || b >= a.batch_size || sp >= a.num_splits) return;

    const BatchSlotDescDev sd  = get_batch_slot(a, b);
    const uint32_t         pos = sd.pos;
    const uint32_t         kvh = h / kGqaRatio;
    const uint32_t         d4  = lane * 4u;
    const uint32_t         lo  = (IS_FULL || pos + 1u <= kSlidingWindow) ? 0u : (pos + 1u - kSlidingWindow);
    const uint32_t         hi  = pos + 1u;

    const uint64_t out_ml_idx  = (static_cast<uint64_t>(b) * kNumQHeads + h) * a.num_splits + sp;
    const uint64_t out_acc_off = out_ml_idx * kHeadDim + d4;

    float2* split_ml  = static_cast<float2*>(a.scratch_ml);
    float*  split_acc = static_cast<float*>(a.scratch_acc);

    const uint32_t n_vis     = hi - lo;
    const uint32_t sp_stride = decode_exact_split_stride(n_vis);
    const uint32_t sp_lo     = lo + sp * sp_stride;
    if (sp_lo >= hi) {
        if (a.num_splits == 1u) {
            if (wave == 0u) {
                const uint64_t out_off = (static_cast<uint64_t>(b) * kNumQHeads + h) * kHeadDim + d4;
                st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            }
        } else if (tid == 0u) {
            split_ml[out_ml_idx] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }
    const uint32_t sp_end = (sp + 1u == a.num_splits) ? hi : min(hi, sp_lo + sp_stride);

    const uint64_t  q_off   = (static_cast<uint64_t>(b) * kNumQHeads + h) * kHeadDim + d4;
    const float     q_sc    = kInvSqrt128 * kLog2E;
    const float4    q_raw0  = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_q) + q_off);
    const float4    q_raw_s = make_float4(q_raw0.x * q_sc, q_raw0.y * q_sc, q_raw0.z * q_sc, q_raw0.w * q_sc);
    float4          q_wht_s = q_raw_s;
    if constexpr (KV_MODE != 0u) {
        if (kv_uses_wht(a.kv_dtype) && a.scratch_qwht != nullptr) {
            const float4 qw0 = *reinterpret_cast<const float4*>(static_cast<const float*>(a.scratch_qwht) + q_off);
            q_wht_s = make_float4(qw0.x * q_sc, qw0.y * q_sc, qw0.z * q_sc, qw0.w * q_sc);
        }
    }
    const uint16_t* rel_row = static_cast<const uint16_t*>(a.scratch_rel) +
                              (static_cast<uint64_t>(b) * kNumQHeads + h) * kRelExtent;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][kHeadDim];

    float  m_acc = -INFINITY;
    float  l_acc = 0.0f;
    float4 a_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t chunk_lo = sp_lo; chunk_lo < sp_end; chunk_lo += 64u) {
        const uint32_t chunk_hi = min(sp_end, chunk_lo + 64u);
        const uint32_t sg_lo    = chunk_lo + wave * 16u;
        const uint32_t sg_hi    = min(chunk_hi, sg_lo + 16u);

        float  m_sg = -INFINITY;
        float  l_sg = 0.0f;
        float4 o_sg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        auto step_bf16_u2 = [&](uint2 ku, uint2 vu, float rel_bias_log2, bool has_rel) {
            const float4 k4 = u2_to_bf4(ku);
            const float4 v4 = u2_to_bf4(vu);
            float score = wave_sum_f32(dot4_f32(q_raw_s, k4));
            if (has_rel) score += rel_bias_log2;
            if (score > m_sg) {
                const float fac = (m_sg == -INFINITY) ? 0.0f : exp2f(m_sg - score);
                l_sg *= fac;
                o_sg.x *= fac; o_sg.y *= fac; o_sg.z *= fac; o_sg.w *= fac;
                m_sg = score;
            }
            const float w = exp2f(score - m_sg);
            l_sg += w;
            o_sg.x = fmaf(w, v4.x, o_sg.x);
            o_sg.y = fmaf(w, v4.y, o_sg.y);
            o_sg.z = fmaf(w, v4.z, o_sg.z);
            o_sg.w = fmaf(w, v4.w, o_sg.w);
        };

        uint32_t j = sg_lo;
        if constexpr (KV_MODE == 0u) {
            if (j < sg_hi) {
                const uint32_t comm_hi = min(sg_hi, pos);
                if (j < comm_hi) {
                    if constexpr (!IS_FULL) {
                        const uint32_t  ring_cap = sd.ring_cap;
                        const uint16_t* kv_k_h   = reinterpret_cast<const uint16_t*>(sd.swa_k_ptr) +
                                                   static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                        const uint16_t* kv_v_h   = reinterpret_cast<const uint16_t*>(sd.swa_v_ptr) +
                                                   static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                        uint32_t slot = j % ring_cap;
                        while (j + 4u <= comm_hi && slot + 4u <= ring_cap) {
                            const uint64_t off0 = static_cast<uint64_t>(slot) * kHeadDim;
                            const uint2 k0u = *reinterpret_cast<const uint2*>(kv_k_h + off0);
                            const uint2 v0u = *reinterpret_cast<const uint2*>(kv_v_h + off0);
                            const uint2 k1u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 128u);
                            const uint2 v1u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 128u);
                            const uint2 k2u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 256u);
                            const uint2 v2u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 256u);
                            const uint2 k3u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 384u);
                            const uint2 v3u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 384u);
                            const uint32_t d0 = pos - j;
                            const bool h0 = (d0      < kRelExtent);
                            const bool h1 = (d0 - 1u < kRelExtent);
                            const bool h2 = (d0 - 2u < kRelExtent);
                            const bool h3 = (d0 - 3u < kRelExtent);
                            const float rb0 = h0 ? (bf16_to_f32(rel_row[d0     ]) * kLog2E) : 0.0f;
                            const float rb1 = h1 ? (bf16_to_f32(rel_row[d0 - 1u]) * kLog2E) : 0.0f;
                            const float rb2 = h2 ? (bf16_to_f32(rel_row[d0 - 2u]) * kLog2E) : 0.0f;
                            const float rb3 = h3 ? (bf16_to_f32(rel_row[d0 - 3u]) * kLog2E) : 0.0f;
                            step_bf16_u2(k0u, v0u, rb0, h0);
                            step_bf16_u2(k1u, v1u, rb1, h1);
                            step_bf16_u2(k2u, v2u, rb2, h2);
                            step_bf16_u2(k3u, v3u, rb3, h3);
                            j    += 4u;
                            slot += 4u;
                            if (slot == ring_cap) slot = 0u;
                        }
                        for (; j < comm_hi; ++j) {
                            const uint64_t off  = static_cast<uint64_t>(slot) * kHeadDim;
                            const uint2    ku   = *reinterpret_cast<const uint2*>(kv_k_h + off);
                            const uint2    vu   = *reinterpret_cast<const uint2*>(kv_v_h + off);
                            const uint32_t dist = pos - j;
                            const bool     hr   = (dist < kRelExtent);
                            const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                            step_bf16_u2(ku, vu, rb, hr);
                            if (++slot == ring_cap) slot = 0u;
                        }
                    } else if (sd.page_tokens == 256u) {
                        const int32_t*  pt     = reinterpret_cast<const int32_t*>(sd.page_table_ptr);
                        const uint16_t* kv_k_p = reinterpret_cast<const uint16_t*>(sd.swa_k_ptr) + d4;
                        const uint16_t* kv_v_p = reinterpret_cast<const uint16_t*>(sd.swa_v_ptr) + d4;
                        while (j < comm_hi) {
                            const uint32_t  pg_i        = j >> 8u;
                            const uint32_t  pg          = static_cast<uint32_t>(pt[pg_i]);
                            const uint32_t  pg_end      = min(comm_hi, (pg_i + 1u) << 8u);
                            const uint64_t  pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                            const uint16_t* pk          = kv_k_p + pg_row_base * kHeadDim;
                            const uint16_t* pv          = kv_v_p + pg_row_base * kHeadDim;
                            uint32_t tok = j & 255u;
                            while (j + 4u <= pg_end) {
                                const uint64_t off0 = static_cast<uint64_t>(tok) * kHeadDim;
                                const uint2 k0u = *reinterpret_cast<const uint2*>(pk + off0);
                                const uint2 v0u = *reinterpret_cast<const uint2*>(pv + off0);
                                const uint2 k1u = *reinterpret_cast<const uint2*>(pk + off0 + 128u);
                                const uint2 v1u = *reinterpret_cast<const uint2*>(pv + off0 + 128u);
                                const uint2 k2u = *reinterpret_cast<const uint2*>(pk + off0 + 256u);
                                const uint2 v2u = *reinterpret_cast<const uint2*>(pv + off0 + 256u);
                                const uint2 k3u = *reinterpret_cast<const uint2*>(pk + off0 + 384u);
                                const uint2 v3u = *reinterpret_cast<const uint2*>(pv + off0 + 384u);
                                const uint32_t d0 = pos - j;
                                const bool h0 = (d0      < kRelExtent);
                                const bool h1 = (d0 - 1u < kRelExtent);
                                const bool h2 = (d0 - 2u < kRelExtent);
                                const bool h3 = (d0 - 3u < kRelExtent);
                                const float rb0 = h0 ? (bf16_to_f32(rel_row[d0     ]) * kLog2E) : 0.0f;
                                const float rb1 = h1 ? (bf16_to_f32(rel_row[d0 - 1u]) * kLog2E) : 0.0f;
                                const float rb2 = h2 ? (bf16_to_f32(rel_row[d0 - 2u]) * kLog2E) : 0.0f;
                                const float rb3 = h3 ? (bf16_to_f32(rel_row[d0 - 3u]) * kLog2E) : 0.0f;
                                step_bf16_u2(k0u, v0u, rb0, h0);
                                step_bf16_u2(k1u, v1u, rb1, h1);
                                step_bf16_u2(k2u, v2u, rb2, h2);
                                step_bf16_u2(k3u, v3u, rb3, h3);
                                j   += 4u;
                                tok += 4u;
                            }
                            for (; j < pg_end; ++j, ++tok) {
                                const uint64_t off  = static_cast<uint64_t>(tok) * kHeadDim;
                                const uint2    ku   = *reinterpret_cast<const uint2*>(pk + off);
                                const uint2    vu   = *reinterpret_cast<const uint2*>(pv + off);
                                const uint32_t dist = pos - j;
                                const bool     hr   = (dist < kRelExtent);
                                const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                                step_bf16_u2(ku, vu, rb, hr);
                            }
                        }
                    }
                }
                for (; j < sg_hi; ++j) {
                    if (j == pos) {
                        const uint64_t off  = (static_cast<uint64_t>(b) * kNumKVHeads + kvh) * kHeadDim + d4;
                        const uint2    ku   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.scratch_k_proc) + off);
                        const uint2    vu   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.scratch_v_proc) + off);
                        const float    rb   = bf16_to_f32(rel_row[0u]) * kLog2E;
                        step_bf16_u2(ku, vu, rb, true);
                    } else if constexpr (IS_FULL) {
                        const uint64_t row  = kv_row_index(j, kvh, true, kNumKVHeads,
                                                           sd.ring_cap, sd.page_tokens,
                                                           reinterpret_cast<const int32_t*>(sd.page_table_ptr));
                        const uint2    ku   = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(sd.swa_k_ptr) + row * kHeadDim + d4);
                        const uint2    vu   = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(sd.swa_v_ptr) + row * kHeadDim + d4);
                        const uint32_t dist = pos - j;
                        const bool     hr   = (dist < kRelExtent);
                        const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                        step_bf16_u2(ku, vu, rb, hr);
                    }
                }
            }
        } else {
            if (j < sg_hi) {
                const uint32_t comm_hi = min(sg_hi, pos);
                const bool     has_hot = (sd.hot_ptr != 0ULL);
                const uint32_t cold_lo = has_hot ? max(j, 4u) : j;
                const uint32_t cold_hi = has_hot ? ((pos > 48u) ? min(comm_hi, pos - 48u) : 0u) : comm_hi;
                const uint32_t pre_hi  = min(comm_hi, cold_lo);

                for (; j < pre_hi; ++j) {
                    float4 k4, v4;
                    bool   use_wht = false;
                    load_committed_kv(j, kvh, lane, pos,
                                      IS_FULL, has_hot, a.kv_dtype,
                                      kNumKVHeads, kHeadDim, sd.ring_cap, sd.page_tokens,
                                      reinterpret_cast<const uint16_t*>(sd.swa_k_ptr),
                                      reinterpret_cast<const uint16_t*>(sd.swa_v_ptr),
                                      reinterpret_cast<const __half*>(sd.scales_k_ptr),
                                      reinterpret_cast<const __half*>(sd.scales_v_ptr),
                                      reinterpret_cast<const uint16_t*>(sd.hot_ptr),
                                      reinterpret_cast<const int32_t*>(sd.page_table_ptr),
                                      k4, v4, use_wht);
                    const uint32_t dist = pos - j;
                    const bool     hr   = (dist < kRelExtent);
                    const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                    decode_step_f4(use_wht ? q_wht_s : q_raw_s, k4, v4, rb, hr, m_sg, l_sg, o_sg);
                }

                if (j < cold_hi) {
                    const float4 q_cold = (KV_MODE == 1u || kv_uses_wht(a.kv_dtype)) ? q_wht_s : q_raw_s;
                    decode_cold_quant_range<IS_FULL, (KV_MODE == 1u)>(
                        j, cold_hi, pos, kvh, lane, sd.ring_cap, sd.page_tokens, a.kv_dtype,
                        reinterpret_cast<const void*>(sd.swa_k_ptr),
                        reinterpret_cast<const void*>(sd.swa_v_ptr),
                        reinterpret_cast<const __half*>(sd.scales_k_ptr),
                        reinterpret_cast<const __half*>(sd.scales_v_ptr),
                        reinterpret_cast<const int32_t*>(sd.page_table_ptr),
                        q_cold, rel_row, m_sg, l_sg, o_sg);
                }

                for (; j < sg_hi; ++j) {
                    float4 k4, v4;
                    bool   use_wht = false;
                    if (j == pos) {
                        const uint64_t off = (static_cast<uint64_t>(b) * kNumKVHeads + kvh) * kHeadDim + d4;
                        k4 = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_k_proc) + off);
                        v4 = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_v_proc) + off);
                        use_wht = false;
                    } else {
                        load_committed_kv(j, kvh, lane, pos,
                                          IS_FULL, has_hot, a.kv_dtype,
                                          kNumKVHeads, kHeadDim, sd.ring_cap, sd.page_tokens,
                                          reinterpret_cast<const uint16_t*>(sd.swa_k_ptr),
                                          reinterpret_cast<const uint16_t*>(sd.swa_v_ptr),
                                          reinterpret_cast<const __half*>(sd.scales_k_ptr),
                                          reinterpret_cast<const __half*>(sd.scales_v_ptr),
                                          reinterpret_cast<const uint16_t*>(sd.hot_ptr),
                                          reinterpret_cast<const int32_t*>(sd.page_table_ptr),
                                          k4, v4, use_wht);
                    }
                    const uint32_t dist = pos - j;
                    const bool     hr   = (dist < kRelExtent);
                    const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                    decode_step_f4(use_wht ? q_wht_s : q_raw_s, k4, v4, rb, hr, m_sg, l_sg, o_sg);
                }
            }
        }

        if (lane == 0u) {
            s_m[wave] = m_sg;
            s_l[wave] = l_sg;
        }
        *reinterpret_cast<float4*>(&s_acc[wave][d4]) = o_sg;
        __syncthreads();

        if (wave == 0u) {
            float  mc = -INFINITY;
            float  lc = 0.0f;
            float4 ac = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const float ls = s_l[s];
                if (ls <= 0.0f) continue;
                const float  ms  = s_m[s];
                const float4 as4 = *reinterpret_cast<const float4*>(&s_acc[s][d4]);
                if (lc <= 0.0f) {
                    mc = ms;
                    lc = ls;
                    ac = as4;
                } else {
                    const float mn = fmaxf(mc, ms);
                    const float fa = exp2f(mc - mn);
                    const float fb = exp2f(ms - mn);
                    lc   = lc * fa + ls * fb;
                    ac.x = ac.x * fa + as4.x * fb;
                    ac.y = ac.y * fa + as4.y * fb;
                    ac.z = ac.z * fa + as4.z * fb;
                    ac.w = ac.w * fa + as4.w * fb;
                    mc   = mn;
                }
            }
            if (lc > 0.0f) {
                if (l_acc <= 0.0f) {
                    m_acc = mc;
                    l_acc = lc;
                    a_acc = ac;
                } else {
                    const float mn = fmaxf(m_acc, mc);
                    const float fa = exp2f(m_acc - mn);
                    const float fb = exp2f(mc - mn);
                    l_acc   = l_acc * fa + lc * fb;
                    a_acc.x = a_acc.x * fa + ac.x * fb;
                    a_acc.y = a_acc.y * fa + ac.y * fb;
                    a_acc.z = a_acc.z * fa + ac.z * fb;
                    a_acc.w = a_acc.w * fa + ac.w * fb;
                    m_acc   = mn;
                }
            }
        }
        __syncthreads();
    }

    if (wave == 0u) {
        if (a.num_splits == 1u) {
            const float sink_s = bf16_to_f32(static_cast<const uint16_t*>(a.sink)[static_cast<uint64_t>(b) * kNumQHeads + h]) * kLog2E;
            float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (l_acc > 0.0f) {
                const float m_fin = fmaxf(m_acc, sink_s);
                const float s_kv  = exp2f(m_acc - m_fin);
                const float s_snk = exp2f(sink_s - m_fin);
                const float denom = l_acc * s_kv + s_snk;
                const float inv   = s_kv / denom;
                o4 = make_float4(a_acc.x * inv, a_acc.y * inv, a_acc.z * inv, a_acc.w * inv);
            }
            const uint64_t out_off = (static_cast<uint64_t>(b) * kNumQHeads + h) * kHeadDim + d4;
            const float4   g4      = ld_bf4_u2(static_cast<const uint16_t*>(a.gate) + out_off);
            const float4   gated   = make_float4(o4.x * sigmoid_f32(g4.x), o4.y * sigmoid_f32(g4.y),
                                                 o4.z * sigmoid_f32(g4.z), o4.w * sigmoid_f32(g4.w));
            st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, gated);
        } else {
            if (lane == 0u) split_ml[out_ml_idx] = make_float2(m_acc, l_acc);
            *reinterpret_cast<float4*>(split_acc + out_acc_off) = a_acc;
        }
    }
}

// Grid: (Hk=8 * ceil(R_s / RB), num_splits, B), Block: (128, 1, 1)
// Shares each slot's KV cache reads across `RB` verify rows + `G = 3` heads in-WG AND across `r_tiles` in L2
// (zero divisions, <=128 VGPRs, 4 WGs/CU), while remaining 100.000% 0-bit-diff vs `B * R_s` sequential R=1 calls!
template <bool IS_FULL, uint32_t KV_MODE, uint32_t RB, uint32_t MIN_WG>
__global__ __launch_bounds__(128, MIN_WG) void k_attn_decode_batch_exact_s1_shared(AttnDecodeBatchLaunchArgs a) {
    const uint32_t kvh    = blockIdx.x & 7u;
    const uint32_t r_base = (blockIdx.x >> 3u) * RB;
    const uint32_t sp     = blockIdx.y;
    const uint32_t b      = blockIdx.z;
    const uint32_t R_s    = (a.rows_per_slot > 0u) ? a.rows_per_slot : 1u;
    if (kvh >= kNumKVHeads || sp >= a.num_splits || b >= a.batch_size || r_base >= R_s) return;

    const BatchSlotDescDev sd    = get_batch_slot(a, b);
    const uint32_t         r_cnt = min(RB, R_s - r_base);

    SharedSlotView sv{};
    sv.kv_cache_k     = reinterpret_cast<const void*>(sd.swa_k_ptr);
    sv.kv_cache_v     = reinterpret_cast<const void*>(sd.swa_v_ptr);
    sv.kv_scales_k    = reinterpret_cast<const __half*>(sd.scales_k_ptr);
    sv.kv_scales_v    = reinterpret_cast<const __half*>(sd.scales_v_ptr);
    sv.kv_hot_bf16    = reinterpret_cast<const uint16_t*>(sd.hot_ptr);
    sv.page_table     = reinterpret_cast<const int32_t*>(sd.page_table_ptr);
    sv.scratch_q      = static_cast<const uint16_t*>(a.scratch_q);
    sv.scratch_qwht   = static_cast<const float*>(a.scratch_qwht);
    sv.scratch_k_proc = static_cast<const uint16_t*>(a.scratch_k_proc);
    sv.scratch_v_proc = static_cast<const uint16_t*>(a.scratch_v_proc);
    sv.scratch_rel    = static_cast<const uint16_t*>(a.scratch_rel);
    sv.sink           = static_cast<const uint16_t*>(a.sink);
    sv.gate           = static_cast<const uint16_t*>(a.gate);
    sv.out_gated      = static_cast<uint16_t*>(a.out_gated);
    sv.scratch_ml     = static_cast<float2*>(a.scratch_ml);
    sv.scratch_acc    = static_cast<float*>(a.scratch_acc);
    sv.ring_cap       = sd.ring_cap;
    sv.page_tokens    = sd.page_tokens;
    sv.kv_dtype       = a.kv_dtype;
    sv.num_splits     = a.num_splits;
    sv.has_hot        = (sd.hot_ptr != 0ULL);

    decode_exact_shared_core<IS_FULL, KV_MODE, RB>(sv, kvh, sp, sd.pos, b * R_s, r_base, r_cnt);
}

// Grid: (H=24, R_s, B), Block: (32, 1, 1)
__global__ void k_attn_decode_batch_combine(AttnDecodeBatchLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t b    = blockIdx.z;
    const uint32_t lane = threadIdx.x;
    const uint32_t R_s  = (a.rows_per_slot > 0u) ? a.rows_per_slot : 1u;
    if (h >= kNumQHeads || r >= R_s || b >= a.batch_size) return;

    const BatchSlotDescDev sd        = get_batch_slot(a, b);
    const uint32_t         pos       = sd.pos + r;
    const uint32_t         row_idx   = b * R_s + r;
    const uint32_t         lo        = (a.is_full_visit || pos + 1u <= kSlidingWindow) ? 0u : (pos + 1u - kSlidingWindow);
    const uint32_t         n_vis     = pos - lo + 1u;
    const uint32_t         sp_stride = decode_exact_split_stride(n_vis);
    const uint32_t         num_sp    = min(a.num_splits, (n_vis + sp_stride - 1u) / sp_stride);

    const float2*  split_ml  = static_cast<const float2*>(a.scratch_ml);
    const float*   split_acc = static_cast<const float*>(a.scratch_acc);
    const uint64_t base_ml   = (static_cast<uint64_t>(row_idx) * kNumQHeads + h) * a.num_splits;
    const uint32_t d4        = lane * 4u;

    float  m_tot = -INFINITY;
    float  l_tot = 0.0f;
    float4 a_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (num_sp == 1u) {
        const float2 ml = split_ml[base_ml];
        if (ml.y > 0.0f) {
            m_tot = ml.x;
            l_tot = ml.y;
            a_tot = *reinterpret_cast<const float4*>(split_acc + base_ml * kHeadDim + d4);
        }
    } else {
        for (uint32_t sp = 0u; sp < num_sp; ++sp) {
            const float2 ml = split_ml[base_ml + sp];
            if (ml.y <= 0.0f) continue;
            const float4 as4 = *reinterpret_cast<const float4*>(split_acc + (base_ml + sp) * kHeadDim + d4);
            if (l_tot <= 0.0f) {
                m_tot = ml.x;
                l_tot = ml.y;
                a_tot = as4;
            } else {
                const float mn = fmaxf(m_tot, ml.x);
                const float fa = exp2f(m_tot - mn);
                const float fb = exp2f(ml.x - mn);
                l_tot   = l_tot * fa + ml.y * fb;
                a_tot.x = a_tot.x * fa + as4.x * fb;
                a_tot.y = a_tot.y * fa + as4.y * fb;
                a_tot.z = a_tot.z * fa + as4.z * fb;
                a_tot.w = a_tot.w * fa + as4.w * fb;
                m_tot   = mn;
            }
        }
    }

    const float sink_s = bf16_to_f32(static_cast<const uint16_t*>(a.sink)[static_cast<uint64_t>(row_idx) * kNumQHeads + h]) * kLog2E;
    float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (l_tot > 0.0f) {
        const float m_fin = fmaxf(m_tot, sink_s);
        const float s_kv  = exp2f(m_tot - m_fin);
        const float s_snk = exp2f(sink_s - m_fin);
        const float denom = l_tot * s_kv + s_snk;
        const float inv   = s_kv / denom;
        o4 = make_float4(a_tot.x * inv, a_tot.y * inv, a_tot.z * inv, a_tot.w * inv);
    }

    const uint64_t out_off = (static_cast<uint64_t>(row_idx) * kNumQHeads + h) * kHeadDim + d4;
    const float4   g4      = ld_bf4_u2(static_cast<const uint16_t*>(a.gate) + out_off);
    const float4   gated   = make_float4(o4.x * sigmoid_f32(g4.x), o4.y * sigmoid_f32(g4.y),
                                         o4.z * sigmoid_f32(g4.z), o4.w * sigmoid_f32(g4.w));
    st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, gated);
}

} // namespace

void hip_launch_attn_decode_fused(void* hip_stream, const AttnDecodeLaunchArgs& a) {
    if (a.num_rows == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    // 1. 4-wave overlapped Prologue: Wave 1 CONV_PRE/WHT(K)/quant || Wave 0 Q/R/WHT(Q) -> 4-wave BIAS_PRE
    hipLaunchKernelGGL(k_attn_decode_prologue,
                       dim3(kNumQHeads, a.num_rows, 1u), dim3(128u, 1u, 1u), 0, st, a);

    // 2. Attention Split-K stage (multi-row + GQA-3 KV-sharing with 100% 0-bit-diff rows_exact!)
    if (a.exact_rows) {
        auto launch_exact = [&](auto full_tag, auto kv_tag) {
            constexpr bool     IS_FULL = decltype(full_tag)::value;
            constexpr uint32_t KV_MODE = decltype(kv_tag)::value;
            // Fast 24-WG x R `k_attn_decode_exact_s1` (75v BF16 / 118v WHT-Q4, 2 KB LDS, 4-key unroll)
            // beats RB=2 shared core on c=1 decode, DFlash2 verify (128..16K), AND 32K WHT-Q4 (+10-18%)!
            const dim3 grid(kNumQHeads, a.num_splits, a.num_rows);
            const dim3 block(128u, 1u, 1u);
            hipLaunchKernelGGL((k_attn_decode_exact_s1<IS_FULL, KV_MODE>), grid, block, 0, st, a);
        };

        if (a.kv_dtype == 0u) {
            if (a.is_full_visit) launch_exact(std::true_type{},  std::integral_constant<uint32_t, 0u>{});
            else                 launch_exact(std::false_type{}, std::integral_constant<uint32_t, 0u>{});
        } else if (a.kv_dtype == 3u) {
            if (a.is_full_visit) launch_exact(std::true_type{},  std::integral_constant<uint32_t, 1u>{});
            else                 launch_exact(std::false_type{}, std::integral_constant<uint32_t, 1u>{});
        } else {
            if (a.is_full_visit) launch_exact(std::true_type{},  std::integral_constant<uint32_t, 2u>{});
            else                 launch_exact(std::false_type{}, std::integral_constant<uint32_t, 2u>{});
        }

        if (a.num_splits == 1u) {
            return; // Single-split exact_s1 fused sink + sigmoid(gate) + out_gated directly!
        }
    } else {
        hipLaunchKernelGGL(k_attn_decode_gqa_splitk,
                           dim3(kNumKVHeads, a.num_splits, 1u), dim3(128u, 1u, 1u), 0, st, a);
    }

    // 3. Ascending split combine + per-query sink + fused sigmoid output gate
    hipLaunchKernelGGL(k_attn_decode_combine,
                       dim3(kNumQHeads, a.num_rows, 1u), dim3(32u, 1u, 1u), 0, st, a);
}

void hip_launch_attn_decode_batch(void* hip_stream, const AttnDecodeBatchLaunchArgs& a) {
    if (a.batch_size == 0u || a.batch_size > 16u) return;
    const uint32_t R_s = (a.rows_per_slot > 0u) ? a.rows_per_slot : 1u;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    // 1. 4-wave Batched Multi-Row Prologue across all B slots x R_s rows in ONE launch!
    hipLaunchKernelGGL(k_attn_decode_batch_prologue,
                       dim3(kNumQHeads, R_s, a.batch_size), dim3(128u, 1u, 1u), 0, st, a);

    // 2. Batched KV-Sharing Exact Split-K Stage 1 (shares KV across RB rows + G=3 heads, 0-bit-diff!)
    auto launch_batch = [&](auto full_tag, auto kv_tag) {
        constexpr bool     IS_FULL = decltype(full_tag)::value;
        constexpr uint32_t KV_MODE = decltype(kv_tag)::value;
        const dim3 block(128u, 1u, 1u);
        if (R_s == 1u) {
            // Fast 24-WG/slot 4-key-unrolled batch decode (`R_s == 1`): saturates all 64 CUs even at B=4 ctx=128!
            const dim3 grid(kNumQHeads, a.num_splits, a.batch_size);
            hipLaunchKernelGGL((k_attn_decode_batch_exact_s1<IS_FULL, KV_MODE>), grid, block, 0, st, a);
        } else {
            const uint32_t r_tiles = (R_s + 1u) >> 1u;
            const dim3 grid(kNumKVHeads * r_tiles, a.num_splits, a.batch_size);
            hipLaunchKernelGGL((k_attn_decode_batch_exact_s1_shared<IS_FULL, KV_MODE, 2u, 6u>), grid, block, 0, st, a);
        }
    };

    if (a.kv_dtype == 0u) {
        if (a.is_full_visit) launch_batch(std::true_type{},  std::integral_constant<uint32_t, 0u>{});
        else                 launch_batch(std::false_type{}, std::integral_constant<uint32_t, 0u>{});
    } else if (a.kv_dtype == 3u) {
        if (a.is_full_visit) launch_batch(std::true_type{},  std::integral_constant<uint32_t, 1u>{});
        else                 launch_batch(std::false_type{}, std::integral_constant<uint32_t, 1u>{});
    } else {
        if (a.is_full_visit) launch_batch(std::true_type{},  std::integral_constant<uint32_t, 2u>{});
        else                 launch_batch(std::false_type{}, std::integral_constant<uint32_t, 2u>{});
    }

    if (a.num_splits == 1u) {
        return; // Single-split fast path fused sink + sigmoid(gate) directly!
    }

    // 3. Batched Multi-Row Ascending Combine (`grid = (H=24, R_s, B)`)
    hipLaunchKernelGGL(k_attn_decode_batch_combine,
                       dim3(kNumQHeads, R_s, a.batch_size), dim3(32u, 1u, 1u), 0, st, a);
}

} // namespace magneto::k_attn
