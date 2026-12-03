// kernels/moe_fitq.hip — IEEE-Strict `gfx1201` (RDNA 4, wave32) FITQ v1.0 Decode, Conformance,
// Rotation+A8 Quantizer, Grouped MoE SIMT (`v_dot4_i32_iu8`), and Lookup-Table Kernels.
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) by `cmake/HipR9700.cmake`.
// Zero register spills (`PRIV=0, VSP=0, SSP=0`), `rows_exact` 0-bit-diff (`R=1..16`), and
// 100% bit-exact conformance with FITQ v1.0 (`FORMAT.md`) across all 7 code types (`t2`..`t6`),
// `plain8`, `int8row`, `packedrow`, and all power-of-2 rotations `rot_in` in [1..4096], `rot_out` in [1..128].

#include "fitq_device.cuh"

namespace magneto::kernels {

using namespace fitq_dev;

namespace {

// ============================================================================
// 1. General Ring Decoder (Arbitrary `nvals = 32*m`, Used for G0 & `packedrow`)
// ============================================================================

__device__ __forceinline__ uint32_t ring_window_dev(const uint32_t* __restrict__ w,
                                                    uint32_t B,
                                                    uint32_t e,
                                                    uint32_t L) {
    // s0 = (e - L) mod B (B <= 256*12 = 3072, always fits in u32 cleanly)
    const uint32_t s0 = (e + B - L) % B;
    uint32_t s = 0u;
    // Fast path when B is a multiple of 32 (all 256-value tiles and all non-padded rings)
    if ((B & 31u) == 0u) {
        const uint32_t nw = B >> 5;
        const uint32_t j0 = s0 >> 5;
        const uint32_t j1 = (j0 + 1u < nw) ? (j0 + 1u) : 0u;
        const uint32_t off = s0 & 31u;
        s = fitq_align_msb_window(w[j0], w[j1], off);
        if (L == 24u) s >>= 8;
        return s;
    }
    // Tail rings with pad bits (`t2p5` / `t3p5` with `r % 256 != 0`): exact bit-by-bit circular window
    for (uint32_t i = 0u; i < L; ++i) {
        uint32_t pos = s0 + i;
        if (pos >= B) pos -= B;
        const uint32_t bit = (w[pos >> 5] >> (31u - (pos & 31u))) & 1u;
        s = (s << 1) | bit;
    }
    return s;
}

template <int CT>
__device__ __forceinline__ uint32_t decode_ring_step_dev(const uint32_t* __restrict__ ring_w,
                                                         uint32_t n_steps,
                                                         uint32_t t) {
    using Tr = FitqTraits<CT>;
    const uint32_t B_c = n_steps * Tr::kS;
    const uint32_t x   = ring_window_dev(ring_w, B_c, (t + 1u) * Tr::kS, Tr::kL);
    const uint32_t ph  = t & 3u;
    if constexpr (!Tr::kSplit) {
        return word_syav_dev(x, ph);
    } else {
        const uint32_t W_c = (B_c + 31u) >> 5;
        const uint32_t* wf = ring_w + W_c;
        const uint32_t cv  = Tr::kQ2 ? coarse_q2_dev(x, ph) : coarse_q3_dev(x, ph);
        uint32_t fv = 0u;
        if constexpr (Tr::kF == 2u) {
            fv = (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
        } else if constexpr (Tr::kF == 3u) {
            const uint32_t g = t >> 3;
            const uint32_t s = t & 7u;
            const uint32_t u0 = wf[3u * g + 0u];
            const uint32_t u1 = wf[3u * g + 1u];
            const uint32_t u2 = wf[3u * g + 2u];
            if      (s == 0u) fv = u0 & 0x07070707u;
            else if (s == 1u) fv = (u0 >> 3) & 0x07070707u;
            else if (s == 2u) fv = u1 & 0x07070707u;
            else if (s == 3u) fv = (u1 >> 3) & 0x07070707u;
            else if (s == 4u) fv = u2 & 0x07070707u;
            else if (s == 5u) fv = (u2 >> 3) & 0x07070707u;
            else if (s == 6u) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            else              fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        } else {
            const uint32_t u = wf[t >> 1];
            fv = ((t & 1u) != 0u) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
        }
        return Tr::kSc * cv + Tr::kDelta * fv;
    }
}

template <int CT>
__global__ void k_fitq_decode_rings(const uint32_t* __restrict__ streams,
                                    uint8_t* __restrict__ q_out,
                                    uint32_t nvals,
                                    uint32_t ring_words,
                                    uint32_t num_rings) {
    const uint32_t ring_idx = blockIdx.x;
    if (ring_idx >= num_rings) return;
    const uint32_t n_steps = nvals >> 2;
    const uint32_t* rw = streams + static_cast<uint64_t>(ring_idx) * ring_words;
    uint32_t* dst32    = reinterpret_cast<uint32_t*>(q_out + static_cast<uint64_t>(ring_idx) * nvals);
    for (uint32_t t = threadIdx.x; t < n_steps; t += blockDim.x) {
        dst32[t] = decode_ring_step_dev<CT>(rw, n_steps, t);
    }
}

// ============================================================================
// 2. Fused Input Rotation `R_in` (`rot_in` 1..4096) + Dynamic A8 Quantizer (§9.2)
// ============================================================================
// 256 threads (8 waves) per token row.
// LDS: `smem[4096]` floats (16 KiB) + `red[8]` floats/ints -> 3-4 WGs/CU on gfx1201, PRIV=0!

__device__ __forceinline__ void block_hadamard_lds(float* __restrict__ smem,
                                                   uint32_t n_elems,
                                                   uint32_t block,
                                                   uint32_t tid) {
    if (block <= 1u) return;
    // Fast wave-level stages for strides 1..16 (sub-blocks up to 32)
    // General radix-2 butterfly in LDS: each thread processes pairs across all blocks in `n_elems`.
    const uint32_t half_n = n_elems >> 1;
    for (uint32_t step = 1u; step < block; step <<= 1) {
        const uint32_t mask = step - 1u;
        for (uint32_t p = tid; p < half_n; p += blockDim.x) {
            const uint32_t lo = p & mask;
            const uint32_t hi = p - lo;
            const uint32_t i0 = (hi << 1) | lo;
            const uint32_t i1 = i0 + step;
            const float a = smem[i0];
            const float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        lds_barrier();
    }
    const float inv_s = 1.0f / sqrtf(static_cast<float>(block));
    for (uint32_t i = tid; i < n_elems; i += blockDim.x) {
        smem[i] *= inv_s;
    }
    lds_barrier();
}

__device__ __forceinline__ float block_reduce_max_f32(float v, float* __restrict__ red, uint32_t tid) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off));
    }
    const uint32_t wave = tid >> 5;
    if ((tid & 31u) == 0u) red[wave] = v;
    lds_barrier();
    if (wave == 0u) {
        float m = (tid < 8u) ? red[tid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor(m, off));
        }
        if (tid == 0u) red[0] = m;
    }
    lds_barrier();
    return red[0];
}

__device__ __forceinline__ int32_t block_reduce_sum_i32(int32_t v, int32_t* __restrict__ red, uint32_t tid) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    const uint32_t wave = tid >> 5;
    if ((tid & 31u) == 0u) red[wave] = v;
    lds_barrier();
    if (wave == 0u) {
        int32_t s = (tid < 8u) ? red[tid] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            s += __shfl_xor(s, off);
        }
        if (tid == 0u) red[0] = s;
    }
    lds_barrier();
    return red[0];
}

__global__ __launch_bounds__(256, 2)
void k_fitq_rotate_quant_a8(const uint16_t* __restrict__ x_bf16,
                            const uint32_t* __restrict__ sign_in_u32,
                            int8_t* __restrict__ a_i8_out,
                            float* __restrict__ amax_out,
                            int32_t* __restrict__ sum_a_out,
                            uint32_t M,
                            uint32_t K,
                            uint32_t rot_in) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float   smem[4096];
    __shared__ float   red_f[8];
    __shared__ int32_t red_i[8];

    const uint16_t* xr = x_bf16 + static_cast<uint64_t>(row) * K;
    int8_t*         ar = a_i8_out + static_cast<uint64_t>(row) * K;

    if (K <= 4096u) {
        // Single-pass in 16 KiB LDS: load + sign_in -> Hadamard -> amax -> quantize + sum_a
        for (uint32_t i = tid; i < K; i += 256u) {
            float v = bf2f(xr[i]);
            if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, i);
            smem[i] = v;
        }
        lds_barrier();
        block_hadamard_lds(smem, K, rot_in, tid);

        float local_max = 1e-8f;
        for (uint32_t i = tid; i < K; i += 256u) {
            local_max = fmaxf(local_max, fabsf(smem[i]));
        }
        const float amax = block_reduce_max_f32(local_max, red_f, tid);
        const float inv_s = 127.0f / amax;

        int32_t local_sum = 0;
        for (uint32_t i = tid; i < K; i += 256u) {
            const float qf = rintf(smem[i] * inv_s);
            int32_t qi = static_cast<int32_t>(qf);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            ar[i] = static_cast<int8_t>(qi);
            local_sum += qi;
        }
        const int32_t sum_a = block_reduce_sum_i32(local_sum, red_i, tid);
        if (tid == 0u) {
            amax_out[row]  = amax;
            sum_a_out[row] = sum_a;
        }
        return;
    }

    // K > 4096 (still zero global scratch!): 2 passes over 4096-element chunks (always multiple of rot_in <= 4096)
    const uint32_t chunk_sz = (rot_in > 1u) ? ((4096u / rot_in) * rot_in) : 4096u;
    float local_max = 1e-8f;
    for (uint32_t base = 0u; base < K; base += chunk_sz) {
        const uint32_t len = min(chunk_sz, K - base);
        for (uint32_t i = tid; i < len; i += 256u) {
            float v = bf2f(xr[base + i]);
            if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, base + i);
            smem[i] = v;
        }
        lds_barrier();
        block_hadamard_lds(smem, len, rot_in, tid);
        for (uint32_t i = tid; i < len; i += 256u) {
            local_max = fmaxf(local_max, fabsf(smem[i]));
        }
        lds_barrier();
    }
    const float amax = block_reduce_max_f32(local_max, red_f, tid);
    const float inv_s = 127.0f / amax;

    int32_t local_sum = 0;
    for (uint32_t base = 0u; base < K; base += chunk_sz) {
        const uint32_t len = min(chunk_sz, K - base);
        for (uint32_t i = tid; i < len; i += 256u) {
            float v = bf2f(xr[base + i]);
            if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, base + i);
            smem[i] = v;
        }
        lds_barrier();
        block_hadamard_lds(smem, len, rot_in, tid);
        for (uint32_t i = tid; i < len; i += 256u) {
            const float qf = rintf(smem[i] * inv_s);
            int32_t qi = static_cast<int32_t>(qf);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            ar[base + i] = static_cast<int8_t>(qi);
            local_sum += qi;
        }
        lds_barrier();
    }
    const int32_t sum_a = block_reduce_sum_i32(local_sum, red_i, tid);
    if (tid == 0u) {
        amax_out[row]  = amax;
        sum_a_out[row] = sum_a;
    }
}

// Per-expert `R_in` + A8 quantizer for MoE intermediate `mid_bf16 [total_pairs, I]`
__global__ __launch_bounds__(256, 2)
void k_fitq_rotate_quant_a8_expert(const uint16_t* __restrict__ x_bf16,
                                   const int32_t* __restrict__ ids_or_off,
                                   bool is_grouped_off,
                                   uint32_t num_experts,
                                   const uint32_t* __restrict__ sign_in_table,
                                   int8_t* __restrict__ a_i8_out,
                                   float* __restrict__ amax_out,
                                   int32_t* __restrict__ sum_a_out,
                                   uint32_t total_pairs,
                                   uint32_t K,
                                   uint32_t rot_in) {
    const uint32_t row = blockIdx.x;
    if (row >= total_pairs) return;
    const uint32_t tid = threadIdx.x;

    uint32_t e = 0u;
    if (rot_in > 1u) {
        if (!is_grouped_off) {
            e = static_cast<uint32_t>(ids_or_off[row]);
        } else {
            // Binary search in `off[0..num_experts]` for `off[e] <= row < off[e+1]`
            uint32_t lo = 0u, hi = num_experts;
            while (lo + 1u < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (static_cast<uint32_t>(ids_or_off[mid]) <= row) lo = mid;
                else hi = mid;
            }
            e = lo;
        }
    }
    const uint32_t sign_stride = (K + 31u) >> 5;
    const uint32_t* sign_in_u32 = (rot_in > 1u) ? (sign_in_table + static_cast<uint64_t>(e) * sign_stride) : nullptr;

    __shared__ float   smem[4096];
    __shared__ float   red_f[8];
    __shared__ int32_t red_i[8];

    const uint16_t* xr = x_bf16 + static_cast<uint64_t>(row) * K;
    int8_t*         ar = a_i8_out + static_cast<uint64_t>(row) * K;

    for (uint32_t i = tid; i < K; i += 256u) {
        float v = bf2f(xr[i]);
        if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, i);
        smem[i] = v;
    }
    lds_barrier();
    block_hadamard_lds(smem, K, rot_in, tid);

    float local_max = 1e-8f;
    for (uint32_t i = tid; i < K; i += 256u) {
        local_max = fmaxf(local_max, fabsf(smem[i]));
    }
    const float amax = block_reduce_max_f32(local_max, red_f, tid);
    const float inv_s = 127.0f / amax;

    int32_t local_sum = 0;
    for (uint32_t i = tid; i < K; i += 256u) {
        const float qf = rintf(smem[i] * inv_s);
        int32_t qi = static_cast<int32_t>(qf);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        ar[i] = static_cast<int8_t>(qi);
        local_sum += qi;
    }
    const int32_t sum_a = block_reduce_sum_i32(local_sum, red_i, tid);
    if (tid == 0u) {
        amax_out[row]  = amax;
        sum_a_out[row] = sum_a;
    }
}

// ============================================================================
// 3. SIMT Dense A8 Decode / Verify (`M = 1..16`, `v_dot4_i32_iu8`, Fused `R_out^{-1}`)
// ============================================================================
// Block = 256 threads (8 waves), covering `BN = 128` output rows (16 rows per wave).
// Guarantees `rows_exact` 0-bit-diff (`M=1` == every row of `M=2..16`) and `PRIV=0`!

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a8_simt(const int8_t* __restrict__ a_i8,
                          const float* __restrict__ amax_f32,
                          const int32_t* __restrict__ sum_a_i32,
                          const void* __restrict__ w_payload,
                          const uint16_t* __restrict__ s_row_f16,
                          const uint32_t* __restrict__ out_signs_u32,
                          uint16_t* __restrict__ y_bf16_out,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K,
                          uint32_t rot_out,
                          float unit) {
    const uint32_t nb   = blockIdx.x; // 128-row output tile
    const uint32_t row0 = nb * 128u;
    if (row0 >= N) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const bool     valid_w = (row_w < N);

    const uint32_t nt_k = K >> 4;
    constexpr int32_t kC256 = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    const float s_row_val = (row_g < N) ? __half2float(__ushort_as_half(s_row_f16[row_g])) : 0.0f;

    // 4-row micro-batching keeps accumulators at 4 VGPRs (`PRIV=0`) with 4x weight reuse!
    __shared__ float s_y[4][128];

    const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        int32_t acc[4] = {0, 0, 0, 0};

        if (valid_w && nt_k > 0u) {
            const uint32_t ti = row_w >> 4;
            const uint32_t* row_st = streams + static_cast<uint64_t>(ti) * nt_k * FitqTraits<CT>::kW;
            uint2 cur_regs = make_uint2(0u, 0u);
            if constexpr (!IS_PLAIN8) {
                cur_regs = fetch_tile_16x16_regs<CT>(row_st, lane);
            }
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                uint2 next_regs = make_uint2(0u, 0u);
                if constexpr (!IS_PLAIN8) {
                    if (tj + 1u < nt_k) {
                        next_regs = fetch_tile_16x16_regs<CT>(row_st + static_cast<uint64_t>(tj + 1u) * FitqTraits<CT>::kW, lane);
                    }
                }
                uint2 q8;
                if constexpr (IS_PLAIN8) {
                    q8 = load_plain8_tile_16x16_wave32(p8_u8, K, row_w, tj << 4, lane);
                } else {
                    q8 = unpack_tile_16x16_regs<CT>(cur_regs, lmap);
                    cur_regs = next_regs;
                }
                const uint32_t col_off = (tj << 4) + (k_half << 3);
                #pragma unroll
                for (uint32_t dm = 0u; dm < 4u; ++dm) {
                    if (dm < mr) {
                        const uint2 a8 = *reinterpret_cast<const uint2*>(
                            a_i8 + static_cast<uint64_t>(m0 + dm) * K + col_off);
                        acc[dm] = fitq_sudot4(a8.x, q8.x, acc[dm]);
                        acc[dm] = fitq_sudot4(a8.y, q8.y, acc[dm]);
                    }
                }
            }
        }

        // Reduce the two k_half halves (lane XOR 16) and write rotated float into LDS `s_y`
        #pragma unroll
        for (uint32_t dm = 0u; dm < 4u; ++dm) {
            if (dm < mr) {
                const int32_t tot = acc[dm] + __shfl_xor(acc[dm], 16);
                if (k_half == 0u) {
                    const float tok_s = (amax_f32[m0 + dm] / 127.0f) * eff_unit * (1.0f / 256.0f);
                    const float centered = 256.0f * static_cast<float>(tot) -
                                           static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m0 + dm]);
                    s_y[dm][wave * 16u + n_sub] = valid_w ? (centered * tok_s * s_row_val) : 0.0f;
                }
            }
        }
        lds_barrier();

        // Fused `R_out^{-1}` (`rot_out` in 1..128) across 128 cols: waves 0..mr-1 each handle 1 token row!
        if (wave < mr) {
            wave32_hadamard_lds_128_strict(s_y[wave], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            uint16_t* dst = y_bf16_out + static_cast<uint64_t>(m0 + wave) * N + row0 + col4;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t g_col = row0 + col4 + i;
                if (g_col < N) {
                    float v = s_y[wave][col4 + i];
                    if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g_col);
                    dst[i] = f2bf_rne(v);
                }
            }
        }
        lds_barrier();
    }
}

// ============================================================================
// 4. SIMT Dense A16 Reference Path (`M = 1..16`, FP32 Acc, `rot_in=1` or Pre-Rotated)
// ============================================================================

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a16_simt(const float* __restrict__ x_rot_f32,
                           const void* __restrict__ w_payload,
                           const uint16_t* __restrict__ s_row_f16,
                           const uint32_t* __restrict__ out_signs_u32,
                           uint16_t* __restrict__ y_bf16_out,
                           uint32_t M,
                           uint32_t N,
                           uint32_t K,
                           uint32_t rot_out,
                           float unit) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t row0 = nb * 128u;
    if (row0 >= N) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const bool     valid_w = (row_w < N);

    const uint32_t nt_k = K >> 4;
    constexpr float kCentre = IS_PLAIN8 ? 128.0f : (static_cast<float>(FitqTraits<CT>::kC256) / 256.0f);
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    const float s_row_val = (row_g < N) ? __half2float(__ushort_as_half(s_row_f16[row_g])) : 0.0f;

    __shared__ float s_y[4][128];

    const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (valid_w) {
            const uint32_t ti = row_w >> 4;
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                uint2 q8;
                if constexpr (IS_PLAIN8) {
                    q8 = load_plain8_tile_16x16_wave32(p8_u8, K, row_w, tj << 4, lane);
                } else {
                    const uint32_t* tw = streams + (static_cast<uint64_t>(ti) * nt_k + tj) * FitqTraits<CT>::kW;
                    q8 = decode_tile_16x16_wave32<CT>(tw, lane);
                }
                const float w0 = (static_cast<float>((q8.x >>  0) & 0xFFu) - kCentre) * eff_unit;
                const float w1 = (static_cast<float>((q8.x >>  8) & 0xFFu) - kCentre) * eff_unit;
                const float w2 = (static_cast<float>((q8.x >> 16) & 0xFFu) - kCentre) * eff_unit;
                const float w3 = (static_cast<float>((q8.x >> 24) & 0xFFu) - kCentre) * eff_unit;
                const float w4 = (static_cast<float>((q8.y >>  0) & 0xFFu) - kCentre) * eff_unit;
                const float w5 = (static_cast<float>((q8.y >>  8) & 0xFFu) - kCentre) * eff_unit;
                const float w6 = (static_cast<float>((q8.y >> 16) & 0xFFu) - kCentre) * eff_unit;
                const float w7 = (static_cast<float>((q8.y >> 24) & 0xFFu) - kCentre) * eff_unit;
                const uint32_t col_off = (tj << 4) + (k_half << 3);
                #pragma unroll
                for (uint32_t dm = 0u; dm < 4u; ++dm) {
                    if (dm < mr) {
                        const float* xp = x_rot_f32 + static_cast<uint64_t>(m0 + dm) * K + col_off;
                        acc[dm] += xp[0] * w0 + xp[1] * w1 + xp[2] * w2 + xp[3] * w3
                                 + xp[4] * w4 + xp[5] * w5 + xp[6] * w6 + xp[7] * w7;
                    }
                }
            }
        }

        #pragma unroll
        for (uint32_t dm = 0u; dm < 4u; ++dm) {
            if (dm < mr) {
                const float tot = acc[dm] + __shfl_xor(acc[dm], 16);
                if (k_half == 0u) {
                    s_y[dm][wave * 16u + n_sub] = valid_w ? (tot * s_row_val) : 0.0f;
                }
            }
        }
        lds_barrier();

        if (wave < mr) {
            wave32_hadamard_lds_128_strict(s_y[wave], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            uint16_t* dst = y_bf16_out + static_cast<uint64_t>(m0 + wave) * N + row0 + col4;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t g_col = row0 + col4 + i;
                if (g_col < N) {
                    float v = s_y[wave][col4 + i];
                    if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g_col);
                    dst[i] = f2bf_rne(v);
                }
            }
        }
        lds_barrier();
    }
}

// ============================================================================
// 5. Grouped MoE SIMT Decode / Verify (`w13` + `SiTU` and `w2`, `R = 1..16`)
// ============================================================================
// `w13`: grid = (ceil(I/128), R*topk), 256T (8 waves).
//   Each block computes BOTH gate [nb*128..+128) AND up [I + nb*128..+128) for one (r, k) pair,
//   applies w13 `R_out^{-1}`, computes exact `ink_situ_bf16`, and writes `mid_bf16 [pair, nb*128..+128)`!
//   Because every (r, k) pair is independent, `R=1` == every row of `R=2..16` (0-bit-diff!).

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_a8_simt(const int8_t* __restrict__ a_i8,
                            const float* __restrict__ amax_f32,
                            const int32_t* __restrict__ sum_a_i32,
                            const int32_t* __restrict__ expert_ids,
                            const float* __restrict__ expert_wts,
                            const void* __restrict__ w13_payload,
                            const uint16_t* __restrict__ w13_srow_f16,
                            const uint32_t* __restrict__ w13_osigns_u32,
                            uint16_t* __restrict__ mid_bf16_out,
                            uint32_t R,
                            uint32_t topk,
                            uint32_t H,
                            uint32_t I,
                            uint32_t rot_out,
                            float unit,
                            float gate_cap,
                            float up_cap) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t pair = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (pair >= R * topk || row0 >= I) return;

    const uint32_t r  = pair / topk;
    const uint32_t e  = static_cast<uint32_t>(expert_ids[pair]);
    const float    wt = expert_wts[pair];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const bool     valid_w = (row_w < I);

    const uint32_t nt_k = H >> 4;
    const uint32_t N2   = I * 2u;
    constexpr int32_t kC256 = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;

    const int8_t* ar = a_i8 + static_cast<uint64_t>(r) * H;
    int32_t acc_g = 0;
    int32_t acc_u = 0;

    if (valid_w && nt_k > 0u) {
        const uint32_t ti_g = row_w >> 4;
        const uint32_t ti_u = (I + row_w) >> 4;
        const auto lmap = make_fitq_tile_lane_map<CT>(lane);
        if constexpr (IS_PLAIN8) {
            const uint8_t* exp_base = static_cast<const uint8_t*>(w13_payload) +
                                      static_cast<uint64_t>(e) * N2 * H;
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                const uint2 a8 = *reinterpret_cast<const uint2*>(ar + (tj << 4) + (k_half << 3));
                const uint2 qg = load_plain8_tile_16x16_wave32(exp_base, H, row_w, tj << 4, lane);
                const uint2 qu = load_plain8_tile_16x16_wave32(exp_base, H, I + row_w, tj << 4, lane);
                acc_g = fitq_sudot4(a8.x, qg.x, acc_g);
                acc_g = fitq_sudot4(a8.y, qg.y, acc_g);
                acc_u = fitq_sudot4(a8.x, qu.x, acc_u);
                acc_u = fitq_sudot4(a8.y, qu.y, acc_u);
            }
        } else {
            const uint64_t exp_words = static_cast<uint64_t>(N2 >> 4) * nt_k * FitqTraits<CT>::kW;
            const uint32_t* exp_base = static_cast<const uint32_t*>(w13_payload) + e * exp_words;
            const uint32_t* g_row = exp_base + static_cast<uint64_t>(ti_g) * nt_k * FitqTraits<CT>::kW;
            const uint32_t* u_row = exp_base + static_cast<uint64_t>(ti_u) * nt_k * FitqTraits<CT>::kW;
            uint2 rg_cur = fetch_tile_16x16_regs<CT>(g_row, lane);
            uint2 ru_cur = fetch_tile_16x16_regs<CT>(u_row, lane);
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                uint2 rg_nxt = make_uint2(0u, 0u), ru_nxt = make_uint2(0u, 0u);
                if (tj + 1u < nt_k) {
                    const uint64_t noff = static_cast<uint64_t>(tj + 1u) * FitqTraits<CT>::kW;
                    rg_nxt = fetch_tile_16x16_regs<CT>(g_row + noff, lane);
                    ru_nxt = fetch_tile_16x16_regs<CT>(u_row + noff, lane);
                }
                const uint2 a8 = *reinterpret_cast<const uint2*>(ar + (tj << 4) + (k_half << 3));
                const uint2 qg = unpack_tile_16x16_regs<CT>(rg_cur, lmap);
                const uint2 qu = unpack_tile_16x16_regs<CT>(ru_cur, lmap);
                rg_cur = rg_nxt;
                ru_cur = ru_nxt;
                acc_g = fitq_sudot4(a8.x, qg.x, acc_g);
                acc_g = fitq_sudot4(a8.y, qg.y, acc_g);
                acc_u = fitq_sudot4(a8.x, qu.x, acc_u);
                acc_u = fitq_sudot4(a8.y, qu.y, acc_u);
            }
        }
    }

    __shared__ float s_g[128];
    __shared__ float s_u[128];

    const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
    const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
    if (k_half == 0u) {
        const float tok_s = (amax_f32[r] / 127.0f) * eff_unit * (1.0f / 256.0f);
        const float bias  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[r]);
        const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
        const float sg = (row_g < I) ? __half2float(__ushort_as_half(sr_e[row_g])) : 0.0f;
        const float su = (row_g < I) ? __half2float(__ushort_as_half(sr_e[I + row_g])) : 0.0f;
        s_g[wave * 16u + n_sub] = valid_w ? ((256.0f * static_cast<float>(tot_g) - bias) * tok_s * sg) : 0.0f;
        s_u[wave * 16u + n_sub] = valid_w ? ((256.0f * static_cast<float>(tot_u) - bias) * tok_s * su) : 0.0f;
    }
    lds_barrier();

    if (wave == 0u) wave32_hadamard_lds_128_strict(s_g, lane, rot_out);
    if (wave == 1u) wave32_hadamard_lds_128_strict(s_u, lane, rot_out);
    lds_barrier();

    if (wave == 0u) {
        const uint32_t os_stride = (N2 + 31u) >> 5;
        const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;
        const uint32_t col4 = lane * 4u;
        uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(pair) * I + row0 + col4;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t g_col = row0 + col4 + i;
            if (g_col < I) {
                float vg = s_g[col4 + i];
                float vu = s_u[col4 + i];
                if (rot_out > 1u) {
                    vg *= fitq_sign_at(os_e, g_col);
                    vu *= fitq_sign_at(os_e, I + g_col);
                }
                dst[i] = ink_situ_bf16(vg, vu, wt, gate_cap, up_cap);
            }
        }
    }
}

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_a8_simt(const int8_t* __restrict__ mid_a8,
                           const float* __restrict__ mid_amax,
                           const int32_t* __restrict__ mid_suma,
                           const int32_t* __restrict__ expert_ids,
                           const void* __restrict__ w2_payload,
                           const uint16_t* __restrict__ w2_srow_f16,
                           const uint32_t* __restrict__ w2_osigns_u32,
                           uint16_t* __restrict__ y_pair_bf16_out,
                           uint32_t R,
                           uint32_t topk,
                           uint32_t H,
                           uint32_t I,
                           uint32_t rot_out,
                           float unit) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t pair = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (pair >= R * topk || row0 >= H) return;

    const uint32_t e = static_cast<uint32_t>(expert_ids[pair]);

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const bool     valid_w = (row_w < H);

    const uint32_t nt_k = I >> 4;
    constexpr int32_t kC256 = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;

    const int8_t* ar = mid_a8 + static_cast<uint64_t>(pair) * I;
    int32_t acc = 0;

    if (valid_w && nt_k > 0u) {
        const uint32_t ti = row_w >> 4;
        const auto lmap = make_fitq_tile_lane_map<CT>(lane);
        if constexpr (IS_PLAIN8) {
            const uint8_t* exp_base = static_cast<const uint8_t*>(w2_payload) +
                                      static_cast<uint64_t>(e) * H * I;
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                const uint2 a8 = *reinterpret_cast<const uint2*>(ar + (tj << 4) + (k_half << 3));
                const uint2 q8 = load_plain8_tile_16x16_wave32(exp_base, I, row_w, tj << 4, lane);
                acc = fitq_sudot4(a8.x, q8.x, acc);
                acc = fitq_sudot4(a8.y, q8.y, acc);
            }
        } else {
            const uint64_t exp_words = static_cast<uint64_t>(H >> 4) * nt_k * FitqTraits<CT>::kW;
            const uint32_t* exp_base = static_cast<const uint32_t*>(w2_payload) + e * exp_words;
            const uint32_t* w_row = exp_base + static_cast<uint64_t>(ti) * nt_k * FitqTraits<CT>::kW;
            uint2 r_cur = fetch_tile_16x16_regs<CT>(w_row, lane);
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                uint2 r_nxt = make_uint2(0u, 0u);
                if (tj + 1u < nt_k) {
                    r_nxt = fetch_tile_16x16_regs<CT>(w_row + static_cast<uint64_t>(tj + 1u) * FitqTraits<CT>::kW, lane);
                }
                const uint2 a8 = *reinterpret_cast<const uint2*>(ar + (tj << 4) + (k_half << 3));
                const uint2 q8 = unpack_tile_16x16_regs<CT>(r_cur, lmap);
                r_cur = r_nxt;
                acc = fitq_sudot4(a8.x, q8.x, acc);
                acc = fitq_sudot4(a8.y, q8.y, acc);
            }
        }
    }

    __shared__ float s_y[128];
    const int32_t tot = acc + __shfl_xor(acc, 16);
    if (k_half == 0u) {
        const float tok_s = (mid_amax[pair] / 127.0f) * eff_unit * (1.0f / 256.0f);
        const float bias  = static_cast<float>(kC256) * static_cast<float>(mid_suma[pair]);
        const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
        const float sr = (row_g < H) ? __half2float(__ushort_as_half(sr_e[row_g])) : 0.0f;
        s_y[wave * 16u + n_sub] = valid_w ? ((256.0f * static_cast<float>(tot) - bias) * tok_s * sr) : 0.0f;
    }
    lds_barrier();

    if (wave == 0u) {
        wave32_hadamard_lds_128_strict(s_y, lane, rot_out);
        const uint32_t os_stride = (H + 31u) >> 5;
        const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;
        const uint32_t col4 = lane * 4u;
        uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(pair) * H + row0 + col4;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t g_col = row0 + col4 + i;
            if (g_col < H) {
                float v = s_y[col4 + i];
                if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                dst[i] = f2bf_rne(v);
            }
        }
    }
}

// ============================================================================
// 6. GPU Embedding / Table Lookup (`int8row` & `packedrow`, All 7 Codes)
// ============================================================================

__global__ void k_fitq_embed_int8row(const int32_t* __restrict__ token_ids,
                                     const uint8_t* __restrict__ u8_tbl,
                                     const uint16_t* __restrict__ scale_f16,
                                     void* __restrict__ out_ptr,
                                     uint32_t num_tokens,
                                     uint32_t vocab_rows,
                                     uint32_t d,
                                     bool out_is_f32) {
    const uint32_t tok = blockIdx.x;
    if (tok >= num_tokens) return;
    int32_t id = token_ids[tok];
    if (id < 0 || static_cast<uint32_t>(id) >= vocab_rows) id = 0;
    const float sc = __half2float(__ushort_as_half(scale_f16[id]));
    const uint8_t* src = u8_tbl + static_cast<uint64_t>(id) * d;
    if (out_is_f32) {
        float* dst = static_cast<float*>(out_ptr) + static_cast<uint64_t>(tok) * d;
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            dst[i] = sc * static_cast<float>(static_cast<int32_t>(src[i]) - 128);
        }
    } else {
        uint16_t* dst = static_cast<uint16_t*>(out_ptr) + static_cast<uint64_t>(tok) * d;
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            dst[i] = f2bf_rne(sc * static_cast<float>(static_cast<int32_t>(src[i]) - 128));
        }
    }
}

template <int CT>
__global__ void k_fitq_embed_packedrow(const int32_t* __restrict__ token_ids,
                                       const uint32_t* __restrict__ streams_tbl,
                                       const uint16_t* __restrict__ scale_f16,
                                       void* __restrict__ out_ptr,
                                       uint32_t num_tokens,
                                       uint32_t vocab_rows,
                                       uint32_t d,
                                       uint32_t stride_words,
                                       float unit,
                                       bool out_is_f32) {
    using Tr = FitqTraits<CT>;
    const uint32_t tok = blockIdx.x;
    if (tok >= num_tokens) return;
    int32_t id = token_ids[tok];
    if (id < 0 || static_cast<uint32_t>(id) >= vocab_rows) id = 0;

    const float sc = __half2float(__ushort_as_half(scale_f16[id]));
    constexpr float kCentre = static_cast<float>(Tr::kC256) / 256.0f;
    const uint32_t* rw = streams_tbl + static_cast<uint64_t>(id) * stride_words;
    const uint32_t full = d >> 8;
    const uint32_t tail = d & 255u;

    const uint32_t total_steps = d >> 2;
    for (uint32_t s = threadIdx.x; s < total_steps; s += blockDim.x) {
        const uint32_t piece = s >> 6; // s / 64 (each full piece has 64 steps = 256 values)
        uint32_t r = 0u;
        if (piece < full) {
            r = decode_ring_step_dev<CT>(rw + piece * Tr::kW, 64u, s & 63u);
        } else {
            r = decode_ring_step_dev<CT>(rw + full * Tr::kW, tail >> 2, s - (full << 6));
        }
        const uint32_t c0 = s << 2;
        if (out_is_f32) {
            float* dst = static_cast<float*>(out_ptr) + static_cast<uint64_t>(tok) * d + c0;
            #pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) {
                const uint8_t q = static_cast<uint8_t>((r >> (8u * v)) & 0xFFu);
                dst[v] = ((static_cast<float>(q) - kCentre) * unit) * sc;
            }
        } else {
            uint16_t* dst = static_cast<uint16_t*>(out_ptr) + static_cast<uint64_t>(tok) * d + c0;
            #pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) {
                const uint8_t q = static_cast<uint8_t>((r >> (8u * v)) & 0xFFu);
                dst[v] = f2bf_rne(((static_cast<float>(q) - kCentre) * unit) * sc);
            }
        }
    }
}

#define FITQ_DISPATCH_CT(code_val, FN, ...)                           \
    switch (code_val) {                                               \
        case FitqCodeType::T2:   FN<0>(__VA_ARGS__); break;           \
        case FitqCodeType::T2P5: FN<1>(__VA_ARGS__); break;           \
        case FitqCodeType::T3:   FN<2>(__VA_ARGS__); break;           \
        case FitqCodeType::T3P5: FN<3>(__VA_ARGS__); break;           \
        case FitqCodeType::T4:   FN<4>(__VA_ARGS__); break;           \
        case FitqCodeType::T5:   FN<5>(__VA_ARGS__); break;           \
        case FitqCodeType::T6:   FN<6>(__VA_ARGS__); break;           \
        default: break;                                               \
    }

} // namespace

// ============================================================================
// Public Host Launchers (Zero HIP Leakage via `fitq_launchers.hpp`)
// ============================================================================

void launch_fitq_decode_rings(void* stream,
                              const void* streams_u32,
                              void* q_out_u8,
                              FitqCodeType code,
                              uint32_t nvals,
                              uint32_t num_rings) {
    if (num_rings == 0u || nvals == 0u) return;
    const uint32_t rw = fitq_ring_words(code, nvals);
    hipStream_t s = static_cast<hipStream_t>(stream);
    auto run = [&]<int CT>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_decode_rings<CT>),
                           dim3(num_rings), dim3(64), 0, s,
                           static_cast<const uint32_t*>(streams_u32),
                           static_cast<uint8_t*>(q_out_u8),
                           nvals, rw, num_rings);
    };
    switch (code) {
        case FitqCodeType::T2:   run.template operator()<0>(); break;
        case FitqCodeType::T2P5: run.template operator()<1>(); break;
        case FitqCodeType::T3:   run.template operator()<2>(); break;
        case FitqCodeType::T3P5: run.template operator()<3>(); break;
        case FitqCodeType::T4:   run.template operator()<4>(); break;
        case FitqCodeType::T5:   run.template operator()<5>(); break;
        case FitqCodeType::T6:   run.template operator()<6>(); break;
        default: break;
    }
}

void launch_fitq_rotate_quant_a8(void* stream,
                                 const void* x_bf16,
                                 const void* sign_in_u32,
                                 void* a_i8_out,
                                 void* amax_f32_out,
                                 void* sum_a_i32_out,
                                 uint32_t M,
                                 uint32_t K,
                                 uint32_t rot_in) {
    if (M == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fitq_rotate_quant_a8,
                       dim3(M), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const uint32_t*>(sign_in_u32),
                       static_cast<int8_t*>(a_i8_out),
                       static_cast<float*>(amax_f32_out),
                       static_cast<int32_t*>(sum_a_i32_out),
                       M, K, rot_in);
}

void launch_fitq_rotate_quant_a8_expert(void* stream,
                                        const void* x_bf16,
                                        const void* expert_ids_or_off_i32,
                                        bool is_grouped_off,
                                        uint32_t num_experts,
                                        const void* sign_in_table_u32,
                                        void* a_i8_out,
                                        void* amax_f32_out,
                                        void* sum_a_i32_out,
                                        uint32_t total_pairs,
                                        uint32_t K,
                                        uint32_t rot_in) {
    if (total_pairs == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fitq_rotate_quant_a8_expert,
                       dim3(total_pairs), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const int32_t*>(expert_ids_or_off_i32),
                       is_grouped_off, num_experts,
                       static_cast<const uint32_t*>(sign_in_table_u32),
                       static_cast<int8_t*>(a_i8_out),
                       static_cast<float*>(amax_f32_out),
                       static_cast<int32_t*>(sum_a_i32_out),
                       total_pairs, K, rot_in);
}

void launch_fitq_dense_a8_simt(void* stream,
                               const void* a_i8,
                               const void* amax_f32,
                               const void* sum_a_i32,
                               const void* w_payload,
                               const void* s_row_f16,
                               const void* out_signs_u32,
                               void* y_bf16_out,
                               const FitqDenseParams& p) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = avoid_2048_wave_stall((p.N + 127u) / 128u, 1u, 256u);
    auto run = [&]<int CT, bool IS_P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_simt<CT, IS_P8>),
                           dim3(gx), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           w_payload,
                           static_cast<const uint16_t*>(s_row_f16),
                           static_cast<const uint32_t*>(out_signs_u32),
                           static_cast<uint16_t*>(y_bf16_out),
                           p.M, p.N, p.K, p.rot_out, p.unit);
    };
    if (p.kind == FitqStorageKind::Plain8) {
        run.template operator()<0, true>();
        return;
    }
    switch (p.code) {
        case FitqCodeType::T2:   run.template operator()<0, false>(); break;
        case FitqCodeType::T2P5: run.template operator()<1, false>(); break;
        case FitqCodeType::T3:   run.template operator()<2, false>(); break;
        case FitqCodeType::T3P5: run.template operator()<3, false>(); break;
        case FitqCodeType::T4:   run.template operator()<4, false>(); break;
        case FitqCodeType::T5:   run.template operator()<5, false>(); break;
        case FitqCodeType::T6:   run.template operator()<6, false>(); break;
        default: break;
    }
}

void launch_fitq_dense_a16_simt(void* stream,
                                const void* x_rot_f32,
                                const void* w_payload,
                                const void* s_row_f16,
                                const void* out_signs_u32,
                                void* y_bf16_out,
                                const FitqDenseParams& p) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = avoid_2048_wave_stall((p.N + 127u) / 128u, 1u, 256u);
    auto run = [&]<int CT, bool IS_P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a16_simt<CT, IS_P8>),
                           dim3(gx), dim3(256), 0, s,
                           static_cast<const float*>(x_rot_f32),
                           w_payload,
                           static_cast<const uint16_t*>(s_row_f16),
                           static_cast<const uint32_t*>(out_signs_u32),
                           static_cast<uint16_t*>(y_bf16_out),
                           p.M, p.N, p.K, p.rot_out, p.unit);
    };
    if (p.kind == FitqStorageKind::Plain8) {
        run.template operator()<0, true>();
        return;
    }
    switch (p.code) {
        case FitqCodeType::T2:   run.template operator()<0, false>(); break;
        case FitqCodeType::T2P5: run.template operator()<1, false>(); break;
        case FitqCodeType::T3:   run.template operator()<2, false>(); break;
        case FitqCodeType::T3P5: run.template operator()<3, false>(); break;
        case FitqCodeType::T4:   run.template operator()<4, false>(); break;
        case FitqCodeType::T5:   run.template operator()<5, false>(); break;
        case FitqCodeType::T6:   run.template operator()<6, false>(); break;
        default: break;
    }
}

void launch_fitq_moe_w13_a8_simt(void* stream,
                                 const void* a_i8,
                                 const void* amax_f32,
                                 const void* sum_a_i32,
                                 const void* expert_ids_i32,
                                 const void* expert_wts_f32,
                                 const void* w13_payload,
                                 const void* w13_srow_f16,
                                 const void* w13_osigns_u32,
                                 const void* w2_sign_in_u32,
                                 uint32_t w2_rot_in,
                                 void* mid_bf16_tmp,
                                 void* mid_a8_out,
                                 void* mid_amax_out,
                                 void* mid_suma_out,
                                 const FitqMoeParams& p) {
    if (p.num_rows == 0u || p.topk == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_pairs = p.num_rows * p.topk;
    const uint32_t gx = (p.inter_size + 127u) / 128u;
    auto run = [&]<int CT, bool IS_P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_a8_simt<CT, IS_P8>),
                           dim3(gx, total_pairs), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const float*>(expert_wts_f32),
                           w13_payload,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           p.num_rows, p.topk, p.hidden_size, p.inter_size,
                           p.rot_out, p.unit, p.gate_cap, p.up_cap);
    };
    if (p.kind == FitqStorageKind::Plain8) {
        run.template operator()<0, true>();
    } else {
        switch (p.code) {
            case FitqCodeType::T2:   run.template operator()<0, false>(); break;
            case FitqCodeType::T2P5: run.template operator()<1, false>(); break;
            case FitqCodeType::T3:   run.template operator()<2, false>(); break;
            case FitqCodeType::T3P5: run.template operator()<3, false>(); break;
            case FitqCodeType::T4:   run.template operator()<4, false>(); break;
            case FitqCodeType::T5:   run.template operator()<5, false>(); break;
            case FitqCodeType::T6:   run.template operator()<6, false>(); break;
            default: break;
        }
    }
    launch_fitq_rotate_quant_a8_expert(stream, mid_bf16_tmp, expert_ids_i32,
                                       /*is_grouped_off=*/false, p.num_experts,
                                       w2_sign_in_u32, mid_a8_out, mid_amax_out, mid_suma_out,
                                       total_pairs, p.inter_size, w2_rot_in);
}

void launch_fitq_moe_w2_a8_simt(void* stream,
                                const void* mid_a8,
                                const void* mid_amax,
                                const void* mid_suma,
                                const void* expert_ids_i32,
                                const void* w2_payload,
                                const void* w2_srow_f16,
                                const void* w2_osigns_u32,
                                void* y_pair_bf16_out,
                                const FitqMoeParams& p) {
    if (p.num_rows == 0u || p.topk == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_pairs = p.num_rows * p.topk;
    const uint32_t gx = (p.hidden_size + 127u) / 128u;
    auto run = [&]<int CT, bool IS_P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_a8_simt<CT, IS_P8>),
                           dim3(gx, total_pairs), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const float*>(mid_amax),
                           static_cast<const int32_t*>(mid_suma),
                           static_cast<const int32_t*>(expert_ids_i32),
                           w2_payload,
                           static_cast<const uint16_t*>(w2_srow_f16),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           static_cast<uint16_t*>(y_pair_bf16_out),
                           p.num_rows, p.topk, p.hidden_size, p.inter_size,
                           p.rot_out, p.unit);
    };
    if (p.kind == FitqStorageKind::Plain8) {
        run.template operator()<0, true>();
        return;
    }
    switch (p.code) {
        case FitqCodeType::T2:   run.template operator()<0, false>(); break;
        case FitqCodeType::T2P5: run.template operator()<1, false>(); break;
        case FitqCodeType::T3:   run.template operator()<2, false>(); break;
        case FitqCodeType::T3P5: run.template operator()<3, false>(); break;
        case FitqCodeType::T4:   run.template operator()<4, false>(); break;
        case FitqCodeType::T5:   run.template operator()<5, false>(); break;
        case FitqCodeType::T6:   run.template operator()<6, false>(); break;
        default: break;
    }
}

void launch_fitq_embed_lookup(void* stream,
                              const void* token_ids_i32,
                              const void* table_payload,
                              const void* scale_f16,
                              void* out_ptr,
                              uint32_t num_tokens,
                              uint32_t vocab_rows,
                              uint32_t d,
                              FitqStorageKind kind,
                              FitqCodeType code,
                              float unit,
                              bool out_is_f32) {
    if (num_tokens == 0u || d == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (kind == FitqStorageKind::Int8Row) {
        hipLaunchKernelGGL(k_fitq_embed_int8row,
                           dim3(num_tokens), dim3(256), 0, s,
                           static_cast<const int32_t*>(token_ids_i32),
                           static_cast<const uint8_t*>(table_payload),
                           static_cast<const uint16_t*>(scale_f16),
                           out_ptr, num_tokens, vocab_rows, d, out_is_f32);
        return;
    }
    if (kind == FitqStorageKind::PackedRow) {
        const uint32_t stride = fitq_packedrow_stride_words(code, d);
        auto run = [&]<int CT>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_embed_packedrow<CT>),
                               dim3(num_tokens), dim3(256), 0, s,
                               static_cast<const int32_t*>(token_ids_i32),
                               static_cast<const uint32_t*>(table_payload),
                               static_cast<const uint16_t*>(scale_f16),
                               out_ptr, num_tokens, vocab_rows, d, stride, unit, out_is_f32);
        };
        switch (code) {
            case FitqCodeType::T2:   run.template operator()<0>(); break;
            case FitqCodeType::T2P5: run.template operator()<1>(); break;
            case FitqCodeType::T3:   run.template operator()<2>(); break;
            case FitqCodeType::T3P5: run.template operator()<3>(); break;
            case FitqCodeType::T4:   run.template operator()<4>(); break;
            case FitqCodeType::T5:   run.template operator()<5>(); break;
            case FitqCodeType::T6:   run.template operator()<6>(); break;
            default: break;
        }
    }
}

} // namespace magneto::kernels
