// kernels/fitq_wmma.hip — High-Throughput `gfx1201` (RDNA 4) INT8 WMMA (`v_wmma_i32_16x16x16_iu8`)
// Prefill & Batched GEMM + Grouped MoE Prefill Kernels for FITQ v1.0.
//
// Automatically compiled with fast-math (`_wmma` filename rule in `cmake/HipR9700.cmake`).
// Architecture highlights:
//   - Hits R9700's 383 TOPS INT8 WMMA hardware tier (2x BF16/FP16 WMMA!) using native mixed-sign
//     `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_i8, false, b_u8, c_i32, false)`.
//   - ZERO weight LDS: every FITQ 16x16 tile (`t2`..`t6` or `plain8`) is loaded coalesced into
//     wave registers, decoded via `__shfl` straight into `uint2 b_u8`, and reused 4x across
//     4 M-tiles (`BM = 128`, `2 M-waves x 4 N-waves`, `BN = 128`, `BK = 64`).
//   - Double-buffered `X_i8` in 16 KiB LDS with `g_inv=0` LDS-only barriers (`s_wait_dscnt 0; s_barrier`).
//   - Fused epilogue: integer centre removal (`256*acc - c256*sum_a`), `tok_scale * s_row`,
//     in-place `R_out^{-1}` (`rot_out` in 1..128), and BF16 output (or `SiTU` for MoE `w13`).

#include "fitq_device.cuh"
#include <type_traits>

namespace magneto::kernels {

using namespace fitq_dev;

namespace {

// ============================================================================
// 1. Dense INT8 WMMA GEMM (`BM = 128` or `64`, `BN = 128`, `BK = 64`, 256T)
// ============================================================================
// Wave grid: 2 M-waves x 4 N-waves = 8 waves (256 threads).
//   - `BM = 128`: M_TILES = 4 (each wave owns 64 tokens x 32 output cols -> 8 v8i32 accs = 64 VGPRs!)
//   - `BM = 64`:  M_TILES = 2 (each wave owns 32 tokens x 32 output cols -> 4 v8i32 accs = 32 VGPRs!)
// Double-buffered `X_i8[2][BM][64]` = 16 KiB (`BM=128`) or 8 KiB (`BM=64`), unioned with `epi[16][128]` (8 KiB).

template <int CT, bool IS_PLAIN8, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a8_wmma(const int8_t* __restrict__ a_i8,
                          const float* __restrict__ amax_f32,
                          const int32_t* __restrict__ sum_a_i32,
                          const void* __restrict__ w_payload,
                          const uint16_t* __restrict__ s_row_f16,
                          const uint32_t* __restrict__ out_signs_u32,
                          void* __restrict__ y_out,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K,
                          uint32_t rot_out,
                          float unit,
                          bool out_is_f32,
                          uint32_t out_stride) {
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = (BM == 128u) ? 4u : 2u; // per M-wave (2 M-waves total)
    constexpr uint32_t N_TILES = 2u;                     // per N-wave (4 N-waves total -> 4*32 = 128)
    constexpr int32_t  kC256   = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;

    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;
    if (m0 >= M || n0 >= N) return;
    const uint32_t ld_out = (out_stride > 0u) ? out_stride : N;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2; // 0..1
    const uint32_t n_wave = wave & 3u; // 0..3
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u; // 80 B/row -> conflict-free LDS banks!
    struct MainLdsPlain8 {
        int8_t  x[2][BM][BK_STRIDE];
        uint8_t w[BN][BK_STRIDE]; // 10 KiB coalesced Plain8 tile (total <= 30 KiB -> 2 WGs/CU!)
    };
    struct MainLdsPacked {
        int8_t  x[2][BM][BK_STRIDE];
        uint8_t w[1][1];
    };
    using MainLds = typename std::conditional<IS_PLAIN8, MainLdsPlain8, MainLdsPacked>::type;
    union SharedMem {
        MainLds m;
        float   epi[16][BN];
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const uint32_t rows = min(BM, M - m0);
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_f32[m0 + tid] / 127.0f) * eff_unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    // Initialize accumulators
    v8i32 acc[M_TILES][N_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
            acc[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const uint32_t nt_k = K >> 4;
    const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);

    // Precompute per-N-tile weight row pointers once before the K-loop
    uint32_t row_w_arr[N_TILES];
    const uint32_t* w_row_ptr[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        row_w_arr[ns] = n0 + n_wave * 32u + ns * 16u;
        w_row_ptr[ns] = streams + static_cast<uint64_t>(row_w_arr[ns] >> 4) * nt_k * FitqTraits<CT>::kW;
    }

    constexpr uint32_t kVecsPerThread = (BM * BK) / (16u * 256u); // 2 for BM=128, 1 for BM=64
    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < K) {
                val = *reinterpret_cast<const uint4*>(
                    a_i8 + static_cast<uint64_t>(m0 + r_loc) * K + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.m.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };
    auto prefetch_w_p8_regs = [&](uint32_t k_off, uint4 out_regs[2]) {
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if ((n0 + r_loc) < N && (k_off + c_loc) < K) {
                val = *reinterpret_cast<const uint4*>(
                    p8_u8 + static_cast<uint64_t>(n0 + r_loc) * K + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_w_p8_regs = [&](const uint4 in_regs[2]) {
        if constexpr (IS_PLAIN8) {
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t v     = tid + i * 256u;
                const uint32_t r_loc = v >> 2;
                const uint32_t c_loc = (v & 3u) << 4;
                *reinterpret_cast<uint4*>(&sh.m.w[r_loc][c_loc]) = in_regs[i];
            }
        }
    };

    // Prime buffer 0 + coalesced Plain8 tile 0
    uint32_t buf = 0u;
    uint4 x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    uint4 w_p8_regs[2];
    if constexpr (IS_PLAIN8) {
        prefetch_w_p8_regs(0u, w_p8_regs);
    }
    store_x_regs(0u, x_regs);
    store_w_p8_regs(w_p8_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (K + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (K - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        // Issue global X_i8 (+ Plain8 W_u8) loads for `kc + 1` into registers NOW behind 32 WMMAs!
        uint4 x_next[kVecsPerThread];
        uint4 w_p8_next[2];
        if (has_next) {
            prefetch_x_regs((kc + 1u) * BK, x_next);
            if constexpr (IS_PLAIN8) {
                prefetch_w_p8_regs((kc + 1u) * BK, w_p8_next);
            }
        }

        // Software-pipeline FITQ tile fetches across `ks = 0..sub_lim-1`
        uint2 w_cur[N_TILES];
        if constexpr (!IS_PLAIN8) {
            const uint32_t tj0 = k_base >> 4;
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                w_cur[ns] = (row_w_arr[ns] < N && sub_lim > 0u)
                    ? fetch_tile_16x16_regs<CT>(w_row_ptr[ns] + static_cast<uint64_t>(tj0) * FitqTraits<CT>::kW, lane)
                    : make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            // Issue global weight fetch for `ks + 1` before unpacking & executing WMMAs for `ks`
            uint2 w_nxt[N_TILES];
            if constexpr (!IS_PLAIN8) {
                if (ks + 1u < sub_lim) {
                    const uint32_t tj_n = (k_base >> 4) + ks + 1u;
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                        w_nxt[ns] = (row_w_arr[ns] < N)
                            ? fetch_tile_16x16_regs<CT>(w_row_ptr[ns] + static_cast<uint64_t>(tj_n) * FitqTraits<CT>::kW, lane)
                            : make_uint2(0u, 0u);
                    }
                }
            }

            uint2 a_frag[M_TILES];
            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint32_t r_loc = m_wave * (M_TILES * 16u) + ms * 16u + l_idx;
                a_frag[ms] = *reinterpret_cast<const uint2*>(&sh.m.x[buf][r_loc][k_sub_off]);
            }

            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                uint2 b_frag = make_uint2(0u, 0u);
                if (row_w_arr[ns] < N) {
                    if constexpr (IS_PLAIN8) {
                        const uint32_t wn_loc = n_wave * 32u + ns * 16u + l_idx;
                        b_frag = *reinterpret_cast<const uint2*>(&sh.m.w[wn_loc][k_sub_off]);
                    } else {
                        b_frag = unpack_tile_16x16_regs<CT>(w_cur[ns], lmap);
                        w_cur[ns] = w_nxt[ns];
                    }
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    acc[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], b_frag, acc[ms][ns]);
                }
            }
        }

        if (has_next) {
            if constexpr (IS_PLAIN8) {
                lds_barrier();
                store_w_p8_regs(w_p8_next);
            }
            store_x_regs(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    // Preload `s_row` for this lane's 2 fixed output channels (`ns = 0, 1`)
    float sr_val[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        const uint32_t col_g = n0 + n_wave * 32u + ns * 16u + l_idx;
        sr_val[ns] = (col_g < N) ? __half2float(__ushort_as_half(s_row_f16[col_g])) : 0.0f;
    }

    // Epilogue: 16-row strips (`BM / 16` strips) reusing `sh.epi[16][128]` for fused `R_out^{-1}` + BF16 store
    // Compile-time unrolled `strip_ms` ensures `acc[M_TILES][N_TILES]` stays 100% in VGPRs (`PRIV=0`).
    lds_barrier();
    auto emit_strip = [&](uint32_t strip, v8i32 acc_row[N_TILES]) {
        if (strip * 16u >= rows) return;
        const uint32_t strip_mw = strip / M_TILES;
        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                const uint32_t c_loc = n_wave * 32u + ns * 16u + l_idx;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t r_sub = k_half * 8u + j;
                    const uint32_t r_loc = strip * 16u + r_sub;
                    const float centered = 256.0f * static_cast<float>(acc_row[ns][j]) - s_tok_bias[r_loc];
                    sh.epi[r_sub][c_loc] = centered * s_tok_scale[r_loc] * sr_val[ns];
                }
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                if (out_is_f32) {
                    float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m0 + r_loc) * ld_out + n0 + col4;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t g_col = n0 + col4 + i;
                        if (g_col < N) {
                            float v = sh.epi[r_sub][col4 + i];
                            if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g_col);
                            dst[i] = v;
                        }
                    }
                } else {
                    uint16_t* dst = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(m0 + r_loc) * ld_out + n0 + col4;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t g_col = n0 + col4 + i;
                        if (g_col < N) {
                            float v = sh.epi[r_sub][col4 + i];
                            if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g_col);
                            dst[i] = f2bf_rne(v);
                        }
                    }
                }
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t mw = 0u; mw < 2u; ++mw) {
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
            emit_strip(mw * M_TILES + ms, acc[ms]);
        }
    }
}

// ============================================================================
// 1b. Low-M Batched Decode Dense INT8 WMMA (`BM = 16`, `BN = 128`, `BK = 64`, 256T)
// ============================================================================
// Wave grid: 1 M-wave x 8 N-waves = 8 waves (256 threads).
// Every wave owns 1 single `16x16` tile (16 tokens x 16 output cols -> 1 v8i32 acc = 8 VGPRs!).
// Eliminates 75% wasted M-lanes vs BM=64 at B=8..16 while staying 100% 0-bit-diff with SIMT & BM=64/128.

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a8_wmma_bm16(const int8_t* __restrict__ a_i8,
                               const float* __restrict__ amax_f32,
                               const int32_t* __restrict__ sum_a_i32,
                               const void* __restrict__ w_payload,
                               const uint16_t* __restrict__ s_row_f16,
                               const uint32_t* __restrict__ out_signs_u32,
                               void* __restrict__ y_out,
                               uint32_t M,
                               uint32_t N,
                               uint32_t K,
                               uint32_t rot_out,
                               float unit,
                               bool out_is_f32,
                               uint32_t out_stride) {
    constexpr uint32_t BM      = 16u;
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr int32_t  kC256   = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;

    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;
    if (m0 >= M || n0 >= N) return;
    const uint32_t ld_out = (out_stride > 0u) ? out_stride : N;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;  // 0..7 (8 N-waves -> 8 * 16 = 128 cols)
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u; // 80 B/row -> conflict-free LDS banks
    struct MainLdsPlain8 {
        int8_t  x[2][BM][BK_STRIDE]; // 2.5 KiB
        uint8_t w[BN][BK_STRIDE];    // 10 KiB coalesced Plain8 tile
    };
    struct MainLdsPacked {
        int8_t  x[2][BM][BK_STRIDE]; // 2.5 KiB
        uint8_t w[1][1];
    };
    using MainLds = typename std::conditional<IS_PLAIN8, MainLdsPlain8, MainLdsPacked>::type;
    union SharedMem {
        MainLds m;
        float   epi[BM][BN]; // 8 KiB
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const uint32_t rows = min(BM, M - m0);
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_f32[m0 + tid] / 127.0f) * eff_unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t nt_k    = K >> 4;
    const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    const auto lmap         = make_fitq_tile_lane_map<CT>(lane);

    const uint32_t row_w      = n0 + wave * 16u;
    const uint32_t* w_row_ptr = streams + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;

    auto prefetch_x_reg = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 64u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            if (r_loc < rows && (k_off + c_loc) < K) {
                val = *reinterpret_cast<const uint4*>(
                    a_i8 + static_cast<uint64_t>(m0 + r_loc) * K + k_off + c_loc);
            }
        }
        return val;
    };
    auto store_x_reg = [&](uint32_t buf_idx, uint4 in_reg) {
        if (tid < 64u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.m.x[buf_idx][r_loc][c_loc]) = in_reg;
        }
    };
    auto prefetch_w_p8_regs = [&](uint32_t k_off, uint4 out_regs[2]) {
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if ((n0 + r_loc) < N && (k_off + c_loc) < K) {
                val = *reinterpret_cast<const uint4*>(
                    p8_u8 + static_cast<uint64_t>(n0 + r_loc) * K + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_w_p8_regs = [&](const uint4 in_regs[2]) {
        if constexpr (IS_PLAIN8) {
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t v     = tid + i * 256u;
                const uint32_t r_loc = v >> 2;
                const uint32_t c_loc = (v & 3u) << 4;
                *reinterpret_cast<uint4*>(&sh.m.w[r_loc][c_loc]) = in_regs[i];
            }
        }
    };

    uint32_t buf = 0u;
    uint4 x_reg = prefetch_x_reg(0u);
    uint4 w_p8_regs[2];
    if constexpr (IS_PLAIN8) {
        prefetch_w_p8_regs(0u, w_p8_regs);
    }
    store_x_reg(0u, x_reg);
    store_w_p8_regs(w_p8_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (K + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (K - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_p8_next[2];
        if (has_next) {
            x_next = prefetch_x_reg((kc + 1u) * BK);
            if constexpr (IS_PLAIN8) {
                prefetch_w_p8_regs((kc + 1u) * BK, w_p8_next);
            }
        }

        uint2 w_cur = make_uint2(0u, 0u);
        if constexpr (!IS_PLAIN8) {
            if (row_w < N && sub_lim > 0u) {
                w_cur = fetch_tile_16x16_regs<CT>(
                    w_row_ptr + static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW, lane);
            }
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 w_nxt = make_uint2(0u, 0u);
            if constexpr (!IS_PLAIN8) {
                if (ks + 1u < sub_lim && row_w < N) {
                    w_nxt = fetch_tile_16x16_regs<CT>(
                        w_row_ptr + static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW, lane);
                }
            }

            const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh.m.x[buf][l_idx][k_sub_off]);
            uint2 b_frag = make_uint2(0u, 0u);
            if (row_w < N) {
                if constexpr (IS_PLAIN8) {
                    b_frag = *reinterpret_cast<const uint2*>(&sh.m.w[wave * 16u + l_idx][k_sub_off]);
                } else {
                    b_frag = unpack_tile_16x16_regs<CT>(w_cur, lmap);
                    w_cur = w_nxt;
                }
            }
            acc = fitq_wmma_i32_iu8(a_frag, b_frag, acc);
        }

        if (has_next) {
            if constexpr (IS_PLAIN8) {
                lds_barrier();
                store_w_p8_regs(w_p8_next);
            }
            store_x_reg(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint32_t col_g = row_w + l_idx;
    const float sr_val   = (col_g < N) ? __half2float(__ushort_as_half(s_row_f16[col_g])) : 0.0f;

    lds_barrier();
    {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const float centered = 256.0f * static_cast<float>(acc[j]) - s_tok_bias[r_sub];
            sh.epi[r_sub][c_loc] = centered * s_tok_scale[r_sub] * sr_val;
        }
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t r_sub = wave; r_sub < BM; r_sub += 8u) {
        if (r_sub < rows) {
            wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            if (out_is_f32) {
                float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m0 + r_sub) * ld_out + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < N) {
                        float v = sh.epi[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g_col);
                        dst[i] = v;
                    }
                }
            } else {
                uint16_t* dst = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(m0 + r_sub) * ld_out + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < N) {
                        float v = sh.epi[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g_col);
                        dst[i] = f2bf_rne(v);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Grouped MoE INT8 WMMA Prefill (`w13` + `SiTU` and `w2`, `BM = 64` or `128`)
// ============================================================================
// Grid: `(num_n_blocks, num_m_tiles, num_experts)` — empty expert tiles early-exit in 1 instruction!

template <int CT, bool IS_PLAIN8, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_a8_wmma(const int8_t* __restrict__ a_sorted_i8,
                            const float* __restrict__ amax_sorted_f32,
                            const int32_t* __restrict__ suma_sorted_i32,
                            const float* __restrict__ wts_sorted_f32,
                            const int32_t* __restrict__ off_i32,
                            const void* __restrict__ w13_payload,
                            const uint16_t* __restrict__ w13_srow_f16,
                            const uint32_t* __restrict__ w13_osigns_u32,
                            uint16_t* __restrict__ mid_bf16_out,
                            uint32_t H,
                            uint32_t I,
                            uint32_t rot_out,
                            float unit,
                            float gate_cap,
                            float up_cap) {
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = (BM == 128u) ? 4u : 2u;
    constexpr uint32_t N_TILES = 2u;
    constexpr int32_t  kC256   = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;

    const uint32_t e   = blockIdx.z;
    const uint32_t s0  = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1  = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u;
    union SharedMem {
        int8_t x[2][BM][BK_STRIDE];
        struct {
            float g[16][BN];
            float u[16][BN];
        } epi;
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_sorted_f32[p0 + tid] / 127.0f) * eff_unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[p0 + tid]);
            s_wt[tid]        = wts_sorted_f32[p0 + tid];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    // Note: keep VGPRs low (`BM=64` -> `M_TILES=2`, 2*(2*2)=8 v8i32 = 64 VGPRs -> PRIV=0!)
    v8i32 acc_g[M_TILES][N_TILES];
    v8i32 acc_u[M_TILES][N_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
            acc_g[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
            acc_u[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const uint32_t nt_k = H >> 4;
    const uint64_t exp_words = static_cast<uint64_t>(N2 >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* exp_st = static_cast<const uint32_t*>(w13_payload) + e * exp_words;
    const uint8_t*  exp_p8 = static_cast<const uint8_t*>(w13_payload) + static_cast<uint64_t>(e) * N2 * H;
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);

    uint32_t row_w_arr[N_TILES];
    const uint32_t* wg_row_ptr[N_TILES];
    const uint32_t* wu_row_ptr[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        row_w_arr[ns]  = n0 + n_wave * 32u + ns * 16u;
        wg_row_ptr[ns] = exp_st + static_cast<uint64_t>(row_w_arr[ns] >> 4) * nt_k * FitqTraits<CT>::kW;
        wu_row_ptr[ns] = exp_st + static_cast<uint64_t>((I + row_w_arr[ns]) >> 4) * nt_k * FitqTraits<CT>::kW;
    }

    constexpr uint32_t kVecsPerThread = (BM * BK) / (16u * 256u);
    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < H) {
                val = *reinterpret_cast<const uint4*>(
                    a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };

    uint32_t buf = 0u;
    uint4 x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    store_x_regs(0u, x_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (H + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (H - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next[kVecsPerThread];
        if (has_next) prefetch_x_regs((kc + 1u) * BK, x_next);

        uint2 wg_cur[N_TILES], wu_cur[N_TILES];
        if constexpr (!IS_PLAIN8) {
            const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                if (row_w_arr[ns] < I && sub_lim > 0u) {
                    wg_cur[ns] = fetch_tile_16x16_regs<CT>(wg_row_ptr[ns] + toff0, lane);
                    wu_cur[ns] = fetch_tile_16x16_regs<CT>(wu_row_ptr[ns] + toff0, lane);
                } else {
                    wg_cur[ns] = make_uint2(0u, 0u);
                    wu_cur[ns] = make_uint2(0u, 0u);
                }
            }
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 wg_nxt[N_TILES], wu_nxt[N_TILES];
            if constexpr (!IS_PLAIN8) {
                if (ks + 1u < sub_lim) {
                    const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                        if (row_w_arr[ns] < I) {
                            wg_nxt[ns] = fetch_tile_16x16_regs<CT>(wg_row_ptr[ns] + toff_n, lane);
                            wu_nxt[ns] = fetch_tile_16x16_regs<CT>(wu_row_ptr[ns] + toff_n, lane);
                        } else {
                            wg_nxt[ns] = make_uint2(0u, 0u);
                            wu_nxt[ns] = make_uint2(0u, 0u);
                        }
                    }
                }
            }

            uint2 a_frag[M_TILES];
            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint32_t r_loc = m_wave * (M_TILES * 16u) + ms * 16u + l_idx;
                a_frag[ms] = *reinterpret_cast<const uint2*>(&sh.x[buf][r_loc][k_sub_off]);
            }

            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                uint2 bg = make_uint2(0u, 0u);
                uint2 bu = make_uint2(0u, 0u);
                if (row_w_arr[ns] < I) {
                    if constexpr (IS_PLAIN8) {
                        bg = load_plain8_tile_16x16_wave32(exp_p8, N2, H, row_w_arr[ns], k_base + ks * 16u, lane);
                        bu = load_plain8_tile_16x16_wave32(exp_p8, N2, H, I + row_w_arr[ns], k_base + ks * 16u, lane);
                    } else {
                        bg = unpack_tile_16x16_regs<CT>(wg_cur[ns], lmap);
                        bu = unpack_tile_16x16_regs<CT>(wu_cur[ns], lmap);
                        wg_cur[ns] = wg_nxt[ns];
                        wu_cur[ns] = wu_nxt[ns];
                    }
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    acc_g[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], bg, acc_g[ms][ns]);
                    acc_u[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], bu, acc_u[ms][ns]);
                }
            }
        }

        if (has_next) {
            store_x_regs(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    float sg_val[N_TILES], su_val[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        const uint32_t col_g = n0 + n_wave * 32u + ns * 16u + l_idx;
        sg_val[ns] = (col_g < I) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
        su_val[ns] = (col_g < I) ? __half2float(__ushort_as_half(sr_e[I + col_g])) : 0.0f;
    }

    const uint32_t os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    constexpr uint32_t kNumStrips = BM / 16u;
    for (uint32_t strip = 0u; strip < kNumStrips; ++strip) {
        if (strip * 16u >= rows) break;
        const uint32_t strip_mw = strip / M_TILES;
        const uint32_t strip_ms = strip % M_TILES;

        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                const uint32_t c_loc = n_wave * 32u + ns * 16u + l_idx;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t r_sub = k_half * 8u + j;
                    const uint32_t r_loc = strip * 16u + r_sub;
                    const float ts = s_tok_scale[r_loc];
                    const float tb = s_tok_bias[r_loc];
                    sh.epi.g[r_sub][c_loc] = (256.0f * static_cast<float>(acc_g[strip_ms][ns][j]) - tb) * ts * sg_val[ns];
                    sh.epi.u[r_sub][c_loc] = (256.0f * static_cast<float>(acc_u[strip_ms][ns][j]) - tb) * ts * su_val[ns];
                }
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
                wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
                const float wt = s_wt[r_loc];
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r_loc) * I + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < I) {
                        float vg = sh.epi.g[r_sub][col4 + i];
                        float vu = sh.epi.u[r_sub][col4 + i];
                        if (rot_out > 1u) {
                            vg *= fitq_sign_at(os_e, g_col);
                            vu *= fitq_sign_at(os_e, I + g_col);
                        }
                        dst[i] = ink_situ_bf16(vg, vu, wt, gate_cap, up_cap);
                    }
                }
            }
        }
        lds_barrier();
    }
}

template <int CT, bool IS_PLAIN8, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_a8_wmma(const int8_t* __restrict__ mid_a8,
                           const float* __restrict__ mid_amax,
                           const int32_t* __restrict__ mid_suma,
                           const int32_t* __restrict__ off_i32,
                           const void* __restrict__ w2_payload,
                           const uint16_t* __restrict__ w2_srow_f16,
                           const uint32_t* __restrict__ w2_osigns_u32,
                           uint16_t* __restrict__ y_pair_bf16_out,
                           uint32_t H,
                           uint32_t I,
                           uint32_t rot_out,
                           float unit) {
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = (BM == 128u) ? 4u : 2u;
    constexpr uint32_t N_TILES = 2u;
    constexpr int32_t  kC256   = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;

    const uint32_t e   = blockIdx.z;
    const uint32_t s0  = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1  = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u;
    union SharedMem {
        int8_t x[2][BM][BK_STRIDE];
        float  epi[16][BN];
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (mid_amax[p0 + tid] / 127.0f) * eff_unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc[M_TILES][N_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
            acc[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const uint32_t nt_k = I >> 4;
    const uint64_t exp_words = static_cast<uint64_t>(H >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* exp_st = static_cast<const uint32_t*>(w2_payload) + e * exp_words;
    const uint8_t*  exp_p8 = static_cast<const uint8_t*>(w2_payload) + static_cast<uint64_t>(e) * H * I;
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);

    uint32_t row_w_arr[N_TILES];
    const uint32_t* w_row_ptr[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        row_w_arr[ns] = n0 + n_wave * 32u + ns * 16u;
        w_row_ptr[ns] = exp_st + static_cast<uint64_t>(row_w_arr[ns] >> 4) * nt_k * FitqTraits<CT>::kW;
    }

    constexpr uint32_t kVecsPerThread = (BM * BK) / (16u * 256u);
    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < I) {
                val = *reinterpret_cast<const uint4*>(
                    mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };

    uint32_t buf = 0u;
    uint4 x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    store_x_regs(0u, x_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (I + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (I - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next[kVecsPerThread];
        if (has_next) prefetch_x_regs((kc + 1u) * BK, x_next);

        uint2 w_cur[N_TILES];
        if constexpr (!IS_PLAIN8) {
            const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                w_cur[ns] = (row_w_arr[ns] < H && sub_lim > 0u)
                    ? fetch_tile_16x16_regs<CT>(w_row_ptr[ns] + toff0, lane)
                    : make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 w_nxt[N_TILES];
            if constexpr (!IS_PLAIN8) {
                if (ks + 1u < sub_lim) {
                    const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                        w_nxt[ns] = (row_w_arr[ns] < H)
                            ? fetch_tile_16x16_regs<CT>(w_row_ptr[ns] + toff_n, lane)
                            : make_uint2(0u, 0u);
                    }
                }
            }

            uint2 a_frag[M_TILES];
            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint32_t r_loc = m_wave * (M_TILES * 16u) + ms * 16u + l_idx;
                a_frag[ms] = *reinterpret_cast<const uint2*>(&sh.x[buf][r_loc][k_sub_off]);
            }

            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                uint2 b_frag = make_uint2(0u, 0u);
                if (row_w_arr[ns] < H) {
                    if constexpr (IS_PLAIN8) {
                        b_frag = load_plain8_tile_16x16_wave32(exp_p8, H, I, row_w_arr[ns], k_base + ks * 16u, lane);
                    } else {
                        b_frag = unpack_tile_16x16_regs<CT>(w_cur[ns], lmap);
                        w_cur[ns] = w_nxt[ns];
                    }
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    acc[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], b_frag, acc[ms][ns]);
                }
            }
        }

        if (has_next) {
            store_x_regs(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    float sr_val[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        const uint32_t col_g = n0 + n_wave * 32u + ns * 16u + l_idx;
        sr_val[ns] = (col_g < H) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    }

    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    auto emit_strip = [&](uint32_t strip, v8i32 acc_row[N_TILES]) {
        if (strip * 16u >= rows) return;
        const uint32_t strip_mw = strip / M_TILES;
        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                const uint32_t c_loc = n_wave * 32u + ns * 16u + l_idx;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t r_sub = k_half * 8u + j;
                    const uint32_t r_loc = strip * 16u + r_sub;
                    const float centered = 256.0f * static_cast<float>(acc_row[ns][j]) - s_tok_bias[r_loc];
                    sh.epi[r_sub][c_loc] = centered * s_tok_scale[r_loc] * sr_val[ns];
                }
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(p0 + r_loc) * H + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < H) {
                        float v = sh.epi[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                        dst[i] = f2bf_rne(v);
                    }
                }
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t mw = 0u; mw < 2u; ++mw) {
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
            emit_strip(mw * M_TILES + ms, acc[ms]);
        }
    }
}

// ============================================================================
// 3. Bucketed Heterogeneous-Expert MoE INT8 WMMA Prefill (`CT in 0..6`)
// ============================================================================
// Grid: `(num_n_blocks, num_m_tiles, bucket_count)` with `e = bucket_eids[blockIdx.z]`.
// Zero wasted blocks for non-matching code types; compile-time unrolled epilogue (`PRIV=0`).

template <int CT, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_a8_wmma(const int8_t* __restrict__ a_sorted_i8,
                                const float* __restrict__ amax_sorted_f32,
                                const int32_t* __restrict__ suma_sorted_i32,
                                const float* __restrict__ wts_sorted_f32,
                                const int32_t* __restrict__ off_i32,
                                const int32_t* __restrict__ bucket_eids,
                                const uint32_t* __restrict__ w13_slab,
                                const FitqExpertDesc* __restrict__ descs,
                                const uint16_t* __restrict__ w13_srow_f16,
                                const uint32_t* __restrict__ w13_osigns_u32,
                                uint16_t* __restrict__ mid_bf16_out,
                                uint32_t H,
                                uint32_t I,
                                uint32_t rot_out,
                                float gate_cap,
                                float up_cap) {
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = (BM == 128u) ? 4u : 2u;
    constexpr uint32_t N_TILES = 2u;
    constexpr int32_t  kC256   = FitqTraits<CT>::kC256;

    const uint32_t e     = static_cast<uint32_t>(bucket_eids[blockIdx.z]);
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u;
    union SharedMem {
        int8_t x[2][BM][BK_STRIDE];
        struct {
            float g[16][BN];
            float u[16][BN];
        } epi;
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_sorted_f32[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[p0 + tid]);
            s_wt[tid]        = wts_sorted_f32[p0 + tid];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g[M_TILES][N_TILES];
    v8i32 acc_u[M_TILES][N_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
            acc_g[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
            acc_u[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const uint32_t nt_k = H >> 4;
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);

    uint32_t row_w_arr[N_TILES];
    const uint32_t* wg_row_ptr[N_TILES];
    const uint32_t* wu_row_ptr[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        row_w_arr[ns]  = n0 + n_wave * 32u + ns * 16u;
        wg_row_ptr[ns] = exp_st + static_cast<uint64_t>(row_w_arr[ns] >> 4) * nt_k * FitqTraits<CT>::kW;
        wu_row_ptr[ns] = exp_st + static_cast<uint64_t>((I + row_w_arr[ns]) >> 4) * nt_k * FitqTraits<CT>::kW;
    }

    constexpr uint32_t kVecsPerThread = (BM * BK) / (16u * 256u);
    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < H) {
                val = *reinterpret_cast<const uint4*>(
                    a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };

    uint32_t buf = 0u;
    uint4 x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    store_x_regs(0u, x_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (H + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (H - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next[kVecsPerThread];
        if (has_next) prefetch_x_regs((kc + 1u) * BK, x_next);

        uint2 wg_cur[N_TILES], wu_cur[N_TILES];
        const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
        #pragma unroll
        for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
            if (row_w_arr[ns] < I && sub_lim > 0u) {
                wg_cur[ns] = fetch_tile_16x16_regs<CT>(wg_row_ptr[ns] + toff0, lane);
                wu_cur[ns] = fetch_tile_16x16_regs<CT>(wu_row_ptr[ns] + toff0, lane);
            } else {
                wg_cur[ns] = make_uint2(0u, 0u);
                wu_cur[ns] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 wg_nxt[N_TILES], wu_nxt[N_TILES];
            if (ks + 1u < sub_lim) {
                const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                #pragma unroll
                for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                    if (row_w_arr[ns] < I) {
                        wg_nxt[ns] = fetch_tile_16x16_regs<CT>(wg_row_ptr[ns] + toff_n, lane);
                        wu_nxt[ns] = fetch_tile_16x16_regs<CT>(wu_row_ptr[ns] + toff_n, lane);
                    } else {
                        wg_nxt[ns] = make_uint2(0u, 0u);
                        wu_nxt[ns] = make_uint2(0u, 0u);
                    }
                }
            }

            uint2 a_frag[M_TILES];
            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint32_t r_loc = m_wave * (M_TILES * 16u) + ms * 16u + l_idx;
                a_frag[ms] = *reinterpret_cast<const uint2*>(&sh.x[buf][r_loc][k_sub_off]);
            }

            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                uint2 bg = make_uint2(0u, 0u);
                uint2 bu = make_uint2(0u, 0u);
                if (row_w_arr[ns] < I) {
                    bg = unpack_tile_16x16_regs<CT>(wg_cur[ns], lmap);
                    bu = unpack_tile_16x16_regs<CT>(wu_cur[ns], lmap);
                    wg_cur[ns] = wg_nxt[ns];
                    wu_cur[ns] = wu_nxt[ns];
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    acc_g[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], bg, acc_g[ms][ns]);
                    acc_u[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], bu, acc_u[ms][ns]);
                }
            }
        }

        if (has_next) {
            store_x_regs(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    float sg_val[N_TILES], su_val[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        const uint32_t col_g = n0 + n_wave * 32u + ns * 16u + l_idx;
        sg_val[ns] = (col_g < I) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
        su_val[ns] = (col_g < I) ? __half2float(__ushort_as_half(sr_e[I + col_g])) : 0.0f;
    }

    const uint32_t os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    auto emit_strip = [&](uint32_t strip, v8i32 ag_row[N_TILES], v8i32 au_row[N_TILES]) {
        if (strip * 16u >= rows) return;
        const uint32_t strip_mw = strip / M_TILES;
        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                const uint32_t c_loc = n_wave * 32u + ns * 16u + l_idx;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t r_sub = k_half * 8u + j;
                    const uint32_t r_loc = strip * 16u + r_sub;
                    const float ts = s_tok_scale[r_loc];
                    const float tb = s_tok_bias[r_loc];
                    sh.epi.g[r_sub][c_loc] = (256.0f * static_cast<float>(ag_row[ns][j]) - tb) * ts * sg_val[ns];
                    sh.epi.u[r_sub][c_loc] = (256.0f * static_cast<float>(au_row[ns][j]) - tb) * ts * su_val[ns];
                }
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
                wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
                const float wt = s_wt[r_loc];
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r_loc) * I + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < I) {
                        float vg = sh.epi.g[r_sub][col4 + i];
                        float vu = sh.epi.u[r_sub][col4 + i];
                        if (rot_out > 1u) {
                            vg *= fitq_sign_at(os_e, g_col);
                            vu *= fitq_sign_at(os_e, I + g_col);
                        }
                        dst[i] = ink_situ_bf16(vg, vu, wt, gate_cap, up_cap);
                    }
                }
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t mw = 0u; mw < 2u; ++mw) {
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
            emit_strip(mw * M_TILES + ms, acc_g[ms], acc_u[ms]);
        }
    }
}

template <int CT, uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_het_a8_wmma(const int8_t* __restrict__ mid_a8,
                               const float* __restrict__ mid_amax,
                               const int32_t* __restrict__ mid_suma,
                               const int32_t* __restrict__ off_i32,
                               const int32_t* __restrict__ bucket_eids,
                               const uint32_t* __restrict__ w2_slab,
                               const FitqExpertDesc* __restrict__ descs,
                               const uint16_t* __restrict__ w2_srow_f16,
                               const uint32_t* __restrict__ w2_osigns_u32,
                               uint16_t* __restrict__ y_pair_bf16_out,
                               uint32_t H,
                               uint32_t I,
                               uint32_t rot_out) {
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = (BM == 128u) ? 4u : 2u;
    constexpr uint32_t N_TILES = 2u;
    constexpr int32_t  kC256   = FitqTraits<CT>::kC256;

    const uint32_t e     = static_cast<uint32_t>(bucket_eids[blockIdx.z]);
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u;
    union SharedMem {
        int8_t x[2][BM][BK_STRIDE];
        float  epi[16][BN];
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (mid_amax[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc[M_TILES][N_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
            acc[ms][ns] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const uint32_t nt_k = I >> 4;
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);

    uint32_t row_w_arr[N_TILES];
    const uint32_t* w_row_ptr[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        row_w_arr[ns] = n0 + n_wave * 32u + ns * 16u;
        w_row_ptr[ns] = exp_st + static_cast<uint64_t>(row_w_arr[ns] >> 4) * nt_k * FitqTraits<CT>::kW;
    }

    constexpr uint32_t kVecsPerThread = (BM * BK) / (16u * 256u);
    auto prefetch_x_regs = [&](uint32_t k_off, uint4 out_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows && (k_off + c_loc) < I) {
                val = *reinterpret_cast<const uint4*>(
                    mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
            }
            out_regs[i] = val;
        }
    };
    auto store_x_regs = [&](uint32_t buf_idx, const uint4 in_regs[kVecsPerThread]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecsPerThread; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };

    uint32_t buf = 0u;
    uint4 x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    store_x_regs(0u, x_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (I + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (I - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next[kVecsPerThread];
        if (has_next) prefetch_x_regs((kc + 1u) * BK, x_next);

        uint2 w_cur[N_TILES];
        const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
        #pragma unroll
        for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
            w_cur[ns] = (row_w_arr[ns] < H && sub_lim > 0u)
                ? fetch_tile_16x16_regs<CT>(w_row_ptr[ns] + toff0, lane)
                : make_uint2(0u, 0u);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 w_nxt[N_TILES];
            if (ks + 1u < sub_lim) {
                const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                #pragma unroll
                for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                    w_nxt[ns] = (row_w_arr[ns] < H)
                        ? fetch_tile_16x16_regs<CT>(w_row_ptr[ns] + toff_n, lane)
                        : make_uint2(0u, 0u);
                }
            }

            uint2 a_frag[M_TILES];
            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint32_t r_loc = m_wave * (M_TILES * 16u) + ms * 16u + l_idx;
                a_frag[ms] = *reinterpret_cast<const uint2*>(&sh.x[buf][r_loc][k_sub_off]);
            }

            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                uint2 b_frag = make_uint2(0u, 0u);
                if (row_w_arr[ns] < H) {
                    b_frag = unpack_tile_16x16_regs<CT>(w_cur[ns], lmap);
                    w_cur[ns] = w_nxt[ns];
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    acc[ms][ns] = fitq_wmma_i32_iu8(a_frag[ms], b_frag, acc[ms][ns]);
                }
            }
        }

        if (has_next) {
            store_x_regs(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    float sr_val[N_TILES];
    #pragma unroll
    for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
        const uint32_t col_g = n0 + n_wave * 32u + ns * 16u + l_idx;
        sr_val[ns] = (col_g < H) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    }

    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    auto emit_strip = [&](uint32_t strip, v8i32 acc_row[N_TILES]) {
        if (strip * 16u >= rows) return;
        const uint32_t strip_mw = strip / M_TILES;
        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                const uint32_t c_loc = n_wave * 32u + ns * 16u + l_idx;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t r_sub = k_half * 8u + j;
                    const uint32_t r_loc = strip * 16u + r_sub;
                    const float centered = 256.0f * static_cast<float>(acc_row[ns][j]) - s_tok_bias[r_loc];
                    sh.epi[r_sub][c_loc] = centered * s_tok_scale[r_loc] * sr_val[ns];
                }
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc < rows) {
                wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(p0 + r_loc) * H + n0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = n0 + col4 + i;
                    if (g_col < H) {
                        float v = sh.epi[r_sub][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                        dst[i] = f2bf_rne(v);
                    }
                }
            }
        }
        lds_barrier();
    };
    #pragma unroll
    for (uint32_t mw = 0u; mw < 2u; ++mw) {
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
            emit_strip(mw * M_TILES + ms, acc[ms]);
        }
    }
}

// ============================================================================
// 4. Single-Launch Concurrent Het MoE `BM = 16` INT8 WMMA (Batched Decode `B >= 8`)
// ============================================================================
// Grid: `(num_n_blocks, ceil(max_rows/16), num_experts)` — 1 launch instead of 7 bucketed
// launches, empty experts early-exit in 1 instruction, 8 N-waves x 1 M-tile (`acc_g/acc_u`
// = 16 VGPRs for `w13`, `acc` = 8 VGPRs for `w2` -> `PRIV=0`), 100% 0-bit-diff with SIMT!

inline constexpr int32_t kFitqWmmaC256Table[7] = {
    FitqTraits<0>::kC256, FitqTraits<1>::kC256, FitqTraits<2>::kC256,
    FitqTraits<3>::kC256, FitqTraits<4>::kC256, FitqTraits<5>::kC256,
    FitqTraits<6>::kC256
};

template <int CT>
__device__ __forceinline__ void fitq_wmma_bm16_w13_kloop(const int8_t* __restrict__ a_sorted_i8,
                                                         const uint32_t* __restrict__ exp_st,
                                                         int8_t (&sh_x)[2][16][80],
                                                         uint32_t p0,
                                                         uint32_t rows,
                                                         uint32_t H,
                                                         uint32_t I,
                                                         uint32_t row_w,
                                                         uint32_t tid,
                                                         uint32_t lane,
                                                         uint32_t l_idx,
                                                         uint32_t k_half,
                                                         v8i32& acc_g,
                                                         v8i32& acc_u) {
    constexpr uint32_t BK = 64u;
    const uint32_t nt_k   = H >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* wg_row_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* wu_row_ptr = exp_st + static_cast<uint64_t>((I + row_w) >> 4) * nt_k * FitqTraits<CT>::kW;

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 64u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            if (r_loc < rows && (k_off + c_loc) < H) {
                val = *reinterpret_cast<const uint4*>(
                    a_sorted_i8 + static_cast<uint64_t>(p0 + r_loc) * H + k_off + c_loc);
            }
        }
        return val;
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        if (tid < 64u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh_x[buf_idx][r_loc][c_loc]) = v;
        }
    };

    uint32_t buf = 0u;
    store_x(0u, prefetch_x(0u));
    lds_barrier();

    const uint32_t num_k_chunks = (H + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (H - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = prefetch_x((kc + 1u) * BK);

        uint2 wg_cur = make_uint2(0u, 0u);
        uint2 wu_cur = make_uint2(0u, 0u);
        if (row_w < I && sub_lim > 0u) {
            const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
            wg_cur = fetch_tile_16x16_regs<CT>(wg_row_ptr + toff0, lane);
            wu_cur = fetch_tile_16x16_regs<CT>(wu_row_ptr + toff0, lane);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 wg_nxt = make_uint2(0u, 0u);
            uint2 wu_nxt = make_uint2(0u, 0u);
            if (ks + 1u < sub_lim && row_w < I) {
                const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                wg_nxt = fetch_tile_16x16_regs<CT>(wg_row_ptr + toff_n, lane);
                wu_nxt = fetch_tile_16x16_regs<CT>(wu_row_ptr + toff_n, lane);
            }

            const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][k_sub_off]);
            if (row_w < I) {
                const uint2 bg = unpack_tile_16x16_regs<CT>(wg_cur, lmap);
                const uint2 bu = unpack_tile_16x16_regs<CT>(wu_cur, lmap);
                wg_cur = wg_nxt;
                wu_cur = wu_nxt;
                acc_g = fitq_wmma_i32_iu8(a_frag, bg, acc_g);
                acc_u = fitq_wmma_i32_iu8(a_frag, bu, acc_u);
            }
        }

        if (has_next) {
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }
}

template <int CT>
__device__ __forceinline__ void fitq_wmma_bm16_w2_kloop(const int8_t* __restrict__ mid_a8,
                                                        const uint32_t* __restrict__ exp_st,
                                                        int8_t (&sh_x)[2][16][80],
                                                        uint32_t p0,
                                                        uint32_t rows,
                                                        uint32_t H,
                                                        uint32_t I,
                                                        uint32_t row_w,
                                                        uint32_t tid,
                                                        uint32_t lane,
                                                        uint32_t l_idx,
                                                        uint32_t k_half,
                                                        v8i32& acc) {
    constexpr uint32_t BK = 64u;
    const uint32_t nt_k   = I >> 4;
    const auto lmap       = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w_row_ptr = exp_st + static_cast<uint64_t>(row_w >> 4) * nt_k * FitqTraits<CT>::kW;

    auto prefetch_x = [&](uint32_t k_off) -> uint4 {
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 64u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            if (r_loc < rows && (k_off + c_loc) < I) {
                val = *reinterpret_cast<const uint4*>(
                    mid_a8 + static_cast<uint64_t>(p0 + r_loc) * I + k_off + c_loc);
            }
        }
        return val;
    };
    auto store_x = [&](uint32_t buf_idx, uint4 v) {
        if (tid < 64u) {
            const uint32_t r_loc = tid >> 2;
            const uint32_t c_loc = (tid & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh_x[buf_idx][r_loc][c_loc]) = v;
        }
    };

    uint32_t buf = 0u;
    store_x(0u, prefetch_x(0u));
    lds_barrier();

    const uint32_t num_k_chunks = (I + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (I - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = prefetch_x((kc + 1u) * BK);

        uint2 w_cur = make_uint2(0u, 0u);
        if (row_w < H && sub_lim > 0u) {
            const uint64_t toff0 = static_cast<uint64_t>(k_base >> 4) * FitqTraits<CT>::kW;
            w_cur = fetch_tile_16x16_regs<CT>(w_row_ptr + toff0, lane);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks >= sub_lim) break;
            const uint32_t k_sub_off = ks * 16u + (k_half << 3);

            uint2 w_nxt = make_uint2(0u, 0u);
            if (ks + 1u < sub_lim && row_w < H) {
                const uint64_t toff_n = static_cast<uint64_t>((k_base >> 4) + ks + 1u) * FitqTraits<CT>::kW;
                w_nxt = fetch_tile_16x16_regs<CT>(w_row_ptr + toff_n, lane);
            }

            const uint2 a_frag = *reinterpret_cast<const uint2*>(&sh_x[buf][l_idx][k_sub_off]);
            if (row_w < H) {
                const uint2 b_frag = unpack_tile_16x16_regs<CT>(w_cur, lmap);
                w_cur = w_nxt;
                acc = fitq_wmma_i32_iu8(a_frag, b_frag, acc);
            }
        }

        if (has_next) {
            store_x(next_buf, x_next);
            lds_barrier();
            buf = next_buf;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_a8_wmma_bm16_all(const int8_t* __restrict__ a_sorted_i8,
                                         const float* __restrict__ amax_sorted_f32,
                                         const int32_t* __restrict__ suma_sorted_i32,
                                         const float* __restrict__ wts_sorted_f32,
                                         const int32_t* __restrict__ off_i32,
                                         const uint32_t* __restrict__ w13_slab,
                                         const FitqExpertDesc* __restrict__ descs,
                                         const uint16_t* __restrict__ w13_srow_f16,
                                         const uint32_t* __restrict__ w13_osigns_u32,
                                         uint16_t* __restrict__ mid_bf16_out,
                                         uint32_t H,
                                         uint32_t I,
                                         uint32_t rot_out,
                                         float gate_cap,
                                         float up_cap) {
    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 128u;

    const uint32_t e     = blockIdx.z;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= I) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;
    const uint32_t N2   = I * 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        int8_t x[2][16][80];
        struct {
            float g[16][128];
            float u[16][128];
        } epi;
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];
    __shared__ float s_wt[BM];

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_sorted_f32[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(suma_sorted_i32[p0 + tid]);
            s_wt[tid]        = wts_sorted_f32[p0 + tid];
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
            s_wt[tid]        = 0.0f;
        }
    }

    v8i32 acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc_u = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* exp_st = w13_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    switch (ct) {
        case 0u: fitq_wmma_bm16_w13_kloop<0>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 1u: fitq_wmma_bm16_w13_kloop<1>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 2u: fitq_wmma_bm16_w13_kloop<2>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 3u: fitq_wmma_bm16_w13_kloop<3>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 4u: fitq_wmma_bm16_w13_kloop<4>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 5u: fitq_wmma_bm16_w13_kloop<5>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        case 6u: fitq_wmma_bm16_w13_kloop<6>(a_sorted_i8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc_g, acc_u); break;
        default: break;
    }

    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const uint32_t col_g = row_w + l_idx;
    const float sg_val = (col_g < I) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;
    const float su_val = (col_g < I) ? __half2float(__ushort_as_half(sr_e[I + col_g])) : 0.0f;

    const uint32_t os_stride = (N2 + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const float ts = s_tok_scale[r_sub];
            const float tb = s_tok_bias[r_sub];
            sh.epi.g[r_sub][c_loc] = (256.0f * static_cast<float>(acc_g[j]) - tb) * ts * sg_val;
            sh.epi.u[r_sub][c_loc] = (256.0f * static_cast<float>(acc_u[j]) - tb) * ts * su_val;
        }
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t r_sub = wave; r_sub < BM; r_sub += 8u) {
        if (r_sub < rows) {
            wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
            wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
            const float wt = s_wt[r_sub];
            const uint32_t col4 = lane * 4u;
            uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(p0 + r_sub) * I + n0 + col4;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t g_col = n0 + col4 + i;
                if (g_col < I) {
                    float vg = sh.epi.g[r_sub][col4 + i];
                    float vu = sh.epi.u[r_sub][col4 + i];
                    if (rot_out > 1u) {
                        vg *= fitq_sign_at(os_e, g_col);
                        vu *= fitq_sign_at(os_e, I + g_col);
                    }
                    dst[i] = ink_situ_bf16(vg, vu, wt, gate_cap, up_cap);
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_het_a8_wmma_bm16_all(const int8_t* __restrict__ mid_a8,
                                        const float* __restrict__ mid_amax,
                                        const int32_t* __restrict__ mid_suma,
                                        const int32_t* __restrict__ off_i32,
                                        const uint32_t* __restrict__ w2_slab,
                                        const FitqExpertDesc* __restrict__ descs,
                                        const uint16_t* __restrict__ w2_srow_f16,
                                        const uint32_t* __restrict__ w2_osigns_u32,
                                        uint16_t* __restrict__ y_pair_bf16_out,
                                        uint32_t H,
                                        uint32_t I,
                                        uint32_t rot_out) {
    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 128u;

    const uint32_t e     = blockIdx.z;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    const uint32_t m_off = blockIdx.y * BM;
    if (s0 + m_off >= s1) return;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= H) return;

    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t rows = min(BM, s1 - (s0 + m_off));
    const uint32_t p0   = s0 + m_off;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    union SharedMem {
        int8_t x[2][16][80];
        float  epi[16][128];
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const int32_t kC256 = kFitqWmmaC256Table[ct];
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (mid_amax[p0 + tid] / 127.0f) * desc.unit * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(mid_suma[p0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* exp_st = w2_slab + desc.payload_offset_u32;
    const uint32_t  row_w  = n0 + wave * 16u;

    switch (ct) {
        case 0u: fitq_wmma_bm16_w2_kloop<0>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 1u: fitq_wmma_bm16_w2_kloop<1>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 2u: fitq_wmma_bm16_w2_kloop<2>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 3u: fitq_wmma_bm16_w2_kloop<3>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 4u: fitq_wmma_bm16_w2_kloop<4>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 5u: fitq_wmma_bm16_w2_kloop<5>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        case 6u: fitq_wmma_bm16_w2_kloop<6>(mid_a8, exp_st, sh.x, p0, rows, H, I, row_w, tid, lane, l_idx, k_half, acc); break;
        default: break;
    }

    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
    const uint32_t col_g = row_w + l_idx;
    const float sr_val = (col_g < H) ? __half2float(__ushort_as_half(sr_e[col_g])) : 0.0f;

    const uint32_t os_stride = (H + 31u) >> 5;
    const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;

    lds_barrier();
    {
        const uint32_t c_loc = wave * 16u + l_idx;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const float centered = 256.0f * static_cast<float>(acc[j]) - s_tok_bias[r_sub];
            sh.epi[r_sub][c_loc] = centered * s_tok_scale[r_sub] * sr_val;
        }
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t r_sub = wave; r_sub < BM; r_sub += 8u) {
        if (r_sub < rows) {
            wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(p0 + r_sub) * H + n0 + col4;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t g_col = n0 + col4 + i;
                if (g_col < H) {
                    float v = sh.epi[r_sub][col4 + i];
                    if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                    dst[i] = f2bf_rne(v);
                }
            }
        }
    }
}

} // namespace

// ============================================================================
// Public Host Launchers
// ============================================================================

void launch_fitq_dense_a8_wmma(void* stream,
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
    const uint32_t gx = (p.N + 127u) / 128u;
    const bool use_bm16 = (p.M <= 16u);
    const bool use_bm64 = (!use_bm16 && p.M <= 64u);
    const uint32_t gy = use_bm16 ? ((p.M + 15u) / 16u)
                      : (use_bm64 ? ((p.M + 63u) / 64u) : ((p.M + 127u) / 128u));
    const uint32_t ld_out = (p.out_stride > 0u) ? p.out_stride : p.N;

    auto run = [&]<int CT, bool IS_P8>() {
        if (use_bm16) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma_bm16<CT, IS_P8>),
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               w_payload,
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               y_bf16_out,
                               p.M, p.N, p.K, p.rot_out, p.unit, p.out_is_f32, ld_out);
        } else if (use_bm64) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma<CT, IS_P8, 64u>),
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               w_payload,
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               y_bf16_out,
                               p.M, p.N, p.K, p.rot_out, p.unit, p.out_is_f32, ld_out);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma<CT, IS_P8, 128u>),
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               w_payload,
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               y_bf16_out,
                               p.M, p.N, p.K, p.rot_out, p.unit, p.out_is_f32, ld_out);
        }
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

void launch_fitq_moe_w13_a8_wmma(void* stream,
                                 const void* a_sorted_i8,
                                 const void* amax_sorted_f32,
                                 const void* suma_sorted_i32,
                                 const void* wts_sorted_f32,
                                 const void* off_i32,
                                 const void* w13_payload,
                                 const void* w13_srow_f16,
                                 const void* w13_osigns_u32,
                                 const void* w2_sign_in_u32,
                                 uint32_t w2_rot_in,
                                 void* mid_bf16_tmp,
                                 void* mid_a8_out,
                                 void* mid_amax_out,
                                 void* mid_suma_out,
                                 uint32_t total_pairs,
                                 uint32_t max_rows_per_expert,
                                 const FitqMoeParams& p) {
    if (total_pairs == 0u || max_rows_per_expert == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (p.inter_size + 127u) / 128u;
    // Always use `BM = 64` for dual gate+up w13 so 2*(2*2)=8 v8i32 accs stay at 64 VGPRs (`PRIV=0`, 2 WGs/CU)!
    const uint32_t gy = (max_rows_per_expert + 63u) / 64u;
    auto run = [&]<int CT, bool IS_P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_a8_wmma<CT, IS_P8, 64u>),
                           dim3(gx, gy, p.num_experts), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_sorted_i8),
                           static_cast<const float*>(amax_sorted_f32),
                           static_cast<const int32_t*>(suma_sorted_i32),
                           static_cast<const float*>(wts_sorted_f32),
                           static_cast<const int32_t*>(off_i32),
                           w13_payload,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           p.hidden_size, p.inter_size,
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
    launch_fitq_rotate_quant_a8_expert(stream, mid_bf16_tmp, off_i32,
                                       /*is_grouped_off=*/true, p.num_experts,
                                       w2_sign_in_u32, mid_a8_out, mid_amax_out, mid_suma_out,
                                       total_pairs, p.inter_size, w2_rot_in);
}

void launch_fitq_moe_w2_a8_wmma(void* stream,
                                const void* mid_a8,
                                const void* mid_amax,
                                const void* mid_suma,
                                const void* off_i32,
                                const void* w2_payload,
                                const void* w2_srow_f16,
                                const void* w2_osigns_u32,
                                void* y_pair_bf16_out,
                                uint32_t max_rows_per_expert,
                                const FitqMoeParams& p) {
    if (max_rows_per_expert == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (p.hidden_size + 127u) / 128u;
    const bool use_bm64 = (max_rows_per_expert <= 64u);
    const uint32_t gy = use_bm64 ? ((max_rows_per_expert + 63u) / 64u)
                                 : ((max_rows_per_expert + 127u) / 128u);
    auto run = [&]<int CT, bool IS_P8>() {
        if (use_bm64) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_a8_wmma<CT, IS_P8, 64u>),
                               dim3(gx, gy, p.num_experts), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(off_i32),
                               w2_payload,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               static_cast<uint16_t*>(y_pair_bf16_out),
                               p.hidden_size, p.inter_size, p.rot_out, p.unit);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_a8_wmma<CT, IS_P8, 128u>),
                               dim3(gx, gy, p.num_experts), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(off_i32),
                               w2_payload,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               static_cast<uint16_t*>(y_pair_bf16_out),
                               p.hidden_size, p.inter_size, p.rot_out, p.unit);
        }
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

void launch_fitq_moe_w13_het_a8_wmma(void* stream,
                                     const void* a_sorted_i8,
                                     const void* amax_sorted_f32,
                                     const void* suma_sorted_i32,
                                     const void* wts_sorted_f32,
                                     const void* off_i32,
                                     const void* w13_slab_u32,
                                     const FitqExpertDesc* w13_descs_dev,
                                     const uint32_t bucket_counts[kFitqNumCodeTypes],
                                     const void* const bucket_eids_dev[kFitqNumCodeTypes],
                                     const void* w13_srow_f16,
                                     const void* w13_osigns_u32,
                                     const void* w2_sign_in_u32,
                                     uint32_t w2_rot_in,
                                     void* mid_bf16_tmp,
                                     void* mid_a8_out,
                                     void* mid_amax_out,
                                     void* mid_suma_out,
                                     uint32_t total_pairs,
                                     uint32_t max_rows_per_expert,
                                     const FitqMoeParams& p) {
    if (total_pairs == 0u || max_rows_per_expert == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (p.inter_size + 127u) / 128u;
    if (max_rows_per_expert <= 16u) {
        // Single-launch concurrent heterogeneous BM=16 INT8 WMMA across ALL experts!
        hipLaunchKernelGGL(k_fitq_moe_w13_het_a8_wmma_bm16_all,
                           dim3(gx, 1u, p.num_experts), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_sorted_i8),
                           static_cast<const float*>(amax_sorted_f32),
                           static_cast<const int32_t*>(suma_sorted_i32),
                           static_cast<const float*>(wts_sorted_f32),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           p.hidden_size, p.inter_size,
                           p.rot_out, p.gate_cap, p.up_cap);
    } else {
        const uint32_t gy = (max_rows_per_expert + 63u) / 64u;
        auto run = [&]<int CT>() {
            const uint32_t cnt = bucket_counts[CT];
            if (cnt == 0u || bucket_eids_dev[CT] == nullptr) return;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_wmma<CT, 64u>),
                               dim3(gx, gy, cnt), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_sorted_i8),
                               static_cast<const float*>(amax_sorted_f32),
                               static_cast<const int32_t*>(suma_sorted_i32),
                               static_cast<const float*>(wts_sorted_f32),
                               static_cast<const int32_t*>(off_i32),
                               static_cast<const int32_t*>(bucket_eids_dev[CT]),
                               static_cast<const uint32_t*>(w13_slab_u32),
                               w13_descs_dev,
                               static_cast<const uint16_t*>(w13_srow_f16),
                               static_cast<const uint32_t*>(w13_osigns_u32),
                               static_cast<uint16_t*>(mid_bf16_tmp),
                               p.hidden_size, p.inter_size,
                               p.rot_out, p.gate_cap, p.up_cap);
        };
        run.template operator()<0>();
        run.template operator()<1>();
        run.template operator()<2>();
        run.template operator()<3>();
        run.template operator()<4>();
        run.template operator()<5>();
        run.template operator()<6>();
    }

    launch_fitq_rotate_quant_a8_expert(stream, mid_bf16_tmp, off_i32,
                                       /*is_grouped_off=*/true, p.num_experts,
                                       w2_sign_in_u32, mid_a8_out, mid_amax_out, mid_suma_out,
                                       total_pairs, p.inter_size, w2_rot_in);
}

void launch_fitq_moe_w2_het_a8_wmma(void* stream,
                                    const void* mid_a8,
                                    const void* mid_amax,
                                    const void* mid_suma,
                                    const void* off_i32,
                                    const void* w2_slab_u32,
                                    const FitqExpertDesc* w2_descs_dev,
                                    const uint32_t bucket_counts[kFitqNumCodeTypes],
                                    const void* const bucket_eids_dev[kFitqNumCodeTypes],
                                    const void* w2_srow_f16,
                                    const void* w2_osigns_u32,
                                    void* y_pair_bf16_out,
                                    uint32_t max_rows_per_expert,
                                    const FitqMoeParams& p) {
    if (max_rows_per_expert == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (p.hidden_size + 127u) / 128u;
    if (max_rows_per_expert <= 16u) {
        // Single-launch concurrent heterogeneous BM=16 INT8 WMMA across ALL experts!
        hipLaunchKernelGGL(k_fitq_moe_w2_het_a8_wmma_bm16_all,
                           dim3(gx, 1u, p.num_experts), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const float*>(mid_amax),
                           static_cast<const int32_t*>(mid_suma),
                           static_cast<const int32_t*>(off_i32),
                           static_cast<const uint32_t*>(w2_slab_u32),
                           w2_descs_dev,
                           static_cast<const uint16_t*>(w2_srow_f16),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           static_cast<uint16_t*>(y_pair_bf16_out),
                           p.hidden_size, p.inter_size, p.rot_out);
        return;
    }
    const bool use_bm64 = (max_rows_per_expert <= 64u);
    const uint32_t gy = use_bm64 ? ((max_rows_per_expert + 63u) / 64u)
                                 : ((max_rows_per_expert + 127u) / 128u);
    auto run = [&]<int CT>() {
        const uint32_t cnt = bucket_counts[CT];
        if (cnt == 0u || bucket_eids_dev[CT] == nullptr) return;
        if (use_bm64) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma<CT, 64u>),
                               dim3(gx, gy, cnt), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(off_i32),
                               static_cast<const int32_t*>(bucket_eids_dev[CT]),
                               static_cast<const uint32_t*>(w2_slab_u32),
                               w2_descs_dev,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               static_cast<uint16_t*>(y_pair_bf16_out),
                               p.hidden_size, p.inter_size, p.rot_out);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_a8_wmma<CT, 128u>),
                               dim3(gx, gy, cnt), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(off_i32),
                               static_cast<const int32_t*>(bucket_eids_dev[CT]),
                               static_cast<const uint32_t*>(w2_slab_u32),
                               w2_descs_dev,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               static_cast<uint16_t*>(y_pair_bf16_out),
                               p.hidden_size, p.inter_size, p.rot_out);
        }
    };
    run.template operator()<0>();
    run.template operator()<1>();
    run.template operator()<2>();
    run.template operator()<3>();
    run.template operator()<4>();
    run.template operator()<5>();
    run.template operator()<6>();
}

// ============================================================================
// 5. BF16 WMMA Small Exact Projection (`sink_proj [24, 2304]`, `kv_taps [32, 2304]`)
// ============================================================================
namespace {

typedef __bf16 fitq_v8bf16 __attribute__((ext_vector_type(8)));
typedef float  fitq_v8f32  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ fitq_v8f32 fitq_wmma_bf16_16x16x16(fitq_v8bf16 a, fitq_v8bf16 b, fitq_v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

__global__ __launch_bounds__(256, 2)
void k_fitq_small_bf16_proj_wmma(const uint16_t* __restrict__ x_bf16,
                                 const uint16_t* __restrict__ w_bf16,
                                 uint16_t* __restrict__ y_bf16,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K) {
    constexpr uint32_t BM        = 64u;
    constexpr uint32_t BN        = 32u;
    constexpr uint32_t BK        = 32u;
    constexpr uint32_t BK_STRIDE = BK + 8u; // 40 bf16 = 80 B/row -> conflict-free LDS

    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;
    if (m0 >= M || n0 >= N) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 1; // 0..3
    const uint32_t n_wave = wave & 1u; // 0..1
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    __shared__ uint16_t sh_x[2][BM][BK_STRIDE];
    __shared__ uint16_t sh_w[2][BN][BK_STRIDE];

    const uint32_t rows = min(BM, M - m0);
    const uint32_t xr_l = tid >> 2;
    const uint32_t xc_l = (tid & 3u) << 3;
    const uint32_t wr_l = tid >> 2;
    const uint32_t wc_l = (tid & 3u) << 3;

    auto load_x = [&](uint32_t k_off) -> uint4 {
        if (xr_l < rows && (k_off + xc_l) < K) {
            return *reinterpret_cast<const uint4*>(
                x_bf16 + static_cast<uint64_t>(m0 + xr_l) * K + k_off + xc_l);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_w = [&](uint32_t k_off) -> uint4 {
        if (tid < 128u && (n0 + wr_l) < N && (k_off + wc_l) < K) {
            return *reinterpret_cast<const uint4*>(
                w_bf16 + static_cast<uint64_t>(n0 + wr_l) * K + k_off + wc_l);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    uint32_t buf = 0u;
    *reinterpret_cast<uint4*>(&sh_x[0][xr_l][xc_l]) = load_x(0u);
    if (tid < 128u) {
        *reinterpret_cast<uint4*>(&sh_w[0][wr_l][wc_l]) = load_w(0u);
    }
    lds_barrier();

    fitq_v8f32 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t num_kc = (K + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_kc; ++kc) {
        const uint32_t next_buf = buf ^ 1u;
        const bool has_next = (kc + 1u < num_kc);
        uint4 x_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            x_nxt = load_x((kc + 1u) * BK);
            w_nxt = load_w((kc + 1u) * BK);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t ko = ks * 16u + (k_half << 3);
            const uint4 ax = *reinterpret_cast<const uint4*>(&sh_x[buf][m_wave * 16u + l_idx][ko]);
            const uint4 bx = *reinterpret_cast<const uint4*>(&sh_w[buf][n_wave * 16u + l_idx][ko]);
            acc = fitq_wmma_bf16_16x16x16(__builtin_bit_cast(fitq_v8bf16, ax),
                                          __builtin_bit_cast(fitq_v8bf16, bx),
                                          acc);
        }

        if (has_next) {
            *reinterpret_cast<uint4*>(&sh_x[next_buf][xr_l][xc_l]) = x_nxt;
            if (tid < 128u) {
                *reinterpret_cast<uint4*>(&sh_w[next_buf][wr_l][wc_l]) = w_nxt;
            }
            lds_barrier();
            buf = next_buf;
        }
    }

    const uint32_t col_g = n0 + n_wave * 16u + l_idx;
    if (col_g < N) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_g = m0 + m_wave * 16u + k_half * 8u + j;
            if (row_g < M) {
                y_bf16[static_cast<uint64_t>(row_g) * N + col_g] = f2bf_rne(acc[j]);
            }
        }
    }
}

} // namespace

void launch_fitq_small_bf16_proj_wmma(void* stream,
                                      const void* x_bf16,
                                      const void* w_bf16,
                                      void* out_y_bf16,
                                      uint32_t M,
                                      uint32_t N,
                                      uint32_t K) {
    if (M == 0u || N == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (N + 31u) / 32u;
    const uint32_t gy = (M + 63u) / 64u;
    hipLaunchKernelGGL(k_fitq_small_bf16_proj_wmma,
                       dim3(gx, gy), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const uint16_t*>(w_bf16),
                       static_cast<uint16_t*>(out_y_bf16),
                       M, N, K);
}

} // namespace magneto::kernels
