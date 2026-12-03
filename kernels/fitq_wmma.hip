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
                          uint16_t* __restrict__ y_bf16_out,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K,
                          uint32_t rot_out,
                          float unit) {
    constexpr uint32_t BN      = 128u;
    constexpr uint32_t BK      = 64u;
    constexpr uint32_t M_TILES = (BM == 128u) ? 4u : 2u; // per M-wave (2 M-waves total)
    constexpr uint32_t N_TILES = 2u;                     // per N-wave (4 N-waves total -> 4*32 = 128)
    constexpr int32_t  kC256   = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;

    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;
    if (m0 >= M || n0 >= N) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2; // 0..1
    const uint32_t n_wave = wave & 3u; // 0..3
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;

    constexpr uint32_t BK_STRIDE = BK + 16u; // 80 B/row -> conflict-free LDS banks!
    union SharedMem {
        int8_t x[2][BM][BK_STRIDE];
        float  epi[16][BN];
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
            *reinterpret_cast<uint4*>(&sh.x[buf_idx][r_loc][c_loc]) = in_regs[i];
        }
    };

    // Prime buffer 0 + prefetch first weight tiles
    uint32_t buf = 0u;
    uint4 x_regs[kVecsPerThread];
    prefetch_x_regs(0u, x_regs);
    store_x_regs(0u, x_regs);
    lds_barrier();

    const uint32_t num_k_chunks = (K + BK - 1u) / BK;
    for (uint32_t kc = 0u; kc < num_k_chunks; ++kc) {
        const uint32_t k_base   = kc * BK;
        const uint32_t next_buf = buf ^ 1u;
        const uint32_t sub_lim  = min(4u, (K - k_base) >> 4);
        const bool     has_next = (kc + 1u < num_k_chunks);

        // Issue global X_i8 loads for `kc + 1` into registers NOW so DRAM latency hides behind 32 WMMAs!
        uint4 x_next[kVecsPerThread];
        if (has_next) {
            prefetch_x_regs((kc + 1u) * BK, x_next);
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
                a_frag[ms] = *reinterpret_cast<const uint2*>(&sh.x[buf][r_loc][k_sub_off]);
            }

            #pragma unroll
            for (uint32_t ns = 0u; ns < N_TILES; ++ns) {
                uint2 b_frag = make_uint2(0u, 0u);
                if (row_w_arr[ns] < N) {
                    if constexpr (IS_PLAIN8) {
                        b_frag = load_plain8_tile_16x16_wave32(p8_u8, K, row_w_arr[ns], k_base + ks * 16u, lane);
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
                wave32_hadamard_lds_128(sh.epi[r_sub], lane, rot_out);
                const uint32_t col4 = lane * 4u;
                uint16_t* dst = y_bf16_out + static_cast<uint64_t>(m0 + r_loc) * N + n0 + col4;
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
                        bg = load_plain8_tile_16x16_wave32(exp_p8, H, row_w_arr[ns], k_base + ks * 16u, lane);
                        bu = load_plain8_tile_16x16_wave32(exp_p8, H, I + row_w_arr[ns], k_base + ks * 16u, lane);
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
                wave32_hadamard_lds_128(sh.epi.g[r_sub], lane, rot_out);
                wave32_hadamard_lds_128(sh.epi.u[r_sub], lane, rot_out);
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
                        b_frag = load_plain8_tile_16x16_wave32(exp_p8, I, row_w_arr[ns], k_base + ks * 16u, lane);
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
                wave32_hadamard_lds_128(sh.epi[r_sub], lane, rot_out);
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
    const bool use_bm64 = (p.M <= 64u);
    const uint32_t gy = use_bm64 ? ((p.M + 63u) / 64u) : ((p.M + 127u) / 128u);

    auto run = [&]<int CT, bool IS_P8>() {
        if (use_bm64) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma<CT, IS_P8, 64u>),
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               w_payload,
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               static_cast<uint16_t*>(y_bf16_out),
                               p.M, p.N, p.K, p.rot_out, p.unit);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_wmma<CT, IS_P8, 128u>),
                               dim3(gx, gy), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               w_payload,
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               static_cast<uint16_t*>(y_bf16_out),
                               p.M, p.N, p.K, p.rot_out, p.unit);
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

} // namespace magneto::kernels
