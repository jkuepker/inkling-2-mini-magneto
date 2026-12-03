#pragma once

// kernels/fitq_launchers.hpp — Pure-C++20 Host-Callable Launchers for FITQ v1.0 `gfx1201` Kernels
//
// ZERO `<hip/hip_runtime.h>` leakage: safe to include from any pure C++20 host TU.
// Implemented across:
//   - `kernels/moe_fitq.hip`  (IEEE-strict `-O3 -fno-fast-math -ffp-contract=off`):
//       G0 ring/tile conformance, `R_in`+A8 quantizer (`rot_in` 1..4096), SIMT A8 (`v_dot4_i32_iu8`)
//       & A16 dense/MoE decode (`R=1..16`, `rot_out` 1..128), `int8row`/`packedrow` GPU lookup.
//   - `kernels/fitq_wmma.hip` (fast-math `-O3 -ffast-math -ffp-contract=fast`, `g_inv=0`):
//       High-throughput `v_wmma_i32_16x16x16_iu8` (383 TOPS RDNA 4) dense & grouped MoE prefill
//       with direct register-decoded FITQ weight tiles (zero weight LDS) and fused `R_out^{-1}`.

#include "magneto/fitq.hpp"
#include "magneto/types.hpp"

#include <cstdint>

namespace magneto::kernels {

struct FitqDenseParams {
    uint32_t M       = 1;   // token rows
    uint32_t N       = 0;   // output features (multiple of 16)
    uint32_t K       = 0;   // input features (multiple of 16)
    uint32_t rot_in  = 1;   // power of 2 in [1..4096]
    uint32_t rot_out = 1;   // power of 2 in [1..128]
    float    unit    = 1.0f;// per-record fp32 unit (ignored for Plain8)
    FitqStorageKind kind = FitqStorageKind::Packed;
    FitqCodeType    code = FitqCodeType::T3;
};

struct FitqMoeParams {
    uint32_t num_rows    = 1;
    uint32_t num_experts = kNumExperts;
    uint32_t topk        = kTopKExperts;
    uint32_t hidden_size = kHiddenSize;
    uint32_t inter_size  = kIntermediateSize;
    uint32_t rot_in      = 128; // power of 2 in [1..4096]
    uint32_t rot_out     = 128; // power of 2 in [1..128]
    float    unit        = 1.0f;
    float    gate_cap    = kMlpGateSoftcap;
    float    up_cap      = kMlpUpSoftcap;
    FitqStorageKind kind = FitqStorageKind::Packed;
    FitqCodeType    code = FitqCodeType::T3;
};

// 1. G0 GPU Conformance: decode `num_rings` rings of `nvals = 32*m` values on GPU (all 7 code types).
void launch_fitq_decode_rings(void* stream,
                              const void* streams_u32,
                              void* q_out_u8,
                              FitqCodeType code,
                              uint32_t nvals,
                              uint32_t num_rings);

// 2. Fused Input Rotation `R_in` (`rot_in` in 1..4096) + Dynamic A8 Quantization (§9.2):
//    `x_bf16 [M, K]` -> `a_i8 [M, K]`, `amax_f32 [M]`, `sum_a_i32 [M]`.
void launch_fitq_rotate_quant_a8(void* stream,
                                 const void* x_bf16,
                                 const void* sign_in_u32, // nullptr if rot_in == 1
                                 void* a_i8_out,
                                 void* amax_f32_out,
                                 void* sum_a_i32_out,
                                 uint32_t M,
                                 uint32_t K,
                                 uint32_t rot_in);

// 3. SIMT Dense A8 Decode / Verify (`M = 1..16`, `v_dot4_i32_iu8`, fused `R_out^{-1}`, all 7 codes + plain8).
//    Consumes pre-rotated/quantized `a_i8 [M, K]`, `amax_f32 [M]`, `sum_a_i32 [M]`.
void launch_fitq_dense_a8_simt(void* stream,
                               const void* a_i8,
                               const void* amax_f32,
                               const void* sum_a_i32,
                               const void* w_payload,    // streams u32 (Packed) or u8 (Plain8)
                               const void* s_row_f16,    // [N] fp16
                               const void* out_signs_u32,// nullptr if rot_out == 1
                               void* y_bf16_out,         // [M, N] bf16
                               const FitqDenseParams& p);

// 4. SIMT Dense A16 Reference Path (`M = 1..16`, FP32 acc, handles `rot_in = 1` or pre-rotated `x_rot_f32`).
void launch_fitq_dense_a16_simt(void* stream,
                                const void* x_rot_f32,   // [M, K] fp32 (already R_in rotated if rot_in > 1)
                                const void* w_payload,
                                const void* s_row_f16,
                                const void* out_signs_u32,
                                void* y_bf16_out,
                                const FitqDenseParams& p);

// 5. High-Throughput `gfx1201` INT8 WMMA Dense GEMM (`v_wmma_i32_16x16x16_iu8`, 383 TOPS, `g_inv=0`,
//    direct register-decoded FITQ tiles, fused `R_out^{-1}`, all 7 codes + plain8).
void launch_fitq_dense_a8_wmma(void* stream,
                               const void* a_i8,
                               const void* amax_f32,
                               const void* sum_a_i32,
                               const void* w_payload,
                               const void* s_row_f16,
                               const void* out_signs_u32,
                               void* y_bf16_out,
                               const FitqDenseParams& p);

// 6. Grouped MoE SIMT Decode / Verify (`R = 1..16`, `v_dot4_i32_iu8`, strict `rows_exact` 0-bit-diff!).
//    - `w13`: `[E, 2*I, H]` stacked gate_up (`[0..I)=gate, [I..2I)=up`), applies `R_out^{-1}` + SiTU +
//      per-expert `w2` `R_in` + A8 quant -> `mid_a8 [R*topk, I]`, `mid_amax [R*topk]`, `mid_suma [R*topk]`.
//    - `w2`:  `[E, H, I]` down projection, applies `R_out^{-1}` -> `y_pair_bf16 [R*topk, H]`.
void launch_fitq_moe_w13_a8_simt(void* stream,
                                 const void* a_i8,           // [R, H] int8
                                 const void* amax_f32,       // [R] fp32
                                 const void* sum_a_i32,      // [R] i32
                                 const void* expert_ids_i32, // [R, topk] i32
                                 const void* expert_wts_f32, // [R, topk] fp32
                                 const void* w13_payload,    // [E, ...]
                                 const void* w13_srow_f16,   // [E, 2*I] fp16
                                 const void* w13_osigns_u32, // [E, ceil(2*I/32)] or nullptr
                                 const void* w2_sign_in_u32, // [E, ceil(I/32)] or nullptr
                                 uint32_t w2_rot_in,
                                 void* mid_bf16_tmp,         // [R*topk, I] bf16 scratch
                                 void* mid_a8_out,           // [R*topk, I] int8
                                 void* mid_amax_out,         // [R*topk] fp32
                                 void* mid_suma_out,         // [R*topk] i32
                                 const FitqMoeParams& p);

void launch_fitq_moe_w2_a8_simt(void* stream,
                                const void* mid_a8,         // [R*topk, I] int8
                                const void* mid_amax,       // [R*topk] fp32
                                const void* mid_suma,       // [R*topk] i32
                                const void* expert_ids_i32, // [R, topk] i32
                                const void* w2_payload,     // [E, ...]
                                const void* w2_srow_f16,    // [E, H] fp16
                                const void* w2_osigns_u32,  // [E, ceil(H/32)] or nullptr
                                void* y_pair_bf16_out,      // [R*topk, H] bf16
                                const FitqMoeParams& p);

// 7. High-Throughput `gfx1201` INT8 WMMA Grouped MoE Prefill (`v_wmma_i32_16x16x16_iu8`, `g_inv=0`).
//    Consumes expert-grouped sorted pairs (`off_i32 [E+1]`, `a_sorted [total_pairs, K]`).
void launch_fitq_moe_w13_a8_wmma(void* stream,
                                 const void* a_sorted_i8,     // [total_pairs, H] int8
                                 const void* amax_sorted_f32, // [total_pairs] fp32
                                 const void* suma_sorted_i32, // [total_pairs] i32
                                 const void* wts_sorted_f32,  // [total_pairs] fp32
                                 const void* off_i32,         // [E + 1] i32
                                 const void* w13_payload,
                                 const void* w13_srow_f16,
                                 const void* w13_osigns_u32,
                                 const void* w2_sign_in_u32,
                                 uint32_t w2_rot_in,
                                 void* mid_bf16_tmp,          // [total_pairs, I] bf16 scratch
                                 void* mid_a8_out,            // [total_pairs, I] int8
                                 void* mid_amax_out,          // [total_pairs] fp32
                                 void* mid_suma_out,          // [total_pairs] i32
                                 uint32_t total_pairs,
                                 uint32_t max_rows_per_expert,
                                 const FitqMoeParams& p);

// Helper: per-expert `R_in` + A8 quantize on `mid_bf16 [total_pairs, I]` using `expert_ids` or `off_i32`.
void launch_fitq_rotate_quant_a8_expert(void* stream,
                                        const void* x_bf16,
                                        const void* expert_ids_or_off_i32,
                                        bool is_grouped_off,
                                        uint32_t num_experts,
                                        const void* sign_in_table_u32, // [E, ceil(K/32)] or nullptr
                                        void* a_i8_out,
                                        void* amax_f32_out,
                                        void* sum_a_i32_out,
                                        uint32_t total_pairs,
                                        uint32_t K,
                                        uint32_t rot_in);

void launch_fitq_moe_w2_a8_wmma(void* stream,
                                const void* mid_a8,          // [total_pairs, I] int8
                                const void* mid_amax,        // [total_pairs] fp32
                                const void* mid_suma,        // [total_pairs] i32
                                const void* off_i32,         // [E + 1] i32
                                const void* w2_payload,
                                const void* w2_srow_f16,
                                const void* w2_osigns_u32,
                                void* y_pair_bf16_out,       // [total_pairs, H] bf16
                                uint32_t max_rows_per_expert,
                                const FitqMoeParams& p);

// 8. GPU Lookup Table Decoder (`int8row` & `packedrow`, all 7 code types, any `d % 32 == 0`).
void launch_fitq_embed_lookup(void* stream,
                              const void* token_ids_i32, // [num_tokens]
                              const void* table_payload, // u8 (Int8Row) or streams u32 (PackedRow)
                              const void* scale_f16,     // [vocab_rows] fp16
                              void* out_bf16,            // [num_tokens, d] bf16 (or fp32 if out_is_f32)
                              uint32_t num_tokens,
                              uint32_t vocab_rows,
                              uint32_t d,
                              FitqStorageKind kind,
                              FitqCodeType code,
                              float unit,
                              bool out_is_f32 = false);

} // namespace magneto::kernels
