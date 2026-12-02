# AGENTS.md — `inkling-2-mini-magneto`

Ground-up C++20 + ROCm/HIP inference engine for `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) targeting the **AMD Radeon AI PRO R9700** (`gfx1201`, RDNA 4, 64 CUs, wave32, 64 KB LDS, 32 GiB GDDR6 @ 640 GB/s, 191 TF BF16 / 383 TF FP8 WMMA, no FP4 WMMA).

## 1. Naming & Architecture Invariants

- **Project / Binaries / Namespace:** `inkling-2-mini-magneto`, executables `magneto-serve` and `magneto-bench`, public headers `include/magneto/*.hpp`, C++ namespace `magneto`, internal Prometheus prefix `magneto_*` (alongside `vllm:*`).
- **Pure Native Hot Path:** Pure C++20 + ROCm/HIP (`--offload-arch=gfx1201`). Zero Python, zero PyTorch, zero GC in serving. Offline evaluation tooling (`tools/verify_golden.py`, `tools/dtypes.py`) is Python 3.12+ only.
- **`.dynamo` v1 Wire Compatibility:** `include/magneto/format.hpp` MUST remain 100% byte-identical to `.dynamo` v1 (`DynamoHeader` 4096 B, `DynamoTensorDesc` 256 B, `DynamoModelDims` 192 B, `QuantKind` 0..10, `DType` 0..13) so `.dynamo` bundles (`p12`, `turbo-v5`, `exl3`) load unmodified.
- **Discrete-VRAM HAL Rule (`include/magneto/hip_ctx.hpp`):**
  - **Zero `host_ptr` on GPU tensors:** `DeviceBuffer` and `DeviceView` expose `dev_ptr` + `size` only. Never assume unified memory or dereference device pointers on CPU.
  - **Zero `<hip/hip_runtime.h>` leakage:** Public headers in `include/magneto/` are pure C++20; HIP/hipBLASLt headers are confined to `src/hip/` and `kernels/`.
  - **512 MiB Pinned Staging Cap:** All `hipHostMalloc` memory flows through `PinnedPool` (hard cap **512 MiB** default, auto-split across replicas in `DP=N`).
  - **Zero Runtime Allocations in Serving:** Pre-allocate `DeviceArena`, `hipBLASLt` workspace, MoE scratch, and KV slabs at startup. Stream `.dynamo` weights via `pread` → pinned staging → `hipMemcpyAsync` (never leave `.dynamo` `mmap`-resident in host RAM).

## 2. `gfx1201` Kernel & Numerical Guardrails

- **IEEE-Strict vs Fast-Math Split:** Compile `dense_gemv.hip`, `moe_*.hip`, `dflash_ops.hip`, `attn_decode.hip`, `loop_ops.hip`, `kv_ops.hip`, `sampler.hip` IEEE-strict (`-fno-fast-math`, `-ffp-contract=off` on rows-exact ops). Reserve fast-math strictly for `attn_prefill.hip`.
- **SIMT vs WMMA Path Split:** Keep `R=1..8` (`exact_rows=true`) decode/verify on wave32 SIMT (`rows_exact` 0-bit-diff); use `v_wmma_f32_16x16x16_{bf16,f16}` / `hipBLASLt` for prefill (`T >= 17`) and fast batched decode (`B >= 8`, `!exact_rows`).
- **Never Use FP8 WMMA for Attention:** Prefill FlashAttention MUST use BF16 WMMA (`v_wmma_f32_16x16x16_bf16`) with FP32 accumulation.
- **Pin `hipBLASLt` Algorithms:** Cache `hipblasLtMatmulAlgo_t` selections at startup and enforce `HIPBLAS_COMPUTE_32F` (`HIP_R_32F` output for `lm_head` and router).
- **Avoid 2048-Wave Dispatch Stall:** Keep hot decode/glue grid wave counts clear of `2048 * k ± 64`.
- **ROCm CMake Hygiene:** Set both `CMAKE_HIP_ARCHITECTURES=gfx1201` and `GPU_TARGETS=gfx1201`; isolate `.hip` TUs in `magneto_kernels_device` (`hip::device PRIVATE`); use `<rocwmma/rocwmma.hpp>` header-only (never link `roc::rocwmma`).
- **HIP Graph Invariance:** Place dynamic per-step values (`pos0`, `seq_len`, `token_ids`, `draft_ids`, `rng_seed`, `BatchSlotDesc[16]`) in fixed-address device buffers updated by async H2D before `hipGraphLaunch`. For MoE verify under graph capture, launch fixed `U_max = min(128, R*8)` blocks with `if (blockIdx.x >= *d_u_count) return;`.

## 3. Module Layout

| Module | Owned Paths |
|---|---|
| Public Contracts & Build | `include/magneto/*.hpp`, `CMakeLists.txt`, `cmake/HipR9700.cmake`, `docker/` |
| `magneto_hip` | `src/hip/*`, `tests/test_hip_runtime.cpp` |
| `magneto_kernels` | `kernels/*.{cuh,hip,hpp}`, `src/kernels/*`, `tests/test_kernels_*.cpp` |
| `magneto_cache` | `src/cache/*` (`kv_pool`, `ring_snapshot`, `radix_tree`, `ssd_store` `O_DIRECT`, `scheduler`, `blake3`), `tests/test_cache.cpp` |
| `magneto_model` | `src/model/*` (`config`, `weights_vram`, `inkling_graph`, `dflash_drafter`, `suffix_automaton`, `engine`), `src/main_bench.cpp`, `tests/test_{model_forward,weights_vram,dflash_drafter}.cpp` |
| `magneto_tokenizer` | `src/tokenizer/*`, `tests/test_tokenizer.cpp` |
| `magneto_server` | `src/server/*` (`epoll` + `eventfd` `http_server`, `openai_api`, `metrics`, `dp_router_engine`), `src/main_serve.cpp`, `tests/test_server_contract.cpp` |
| Offline Tools | `tools/verify_golden.py`, `tools/dtypes.py`, `tools/tests/` |

## 4. Verification Gates

- **G0 (Kernel Unit & `rows_exact`):** P12 0-bit-diff across all 65,536 BF16 bit patterns (`R=1..8`); exact NVFP4 `(amax*2688.0f/denom)/2688.0f` ULP; MXFP8 `s=0/255` & `0x7F` NaN guards; `rows_exact` 0-bit-diff (`R=1..16` vs sequential `R=1`); exact FP8 `HeadScreen` (`C_cap=64`); mandatory `30.0*tanh(x/30.0)` softcap before `T>0` sampling; Mode B chi-square (`N>=4096`) zero-bias; `WHT-128` orthogonality `<1e-6`; EXL3 `K2/K3` MCG + H128 0-bit-diff.
- **G1 (Tiny F32/BF16):** Exact parity on `inkling2-tiny` (`40/40` top-1, `prefill == chunked == decode`).
- **G2 (Oracle W4A16 on `p12`):** `short KL21 <= 4.0e-3` (`<=1` confident miss), `long KL21 <= 6.0e-3` (`<=2` misses), `top-1 >= 97%`, `nonfinite == 0`.
- **G3 (vLLM W4A4 on `p12` & `turbo-v5`):** `short KL21 <= 1.05e-2` (`<=1` miss), `long KL21 <= 1.65e-2` (`<=2` misses), `4k KL21 <= 1.40e-2` (`<=9` misses).
- **Speculative Parity:** `T=0` `c=1`: `100%` bitwise token-ID match `spec=off == spec=dflash` across `128/1K/4K/16K` on `p12`, `turbo-v5`, and `exl3`.
- **OpenAI & Prometheus Contracts:** `/v1/models` emits `max_model_len`; responses emit explicit `cached_tokens` in `usage`; `/metrics` emits `vllm:*` + `magneto_*` (incl. `magneto_dp_size`) and **omits** `vllm:spec_decode_*` when `spec=off`.
