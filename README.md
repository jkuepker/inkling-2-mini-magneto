# Inkling-2-Mini Magneto

<p align="center">
  <img src="docs/assets/magneto-launch-card.jpg" alt="Inkling-2-Mini Magneto — Ground-Up C++20 + ROCm/HIP Inference Engine on AMD Radeon AI PRO R9700" width="100%" />
</p>

<p align="center">
  <strong>Ground-up pure C++20 + ROCm/HIP inference engine for <a href="https://huggingface.co/thinkingmachines/Inkling-2-Mini"><code>thinkingmachines/Inkling-2-Mini</code></a> (<code>inkling2_loop</code>) targeting AMD RDNA 4 / Radeon AI PRO R9700 (<code>gfx1201</code>).</strong>
</p>

Zero Python, zero PyTorch, and zero garbage collection in the serving hot path — engineered natively for discrete GDDR6 VRAM, `gfx1201` wave32 SIMT & `v_wmma_f32_16x16x16_{bf16,f16}` tensor ops, `hipBLASLt`, `HipGraph` capture/replay, Linux `epoll` + `eventfd` SSE streaming, and `O_DIRECT` NVMe prefix caching. **100% wire-compatible with `.dynamo` v1 weight bundles** from [`inkling-2-mini-dynamo`](https://github.com/jkuepker/inkling-2-mini-dynamo) (`p12`, `turbo-v5`, `exl3`, and ModelOpt NVFP4 QAT `DFlash2`).

---

## Benchmarks (AMD Radeon AI PRO R9700 · `gfx1201` · 32 GiB GDDR6 · ROCm 10.2)

### Official Cold HTTP Streamed Benchmarks (1× & 2× R9700 `DP=2` · 64K Context · QAT `DFlash2`)

Measured over streamed OpenAI-compatible HTTP (`temperature=0`, fresh nonce-prefixed cold prompts with zero prefix-cache hits, `128..32K` prompt sweep × 3 reps + warmup, `c=4` & `c=16` concurrent streams, plus pinned 25-problem `GSM8K` real-prompt decode & accuracy):

| Configuration (`v0.1.0` · `--hip-graphs`) | Weights | `GSM8K-25` *(Score · Decode)* | Sweep Decode `128 / 1K / 4K / 16K` *(Peak)* | Cold HTTP Prefill `1K / 4K / 16K` *(Server)* | TTFT `1K / 4K / 16K` | `c=4 / c=16` Agg *(TTFT)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1× R9700 `turbo-v5` + `DFlash2`** | `16.2 GB` | **`96%` · `176.7 tok/s`** | **`149.6` / `124.3` / `132.7` / `127.2`** *(`362.6`)* | `3,678 / 4,277 /` **`4,416`** *(`4,705 / 4,535 / 4,526`)* | `0.28 / 0.96 / 3.72 s` | `136.6 / 205.4` *(`1.01 / 3.58 s`)* |
| **1× R9700 `p12` Lossless + `DFlash2`** | `19.4 GB` | **`96%` · `166.3 tok/s`** | `123.3 / 109.9 / 115.8 / 111.8` *(`270.1`)* | `3,596 / 4,057 / 4,407` *(`4,618 / 4,425 / 4,483`)* | `0.29 / 1.02 / 3.73 s` | `124.6 / 196.4` *(`1.15 / 3.61 s`)* |
| **1× R9700 `EXL3` 2.49 bpw + `DFlash2`** | **`9.69 GB`** | **`96%` · `160.5 tok/s`** | `133.4 / 121.8 / 111.8 / 117.7` *(`303.5`)* | `3,284 / 3,838 / 3,889` *(`4,152 / 4,043 / 3,952`)* | `0.32 / 1.08 / 4.22 s` | `124.1 / 191.0` *(`1.23 / 4.04 s`)* |
| **1× R9700 `WHT-Q4` 32K + `DFlash2`** | `3.5× KV` | — *(65K ctx, 3,460 pages)* | `127.2 / 122.8 / 118.0 /` **`92.0`** *(1K–32K; `223.6`)* | `3,752 / 4,142 / 4,038 /` **`3,504`** *(1K–32K)* | `0.28 / 1.00 / 4.07 / 9.51 s` | `135.8 / 203.6` *(`1.02 / 3.63 s`)* |
| **2× R9700 `DP=2` `turbo-v5` + `DFlash2`** | `2× 16.2 GB` | **`96%` · `178.4 tok/s`** | `145.1 / 123.6 / 132.3 / 120.3` *(**`369.4`**)* | `3,553 / 4,133 /` **`4,518`** *(`4,705 / 4,484 / 4,599`)* | `0.29 / 1.00 /` **`3.64 s`** | **`199.2` / `335.0`** *(**`0.57 / 2.09 s`**)* |

### Native `magneto-bench` Throughput & Quality Progression (1× R9700 `gfx1201`)

| Milestone | Tier | Plain `c=1` Decode `128 / 1K / 4K / 16K` | `DFlash2` `c=1` `128 / 1K / 4K / 16K` | Pure `c=4 / c=16` Decode | Native Prefill `1K / 4K / 16K` | Verification Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Phase 2 Bring-Up | `turbo-v5` | `52.4 / 51.9 / 51.1 / 43.9` | — | `42.6 / 42.8` *(serial)* | `1,088 / 1,103 / 1,087` | G0–G3 PASS (`nonfinite=0`) |
| **v0.1.0 (`p12`)** | Lossless `19.4 GB` | `81.3 / 74.7 / 73.6 / 69.3` | `134.7 / 113.5 / 124.2 / 108.0` | `187.9 /` **`375.3`** | `4,763 /` **`5,245`** `/` **`4,589`** | G2 `2.10e-3` (`0/360`), `T=0` `4/4` |
| **v0.1.0 (`turbo-v5`)** | `16.2 GB` | **`97.3 / 88.0 / 86.6 / 80.6`** | **`180.1 / 126.1 / 136.2 / 127.4`** | **`200.9` / `412.0`** | **`4,767` / `5,195` / `4,553`** | G3 `8.92e-3` (`0/364`), `T=0` `6/6` |
| **v0.1.0 (`WHT-Q4`)** | `3.5× KV` | — | `124.2 / 146.6 / 113.8 /` **`110.6`** *(1K–32K)* | — | `3,805 / 4,931 / 4,143 /` **`3,495`** | G3 `8.92e-3` (`0.000000` Δ vs BF16) |
| **v0.1.0 (`exl3`)** | `9.69 GB` | `92.5 / 84.1 / 82.8 / 77.3` | `151.9 (212.9b) / 138.8 / 127.3 / 112.1` | `188.6 /` **`406.3 (423.9b)`** | `4,151 / 4,407 / 3,985` | `nonfinite=0`, `T=0` `4/4` |

- **14/14 (100%) `T=0` Bitwise Speculative Parity:** Identical greedy token IDs (`spec=off == spec=dflash` across `128 / 1K / 4K / 16K` on `p12`, `turbo-v5`, and `exl3`, plus `dflash-tree` on `turbo-v5`).
- **Zero-Bias Sampling (`T > 0`):** Exact Mode B Plackett-Luce rejection (`N = 4096` chi-square `1.994` vs critical `16.266`) with mandatory `30.0 * tanh(x / 30.0)` softcap.
- **Zero Register Spills & Zero Warnings:** `PRIV=0, VSP=0, SSP=0` across every `.hip` kernel (`llvm-readelf --notes`), `-Wall -Wextra -Werror` clean across all 66 targets.

---

## Architecture Highlights (Discrete-VRAM First)

- **Exact 48-Visit `inkling2_loop` Graph:** 6 prelude + 12 core × 3 passes + 6 coda visits, `AttnRes` depth mixes, rank-64 cross-pass controllers (unpacked BF16 cache), `K=4` static/dynamic causal short-convs, SWA-1024 + 8 full-attention visits with per-query sinks, rank-16 relative position bias, `tau(pos)` scaling past 8K (Q/R only), SiTU expert gating, and `30·tanh(x/30)` final logit softcap.
- **Strict Discrete-VRAM HAL (`include/magneto/hip_ctx.hpp`):** Zero `host_ptr` on GPU tensors, zero `<hip/hip_runtime.h>` leakage into public C++20 headers, bounded 512 MiB `PinnedPool` staging cap (auto-split across cards in `DP=N`), `pread` streaming `.dynamo` weight upload (`17.54 GiB` `p12` loads in `2.75 s` at `6.38 GiB/s` without leaving `mmap` resident), and zero runtime VRAM allocations in serving.
- **`gfx1201` (RDNA 4) Kernel Engineering:**
  - **IEEE-Strict SIMT Decode/Verify (`R = 1..16`):** `rows_exact` 0-bit-diff wave32 kernels with branchless `v_perm_b32` E2M1/E4M3FN decode, 64-CU parallel router + fused Option-A expert union, zero-LDS `<= 92`-VGPR NVFP4 union, pre-rotated `v_mul_u32_u24` EXL3 `r1` Split-K (`2,426 -> 548` insns), exact FP8 `HeadScreen` (`C_cap=64`), and 2048-wave dispatch stall avoidance.
  - **Register-Direct `v_wmma_f32_16x16x16_{bf16,f16}` Prefill & Batch:** Single-pass `T = 2048` grouped MoE prefill (`BM = 64` 2×4 `w2` at `53–63` VGPRs, `BM = 128` for 4K/16K), double-buffered BF16 WMMA FlashAttention (never FP8 attention), 3-launch packed multi-request prefill (`N <= 16, T <= 2048`), lossless `hipBLASLt` F32 prefill router, and `HipGraph`-safe `BM = 16` WMMA dense/`lm_head`/EXL3 for `B >= 8`.
  - **Full `HipGraph` Capture/Replay:** Covers single-row decode, `DFlash2` 5-layer drafter (`DFlashStepParamsDev`), `VerifyChain` (`R = 2..16`, fixed-grid `*d_u_count` early exit), and `BatchedDecode` (`B = 2..16`).
- **Dual-Card `DP=N` (`--devices 0,1`):** Lock-free `DpRouterEngine` with parallel multi-card startup (`2.81 s` on 2× R9700), prefix-hash-sticky + least-loaded request routing (`c=4 -> 2+2`, `c=16 -> 8+8`), and unified OpenAI/Prometheus `/metrics` (`magneto_dp_size`).
- **Linux-Native Serving & Tiered KV Cache:** `epoll` + `eventfd` + `llhttp` HTTP/1.1 keep-alive & zero-buffer SSE server, `WHT-128` quantized KV (`wht_q8`, `wht_q4`), radix prefix tree, and `O_DIRECT` NVMe SSD prefix cache.

---

## Quick Start

### 1. Build (ROCm 7+/10+ on Linux / Docker)

Build inside a ROCm Ubuntu 24.04 container (see [docker/Dockerfile.rocm-dev](docker/Dockerfile.rocm-dev)):

```bash
docker build -f docker/Dockerfile.rocm-dev -t magneto-rocm-dev:latest .

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DGPU_TARGETS=gfx1201
cmake --build build -j
```

This builds:
- `build/magneto-serve` — OpenAI-compatible HTTP/SSE server (`1×` and multi-card `DP=N`)
- `build/magneto-bench` — native decode, prefill, `parity-check`, `tiny-check`, and `golden-dump` CLI
- `build/test_*` — CPU (`ctest -L cpu`) and GPU (`ctest -L gpu`) G0/G1 verification suites

### 2. Weights (`.dynamo` v1 Format)

`inkling-2-mini-magneto` loads `.dynamo` v1 weight bundles (`inkling2-p12.dynamo`, `inkling2-turbo-v5.dynamo`, `inkling2-exl3-2.5bpw.dynamo`) and ModelOpt NVFP4 QAT `DFlash2` checkpoints unmodified. Pack weights from HuggingFace (`thinkingmachines/Inkling-2-Mini`, `grant-ai/Inkling-2-Mini-EXL3`) using the `.dynamo` v1 packer in [`inkling-2-mini-dynamo`](https://github.com/jkuepker/inkling-2-mini-dynamo).

### 3. Serve (Single Card or Dual-Card `DP=2`)

```bash
# Single R9700 (turbo-v5 + QAT DFlash2 + HipGraphs)
HIP_VISIBLE_DEVICES=0 ./build/magneto-serve \
  --model /path/to/inkling2-turbo-v5.dynamo \
  --tokenizer-dir /path/to/Inkling-2-Mini \
  --spec dflash \
  --dflash-model /path/to/dflash2-nvfp4-qat \
  --hip-graphs \
  --host 0.0.0.0 --port 8080

# Dual R9700 Data Parallel (DP=2, parallel 2-card startup, prefix-sticky + balanced routing)
HIP_VISIBLE_DEVICES=0,1 ./build/magneto-serve \
  --devices 0,1 \
  --model /path/to/inkling2-turbo-v5.dynamo \
  --tokenizer-dir /path/to/Inkling-2-Mini \
  --spec dflash \
  --dflash-model /path/to/dflash2-nvfp4-qat \
  --hip-graphs \
  --host 0.0.0.0 --port 8080
```

For 64K long context with `3.5×` smaller KV cache, add `--kv-dtype wht_q4`. For branching tree speculation, pass `--spec dflash-tree`. For persistent NVMe prefix caching, add `--ssd-cache-dir /path/to/ssd_cache --ssd-cache-gb 64`.

Query with any OpenAI-compatible client or `curl`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "Explain RDNA 4 wave32 WMMA in 3 concise bullets."}],
    "temperature": 0.0,
    "max_tokens": 256
  }'
```

### 4. Benchmark & Verify

```bash
# CPU-only unit tests (no GPU required)
ctest --test-dir build -L cpu --output-on-failure

# Full GPU G0/G1 verification suite
HIP_VISIBLE_DEVICES=0 ctest --test-dir build -L gpu --output-on-failure

# Verify 100% bitwise T=0 speculative parity (spec=off == spec=dflash)
HIP_VISIBLE_DEVICES=0 ./build/magneto-bench parity-check \
  --model /path/to/inkling2-turbo-v5.dynamo \
  --dflash-model /path/to/dflash2-nvfp4-qat \
  --tokenizer-dir /path/to/Inkling-2-Mini \
  --contexts 128,1024,4096,16384 --gen-tokens 32

# Native decode & prefill benchmarks
HIP_VISIBLE_DEVICES=0 ./build/magneto-bench decode-bench \
  --model /path/to/inkling2-turbo-v5.dynamo \
  --spec dflash --dflash-model /path/to/dflash2-nvfp4-qat \
  --contexts 128,1024,4096,16384 --hip-graphs

HIP_VISIBLE_DEVICES=0 ./build/magneto-bench prefill-bench \
  --model /path/to/inkling2-turbo-v5.dynamo \
  --contexts 1024,4096,16384

# Python golden KL21 evaluator unit tests
PYTHONPATH=. python3 -m unittest discover -s tools/tests -v
```

---

## Repository Layout

```text
include/magneto/  Pure C++20 engine, discrete-VRAM HAL, kernel, format, KV cache & tokenizer headers
cmake/            gfx1201 ROCm/HIP CMake toolchain & IEEE-strict / fast-math split rules
docker/           Reproducible Ubuntu 24.04 + ROCm dev/runtime Dockerfile
kernels/          Wave32 gfx1201 HIP kernels (dense/MoE NVFP4/MXFP8/EXL3, BF16 WMMA attn, loop, DFlash2, KV, Mode B)
src/
  hip/            Discrete-VRAM HipDevice, DeviceArena, PinnedPool, HipGraphCache & hipBLASLt
  kernels/        Pure C++20 dispatchers & UnifiedKernelRegistry
  model/          48-visit InklingGraph, DynamoWeightsVram, DFlash2Drafter, SuffixAutomaton & Engine
  cache/          Discrete-VRAM paged KV pool, WHT-128, radix tree, O_DIRECT SSD store & scheduler
  tokenizer/      Native tiktoken BPE, Inkling chat template, reasoning parser & JSON grammar
  server/         Linux epoll + eventfd OpenAI HTTP/SSE server, Prometheus /metrics & DpRouterEngine (DP=N)
tools/            Golden KL21 & top-1/top-5 accuracy gate evaluator (`verify_golden.py`)
tests/            CPU & ROCm/HIP GPU G0/G1/parity/server/DP unit test suites
docs/             Architecture documentation & launch assets
```

---

## License

[MIT](LICENSE)
