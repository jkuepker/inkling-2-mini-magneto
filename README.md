# Inkling-2-Mini Magneto

<p align="center">
  <img src="docs/assets/magneto-launch-card.jpg" alt="Inkling-2-Mini Magneto — Ground-Up C++20 + ROCm/HIP Inference Engine on AMD Radeon AI PRO R9700" width="100%" />
</p>

<p align="center">
  <strong>Ground-up pure C++20 + ROCm/HIP inference engine for <a href="https://huggingface.co/thinkingmachines/Inkling-2-Mini"><code>thinkingmachines/Inkling-2-Mini</code></a> (<code>inkling2_loop</code>) targeting AMD RDNA 4 / Radeon AI PRO R9700 (<code>gfx1201</code>).</strong>
</p>

Zero Python, zero PyTorch, and zero garbage collection in the serving hot path — engineered natively for discrete GDDR6 VRAM, `gfx1201` wave32 SIMT & `v_wmma_{f32_16x16x16_bf16,i32_16x16x16_iu8}` tensor ops, `hipBLASLt`, paired single- and dual-GPU `HipGraph` capture/replay, zero-RCCL direct PCIe Gen5 P2P **Expert Parallelism (`--ep 2`)** and **Data Parallelism (`--dp 2`)**, Linux `epoll` + `eventfd` SSE streaming, and `O_DIRECT` NVMe prefix caching. Supports both **native [FITQ v1.0](https://github.com/Morrowmake/fitq)** (`t2`–`t6`, `plain8`, and native `DFlash2-FITQ-6.00bpw` drafters) and **100% wire-compatible `.dynamo` v1 weight bundles** from [`inkling-2-mini-dynamo`](https://github.com/jkuepker/inkling-2-mini-dynamo) (`p12`, `turbo-v5`, `exl3`, and ModelOpt NVFP4 QAT `DFlash2`).

---

## Benchmarks (AMD Radeon AI PRO R9700 · `gfx1201` · 32 GiB GDDR6 · ROCm 10.2)

### Official Cold HTTP Streamed Benchmarks (1× & 2× R9700 `EP=2` / `DP=2` · 64K Context · `DFlash2`)

Measured over streamed OpenAI-compatible HTTP (`temperature=0`, fresh nonce-prefixed cold prompts with zero prefix-cache hits, `128..32K` prompt sweep × 3 reps + warmup, `c=4` & `c=16` concurrent streams, plus pinned 25-problem `GSM8K` real-prompt decode & accuracy):

| Configuration (`v0.5.0` · `--hip-graphs`) | Weights | `GSM8K-25` *(Score · Decode · Wall)* | Sweep Decode `128 / 1K / 4K / 16K` *(Peak)* | Cold HTTP Prefill `1K / 4K / 16K` *(Server 4K/16K)* | TTFT `1K / 4K / 16K` | `c=4 / c=16` Agg *(TTFT)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2× R9700 `EP=2` `FITQ 2.89bpw` + `DFlash2`** | **`~5.7 + 4.4 GB`** | **`96%` · `264.7 tok/s`** *(**`28.8 s`**)* | **`188.3` / `173.4` / `170.6` / `134.6`** *(**`584.6`**)* | **`5,074`** / **`7,541`** / **`7,390`** *(**`8,064 / 7,586`**)* | **`0.20 / 0.55 / 2.23 s`** | **`198.7` / `397.0`** *(`0.57 / 2.05 s`)* |
| **2× R9700 `EP=2` `FITQ 4.70bpw` + `DFlash2`** | **`~8.7 + 7.2 GB`** | **`96%` · `217.1 tok/s`** *(**`38.7 s`**)* | **`159.2` / `134.5` / `160.7` / `131.2`** *(**`693.9`**)* | **`5,490`** / **`7,047`** / **`6,954`** *(**`7,495 / 7,088`**)* | **`0.19 / 0.59 / 2.36 s`** | **`175.2` / `349.0`** *(`0.63 / 2.21 s`)* |
| **2× R9700 `EP=2` `FITQ 2.89` `WHT-Q4` 32K** | `3.5× KV` | — *(65K ctx, 1K–32K)* | `152.4 / 144.7 / 125.6 /` **`117.3`** *(`459.9`)* | **`5,873 / 7,233 / 6,977 / 6,348`** *(srv **`6,398`** @ 32K)* | **`0.18 / 0.57 / 2.35 / 5.25 s`** | **`193.5` / `367.3`** *(`0.58 / 2.08 s`)* |
| **2× R9700 `DP=2` `FITQ 2.89bpw` + `DFlash2`** | **`2× 10.1 GB`** | — *(>20 GiB/card KV)* | **`192.5` / `152.3` / `153.4` / `136.7`** *(**`640.4`**)* | `4,765` / **`5,974`** / **`6,206`** *(`6,331 / 6,305`)* | **`0.22 / 0.69 / 2.65 s`** | **`246.1` / `506.5`** *(**`0.37 / 1.33 s`**)* |
| **1× R9700 `FITQ 2.89bpw` + `DFlash2`** | **`10.1 GB`** | **`96%` · `241.8 tok/s`** *(`38.8 s`)* | **`174.4` / `158.1` / `153.5` / `132.0`** *(**`480.5`**)* | `4,765` / **`6,001`** / **`6,094`** *(`6,298 / 6,194`)* | **`0.22 / 0.69 / 2.70 s`** | **`176.5` / `329.1`** *(`0.73 / 2.62 s`)* |
| **1× R9700 `FITQ 2.89` `WHT-Q4` 32K** | `3.5× KV` | — *(65K ctx, 1K–32K)* | `143.9 / 142.3 / 122.3 /` **`125.3`** *(`475.9`)* | `4,694 / 5,810 / 5,826 /` **`5,395`** *(1K–32K)* | `0.22 / 0.71 / 2.82 /` **`6.17 s`** | `170.0 /` **`307.8`** *(`0.75 / 2.66 s`)* |
| **1× R9700 `FITQ 2.89bpw` + `DFlash2-6.00bpw`** | **`10.1 GB`** *(pure FITQ)* | — *(100% `T=0` exact)* | `147.6 / 127.1 / 145.3 / 119.9` *(`368.1`)* | `4,693 / 5,981 / 6,135` *(`6,322 / 6,230`)* | `0.22 / 0.69 / 2.68 s` | `176.8 /` **`321.7`** *(`0.73 / 2.60 s`)* |
| **1× R9700 `FITQ 4.70bpw` + `DFlash2`** | `15.9 GB` | **`96%` · `184.1 tok/s`** *(`40.8 s`)* | `150.0 / 128.2 / 134.2 / 123.2` *(`334.6`)* | `4,179 / 5,395 / 5,529` *(`5,680 / 5,615`)* | `0.25 / 0.77 / 2.97 s` | `147.6 /` **`277.9`** *(`0.84 / 2.94 s`)* |
| **1× R9700 `turbo-v5` + `DFlash2`** | `16.2 GB` | **`96%` · `200.0 tok/s`** *(`40.8 s`)* | **`167.9` / `148.6` / `154.8` / `141.5`** *(`478.1`)* | **`4,445` / `6,349` / `6,424`** *(`6,698 / 6,532`)* | **`0.23 / 0.65 / 2.56 s`** | `162.8 / 284.0` *(`0.80 / 2.55 s`)* |
| **1× R9700 `p12` Lossless + `DFlash2`** | `19.4 GB` | **`96%` · `176.9 tok/s`** *(`44.6 s`)* | `149.5 / 126.9 / 132.5 / 122.1` *(`340.6`)* | `4,356 / 6,200 / 6,306` *(`6,558 / 6,410`)* | `0.24 / 0.67 / 2.61 s` | `151.2 / 255.4` *(`0.75 / 2.61 s`)* |
| **1× R9700 `EXL3` 2.49 bpw + `DFlash2`** | **`9.69 GB`** | **`96%` · `167.2 tok/s`** *(`48.1 s`)* | `143.1 / 128.6 / 121.8 / 113.6` *(`304.5`)* | `3,545 / 5,456 / 5,517` *(`5,721 / 5,600`)* | `0.29 / 0.76 / 2.98 s` | `142.9 / 256.5` *(`0.83 / 2.93 s`)* |
| **2× R9700 `DP=2` `turbo-v5` + `DFlash2`** | `2× 16.2 GB` | **`96%` · `195.5 tok/s`** *(`40.9 s`)* | **`183.1` / `136.8` / `153.8` / `143.8`** *(`495.9`)* | `4,385 / 6,248 / 6,373` *(`6,741` srv)* | `0.24 / 0.66 / 2.58 s` | `226.6 /` **`452.0`** *(`0.42 / 1.33 s`)* |

### Native `magneto-bench` Throughput & Quality Progression (1× & 2× R9700 `gfx1201`)

| Milestone | Tier | Plain `c=1` Decode `128 / 1K / 4K / 16K` | `DFlash2` `c=1` `128 / 1K / 4K / 16K` | Pure `c=4 / c=8 / c=16` Decode | Native Prefill `1K / 4K / 16K` | Verification Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Phase 2 Bring-Up | `1× turbo-v5` | `52.4 / 51.9 / 51.1 / 43.9` | — | `42.6 / — / 42.8` *(serial)* | `1,088 / 1,103 / 1,087` | G0–G3 PASS (`nonfinite=0`) |
| **v0.5.0 (`2× EP=2 FITQ 2.89`)** | PCIe Gen5 P2P `5.7+4.4 GB` | **`98.2 / 92.6 / 87.4 / —`** | **`237.8(410.0b) / 175.1(188.2b) / 172.2`** | **`281.1 / 521.8 / 866.4`** *(plain)* | **`7,140 / 8,247 / 7,596`** | 4K KL21 `3.08e-2`, **`T=0` 100%**, **Paired `100%` HG** |
| **v0.5.0 (`2× EP=2 FITQ 4.70`)** | PCIe Gen5 P2P `8.7+7.2 GB` | **`89.6 / 85.4 / — / —`** | `159.2 / 134.5 / 160.7 / 131.2` *(HTTP)* | **`235.6 / 450.7 / 759.6`** *(plain)* | **`6,602 / 7,702 / 7,132`** | **`T=0` 100%**, **Paired `100%` HG** |
| **v0.5.0 (`1× FITQ 2.89bpw`)** | Native FITQ `10.1 GB` | **`96.3 / 90.4 / 87.0 / 79.9`** | **`184.2(329.5b) / 148.5 / 181.6 / 146.5`** | **`256.2 / 450.7 / 736.3`** *(plain)* | **`5,497 / 6,510 / 6,058`** | **`T=0` 100%** (BF16 & `WHT-Q4`), **`100%` HG** |
| **v0.5.0 (`1× FITQ 4.70bpw`)** | Native FITQ `15.9 GB` | **`86.1 / 81.1 / 77.8 / 72.0`** | **`186.8 / 141.3 / 148.6 / 135.7`** | **`203.2 / 365.1 / 615.6`** *(plain)* | **`4,768 / 5,798 / 5,442`** | G3 4K **`1.12e-2`** (`3/8226`), **`T=0` 100%**, **`100%` HG** |
| **v0.4.0 (`1× turbo-v5`)** | `16.2 GB` | **`102.5`** *(128)* | **`189.4` / `157.6b` / `170.3` / `159.9b`** | `211.6 / — / 445.6` *(plain)* · `576` *(df)* | `— /` **`6,693`** `/` **`6,227`** | G3 **`8.38e-3`** (`0/364`), `T=0` `100%`, **`100%` HG** |
| **v0.4.0 (`1× p12`)** | Lossless `19.4 GB` | `84.4 / 80.3 / 79.3 / 74.4` | `149.5 / 126.9 / 132.5 / 122.1` *(HTTP)* | `190.7 / — / 384.3` *(plain)* | `— /` **`6,634`** `/` **`6,182`** | G2 **`1.63e-3`** (`0/360`), 4K `9.72e-3 (3/8226)` |
| **v0.4.0 (`1× exl3`)** | `9.69 GB` | `96.9 / 91.8 / 90.2 / 84.0` | `205.5b / 134.7 / 127.7 / 115.9` | `198.4 / — / 483.9` *(plain)* · `594` *(df)* | `4,583 / 5,783 / 5,454` | `nonfinite=0`, `T=0` `100%` |

- **100% `T=0` Bitwise Speculative Parity (`c=1` through `c=16`, `1×` and `2× EP=2`):** Identical greedy token IDs (`spec=off == spec=dflash` across `128 / 1K / 4K / 16K` on `FITQ 2.89bpw`, `FITQ 4.70bpw`, `EP=2`, `WHT-Q4` KV, native `DFlash2-FITQ-6.00bpw`, `p12`, `turbo-v5`, and `exl3`, `dflash-tree` on `turbo-v5`, plus multi-slot batched `--strict-rows-exact` at `c=4, 16`).
- **Zero-Bias Sampling (`T > 0`):** Exact Mode B Plackett-Luce rejection (`N = 4096` chi-square `1.994` vs critical `16.266`) with mandatory `30.0 * tanh(x / 30.0)` softcap.
- **Zero Register Spills & Zero Warnings:** `PRIV=0, VSP=0, SSP=0` across all **748/748** compiled `.hip` kernels (`173/173` FITQ + `575/575` `.dynamo`/core, `llvm-readelf --notes`), `-Wall -Wextra -Werror` clean across all targets.

### Native FITQ v1.0 Backend (`gfx1201` RDNA 4 `v_dot4_i32_iu8` & `v_wmma_i32_16x16x16_iu8`)

`inkling-2-mini-magneto` includes a full, spec-conforming **FITQ v1.0** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)) container reader (`include/magneto/fitq.hpp`, `src/model/fitq_reader.cpp`) and `gfx1201` ROCm/HIP backend (`kernels/moe_fitq.hip`, `kernels/fitq_wmma.hip`) covering all **7 trellis code types** (`t2`–`t6`), all **6 storage kinds** (`packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`), full SHA-256 integrity checks, and all required Hadamard rotations (`rot_in` `1..4096`, `rot_out` `1..128`), verified bit-for-bit against all 19 `FORMAT.md` vectors and `rows.fitq` / `ends.fitq` / `drafter.fitq`:

| FITQ Code (`1× R9700`) | Bits | Dense `4096×4096` INT8 WMMA (`M=1024 / 4096`) | Inkling-2-Mini MoE Size (`24L`) | MoE `R=1` Decode / Visit (`v_dot4_i32_iu8`) | MoE `T=4096` Prefill / Visit (`v_wmma_i32_16x16x16_iu8`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`t2`** *(SyAv)* | `2.0` | **`110.1`** / `98.4 TOPS` | `6.12 GB` | `59.9 us` (`265.9 GB/s`) | `6.87 ms` (`75.9 TOPS` · **`12,417 tok/s`** 48v) |
| **`t2p5`** *(SyAv)* | `2.5` | **`109.8`** / `98.3 TOPS` | `7.64 GB` | **`58.7 us`** (`339.4 GB/s`) | `6.66 ms` (`78.3 TOPS` · **`12,809 tok/s`** 48v) |
| **`t3`** *(SyAv)* | `3.0` | **`111.8`** / **`98.9 TOPS`** | **`9.17 GB`** | **`57.9 us`** (`412.9 GB/s`) | **`6.43 ms`** (**`81.2 TOPS`** · **`13,278 tok/s`** 48v) |
| **`t3p5`** *(Split Q2)* | `3.5` | `107.2` / `95.8 TOPS` | `10.70 GB` | `74.5 us` (`374.3 GB/s`) | `8.87 ms` (`58.8 TOPS` · `9,616 tok/s` 48v) |
| **`t4`** *(Split Q3)* | `4.0` | `102.2` / `94.0 TOPS` | `12.23 GB` | `82.2 us` (`387.5 GB/s`) | `9.39 ms` (`55.5 TOPS` · `9,083 tok/s` 48v) |
| **`t6`** *(Split Q3)* | `6.0` | `106.3` / `97.0 TOPS` | `18.35 GB` | `82.6 us` (**`578.3 GB/s`**) | `9.69 ms` (`53.9 TOPS` · `8,811 tok/s` 48v) |
| **`plain8`** *(8-bit)* | `8.0` | **`126.3`** / `72.1 TOPS` | — | — | — |

Run `./build/magneto-bench fitq-check --model <file.fitq|dir>` to validate any FITQ checkpoint, or `HIP_VISIBLE_DEVICES=0 ./build/magneto-bench fitq-bench` to benchmark all 7 code types on R9700.

---

## Architecture Highlights (Discrete-VRAM First)

- **Exact 48-Visit `inkling2_loop` Graph:** 6 prelude + 12 core × 3 passes + 6 coda visits, `AttnRes` depth mixes, rank-64 cross-pass controllers (unpacked BF16 cache), `K=4` static/dynamic causal short-convs, SWA-1024 + 8 full-attention visits with per-query sinks, rank-16 relative position bias, `tau(pos)` scaling past 8K (Q/R only), SiTU expert gating, and `30·tanh(x/30)` final logit softcap.
- **Strict Discrete-VRAM HAL (`include/magneto/hip_ctx.hpp`):** Zero `host_ptr` on GPU tensors, zero `<hip/hip_runtime.h>` leakage into public C++20 headers, bounded 512 MiB `PinnedPool` staging cap (auto-split across cards in `DP=N`), `pread` streaming `.dynamo` weight upload (`17.54 GiB` `p12` loads in `2.75 s` at `6.38 GiB/s` without leaving `mmap` resident), and zero runtime VRAM allocations in serving.
- **`gfx1201` (RDNA 4) Kernel Engineering:**
  - **IEEE-Strict SIMT Decode/Verify (`R = 1..64`):** `rows_exact` 0-bit-diff wave32 kernels with LDS-decoupled `r1`/`union`/`union_r64` NVFP4/MXFP8 MoE (`w13_r1` at `43` VGPRs, `64T` zero-tail `w2_r1`, barrier-free `wcnt == 1` union, `MAX_WIN = 4` `32 waves/CU`, Option-A `UnionTable` reuse saving 48 launches/step on `B = 8/16`), lean 1-head-per-wave `74–86v` GQA-shared Split-K BF16 decode + L2-swizzled `(3*R, 8, splits)` Split-K attention up to `S = 60` (`S = 1` inline skip), 2-term BF16 split WMMA `DFlash2` block attention (`k_dflash_block_attn_wmma_s1`), fused `c=1` `inproj_aux_simt` (`w_r+w_sink+kv_taps`), zero-atomic Fusion A (`sconv+attnres+norm`), 2-launch batched greedy sampler + 1-wave argmax verify, pre-rotated `v_mul_u32_u24` EXL3 `r1` Split-K (`2,426 -> 548` insns), exact FP8 `HeadScreen` (`C_cap=64`), and 2048-wave dispatch stall avoidance.
  - **ISA-Tuned `v_wmma_f32_16x16x16_{bf16,f16}` Prefill & Batch (`g_inv = 0`):** Cooperative BF16-LDS `BM = 128` grouped MoE prefill across NVFP4, MXFP8, **and EXL3 FP16 WMMA** (`32 KiB` LDS, `2 WGs/CU`, `BK_W = 64` async loads hidden behind 32 consecutive WMMAs, LDS-only `s_wait_dscnt 0; s_barrier` eliminating `72–90` CU L0/L1 flushes/WG, 10-insn uncapped-`g` hardware SiTU `< 4 KiB` L0 I-cache), `BQ = 64` BF16-WMMA FlashAttention (`kv_dtype == BF16`) + `BK = 32` XOR-swizzled WHT-domain Q pre-transform for quantized KV (never FP8 attention), BF16-folded dequant + direct BF16 `hipBLASLt` `in_proj`/`wo_proj`, XOR-swizzled BF16-WMMA LoopBlend + streaming non-temporal `loop_msg_pre`, fused `prelude_save`/taps (-4×18.8 MB SDMA copies/prefill), Split-K `inproj_r_sink_wmma`, and 4-way packed multi-request prefill (`N <= 16, T <= 4224`, `16×1035 -> 4×4140` burst packing with starvation aging).
  - **Pre-Warmed `100%` `HipGraph` Capture/Replay & Multi-Slot Batched `DFlash2`:** Startup `prewarm_decode_graphs()` achieves `100.0%` HipGraph hit rate from Token 1 across single-row decode (`cap_taps=false/true`), 3-bucket `DFlash2` 5-layer drafter + `draft_tree` (`DFlashStepParamsDev`, WMMA `ingest` `28.4 -> 1.5 ms`), exact `VerifyChain` (`R = 2..16`), `BatchedDecode` (`B = 2..16`, pre-warmed for `B ∈ {4, 8, 16}`), and opt-in multi-slot batched `DFlash2` (`MAGNETO_BATCH_DFLASH_MAX_B=4|8|16`, `union_r64` + `RB = 4` shared-KV verify, up to `576–594 tok/s` native `c=16`).
- **Zero-RCCL Dual-Card `EP=2` (`--ep 2`) & `DP=N` (`--dp N` / `--devices 0,1`):**
  - **Direct PCIe Gen5 P2P Expert Parallelism (`--ep 2`):** Shards FITQ MoE experts (`[0..63]` on GPU 0, `[64..127]` on GPU 1) and vocab-parallel `unembed` across two R9700 cards (`~5.7 + 4.4 GB` on `2.89bpw`, `~8.7 + 7.2 GB` on `4.70bpw`, zero RCCL, zero KV duplication) with **paired single-device Dual-GPU `HipGraph` capture/replay** synchronized via 2 µs `__HIP_MEMORY_SCOPE_SYSTEM` posted PCIe writes and local-VRAM `s_sleep(1)` self-clearing slot waits → **`264.7 tok/s` GSM8K (`28.8 s`)**, **`7,541 tok/s` 4K (`0.55 s` TTFT, `8,247` native)** & **`7,390 tok/s` 16K (`2.23 s`)** cold HTTP prefill, and **`866.4 tok/s` pure `c=16` decode**.
  - **Lock-Free Data Parallelism (`--dp 2`):** Parallel multi-card startup (`2.81 s`), composite-load + warm-prefix-ring routing (`c=4 -> 2+2`, `c=16 -> 8+8`, **`506.5 tok/s` `c=16` HTTP @ `1.33 s` TTFT**, **`246.1 tok/s` `c=4` @ `0.37 s` TTFT**, `640.4 tok/s` peak), and unified OpenAI/Prometheus `/metrics` (`magneto_dp_size`).
- **Linux-Native Serving & Zero-Stall Async Prefix Cache:** Pre-warmed `epoll` + `eventfd` + `llhttp` + `TCP_QUICKACK` + vectored `sendmsg` HTTP/SSE server (`0.02–0.10 ms` overhead, `0 ms` solo coalescing penalty), inline-key pure-ASCII `tiktoken` (`0.056 ms` @ 4K), `WHT-128` quantized KV (`wht_q8`, `wht_q4`), radix prefix tree with `0.35 ms` GPU unroll + async `transfer_stream()` double-buffered D2H snapshot drain (`5.97×` multi-turn cache hit with zero TTFT/decode stall), and `O_DIRECT` NVMe SSD tiering.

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

### 2. Weights (Native `.fitq` v1.0 & `.dynamo` v1 Formats)

`inkling-2-mini-magneto` auto-detects and loads both:
- **Native FITQ v1.0 (`.fitq`)** checkpoints (`Morrowmake/Inkling-2-Mini-FITQ-2.89bpw`, `4.70bpw`, and native `Inkling-2-Mini-DFlash2-FITQ-6.00bpw` drafters) directly with zero conversion.
- **`.dynamo` v1 weight bundles** (`inkling2-p12.dynamo`, `inkling2-turbo-v5.dynamo`, `inkling2-exl3-2.5bpw.dynamo`) and ModelOpt NVFP4 QAT `DFlash2` checkpoints unmodified. Pack weights from HuggingFace (`thinkingmachines/Inkling-2-Mini`, `grant-ai/Inkling-2-Mini-EXL3`) using the `.dynamo` v1 packer in [`inkling-2-mini-dynamo`](https://github.com/jkuepker/inkling-2-mini-dynamo).

### 3. Serve (Single Card, Dual-Card `EP=2`, or Dual-Card `DP=2`)

```bash
# Dual R9700 Direct PCIe Gen5 P2P EP=2 — FITQ 2.89bpw + DFlash2 + Paired Dual-GPU HipGraphs
# (264.7 tok/s GSM8K in 28.8 s, 7,541 tok/s 4K HTTP prefill @ 0.55 s TTFT, 866.4 pure c=16)
HIP_VISIBLE_DEVICES=0,1 ./build/magneto-serve \
  --ep 2 \
  --model /path/to/Inkling-2-Mini-FITQ-2.89bpw-Morrowmake.fitq \
  --tokenizer-dir /path/to/Inkling-2-Mini \
  --spec dflash \
  --dflash-model /path/to/dflash2-nvfp4-qat \
  --hip-graphs \
  --host 0.0.0.0 --port 8080

# Dual R9700 Data Parallel (DP=2, 506.5 tok/s c=16 HTTP @ 1.33 s TTFT, 246.1 c=4 @ 0.37 s)
HIP_VISIBLE_DEVICES=0,1 ./build/magneto-serve \
  --dp 2 \
  --model /path/to/Inkling-2-Mini-FITQ-2.89bpw-Morrowmake.fitq \
  --tokenizer-dir /path/to/Inkling-2-Mini \
  --spec dflash \
  --dflash-model /path/to/dflash2-nvfp4-qat \
  --hip-graphs \
  --host 0.0.0.0 --port 8080

# Single R9700 — Native FITQ 2.89bpw + DFlash2 + HipGraphs (10.1 GB VRAM, 241.8 tok/s GSM8K, 329.1 c=16)
HIP_VISIBLE_DEVICES=0 ./build/magneto-serve \
  --model /path/to/Inkling-2-Mini-FITQ-2.89bpw-Morrowmake.fitq \
  --tokenizer-dir /path/to/Inkling-2-Mini \
  --spec dflash \
  --dflash-model /path/to/dflash2-nvfp4-qat \
  --hip-graphs \
  --host 0.0.0.0 --port 8080

# Single R9700 (turbo-v5 + QAT DFlash2 + HipGraphs)
HIP_VISIBLE_DEVICES=0 ./build/magneto-serve \
  --model /path/to/inkling2-turbo-v5.dynamo \
  --tokenizer-dir /path/to/Inkling-2-Mini \
  --spec dflash \
  --dflash-model /path/to/dflash2-nvfp4-qat \
  --hip-graphs \
  --host 0.0.0.0 --port 8080
```

For 64K long context with `3.5×` smaller KV cache, add `--kv-dtype wht-q4` (`125.3 tok/s @ 32K` on `1×`, `6,348 tok/s` 32K prefill @ `5.25 s` on `EP=2`). For branching tree speculation, pass `--spec dflash-tree`. For persistent NVMe prefix caching, add `--ssd-cache-dir /path/to/ssd_cache --ssd-cache-gb 64`.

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
