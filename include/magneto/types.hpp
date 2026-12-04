#pragma once

// include/magneto/types.hpp — Frozen Step-0 fundamental constants, enums & config structs
// for thinkingmachines/Inkling-2-Mini (inkling2_loop) on AMD Radeon AI PRO R9700 (gfx1201, ROCm/HIP).
// Pure C++20 header — zero <hip/hip_runtime.h> dependency; compiles cleanly in all host .cpp and .hip TUs.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace magneto {

// ============================================================================
// Exact Inkling-2-Mini (`inkling2_loop`) Architectural Constants
// ============================================================================
inline constexpr uint32_t kHiddenSize          = 2304;
inline constexpr uint32_t kNumLayers           = 24;
inline constexpr uint32_t kCoreStart           = 6;
inline constexpr uint32_t kCoreEnd             = 18;   // exclusive: layers 6..17
inline constexpr uint32_t kNumCoreLayers       = 12;
inline constexpr uint32_t kNumPasses           = 3;
inline constexpr uint32_t kNumVisits           = 48;   // 6 prelude + 12*3 core + 6 coda
inline constexpr uint32_t kNumFullLayers       = 4;    // {5, 11, 17, 23}
inline constexpr uint32_t kNumFullVisits       = 8;    // {5, 11, 17, 23, 29, 35, 41, 47}
inline constexpr uint32_t kNumLocalVisits      = 40;
inline constexpr uint32_t kNumLoopedVisits     = 24;   // visits 18..41 (passes 1 & 2)

inline constexpr uint32_t kNumQHeads           = 24;
inline constexpr uint32_t kNumKVHeads          = 8;
inline constexpr uint32_t kGqaRatio            = 3;
inline constexpr uint32_t kHeadDim             = 128;
inline constexpr uint32_t kQDim                = kNumQHeads * kHeadDim;   // 3072
inline constexpr uint32_t kKVDim               = kNumKVHeads * kHeadDim;  // 1024

inline constexpr uint32_t kDRel                = 16;
inline constexpr uint32_t kRDim                = kNumQHeads * kDRel;      // 384
inline constexpr uint32_t kRelExtent           = 1024;
inline constexpr uint32_t kSlidingWindow       = 1024;
inline constexpr uint32_t kSConvKernel         = 4;
inline constexpr uint32_t kSConvHistory        = kSConvKernel - 1;        // 3
inline constexpr uint32_t kDynTapDim           = kNumKVHeads * kSConvKernel; // 32

// Canonical stacked `in_proj` row counts (vLLM / dynamo slice order):
//   Local  [8600] = q(3072) | r(384) | gate(3072) | sink(24) | k(1024) | v(1024)
//   Global [8664] = local + k_taps(32) | v_taps(32)
inline constexpr uint32_t kInProjLocalRows     = 8600;
inline constexpr uint32_t kInProjGlobalRows    = 8664;
inline constexpr uint32_t kInProjMainRows      = 8192; // q(3072) | gate(3072) | k(1024) | v(1024) (Tier 2a/2b split)

inline constexpr uint32_t kGateRank            = 64;
inline constexpr uint32_t kAttnResBlockLayers  = 6;
inline constexpr uint32_t kMaxAttnResSources   = 5;    // up to 4 blocks + running partial

inline constexpr uint32_t kNumExperts          = 128;
inline constexpr uint32_t kTopKExperts         = 8;
inline constexpr uint32_t kIntermediateSize    = 1152;
inline constexpr uint32_t kW13Rows             = 2 * kIntermediateSize;   // 2304 (de-interleaved: gate[0..1152), up[1152..2304))

inline constexpr uint32_t kVocabSizePadded     = 201024;
inline constexpr uint32_t kVocabSizeReal       = 200058;

// Exact numeric constants (MUST NOT be altered for lossless / G2 fidelity)
inline constexpr float    kRmsNormEps          = 1e-6f;
inline constexpr float    kSrcEps              = 1e-6f;  // AttnRes, controller pair-RMS, L2-clip denominator
inline constexpr float    kQkL2Clip            = 22.627416997969522f; // 16 * sqrt(2)
inline constexpr float    kRelL2Clip           = 8.0f;
inline constexpr uint32_t kLogScalingNFloor    = 8192;
inline constexpr float    kLogScalingAlpha     = 0.1f;
inline constexpr float    kMlpGateSoftcap      = 4.0f;
inline constexpr float    kMlpUpSoftcap        = 25.0f;
inline constexpr float    kRouteScale          = 8.0f;
inline constexpr float    kFinalLogitSoftcap   = 30.0f;
inline constexpr float    kNvfp4OuterDenom     = 2688.0f; // 6 * 448

// Bitmasks over 24 physical layers
inline constexpr uint32_t kFullLayerMask       = (1u << 5) | (1u << 11) | (1u << 17) | (1u << 23);
inline constexpr uint32_t kLocalLayerMask      = ((1u << kNumLayers) - 1u) & ~kFullLayerMask;
inline constexpr uint32_t kNvfp4LayerMask      = (1u << 20) - 1u;         // layers 0..19
inline constexpr uint32_t kMxfp8LayerMask      = 0x00F00000u;             // layers 20..23

// ============================================================================
// QAT DFlash2 Block-Diffusion Drafter Constants (Primary Stage-1 Drafter)
// ============================================================================
inline constexpr uint32_t kDFlashNumLayers      = 5;
inline constexpr uint32_t kDFlashNumQHeads      = 32;
inline constexpr uint32_t kDFlashNumKVHeads     = 8;
inline constexpr uint32_t kDFlashHeadDim        = 128;
inline constexpr uint32_t kDFlashIntermediate   = 6912;
inline constexpr uint32_t kDFlashBlockSize      = 8;    // [anchor, mask_1..mask_7]
inline constexpr uint32_t kDFlashMaxDraft       = 7;
inline constexpr uint32_t kDFlashConvGroupSize  = 16;
inline constexpr uint32_t kDFlashConvKernelSize = 2;
inline constexpr uint32_t kDFlashSlidingWindow  = 2048;
inline constexpr int32_t  kDFlashMaskTokenId    = 200056;
inline constexpr uint32_t kDFlashSelectorRank   = 256;
inline constexpr uint32_t kDFlashSelectorTopK   = 16;
inline constexpr uint32_t kDFlashShortlistSize  = 32768;
inline constexpr float    kDFlashRopeTheta      = 10000.0f;
inline constexpr std::array<uint32_t, 4> kDFlashTapVisits = {5, 23, 41, 48};

// ============================================================================
// Legacy DSpark MTP7 Constants (retained for `.dynamo` v1 header compatibility)
// ============================================================================
inline constexpr uint32_t kDsparkNumLayers     = 3;
inline constexpr uint32_t kDsparkIntermediate  = 9216;
inline constexpr uint32_t kDsparkBlockSize     = 8;
inline constexpr uint32_t kDsparkMaxDraft      = 7;
inline constexpr uint32_t kDsparkMarkovRank    = 256;
inline constexpr uint32_t kDsparkMarkovTopK    = 64;
inline constexpr float    kDsparkRopeTheta     = 1000000.0f;
inline constexpr uint32_t kDsparkLocalWindow   = 1024;
inline constexpr uint32_t kDsparkLocalMask     = (1u << 0) | (1u << 2);
inline constexpr uint32_t kDsparkFRnnRingLen   = 64;
inline constexpr std::array<uint32_t, 4> kDsparkTapVisits = {5, 23, 41, 48};

// ============================================================================
// Inkling-2-Mini Special Token IDs (0..199997 BPE, 199998..200057 specials)
// ============================================================================
inline constexpr int32_t kTokPad                  = 199999; // <|endoftext|>
inline constexpr int32_t kTokMsgUser              = 200000; // <|message_user|>
inline constexpr int32_t kTokMsgModel             = 200001; // <|message_model|>
inline constexpr int32_t kTokMsgSystem            = 200002; // <|message_system|>
inline constexpr int32_t kTokMsgTool              = 200003; // <|message_tool|>
inline constexpr int32_t kTokContentText          = 200004; // <|content_text|>
inline constexpr int32_t kTokContentImage         = 200005; // <|content_image|>
inline constexpr int32_t kTokEos                  = 200006; // <|content_model_end_sampling|> (ONLY stop token)
inline constexpr int32_t kTokContentThinking      = 200008; // <|content_thinking|>
inline constexpr int32_t kTokEndMessage           = 200010; // <|end_message|> (block delimiter, NOT stop!)
inline constexpr int32_t kTokContentToolError     = 200022; // <|content_tool_error|>
inline constexpr int32_t kTokContentXml           = 200024; // <|content_xml|>
inline constexpr int32_t kTokBeginOfText          = 200028; // <|begin_of_text|> (unused)
inline constexpr int32_t kTokInvokeToolJson       = 200049; // <|content_invoke_tool_json|>
inline constexpr int32_t kTokImagePlaceholder     = 200054; // <|unused_200054|>
inline constexpr int32_t kTokDFlashMask           = 200056; // DFlash2 block-diffusion mask token
inline constexpr int32_t kTokInvokeToolText       = 200057; // <|content_invoke_tool_text|>

// ============================================================================
// Visit Schedule Helpers (48 Visits = 6 prelude + 12x3 core + 6 coda)
// ============================================================================
constexpr uint32_t visit_layer(uint32_t v) noexcept {
    if (v < 6) return v;
    if (v < 42) return 6u + ((v - 6u) % 12u);
    return 18u + (v - 42u);
}

constexpr uint32_t visit_pass(uint32_t v) noexcept {
    if (v < 6 || v >= 42) return 0u;
    return (v - 6u) / 12u;
}

constexpr bool is_full_layer(uint32_t layer) noexcept {
    return (layer < kNumLayers) && (((kFullLayerMask >> layer) & 1u) != 0u);
}

constexpr bool is_full_visit(uint32_t v) noexcept {
    return is_full_layer(visit_layer(v));
}

constexpr bool is_core_layer(uint32_t layer) noexcept {
    return layer >= kCoreStart && layer < kCoreEnd;
}

constexpr bool is_looped_visit(uint32_t v) noexcept {
    return v >= 18u && v < 42u; // passes 1 and 2 of layers 6..17
}

// Returns 0..7 for full visits {5, 11, 17, 23, 29, 35, 41, 47}, or UINT32_MAX if SWA.
constexpr uint32_t full_visit_index(uint32_t v) noexcept {
    if (!is_full_visit(v)) return UINT32_MAX;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < v; ++i) {
        if (is_full_visit(i)) ++idx;
    }
    return idx;
}

// Returns 0..39 for SWA visits, or UINT32_MAX if full.
constexpr uint32_t local_visit_index(uint32_t v) noexcept {
    if (is_full_visit(v)) return UINT32_MAX;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < v; ++i) {
        if (!is_full_visit(i)) ++idx;
    }
    return idx;
}

// ============================================================================
// Core Enums (numeric values frozen to match `.dynamo` v1 binary headers!)
// ============================================================================
enum class DType : uint16_t {
    F32             = 0,
    BF16            = 1,
    F16             = 2,
    U8              = 3,
    I8              = 4,
    I32             = 5,
    U32             = 6,
    U64             = 7,
    FP8_E4M3        = 8,   // float8_e4m3fn
    FP8_E5M2        = 9,
    UE8M0           = 10,  // unsigned 8-bit exponent (bias 127) for MXFP8 1x32
    FP4_E2M1_PACKED = 11,  // 2x E2M1 nibbles packed per U8 (low=even col, high=odd col)
    P12_CODES       = 12,  // Lossless 12-bit BF16 plane A/B stream (3*K/2 bytes per row)
    P12_AUX         = 13,  // U32 row descriptors ((start_n<<8)|b_n) + escape coords ((col<<16)|bf16)
};

enum class WeightTier : uint8_t {
    Native  = 0,  // Official verbatim NVFP4 L0-19 + MXFP8 L20-23 + BF16 dense/unembed
    P12     = 1,  // Lossless: P12 (12.016 bpw) on in_proj/wo/unembed/ctrl + FP8 HeadScreen
    FP8Attn = 2,  // Tier 2a: Per-row FP8 on main attn/unembed, P12 ctrl, BF16/P12 sensitive
    Turbo   = 3,  // Tier 2b: AWQ+GPTQ NVFP4 main attn (+ opt NVFP4 L20-23) + Per-row FP8 sensitive/head/ctrl
    EXL3    = 4,  // EXL3 2.5 bpw mcg trellis MoE experts + Per-row FP8 dense/unembed
    FITQ    = 5,  // Native FITQ v1.0 trellis MoE experts (t2..t6) + Plain8 dense/unembed
};

enum class DraftWeightTier : uint8_t {
    BF16          = 0,  // Lossless BF16 drafter body + shared target lm_head
    FP8           = 1,  // FP8 drafter body + FP8 lm_head
    NVFP4_Sidecar = 2,  // Q4/NVFP4 drafter body + NVFP4 draft lm_head
};

enum class KVDtype : uint8_t {
    BF16              = 0,  // Exact BF16 K & V (default)
    Q8_B32            = 1,  // Symmetric int8 block-32
    WHT_KQ8B16_VQ8B32 = 2,  // Near-lossless: WHT-128 K-Q8_b16 + V-Q8_b32 (+ [0..4) & hot-64 BF16)
    WHT_KQ8B16_VQ4B32 = 3,  // Long-ctx / high-conc: WHT-128 K-Q8_b16 + V-Q4_b32 (+ [0..4) & hot-64 BF16)
};

enum class SpecMode : uint8_t {
    Off         = 0,
    SuffixOnly  = 1,  // Stage 0: <5 us CPU Suffix-Automaton prompt lookup
    DSpark      = 2,  // Legacy Stage 1: DSpark MTP7 (if mtp.* loaded)
    Cascade     = 3,  // Stage 0 Suffix-Automaton -> Stage 1 (DFlash2 if loaded, else DSpark)
    DFlash2     = 4,  // Stage 1: QAT DFlash2 5-layer NVFP4 block-diffusion chain
    DFlash2Tree = 5,  // Stage 1: QAT DFlash2 speculative tree verification
};

enum class FinishReason : uint8_t {
    None      = 0,
    Stop      = 1,
    Length    = 2,
    ToolCalls = 3,
    Cancelled = 4,
    Error     = 5,
};

enum class ErrorCode : int32_t {
    Ok                  = 0,
    InvalidArgument     = 1,
    IoError             = 2,
    FormatError         = 3,
    OutOfMemory         = 4,
    HipError            = 5,
    ContextOverflow     = 6,
    Cancelled           = 7,
    Unsupported         = 8,
    Busy                = 9,
};

struct Status {
    ErrorCode   code = ErrorCode::Ok;
    std::string message;

    bool ok() const noexcept { return code == ErrorCode::Ok; }
    static Status Ok() { return {}; }
    static Status Err(ErrorCode c, std::string msg) { return {c, std::move(msg)}; }
};

// ============================================================================
// Runtime Configuration & Sampling Structs
// ============================================================================
struct SamplingParams {
    float    temperature = 0.0f;       // 0.0 = strictly deterministic greedy (lowest-id tie break)
    float    top_p       = 1.0f;
    int32_t  top_k       = 0;          // 0 = disabled
    float    min_p       = 0.0f;
    uint64_t seed        = 0;          // Philox4x32-10 PRNG seed (exact T>0 reproducibility)
    bool     has_seed    = false;
    uint32_t max_tokens  = 8192;
    uint32_t min_tokens  = 0;
    bool     ignore_eos  = false;
    std::vector<int32_t> stop_token_ids;
    std::vector<std::pair<int32_t, float>> logit_bias; // token_id -> additive bias before softmax
};

struct SpecConfig {
    SpecMode        mode                   = SpecMode::Off;
    DraftWeightTier draft_tier             = DraftWeightTier::NVFP4_Sidecar;
    uint32_t        max_draft_k            = 7;      // DFlash2 / DSpark K <= 7 (chain)
    uint32_t        max_tree_rows          = 8;      // DFlash2Tree total verify rows R <= 16
    bool            adaptive_cut           = true;   // cut(r) = clamp(1.34 * sqrt(r), 0.30, 0.80)
    float           fixed_cut              = 0.50f;  // used if adaptive_cut == false
    float           per_step_tau           = 0.0f;   // 0.0 = disabled (use cumulative cut)
    bool            sampled_spec           = true;   // exact T>0 Mode B rejection sampling (with softcap 30!)
    bool            use_open_verify        = true;   // commitOpen zero-rollback cursor
    uint32_t        suffix_min_ngram       = 6;      // Stage-0 Suffix Automaton min match
    uint32_t        suffix_confident_match = 24;
    uint32_t        suffix_max_k           = 16;
    uint32_t        suffix_cooldown_steps  = 16;     // Cooldown after consecutive full reject
    bool            enable_head_screen     = true;   // greedy 1-row exact FP8 screen (C_cap=64)
};

struct EngineConfig {
    std::string model_path;            // Path to packed `.dynamo` v1 bundle
    std::string tokenizer_dir;         // Directory containing tokenizer.json / tiktoken/ / chat_template.jinja
    std::string dflash_model_dir;      // Optional path to QAT DFlash2 directory (e.g. dflash2-nvfp4-qat/)
    std::string served_model_name      = "inkling-2-mini";
    std::string ssd_cache_dir;         // Empty = RAM-only prefix cache
    uint64_t    ssd_cache_max_bytes    = 64ULL * 1024 * 1024 * 1024; // 64 GiB default NVMe SSD cache cap
    uint64_t    ram_cache_max_bytes    = 8ULL * 1024 * 1024 * 1024;  // 8 GiB unpinned L1 RAM radix tier
    int32_t     device_id              = 0;      // Pinned R9700 card index (honors HIP_VISIBLE_DEVICES)
    uint32_t    ep_size                = 1;      // 1 = single-card; 2 = dual-card PCIe P2P EP=2 MoE + Vocab-Parallel lm_head
    int32_t     ep_peer_device_id      = -1;     // Peer GPU index for ep_size==2 (<0 => device_id + 1)
    uint32_t    pinned_staging_mb      = 512;    // Hard cap on hipHostMalloc pinned staging pool (MiB)
    uint32_t    kv_budget_mb           = 0;      // 0 = auto-size from free VRAM after weights + arena
    uint32_t    max_model_len          = 65536;
    uint32_t    max_num_seqs           = 16;
    uint32_t    prefill_chunk          = 2048;
    uint32_t    busy_chunk             = 2048;
    uint32_t    kv_page_tokens         = 256;    // 1:1 with SSD Global Pages (.ips)
    uint32_t    ssd_io_threads         = 4;      // O_DIRECT pread/pwrite workers
    KVDtype     kv_dtype               = KVDtype::BF16;
    SpecConfig  spec                   = {};
    bool        use_hip_graphs         = true;   // Capture/replay decode, verify & draft HIP Graphs
    bool        skip_unused_mtp        = true;   // Skip uploading mtp.* tensors when DSpark is inactive (~620 MB VRAM saved)
    bool        unpack_ctrl_bf16       = true;   // Unpack 144 tiny loop controllers (~54 MiB) to BF16 on-device at load
    bool        enable_fp8_wmma_moe    = false;  // Phase 3 opt-in v_perm e2m1->e4m3 FP8 WMMA MoE prefill (default BF16 WMMA)
    bool        enable_prefix_cache    = true;
    bool        enable_ring_snapshots  = true;   // Prompt-boundary GPU ring snapshots for exact multi-turn reuse
    bool        enable_macro_fused     = true;   // Macro-fused visit path (fallback: modular Phase 2 path)
    bool        strict_rows_exact      = false;  // True enforces bitwise 1-row==R-row; False unlocks KV-sharing GQA Split-K
};

struct RequestMetrics {
    uint32_t prompt_tokens      = 0;
    uint32_t cached_tokens      = 0;
    uint32_t completion_tokens  = 0;
    uint32_t reasoning_tokens   = 0;
    double   prompt_ms          = 0.0;
    double   decode_ms          = 0.0;
    double   ssd_load_ms        = 0.0;
    uint64_t ssd_read_bytes     = 0;
    uint32_t spec_proposed      = 0;
    uint32_t spec_accepted      = 0;
    uint32_t spec_steps         = 0;
};

} // namespace magneto
