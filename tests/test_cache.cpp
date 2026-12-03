// tests/test_cache.cpp — CPU-only Unit Test Suite (`ctest -L cpu`, zero GPU runtime calls):
//   1. BLAKE3 official RFC vectors (single & multi-chunk Merkle) + streaming XXH64 parity
//   2. WHT-128 orthogonality, IEEE FP16/BF16 roundtrip, asymmetric KV quant & KVPoolGeometry
//   3. Mandatory `align_resume_len_bitwise` (`kMinPrefillPassRows = 17` / `kRingMargin = 16`) guard
//   4. Linux `O_DIRECT | O_CLOEXEC` + buffered `posix_fadvise` fallback `SsdStore` roundtrip,
//      checksum corruption rejection, warm restart & LRU eviction
//   5. `RadixPrefixTree` two-tier RAM/SSD prefix lookup, turn boundaries, ref-counting & LRU eviction
//   6. `SuffixAutomaton` prompt-lookup matching, EOS truncation, hysteresis & cooldown
//   7. `ModelConfig` 48-visit schedule, bit-exact P12 unpack (all 65,536 BF16 patterns!), and
//      synthetic `.dynamo` v1 header/tensor-table parser (`device == nullptr`, XXH64, `skip_unused_mtp`)
//   8. `ContinuousBatchScheduler` `kv_slot->seq_len` lifecycle regression test (prefill, 1-tok decode,
//      speculative multi-token commit, prefix-cache resume — zero off-by-1 KV holes!)

#include "../src/cache/blake3.hpp"
#include "../src/cache/cache_internal.hpp"
#include "../src/cache/scheduler.hpp"
#include "../src/model/model_config.hpp"
#include "../src/model/weights_vram.hpp"
#include "magneto/engine.hpp"
#include "magneto/format.hpp"
#include "magneto/kv_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::cache;

#define TEST_ASSERT(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond);\
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

std::string make_temp_dir(const char* tag) {
    const char* base = std::getenv("MAGNETO_TEST_TMPDIR");
    std::string prefix = (base && base[0] != '\0') ? std::string(base) : std::string("/tmp");
    std::string tmpl = prefix + "/magneto_test_" + std::string(tag) + "_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* res = ::mkdtemp(buf.data());
    TEST_ASSERT(res != nullptr, "mkdtemp failed");
    return std::string(res);
}

// Reference P12 lossless encoder matching `tools/p12_codec.py::pack_p12` for self-contained tests.
struct P12Encoded {
    std::vector<uint8_t>  codes;
    std::vector<uint32_t> aux;
};

P12Encoded encode_p12_ref(const uint16_t* w_bf16, uint32_t rows, uint32_t cols) {
    TEST_ASSERT(rows > 0 && cols > 0 && (cols % 8u) == 0, "P12 requires cols % 8 == 0");
    P12Encoded out;
    const size_t row_code_bytes = (3ULL * cols) / 2ULL;
    out.codes.assign(static_cast<size_t>(rows) * row_code_bytes, 0);

    std::vector<uint32_t> bases(rows, 0);
    std::vector<uint32_t> starts(rows + 1u, 0);
    std::vector<uint32_t> escapes;

    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t* row = w_bf16 + static_cast<size_t>(r) * cols;
        uint32_t hist[256] = {};
        for (uint32_t c = 0; c < cols; ++c) {
            hist[(row[c] >> 7u) & 0xFFu] += 1u;
        }
        uint32_t best_b = 0;
        uint32_t best_cnt = 0;
        for (uint32_t b = 0; b <= 240u; ++b) {
            uint32_t cnt = 0;
            for (uint32_t k = 0; k < 16u; ++k) cnt += hist[b + k];
            if (cnt > best_cnt) {
                best_cnt = cnt;
                best_b   = b;
            }
        }
        bases[r]  = best_b;
        starts[r] = static_cast<uint32_t>(escapes.size());

        std::vector<uint32_t> halves(cols, 0);
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t u = row[c];
            const uint32_t e = (u >> 7u) & 0xFFu;
            if (e >= best_b && e <= best_b + 15u) {
                halves[c] = (u & 0x807Fu) | ((e - best_b) << 7u);
            } else {
                halves[c] = 0u;
                escapes.push_back((c << 16u) | u);
            }
        }

        uint8_t* plane_a = out.codes.data() + static_cast<size_t>(r) * row_code_bytes;
        uint8_t* plane_b = plane_a + cols;
        const uint32_t chunks = cols / 8u;
        for (uint32_t ch = 0; ch < chunks; ++ch) {
            const uint32_t q0 = halves[8u * ch + 0] | (halves[8u * ch + 1] << 16u);
            const uint32_t q1 = halves[8u * ch + 2] | (halves[8u * ch + 3] << 16u);
            const uint32_t q2 = halves[8u * ch + 4] | (halves[8u * ch + 5] << 16u);
            const uint32_t q3 = halves[8u * ch + 6] | (halves[8u * ch + 7] << 16u);

            const uint32_t w0 = q0 | ((q3 & 0x000F000Fu) << 11u);
            const uint32_t w1 = q1 | ((q3 & 0x00F000F0u) <<  7u);
            const uint32_t w2 = q2 | ((q3 & 0x07000700u) <<  3u) | ((q3 & 0x80008000u) >> 1u);

            std::memcpy(plane_a + static_cast<size_t>(ch) * 8u, &w0, 4);
            std::memcpy(plane_a + static_cast<size_t>(ch) * 8u + 4u, &w1, 4);
            std::memcpy(plane_b + static_cast<size_t>(ch) * 4u, &w2, 4);
        }
    }
    starts[rows] = static_cast<uint32_t>(escapes.size());

    out.aux.resize(static_cast<size_t>(rows) + 1u + escapes.size());
    for (uint32_t r = 0; r < rows; ++r) {
        out.aux[r] = (starts[r] << 8u) | bases[r];
    }
    out.aux[rows] = starts[rows] << 8u;
    for (size_t i = 0; i < escapes.size(); ++i) {
        out.aux[static_cast<size_t>(rows) + 1u + i] = escapes[i];
    }
    return out;
}

// ============================================================================
// Test 1: BLAKE3 RFC Vectors & Streaming XXH64 Parity
// ============================================================================
void test_blake3_and_xxh64() {
    std::printf("[TEST 1] BLAKE3 official RFC vectors & streaming XXH64 parity...\n");

    Hash256 h0 = blake3_hash(nullptr, 0);
    TEST_ASSERT(hash_to_hex(h0) == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
                "BLAKE3 empty vector mismatch");
    TEST_ASSERT(model_detail::blake3_hash(nullptr, 0) == h0,
                "model_detail::blake3_hash must match cache::blake3_hash");

    std::vector<uint8_t> pattern(4096);
    for (size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<uint8_t>(i % 251);
    }

    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 1)) ==
                "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
                "BLAKE3 1-byte mismatch");
    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 64)) ==
                "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
                "BLAKE3 64-byte mismatch");
    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 65)) ==
                "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee",
                "BLAKE3 65-byte mismatch");
    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 1024)) ==
                "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
                "BLAKE3 1024-byte mismatch");
    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 1025)) ==
                "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
                "BLAKE3 1025-byte Merkle mismatch");
    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 2048)) ==
                "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
                "BLAKE3 2048-byte mismatch");

    Hash256 oneshot = blake3_hash(pattern.data(), 4096);
    TEST_ASSERT(model_detail::blake3_hash(pattern.data(), 4096) == oneshot,
                "model_detail::blake3_hash 4096 mismatch");

    Blake3Hasher inc;
    size_t pos = 0, step = 17;
    while (pos < 4096) {
        size_t take = std::min(step, 4096 - pos);
        inc.update(pattern.data() + pos, take);
        pos += take;
        step = (step * 3 + 7) % 313 + 1;
    }
    TEST_ASSERT(inc.finalize() == oneshot, "Incremental BLAKE3 mismatch");

    Hash256 decoded{};
    TEST_ASSERT(hex_to_hash(hash_to_hex(oneshot), &decoded) && decoded == oneshot,
                "hex_to_hash roundtrip failed");

    // Streaming XXH64 vs one-shot XXH64 across small, boundary, and multi-block lengths
    for (size_t len : {size_t(0), size_t(1), size_t(7), size_t(31), size_t(32), size_t(33),
                       size_t(63), size_t(128), size_t(1000), size_t(4096)}) {
        const uint64_t expected = model_detail::xxh64_hash(pattern.data(), len, 0);
        model_detail::Xxh64Hasher xh(0);
        size_t p = 0;
        size_t s = 5;
        while (p < len) {
            size_t take = std::min(s, len - p);
            xh.update(pattern.data() + p, take);
            p += take;
            s = (s * 7 + 3) % 41 + 1;
        }
        TEST_ASSERT(xh.finalize() == expected, "Streaming Xxh64Hasher mismatch vs one-shot");
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 2: WHT-128, IEEE FP16/BF16, Asymmetric KV Quant & KVPoolGeometry
// ============================================================================
void test_wht128_and_geometry() {
    std::printf("[TEST 2] WHT-128 orthogonality, IEEE FP16, KV quant & KVPoolGeometry...\n");

    // Verify true IEEE-754 binary16 roundtrip (normals, subnormals, zero, neg, inf)
    for (float v : {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 65504.0f, 6.103515625e-5f, 5.9604644775e-8f}) {
        uint16_t h = quant::fp32_to_fp16(v);
        float back = quant::fp16_to_fp32(h);
        TEST_ASSERT(std::fabs(back - v) <= std::fabs(v) * 1e-3f + 1e-7f, "FP16 roundtrip inaccurate");
    }
    TEST_ASSERT(quant::fp32_to_fp16(1.0f) == 0x3C00u, "IEEE FP16(1.0) must be 0x3C00");
    TEST_ASSERT(quant::fp32_to_fp16(-2.0f) == 0xC000u, "IEEE FP16(-2.0) must be 0xC000");

    // WHT-128 self-inverse and inner-product preservation
    float q[128], k[128], q_rot[128], k_rot[128];
    float dot_orig = 0.0f;
    for (int i = 0; i < 128; ++i) {
        q[i] = std::sin(static_cast<float>(i) * 0.37f) * 1.5f;
        k[i] = (i == 13) ? 14.0f : (std::cos(static_cast<float>(i) * 0.53f) * 0.8f);
        q_rot[i] = q[i];
        k_rot[i] = k[i];
        dot_orig += q[i] * k[i];
    }
    quant::wht128_inplace(q_rot);
    quant::wht128_inplace(k_rot);
    float dot_rot = 0.0f;
    for (int i = 0; i < 128; ++i) dot_rot += q_rot[i] * k_rot[i];
    TEST_ASSERT(std::fabs(dot_orig - dot_rot) < 1e-4f, "WHT-128 inner product error");
    quant::wht128_inplace(k_rot);
    double err2 = 0.0, norm2 = 0.0;
    for (int i = 0; i < 128; ++i) {
        double d = static_cast<double>(k_rot[i]) - static_cast<double>(k[i]);
        err2  += d * d;
        norm2 += static_cast<double>(k[i]) * static_cast<double>(k[i]);
        TEST_ASSERT(std::fabs(k_rot[i] - k[i]) < 1e-5f, "WHT-128 self-inverse element error >= 1e-5");
    }
    TEST_ASSERT(std::sqrt(err2 / norm2) < 1e-6, "WHT-128 orthogonality rel L2 error >= 1e-6");

    // Geometry sizing checks
    auto g_bf16 = KVPoolGeometry::compute(KVDtype::BF16, 256);
    TEST_ASSERT(g_bf16.full_token_bytes == 32768ULL, "BF16 full_token_bytes == 32 KiB");
    TEST_ASSERT(g_bf16.global_page_bytes == 8ULL * 1024 * 1024, "BF16 256-tok page == 8 MiB");
    TEST_ASSERT(g_bf16.swa_rings_bytes == 170393600ULL, "BF16 SWA rings == 162.5 MiB");
    TEST_ASSERT(g_bf16.conv_rings_bytes == 12140544ULL, "Conv rings == 11.58 MiB");
    TEST_ASSERT(g_bf16.dflash_kv_rings_bytes == 43253760ULL, "DFlash2 KV rings == 41.25 MiB");

    auto g_wht_q4 = KVPoolGeometry::compute(KVDtype::WHT_KQ8B16_VQ4B32, 256);
    TEST_ASSERT(g_wht_q4.full_token_bytes == 13824ULL, "WHT-Q4 full_token_bytes == 13.5 KiB");
    TEST_ASSERT(g_wht_q4.global_page_bytes == 3538944ULL, "WHT-Q4 page == 3.54 MB");
    TEST_ASSERT((g_wht_q4.global_page_bytes % kSsdFileAlign) == 0, "Global page 16 KiB aligned");

    // All 4 KVDtypes quant/dequant roundtrip
    float k_row[kKVDim], v_row[kKVDim], k_rec[kKVDim], v_rec[kKVDim];
    for (uint32_t i = 0; i < kKVDim; ++i) {
        k_row[i] = ((i % 128) == 7) ? 9.5f : std::sin(static_cast<float>(i) * 0.11f);
        v_row[i] = std::cos(static_cast<float>(i) * 0.19f);
    }
    uint8_t packed_k[4096], packed_v[4096];
    for (KVDtype dt : {KVDtype::BF16, KVDtype::Q8_B32, KVDtype::WHT_KQ8B16_VQ8B32, KVDtype::WHT_KQ8B16_VQ4B32}) {
        quant::quantize_kv_row(k_row, dt, true, packed_k);
        quant::dequantize_kv_row(packed_k, dt, true, k_rec);
        quant::quantize_kv_row(v_row, dt, false, packed_v);
        quant::dequantize_kv_row(packed_v, dt, false, v_rec);

        double err_k = 0.0, norm_k = 0.0, err_v = 0.0, norm_v = 0.0;
        for (uint32_t i = 0; i < kKVDim; ++i) {
            double dk = static_cast<double>(k_rec[i]) - k_row[i];
            double dv = static_cast<double>(v_rec[i]) - v_row[i];
            err_k += dk * dk; norm_k += static_cast<double>(k_row[i]) * k_row[i];
            err_v += dv * dv; norm_v += static_cast<double>(v_row[i]) * v_row[i];
        }
        TEST_ASSERT(std::sqrt(err_k / norm_k) < 0.015, "Key quant error too high");
        const double v_tol = (dt == KVDtype::WHT_KQ8B16_VQ4B32) ? 0.12 : 0.015;
        TEST_ASSERT(std::sqrt(err_v / norm_v) < v_tol, "Value quant error too high");
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 3: `align_resume_len_bitwise` Backoff Guard
// ============================================================================
void test_align_resume_len_bitwise() {
    std::printf("[TEST 3] align_resume_len_bitwise backoff guard (rem = 0..24)...\n");

    // Prompt too short (<= 17) -> must return 0
    TEST_ASSERT(align_resume_len_bitwise(17, 17, 17) == 0, "prompt_len == 17 must return 0");
    TEST_ASSERT(align_resume_len_bitwise(10, 10, 10) == 0, "prompt_len < 17 must return 0");
    TEST_ASSERT(align_resume_len_bitwise(100, 0, 0) == 0, "candidate == 0 must return 0");

    // Exact prompt match (prompt_len == snapshot_len == 256): backs off by 17 -> 239 (backoff 17 > 16! wait!)
    // WAIT: verify exact math!
    // candidate = 256, prompt = 256 -> resume clamped to 255 -> rem = 1 -> needed_backoff = 16 -> resume = 239.
    // snapshot_len - resume = 256 - 239 = 17 > kRingMargin(16) -> returns 0!
    // Whereas prompt = 257, snapshot = 256 -> rem = 1 -> needed_backoff = 16 -> resume = 240 -> 256 - 240 = 16 <= 16 -> returns 240!
    TEST_ASSERT(align_resume_len_bitwise(256, 256, 256) == 0, "Exact match exceeds 16-row margin by 1");
    TEST_ASSERT(align_resume_len_bitwise(257, 256, 256) == 240, "rem=1 backs off by 16 (within kRingMargin=16)");

    for (uint32_t rem = 1; rem <= 24; ++rem) {
        const uint32_t snap_len   = 300;
        const uint32_t prompt_len = snap_len + rem;
        const uint32_t r = align_resume_len_bitwise(prompt_len, snap_len, snap_len);
        if (rem < kMinPrefillPassRows) {
            TEST_ASSERT(r == prompt_len - kMinPrefillPassRows, "Must back off so remaining == 17");
            TEST_ASSERT(snap_len - r <= kRingMargin, "Backoff must stay within kRingMargin=16");
        } else {
            TEST_ASSERT(r == snap_len, "rem >= 17 needs zero backoff");
        }
    }

    // Outside ring margin (snapshot_len - resume > 16) -> falls back to 0
    TEST_ASSERT(align_resume_len_bitwise(400, 300, 350) == 0, "Outside ring margin must return 0");

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 4: Linux `O_DIRECT` + Buffered Fallback `SsdStore` Roundtrip & LRU
// ============================================================================
void test_ssd_store_odirect_and_lru() {
    std::printf("[TEST 4] Linux O_DIRECT + buffered fallback SsdStore roundtrip & LRU...\n");

    const std::string dir = make_temp_dir("ssd");
    const Hash256 fp = blake3_hash("magneto-ssd-test-fp", 19);

    // 1. Test default mode (O_DIRECT on ext4/NVMe, auto-fallback on tmpfs) AND forced buffered fallback
    const uint64_t page_bytes = 64ULL * 1024; // 64 KiB synthetic global page (multiple of 16 KiB)
    const uint64_t file_bytes = kSsdFileAlign + page_bytes; // 80 KiB per .ips file

    for (bool force_buf : {false, true}) {
        const std::string sub = dir + (force_buf ? "/buf" : "/direct");
        SsdStore store;
        // Quota fits exactly 2 pages + 16 KiB headroom (176 KiB -> 3rd write evicts LRU!)
        TEST_ASSERT(store.init(sub, fp, 2ULL * file_bytes + 16384ULL, 4).ok(), "SsdStore::init failed");
        store.set_force_buffered_io(force_buf);

        AlignedBuffer p1, p2, p3, read_buf;
        TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &p1).ok(), "alloc p1");
        TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &p2).ok(), "alloc p2");
        TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &p3).ok(), "alloc p3");
        TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &read_buf).ok(), "alloc read_buf");
        for (uint64_t i = 0; i < page_bytes; ++i) {
            p1.ptr[i] = static_cast<uint8_t>((i * 13 + 1) & 0xFF);
            p2.ptr[i] = static_cast<uint8_t>((i * 29 + 2) & 0xFF);
            p3.ptr[i] = static_cast<uint8_t>((i * 47 + 3) & 0xFF);
        }

        const Hash256 h1 = blake3_hash("page1", 5);
        const Hash256 h2 = blake3_hash("page2", 5);
        const Hash256 h3 = blake3_hash("page3", 5);

        TEST_ASSERT(store.write_global_page(h1, 256, KVDtype::BF16, p1.ptr, page_bytes).ok(), "write p1");
        TEST_ASSERT(store.write_global_page(h2, 256, KVDtype::BF16, p2.ptr, page_bytes).ok(), "write p2");
        TEST_ASSERT(store.has_global_page(h1) && store.has_global_page(h2), "both pages present");

        // Touch p1 via read so p2 becomes LRU victim!
        uint64_t bread = 0;
        double ms = 0.0;
        TEST_ASSERT(store.read_global_page(h1, 256, KVDtype::BF16, read_buf.ptr, page_bytes, &bread, &ms).ok(),
                    "read p1");
        TEST_ASSERT(std::memcmp(read_buf.ptr, p1.ptr, static_cast<size_t>(page_bytes)) == 0,
                    "p1 roundtrip byte mismatch");
        TEST_ASSERT(bread == file_bytes, "bytes read mismatch");

        // Writing p3 must evict p2 (LRU) while keeping p1!
        TEST_ASSERT(store.write_global_page(h3, 256, KVDtype::BF16, p3.ptr, page_bytes).ok(), "write p3");
        TEST_ASSERT(store.evictions_total() == 1, "expected 1 LRU eviction");
        TEST_ASSERT(store.has_global_page(h1) && !store.has_global_page(h2) && store.has_global_page(h3),
                    "LRU eviction must evict h2 and retain h1, h3");

        // Multi-threaded batch read of h1 + h3
        AlignedBuffer b1, b3;
        TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &b1).ok() && AlignedBuffer::allocate(page_bytes, &b3).ok(),
                    "alloc batch bufs");
        uint64_t batch_b = 0;
        TEST_ASSERT(store.read_global_pages_batch({h1, h3}, 256, KVDtype::BF16,
                                                  {b1.ptr, b3.ptr}, page_bytes, &batch_b, &ms).ok(),
                    "read_global_pages_batch failed");
        TEST_ASSERT(std::memcmp(b1.ptr, p1.ptr, static_cast<size_t>(page_bytes)) == 0 &&
                    std::memcmp(b3.ptr, p3.ptr, static_cast<size_t>(page_bytes)) == 0,
                    "batch read data mismatch");

        if (force_buf) {
            TEST_ASSERT(store.buffered_fallback_opens_total() > 0 && store.direct_io_opens_total() == 0,
                        "forced buffered mode counters mismatch");
        } else {
            TEST_ASSERT((store.direct_io_opens_total() + store.buffered_fallback_opens_total()) > 0,
                        "expected non-zero I/O opens");
            std::printf("    (default mode: O_DIRECT opens=%llu, buffered fallback opens=%llu)\n",
                        static_cast<unsigned long long>(store.direct_io_opens_total()),
                        static_cast<unsigned long long>(store.buffered_fallback_opens_total()));
        }

        // Leaf tail (.idt) roundtrip + warm restart discovery
        LeafRingSnapshotData tail{};
        tail.entry_hash      = blake3_hash("tail-128", 8);
        tail.build_fp        = fp;
        tail.prompt_len      = 128;
        tail.swa_rows        = 128;
        tail.draft_ctx_rows  = 128;
        tail.kv_dtype        = KVDtype::BF16;
        tail.has_draft_state = kDraftStateDFlash2;
        tail.swa_bytes       = 16384;
        tail.conv_bytes      = 16384;
        tail.draft_bytes     = 16384;
        tail.hot_bf16_bytes  = 16384;
        TEST_ASSERT(AlignedBuffer::allocate(tail.total_payload_bytes(), &tail.payload).ok(), "alloc tail");
        for (uint64_t i = 0; i < tail.total_payload_bytes(); ++i) {
            tail.payload.ptr[i] = static_cast<uint8_t>((i * 31 + 7) & 0xFF);
        }

        SsdStore store_big;
        const std::string sub_tail = sub + "_tail";
        TEST_ASSERT(store_big.init(sub_tail, fp, 16ULL << 20, 4).ok(), "init tail store");
        store_big.set_force_buffered_io(force_buf);
        TEST_ASSERT(store_big.write_leaf_tail(tail).ok(), "write_leaf_tail");
        TEST_ASSERT(store_big.has_leaf_tail(tail.entry_hash), "has_leaf_tail");

        LeafRingSnapshotData tail_out{};
        TEST_ASSERT(store_big.read_leaf_tail(tail.entry_hash, KVDtype::BF16, &tail_out).ok(), "read_leaf_tail");
        TEST_ASSERT(tail_out.prompt_len == 128 && tail_out.has_draft_state == kDraftStateDFlash2,
                    "tail header fields mismatch");
        TEST_ASSERT(std::memcmp(tail_out.payload.ptr, tail.payload.ptr,
                                static_cast<size_t>(tail.total_payload_bytes())) == 0,
                    "tail payload mismatch");

        // Warm restart discovery
        store_big.shutdown();
        SsdStore store_warm;
        TEST_ASSERT(store_warm.init(sub_tail, fp, 16ULL << 20, 2).ok(), "warm init");
        TEST_ASSERT(store_warm.has_leaf_tail(tail.entry_hash), "warm restart must rediscover .idt");
        auto lens = store_warm.tail_prompt_lengths();
        TEST_ASSERT(lens.size() == 1 && lens[0] == 128, "warm tail_prompt_lengths mismatch");

        // Corrupt 1 byte of payload on disk -> BLAKE3 checksum must catch it!
        {
            std::string tpath = store_warm.tail_path(tail.entry_hash);
            int fd = ::open(tpath.c_str(), O_RDWR);
            TEST_ASSERT(fd >= 0, "open for corruption test");
            uint8_t b = 0;
            TEST_ASSERT(::pread(fd, &b, 1, static_cast<off_t>(kSsdFileAlign)) == 1, "pread byte");
            b ^= 0xFFu;
            TEST_ASSERT(::pwrite(fd, &b, 1, static_cast<off_t>(kSsdFileAlign)) == 1, "pwrite corrupt byte");
            ::close(fd);
            LeafRingSnapshotData bad_out{};
            Status bst = store_warm.read_leaf_tail(tail.entry_hash, KVDtype::BF16, &bad_out);
            TEST_ASSERT(!bst.ok() && bst.code == ErrorCode::FormatError,
                        "corrupted .idt payload must fail BLAKE3 checksum");
        }
        store_warm.shutdown();
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 5: RadixPrefixTree Longest-Prefix, Pinning & Eviction
// ============================================================================
void test_radix_tree() {
    std::printf("[TEST 5] RadixPrefixTree lookup, pinning & RAM/SSD eviction...\n");

    const Hash256 fp = blake3_hash("radix-test", 10);
    // Budget fits 1 snapshot of 64 KiB
    RadixPrefixTree tree(fp, /*page_tokens=*/64, /*max_ram_snapshot_bytes=*/64ULL * 1024);

    std::vector<int32_t> prompt(200);
    for (int i = 0; i < 200; ++i) prompt[i] = 1000 + i;
    prompt[149] = kTokEndMessage; // Turn boundary at len = 150

    int32_t pids[2] = {10, 11};
    std::vector<Hash256> hashes;
    tree.insert_pages(prompt.data(), 2, pids, /*on_ssd=*/true, &hashes);
    TEST_ASSERT(hashes.size() == 2 && tree.cached_ram_pages_count() == 2, "insert_pages failed");

    // Pin page 0 -> eviction must select unpinned page 1
    tree.add_page_ref(hashes[0]);
    Hash256 ev_h{};
    int32_t ev_pid = -1;
    TEST_ASSERT(tree.select_evictable_ram_page(&ev_h, &ev_pid) && ev_pid == 11,
                "must evict unpinned page 11");
    tree.release_page_ref(hashes[0]);

    // Insert leaf snapshot at turn boundary 150
    auto snap1 = std::make_shared<LeafRingSnapshotData>();
    snap1->prompt_len = 150;
    snap1->swa_bytes  = 64ULL * 1024;
    TEST_ASSERT(AlignedBuffer::allocate(64ULL * 1024, &snap1->payload).ok(), "alloc snap1");
    tree.insert_leaf_snapshot(prompt.data(), 150, snap1, /*on_ssd=*/false);
    TEST_ASSERT(tree.ram_snapshot_bytes_used() == 64ULL * 1024, "RAM snapshot charge mismatch");

    // Query with 200-token prompt sharing prefix [0..150) -> rem=50 >= 17 -> exact resume at 150!
    auto res = tree.lookup(prompt.data(), 200, nullptr, /*require_ring_snapshot=*/true);
    TEST_ASSERT(res.effective_resume == 150 && res.has_leaf_snapshot && res.leaf_in_ram,
                "expected RAM leaf snapshot match at 150");
    TEST_ASSERT(res.matched_full_pages == 2, "expected 2 matched full pages");

    // Query with 155-token prompt -> rem=5 < 17 -> backs off by 12 -> resume=138!
    auto res_bo = tree.lookup(prompt.data(), 155, nullptr, /*require_ring_snapshot=*/true);
    TEST_ASSERT(res_bo.effective_resume == 138, "expected bitwise backoff resume at 138");

    // Insert second 64 KiB snapshot -> evicts snap1 from RAM
    std::vector<int32_t> prompt2(200);
    for (int i = 0; i < 200; ++i) prompt2[i] = 5000 + i;
    auto snap2 = std::make_shared<LeafRingSnapshotData>();
    snap2->prompt_len = 128;
    snap2->swa_bytes  = 64ULL * 1024;
    TEST_ASSERT(AlignedBuffer::allocate(64ULL * 1024, &snap2->payload).ok(), "alloc snap2");
    tree.insert_leaf_snapshot(prompt2.data(), 128, snap2, false);
    TEST_ASSERT(tree.ram_snapshot_bytes_used() == 64ULL * 1024, "LRU eviction must maintain budget");
    TEST_ASSERT(tree.get_ram_leaf_snapshot(compute_leaf_tail_hash(prompt.data(), 150, fp)) == nullptr,
                "snap1 should be evicted");

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 6: SuffixAutomaton Matching, EOS Truncation, Hysteresis & Cooldown
// ============================================================================
void test_suffix_automaton() {
    std::printf("[TEST 6] SuffixAutomaton matching, EOS truncation, hysteresis & cooldown...\n");

    auto sam = SuffixAutomaton::create(/*min_ngram=*/6, /*confident_match=*/12,
                                       /*max_copy_k=*/8, /*cooldown_steps=*/4);

    // Base context: [10..29] then EOS then [10..15] (6-token suffix match!)
    std::vector<int32_t> ctx;
    for (int i = 0; i < 10; ++i) ctx.push_back(10 + i);
    ctx.push_back(kTokEos);
    for (int i = 0; i < 5; ++i) ctx.push_back(100 + i);
    sam->ingest(ctx.data(), ctx.size());

    // Ingest matching 6-gram [10..15]: continuation should be [16, 17, 18, 19] and stop before EOS!
    std::vector<int32_t> trigger = {10, 11, 12, 13, 14, 15};
    sam->ingest(trigger.data(), trigger.size());

    int32_t draft[16] = {};
    uint32_t k = sam->propose(draft, 8);
    TEST_ASSERT(k == 4, "expected 4 continuation tokens before EOS");
    TEST_ASSERT(draft[0] == 16 && draft[1] == 17 && draft[2] == 18 && draft[3] == 19,
                "continuation tokens mismatch");

    // Trigger hysteresis & cooldown via 2 consecutive full rejections
    sam->record_outcome(4, 0);
    TEST_ASSERT(sam->propose(draft, 8) == 4, "single reject should not enter cooldown yet");
    sam->record_outcome(4, 0);
    TEST_ASSERT(sam->propose(draft, 8) == 0, "2 consecutive rejects must enter cooldown");

    // Advance cooldown via 4 zero-proposal steps; hysteresis bonus (+2 -> req_min = 8) still suppresses 6-gram!
    for (int step = 0; step < 4; ++step) {
        sam->record_outcome(0, 0);
    }
    TEST_ASSERT(sam->propose(draft, 8) == 0, "hysteresis bonus (+2) must require >= 8-gram after cooldown");

    // Extend to 8-gram match [16, 17] -> now proposes [18, 19]; acceptance resets hysteresis!
    int32_t ext2[2] = {16, 17};
    sam->ingest(ext2, 2);
    k = sam->propose(draft, 8);
    TEST_ASSERT(k == 2 && draft[0] == 18 && draft[1] == 19, "8-gram must clear hysteresis");
    sam->record_outcome(2, 2);

    sam->reset();
    TEST_ASSERT(sam->propose(draft, 8) == 0, "reset must clear automaton");

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 7: P12 Unpack (All 65,536 BF16 Patterns), ModelConfig & Synthetic `.dynamo` v1 Parser
// ============================================================================
void test_p12_model_config_and_dynamo_parser() {
    std::printf("[TEST 7] P12 bit-exact unpack (65,536 BF16 patterns), ModelConfig & .dynamo v1 parser...\n");

    // 7a. Bit-exact P12 pack + unpack across ALL 65,536 BF16 uint16 bit patterns!
    constexpr uint32_t kRows = 256;
    constexpr uint32_t kCols = 256; // 256 * 256 = 65,536
    std::vector<uint16_t> all_bf16(kRows * kCols);
    for (uint32_t i = 0; i < 65536u; ++i) {
        // Scramble bit patterns across rows so every row mixes normals, subnormals, Inf, NaN, and escapes!
        all_bf16[i] = static_cast<uint16_t>((i * 257u + 13u) & 0xFFFFu);
    }
    P12Encoded enc = encode_p12_ref(all_bf16.data(), kRows, kCols);
    std::vector<uint16_t> dec(kRows * kCols, 0);
    Status p12_st = unpack_p12_to_bf16(enc.codes.data(), enc.codes.size(),
                                       enc.aux.data(), enc.aux.size() * sizeof(uint32_t),
                                       kRows, kCols, dec.data());
    TEST_ASSERT(p12_st.ok(), "unpack_p12_to_bf16 failed");
    for (size_t i = 0; i < all_bf16.size(); ++i) {
        TEST_ASSERT(dec[i] == all_bf16[i], "P12 unpack must be 0-bit-diff across all 65,536 BF16 patterns");
    }

    // 7b. Build a synthetic `.dynamo` v1 bundle on disk and parse via DynamoWeightsVram (device == nullptr)
    const std::string dir  = make_temp_dir("dynamo_v1");
    const std::string path = dir + "/synthetic.dynamo";

    // Prepare 4 synthetic tensors:
    //   1. embed.weight (BF16)
    //   2. layers.6.ctrl.attn.down (P12_Lossless + aux)
    //   3. layers.0.mlp.w13.weight (EXL3_MCG_K2) + .scale + .amax
    //   4. mtp.fuse_alpha (DSpark tensor skipped when skip_unused_mtp == true)
    struct RawBlob {
        DynamoTensorDesc desc{};
        std::vector<uint8_t> data;
        std::vector<uint8_t> aux;
    };
    std::vector<RawBlob> blobs;

    auto add_blob = [&](const char* name, DType dt, QuantKind qk, uint8_t ndim,
                        std::array<uint64_t, 4> shape,
                        std::vector<uint8_t> data,
                        std::vector<uint8_t> aux = {},
                        uint16_t group_size = 0) {
        RawBlob b{};
        std::strncpy(b.desc.name, name, kDynamoNameMax - 1);
        b.desc.dtype          = static_cast<uint16_t>(dt);
        b.desc.quant_kind     = static_cast<uint16_t>(qk);
        b.desc.ndim           = ndim;
        b.desc.group_size     = group_size;
        for (int i = 0; i < 4; ++i) b.desc.shape[i] = shape[i];
        b.desc.byte_length    = data.size();
        b.desc.aux_bytes      = aux.size();
        b.desc.scalar_scale   = 1.0f;
        b.desc.checksum_xxh64 = model_detail::xxh64_hash(data.data(), data.size(), 0);
        b.data                = std::move(data);
        b.aux                 = std::move(aux);
        blobs.push_back(std::move(b));
    };

    std::vector<uint8_t> embed_bytes(256, 0x3Cu);
    add_blob("embed.weight", DType::BF16, QuantKind::None, 2, {16, 8, 0, 0}, embed_bytes);

    std::vector<uint8_t> ctrl_aux_bytes(enc.aux.size() * sizeof(uint32_t));
    std::memcpy(ctrl_aux_bytes.data(), enc.aux.data(), ctrl_aux_bytes.size());
    add_blob("layers.6.ctrl.attn.down", DType::P12_CODES, QuantKind::P12_Lossless, 2,
             {kRows, (3ULL * kCols) / 2ULL, 0, 0}, enc.codes, ctrl_aux_bytes);

    std::vector<uint8_t> exl3_w(512, 0x5Au), exl3_svh(128, 0x11u), exl3_suh(128, 0x22u);
    add_blob("layers.0.mlp.w13.weight", DType::U8, QuantKind::EXL3_MCG_K2, 3,
             {128, 2304, 2304, 0}, exl3_w, {}, /*group_size=*/2);
    add_blob("layers.0.mlp.w13.scale", DType::F16, QuantKind::None, 3, {128, 2, 1152, 0}, exl3_svh);
    add_blob("layers.0.mlp.w13.amax", DType::F16, QuantKind::None, 2, {2, 2304, 0, 0}, exl3_suh);

    std::vector<uint8_t> mtp_bytes(4096, 0x7Eu);
    add_blob("mtp.fuse_alpha", DType::F32, QuantKind::None, 2, {4, 4, 0, 0}, mtp_bytes);

    const std::string json_meta = R"({"tier":"p12","synthetic":true})";
    const uint64_t table_offset = kDynamoHeaderBytes;
    const uint64_t table_bytes  = static_cast<uint64_t>(blobs.size()) * sizeof(DynamoTensorDesc);
    const uint64_t json_offset  = table_offset + table_bytes;
    const uint64_t data_offset  = align_up(json_offset + json_meta.size(), kDynamoPageAlign);

    uint64_t cursor = 0;
    for (auto& b : blobs) {
        cursor = align_up(cursor, kDynamoTensorAlign);
        b.desc.data_offset = cursor;
        cursor += b.data.size();
        if (!b.aux.empty()) {
            cursor = align_up(cursor, kDynamoTensorAlign);
            b.desc.aux_offset = cursor;
            cursor += b.aux.size();
        }
    }
    const uint64_t data_bytes = align_up(cursor, kDynamoPageAlign);

    DynamoHeader hdr{};
    std::memcpy(hdr.magic, kDynamoMagic, sizeof(kDynamoMagic));
    hdr.format_version   = kDynamoFormatVersion;
    hdr.header_size      = kDynamoHeaderBytes;
    hdr.weight_tier      = static_cast<uint8_t>(WeightTier::P12);
    hdr.draft_tier       = static_cast<uint8_t>(DraftWeightTier::BF16);
    hdr.flags            = kFlagDeinterleavedW13 | kFlagTransposedRelProj | kFlagHasDSpark;
    hdr.num_tensors      = static_cast<uint32_t>(blobs.size());
    hdr.tensor_desc_size = sizeof(DynamoTensorDesc);
    hdr.table_offset     = table_offset;
    hdr.table_bytes      = table_bytes;
    hdr.json_meta_offset = json_offset;
    hdr.json_meta_bytes  = json_meta.size();
    hdr.data_offset      = data_offset;
    hdr.data_bytes       = data_bytes;
    hdr.total_file_bytes = data_offset + data_bytes;
    Hash256 mfp = blake3_hash("synthetic-inkling2-bundle", 25);
    std::memcpy(hdr.model_fp_blake3, mfp.data(), 32);
    hdr.dims = ModelConfig::default_inkling2_dims();

    {
        std::vector<uint8_t> file_img(static_cast<size_t>(hdr.total_file_bytes), 0);
        std::memcpy(file_img.data(), &hdr, sizeof(hdr));
        for (size_t i = 0; i < blobs.size(); ++i) {
            std::memcpy(file_img.data() + table_offset + i * sizeof(DynamoTensorDesc),
                        &blobs[i].desc, sizeof(DynamoTensorDesc));
            std::memcpy(file_img.data() + data_offset + blobs[i].desc.data_offset,
                        blobs[i].data.data(), blobs[i].data.size());
            if (!blobs[i].aux.empty()) {
                std::memcpy(file_img.data() + data_offset + blobs[i].desc.aux_offset,
                            blobs[i].aux.data(), blobs[i].aux.size());
            }
        }
        std::memcpy(file_img.data() + json_offset, json_meta.data(), json_meta.size());

        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(file_img.data()), static_cast<std::streamsize>(file_img.size()));
        TEST_ASSERT(ofs.good(), "failed to write synthetic .dynamo file");
    }

    WeightLoadOptions opts{};
    opts.require_exact_inkling2_dims = true;
    opts.verify_xxh64_checksums      = true;
    opts.require_nonzero_blake3      = true;
    opts.require_complete_graph      = false;
    opts.skip_unused_mtp             = true;

    std::unique_ptr<DynamoWeightsVram> w;
    Status lst = DynamoWeightsVram::load(path, /*device=*/nullptr, opts, &w);
    TEST_ASSERT(lst.ok() && w != nullptr, "DynamoWeightsVram CPU load failed");

    // Verify 48-visit Inkling-2-Mini schedule
    const ModelConfig& mc = w->config();
    TEST_ASSERT(mc.num_visits == 48 && mc.num_full_visits == 8 && mc.num_local_visits == 40,
                "48-visit schedule counts mismatch");
    TEST_ASSERT(mc.visits[5].is_full && mc.visits[5].full_visit_idx == 0, "v05 full check");
    TEST_ASSERT(mc.visits[6].is_prelude_save && mc.visits[18].is_loop_restart && mc.visits[30].is_loop_restart,
                "prelude save / loop restart markers mismatch");
    TEST_ASSERT(mc.visits[47].is_full && mc.visits[47].full_visit_idx == 7, "v47 full check");
    TEST_ASSERT(w->json_metadata() == json_meta, "json metadata mismatch");
    TEST_ASSERT(w->skipped_mtp_bytes() == 4096ULL, "skip_unused_mtp accounting mismatch");
    TEST_ASSERT(!w->dspark().loaded, "dspark must not load when skip_unused_mtp == true");
    TEST_ASSERT(w->layers()[6].ctrl[0].down.quant_kind == QuantKind::P12_Lossless, "ctrl P12 quant kind");
    TEST_ASSERT(w->layers()[6].ctrl[0].down.rows == kRows && w->layers()[6].ctrl[0].down.cols == kCols,
                "P12 logical cols decode mismatch");
    TEST_ASSERT(w->layers()[0].w13.quant_kind == QuantKind::EXL3_MCG_K2 &&
                w->layers()[0].w13.rows == 2304 && w->layers()[0].w13.cols == 2304 &&
                w->layers()[0].w13.group_size == 2,
                "EXL3_MCG_K2 metadata resolution mismatch");

    // Verify fingerprints & enum helpers
    EngineConfig ecfg{};
    ecfg.spec.mode = SpecMode::DFlash2;
    std::string sfp = build_system_fingerprint(mc, ecfg, "abc123");
    TEST_ASSERT(sfp.find("magneto-abc123-p12-dflash2-") == 0, "system fingerprint prefix mismatch");
    Hash256 bfp1 = compute_build_fingerprint(mc, ecfg);
    ecfg.enable_fp8_wmma_moe = true;
    Hash256 bfp2 = compute_build_fingerprint(mc, ecfg);
    TEST_ASSERT(bfp1 != bfp2, "build fingerprint must change when fp8_wmma_moe changes");

    // Flip 1 byte in embed.weight on disk -> verify_xxh64_checksums must reject!
    {
        int fd = ::open(path.c_str(), O_RDWR);
        TEST_ASSERT(fd >= 0, "open synthetic .dynamo for corruption");
        uint8_t b = 0;
        const off_t off = static_cast<off_t>(data_offset + blobs[0].desc.data_offset);
        TEST_ASSERT(::pread(fd, &b, 1, off) == 1, "pread");
        b ^= 0x01u;
        TEST_ASSERT(::pwrite(fd, &b, 1, off) == 1, "pwrite");
        ::close(fd);

        std::unique_ptr<DynamoWeightsVram> bad_w;
        Status bst = DynamoWeightsVram::load(path, nullptr, opts, &bad_w);
        TEST_ASSERT(!bst.ok() && bst.code == ErrorCode::FormatError,
                    "XXH64 checksum mismatch must fail load");
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 8: ContinuousBatchScheduler `kv_slot->seq_len` Lifecycle Regression Test
// ============================================================================
class CpuMockHipStream final : public HipStream {
public:
    void* native_handle() const noexcept override { return nullptr; }
    Status upload_sync(const void*, const DeviceView&, uint64_t) override { return Status::Ok(); }
    Status upload_async(const PinnedView&, const DeviceView&, uint64_t) override { return Status::Ok(); }
    Status download_sync(const DeviceView&, void*, uint64_t) override { return Status::Ok(); }
    Status download_async(const DeviceView&, const PinnedView&, uint64_t) override { return Status::Ok(); }
    Status copy_d2d_async(const DeviceView&, const DeviceView&, uint64_t) override { return Status::Ok(); }
    Status memset_async(const DeviceView&, uint8_t, uint64_t) override { return Status::Ok(); }
    Status record_event(const HipEvent&) override { return Status::Ok(); }
    Status wait_event(const HipEvent&) override { return Status::Ok(); }
    Status synchronize() override { return Status::Ok(); }
    Status begin_capture() override { return Status::Err(ErrorCode::Unsupported, "cpu mock"); }
    Status end_capture(std::unique_ptr<HipGraphExec>*) override {
        return Status::Err(ErrorCode::Unsupported, "cpu mock");
    }
    bool is_capturing() const noexcept override { return false; }
    Status launch_graph(const HipGraphExec&) override { return Status::Err(ErrorCode::Unsupported, "cpu mock"); }
};

class CpuMockKVCacheManager final : public KVCacheManager {
public:
    explicit CpuMockKVCacheManager(uint32_t max_slots) : slots_(max_slots), in_use_(max_slots, false) {
        for (uint32_t i = 0; i < max_slots; ++i) {
            slots_[i].slot_index = i;
        }
    }

    uint32_t next_prefix_match_tokens            = 0;
    bool     next_prefix_has_draft_state         = false;
    bool     fail_next_lookup                    = false;
    uint32_t last_ensured_target_len             = 0;
    uint32_t open_base_len_                      = 0;
    uint32_t open_cand_rows_                     = 0;
    bool     open_active_                        = false;
    uint32_t snapshot_capture_calls              = 0;
    uint32_t last_snapshot_prompt_len            = 0;
    uint32_t last_snapshot_seq_len_at_capture    = 0;
    bool     last_snapshot_captured_while_in_use = false;
    bool     last_snapshot_had_dflash_ring       = false;

    Status acquire_slot(uint32_t seq_id, SequenceKVState** out_slot) override {
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (!in_use_[i]) {
                in_use_[i]            = true;
                slots_[i]                 = SequenceKVState{};
                slots_[i].seq_id          = seq_id;
                slots_[i].slot_index      = static_cast<uint32_t>(i);
                slots_[i].seq_len         = 0;
                slots_[i].dflash_kv_rings = DeviceView{reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000u + i * 64u)), 4096ULL};
                *out_slot                 = &slots_[i];
                return Status::Ok();
            }
        }
        return Status::Err(ErrorCode::Busy, "no free slots");
    }

    void release_slot(uint32_t seq_id) override {
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (in_use_[i] && slots_[i].seq_id == seq_id) {
                in_use_[i]        = false;
                slots_[i].seq_id  = 0;
                slots_[i].seq_len = 0;
                return;
            }
        }
    }

    Status lookup_and_restore(SequenceKVState& slot,
                              HipStream&,
                              const int32_t*,
                              uint32_t,
                              PrefixMatch* out_match) override {
        *out_match = PrefixMatch{};
        if (fail_next_lookup) {
            fail_next_lookup = false;
            slot.seq_len     = 777; // Dirty state to verify defensive reset in scheduler
            return Status::Err(ErrorCode::IoError, "simulated lookup error");
        }
        if (next_prefix_match_tokens > 0) {
            out_match->matched_tokens    = next_prefix_match_tokens;
            out_match->raw_matched       = next_prefix_match_tokens;
            out_match->from_ram          = true;
            out_match->has_leaf_snapshot = true;
            out_match->has_draft_state   = next_prefix_has_draft_state;
            slot.seq_len                 = next_prefix_match_tokens;
            next_prefix_match_tokens     = 0;
            next_prefix_has_draft_state  = false;
        }
        return Status::Ok();
    }

    Status ensure_capacity(SequenceKVState&, HipStream&, uint32_t target_len) override {
        last_ensured_target_len = target_len;
        return Status::Ok();
    }

    Status capture_prompt_snapshot(SequenceKVState& slot, HipStream&, const int32_t*, uint32_t prompt_len) override {
        ++snapshot_capture_calls;
        last_snapshot_prompt_len         = prompt_len;
        last_snapshot_seq_len_at_capture = slot.seq_len;
        last_snapshot_had_dflash_ring    = slot.dflash_kv_rings.valid();
        last_snapshot_captured_while_in_use =
            (slot.slot_index < in_use_.size() && in_use_[slot.slot_index] && slots_[slot.slot_index].seq_id == slot.seq_id);
        return Status::Ok();
    }

    Status open_verify(SequenceKVState& slot, uint32_t candidate_rows) override {
        open_active_    = true;
        open_base_len_  = slot.seq_len;
        open_cand_rows_ = candidate_rows;
        return Status::Ok();
    }

    void commit_open(SequenceKVState& slot, uint32_t accepted_plus_bonus) noexcept override {
        if (open_active_) {
            slot.seq_len = open_base_len_ + std::min(accepted_plus_bonus, open_cand_rows_);
            open_active_ = false;
        } else {
            slot.seq_len += accepted_plus_bonus;
        }
    }

    void truncate(SequenceKVState& slot, uint32_t new_len) noexcept override {
        if (new_len < slot.seq_len) slot.seq_len = new_len;
    }

    DeviceView full_kv_slab_k() const noexcept override { return {}; }
    DeviceView full_kv_slab_v() const noexcept override { return {}; }
    DeviceView full_kv_scales_k() const noexcept override { return {}; }
    DeviceView full_kv_scales_v() const noexcept override { return {}; }
    uint32_t pages_used() const noexcept override { return 0; }
    uint32_t pages_total() const noexcept override { return 64; }
    uint64_t ssd_hits_total() const noexcept override { return 0; }
    uint64_t ssd_read_bytes_total() const noexcept override { return 0; }
    double   ssd_read_seconds_total() const noexcept override { return 0.0; }

private:
    std::vector<SequenceKVState> slots_;
    std::vector<bool>            in_use_;
};

void test_scheduler_seq_len_lifecycle() {
    std::printf("[TEST 8] ContinuousBatchScheduler kv_slot->seq_len lifecycle (zero off-by-1 KV holes)...\n");

    EngineConfig cfg{};
    cfg.max_num_seqs        = 4;
    cfg.max_model_len       = 4096;
    cfg.prefill_chunk       = 128;
    cfg.busy_chunk          = 128;
    cfg.enable_prefix_cache = true;

    CpuMockHipStream      stream;
    CpuMockKVCacheManager kv_mgr(cfg.max_num_seqs);
    ContinuousBatchScheduler sched(cfg, kv_mgr, stream);

    // 8a. Multi-chunk prefill (P = 300) -> 1-tok decode -> speculative commit of c tokens
    {
        constexpr uint32_t P = 300;
        GenerationRequest req{};
        req.request_id = 1;
        req.prompt_tokens.resize(P);
        for (uint32_t i = 0; i < P; ++i) req.prompt_tokens[i] = 100 + static_cast<int32_t>(i);
        req.sampling.max_tokens = 20;

        std::vector<int32_t> streamed;
        FinishReason final_reason = FinishReason::None;
        TEST_ASSERT(sched.enqueue(std::move(req), [&](const TokenStreamEvent& ev) {
            for (int32_t t : ev.token_ids) streamed.push_back(t);
            if (ev.finish_reason != FinishReason::None) final_reason = ev.finish_reason;
        }).ok(), "enqueue req 1");

        SchedulerStepPlan plan;
        // Chunk 1: [0..128)
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule chunk 1");
        TEST_ASSERT(plan.prefill_tasks.size() == 1 && plan.decode_tasks.empty(), "chunk 1 task count");
        const auto pt1 = plan.prefill_tasks[0];
        TEST_ASSERT(pt1.chunk_start == 0 && pt1.chunk_tokens == 128 && !pt1.is_final_chunk, "chunk 1 bounds");
        TEST_ASSERT(sched.complete_prefill_chunk(pt1.slot_id, pt1.chunk_tokens, -1).ok(), "complete chunk 1");
        TEST_ASSERT(pt1.kv_slot->seq_len == 128, "seq_len after chunk 1 must be 128");

        // Chunk 2: [128..256)
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule chunk 2");
        TEST_ASSERT(plan.prefill_tasks.size() == 1, "chunk 2 task count");
        const auto pt2 = plan.prefill_tasks[0];
        TEST_ASSERT(pt2.chunk_start == 128 && pt2.chunk_tokens == 128 && !pt2.is_final_chunk, "chunk 2 bounds");
        TEST_ASSERT(sched.complete_prefill_chunk(pt2.slot_id, pt2.chunk_tokens, -1).ok(), "complete chunk 2");
        TEST_ASSERT(pt2.kv_slot->seq_len == 256, "seq_len after chunk 2 must be 256");

        // Final chunk: [256..300) + first_sampled_token (completion_tokens == 1)
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule chunk 3");
        TEST_ASSERT(plan.prefill_tasks.size() == 1, "chunk 3 task count");
        const auto pt3 = plan.prefill_tasks[0];
        TEST_ASSERT(pt3.chunk_start == 256 && pt3.chunk_tokens == 44 && pt3.is_final_chunk, "chunk 3 bounds");
        TEST_ASSERT(sched.complete_prefill_chunk(pt3.slot_id, pt3.chunk_tokens, /*first_sampled_token=*/42).ok(),
                    "complete final chunk");

        // CRITICAL REGRESSION ASSERTION (#74): completion_tokens == 1, first token NOT in KV yet -> seq_len == P!
        TEST_ASSERT(pt3.kv_slot->seq_len == P, "seq_len right after prefill (completion_tokens==1) MUST be P");
        TEST_ASSERT(streamed.size() == 1 && streamed[0] == 42 && final_reason == FinishReason::None,
                    "first sampled token must be emitted");

        // First decode step MUST start at pos0 == P (not P + 1!)
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule first decode");
        TEST_ASSERT(plan.prefill_tasks.empty() && plan.decode_tasks.size() == 1, "first decode task");
        const auto dt1 = plan.decode_tasks[0];
        TEST_ASSERT(dt1.pos0 == P && dt1.last_token == 42, "first decode must forward first_tok at pos0 == P");
        TEST_ASSERT(kv_mgr.last_ensured_target_len == P + 1u, "ensure_capacity must reserve P + 1");

        // First decode token committed (completion_tokens == 2) without caller pre-bumping seq_len -> seq_len == P + 1
        const int32_t tok1 = 43;
        TEST_ASSERT(sched.commit_decode_tokens(dt1.slot_id, &tok1, 1).ok(), "commit decode tok 1");
        TEST_ASSERT(dt1.kv_slot->seq_len == P + 1u, "seq_len after first decode token (completion_tokens==2) must be P + 1");

        // Next decode step starts at pos0 == P + 1 with last_token == 43
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule second decode");
        TEST_ASSERT(plan.decode_tasks.size() == 1 && plan.decode_tasks[0].pos0 == P + 1u &&
                    plan.decode_tasks[0].last_token == 43,
                    "second decode must start at pos0 == P + 1");

        // Speculative commit of c = 5 tokens (completion_tokens == 2 + 5 == 7 -> 6 tokens after P in KV -> P + 6)
        TEST_ASSERT(kv_mgr.open_verify(*dt1.kv_slot, 8).ok(), "open_verify");
        kv_mgr.commit_open(*dt1.kv_slot, 5);
        TEST_ASSERT(dt1.kv_slot->seq_len == P + 6u, "commit_open(5) advances seq_len to P + 6");
        const int32_t spec5[5] = {44, 45, 46, 47, 48};
        TEST_ASSERT(sched.commit_decode_tokens(dt1.slot_id, spec5, 5, 7, 4, false).ok(), "commit spec 5");
        TEST_ASSERT(dt1.kv_slot->seq_len == P + 6u, "commit_decode_tokens must keep seq_len == P + 6 (no +1 overshoot)");

        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule post-spec decode");
        TEST_ASSERT(plan.decode_tasks.size() == 1 && plan.decode_tasks[0].pos0 == P + 6u &&
                    plan.decode_tasks[0].last_token == 48,
                    "post-spec decode must start at pos0 == P + 6");

        // Finish request cleanly with EOS
        const int32_t eos_tok = kTokEos;
        TEST_ASSERT(sched.commit_decode_tokens(dt1.slot_id, &eos_tok, 1).ok(), "commit EOS");
        TEST_ASSERT(final_reason == FinishReason::Stop && sched.num_running() == 0, "EOS finishes slot");
    }

    // 8b. Fresh P = 1024 prefill -> direct speculative commit of c = 4 tokens (completion_tokens == 1 + c = 5)
    {
        constexpr uint32_t P = 1024;
        EngineConfig cfg2 = cfg;
        cfg2.prefill_chunk = 2048;
        ContinuousBatchScheduler sched2(cfg2, kv_mgr, stream);

        GenerationRequest req{};
        req.request_id = 2;
        req.prompt_tokens.assign(P, 777);
        req.sampling.max_tokens = 16;

        TEST_ASSERT(sched2.enqueue(std::move(req), [](const TokenStreamEvent&) {}).ok(), "enqueue req 2");
        SchedulerStepPlan plan;
        TEST_ASSERT(sched2.schedule_next_step(&plan).ok(), "schedule P=1024 prefill");
        const auto pt = plan.prefill_tasks[0];
        TEST_ASSERT(pt.chunk_start == 0 && pt.chunk_tokens == P && pt.is_final_chunk, "single-chunk 1024 prefill");
        TEST_ASSERT(sched2.complete_prefill_chunk(pt.slot_id, P, /*first_sampled_token=*/900).ok(),
                    "complete 1024 prefill");
        TEST_ASSERT(pt.kv_slot->seq_len == P, "P=1024 prefill must leave seq_len == 1024");

        // First decode is speculative verify committing c = 4 tokens (without commit_open pre-bump too!)
        TEST_ASSERT(sched2.schedule_next_step(&plan).ok(), "schedule spec step at P=1024");
        const auto dt = plan.decode_tasks[0];
        TEST_ASSERT(dt.pos0 == P && dt.last_token == 900, "spec verify must start at pos0 == 1024");
        const int32_t spec4[4] = {901, 902, 903, 904};
        TEST_ASSERT(sched2.commit_decode_tokens(dt.slot_id, spec4, 4, 7, 3, false).ok(), "commit spec 4");
        // completion_tokens == 1 + 4 == 5 -> seq_len == P + 4 == 1028
        TEST_ASSERT(dt.kv_slot->seq_len == P + 4u,
                    "after speculative commit of c=4 (completion_tokens==1+c), seq_len must be P + c");

        const int32_t eos_tok = kTokEos;
        TEST_ASSERT(sched2.commit_decode_tokens(dt.slot_id, &eos_tok, 1).ok(), "finish req 2");
    }

    // 8c. Prefix-cache resume (P = 300, cached M = 256) + defensive reset on lookup failure
    {
        constexpr uint32_t P = 300;
        kv_mgr.next_prefix_match_tokens = 256;
        GenerationRequest req{};
        req.request_id = 3;
        req.prompt_tokens.assign(P, 555);
        req.sampling.max_tokens = 10;

        TEST_ASSERT(sched.enqueue(std::move(req), [](const TokenStreamEvent&) {}).ok(), "enqueue req 3");
        SchedulerStepPlan plan;
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule cached prefix req");
        const auto pt = plan.prefill_tasks[0];
        TEST_ASSERT(pt.chunk_start == 256 && pt.chunk_tokens == 44 && pt.is_final_chunk, "prefix resume suffix");
        TEST_ASSERT(pt.kv_slot->seq_len == 256, "prefix resume seq_len must be 256");
        TEST_ASSERT(sched.complete_prefill_chunk(pt.slot_id, 44, /*first_sampled_token=*/88).ok(),
                    "complete suffix prefill");
        TEST_ASSERT(pt.kv_slot->seq_len == P, "post-suffix seq_len must be P (300)");

        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule post-suffix decode");
        TEST_ASSERT(plan.decode_tasks.size() == 1 && plan.decode_tasks[0].pos0 == P,
                    "post-suffix decode must start at pos0 == P");
        const int32_t eos_tok = kTokEos;
        TEST_ASSERT(sched.commit_decode_tokens(pt.slot_id, &eos_tok, 1).ok(), "finish req 3");

        // Failed lookup must reset kv_slot->seq_len back to 0 cleanly
        kv_mgr.fail_next_lookup = true;
        GenerationRequest req4{};
        req4.request_id = 4;
        req4.prompt_tokens.assign(64, 333);
        req4.sampling.max_tokens = 1;
        FinishReason r4_reason = FinishReason::None;
        TEST_ASSERT(sched.enqueue(std::move(req4), [&](const TokenStreamEvent& ev) {
            if (ev.finish_reason != FinishReason::None) r4_reason = ev.finish_reason;
        }).ok(), "enqueue req 4");
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule req 4");
        TEST_ASSERT(plan.prefill_tasks.size() == 1 && plan.prefill_tasks[0].chunk_start == 0 &&
                    plan.prefill_tasks[0].kv_slot->seq_len == 0,
                    "failed prefix lookup must reset kv_slot->seq_len to 0");
        TEST_ASSERT(sched.complete_prefill_chunk(plan.prefill_tasks[0].slot_id, 64, 99).ok(),
                    "complete max_tokens==1 prefill");
        TEST_ASSERT(r4_reason == FinishReason::Length && sched.num_running() == 0,
                    "max_tokens==1 must finish cleanly on prefill completion");
    }

    std::printf("  -> PASS\n");
}

void test_phase5_even_chunking_packing_and_deferred_snapshot() {
    std::printf("[TEST 9] Phase 5 even chunk splitting (4124/16426/2304), c=4 1K packing & deferred snapshot safety...\n");

    // 9a. 4124-tok prompt @ max_chunk_rows=4224 -> 1 single pass (eliminates +125 ms 2048+2048+28 cliff!)
    {
        EngineConfig cfg{};
        cfg.max_num_seqs        = 4;
        cfg.max_model_len       = 32768;
        cfg.prefill_chunk       = 4224;
        cfg.busy_chunk          = 1024;
        cfg.enable_prefix_cache = true;

        CpuMockHipStream      stream;
        CpuMockKVCacheManager kv_mgr(cfg.max_num_seqs);
        ContinuousBatchScheduler sched(cfg, kv_mgr, stream);
        sched.set_max_chunk_rows(4224u);
        TEST_ASSERT(sched.max_chunk_rows() == 4224u, "max_chunk_rows override");

        GenerationRequest req{};
        req.request_id = 101;
        req.prompt_tokens.assign(4124u, 42);
        req.sampling.max_tokens = 1;
        TEST_ASSERT(sched.enqueue(std::move(req), [](const TokenStreamEvent&) {}).ok(), "enqueue 4124");

        SchedulerStepPlan plan;
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule 4124");
        TEST_ASSERT(plan.prefill_tasks.size() == 1u, "4124 single task");
        TEST_ASSERT(plan.prefill_tasks[0].chunk_start == 0u &&
                    plan.prefill_tasks[0].chunk_tokens == 4124u &&
                    plan.prefill_tasks[0].is_final_chunk,
                    "4124 prompt must execute in 1 single pass of 4124");
        TEST_ASSERT(sched.complete_prefill_chunk(plan.prefill_tasks[0].slot_id, 4124u, 7).ok(), "finish 4124");
        // Short max_tokens==1 must capture snapshot BEFORE releasing slot!
        TEST_ASSERT(kv_mgr.snapshot_capture_calls == 1u &&
                    kv_mgr.last_snapshot_prompt_len == 4124u &&
                    kv_mgr.last_snapshot_captured_while_in_use,
                    "max_tokens==1 must capture deferred snapshot before release_slot");

        // 16426-tok 16K prompt @ 4224 -> 4 even passes: 4107, 4107, 4106, 4106!
        GenerationRequest req16{};
        req16.request_id = 102;
        req16.prompt_tokens.assign(16426u, 55);
        req16.sampling.max_tokens = 1;
        TEST_ASSERT(sched.enqueue(std::move(req16), [](const TokenStreamEvent&) {}).ok(), "enqueue 16426");

        std::vector<uint32_t> chunks16;
        while (true) {
            TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule 16426 chunk");
            TEST_ASSERT(plan.prefill_tasks.size() == 1u, "16426 single prefill task");
            const auto pt = plan.prefill_tasks[0];
            chunks16.push_back(pt.chunk_tokens);
            TEST_ASSERT(sched.complete_prefill_chunk(pt.slot_id, pt.chunk_tokens,
                                                     pt.is_final_chunk ? 8 : -1).ok(),
                        "complete 16426 chunk");
            if (pt.is_final_chunk) break;
        }
        TEST_ASSERT(chunks16.size() == 4u &&
                    chunks16[0] == 4107u && chunks16[1] == 4107u &&
                    chunks16[2] == 4106u && chunks16[3] == 4106u,
                    "16426 @ 4224 must split into 4 even passes (4107, 4107, 4106, 4106)");

        // VRAM fallback cap 2304: 4124 -> 2 even passes (2062, 2062)
        sched.set_max_chunk_rows(2304u);
        GenerationRequest req_fb{};
        req_fb.request_id = 103;
        req_fb.prompt_tokens.assign(4124u, 66);
        req_fb.sampling.max_tokens = 1;
        TEST_ASSERT(sched.enqueue(std::move(req_fb), [](const TokenStreamEvent&) {}).ok(), "enqueue 4124 fallback");

        std::vector<uint32_t> chunks_fb;
        while (true) {
            TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule fallback chunk");
            const auto pt = plan.prefill_tasks[0];
            chunks_fb.push_back(pt.chunk_tokens);
            TEST_ASSERT(sched.complete_prefill_chunk(pt.slot_id, pt.chunk_tokens,
                                                     pt.is_final_chunk ? 9 : -1).ok(),
                        "complete fallback chunk");
            if (pt.is_final_chunk) break;
        }
        TEST_ASSERT(chunks_fb.size() == 2u && chunks_fb[0] == 2062u && chunks_fb[1] == 2062u,
                    "4124 @ 2304 fallback must split into 2 even passes (2062, 2062)");
    }

    // 9b. Packed c=4 x 1036-tok = 4144 <= 4224 batching in ONE step
    {
        EngineConfig cfg{};
        cfg.max_num_seqs        = 8;
        cfg.max_model_len       = 8192;
        cfg.prefill_chunk       = 4224;
        cfg.enable_prefix_cache = false;

        CpuMockHipStream      stream;
        CpuMockKVCacheManager kv_mgr(cfg.max_num_seqs);
        ContinuousBatchScheduler sched(cfg, kv_mgr, stream);
        sched.set_max_chunk_rows(4224u);

        for (uint32_t i = 0u; i < 4u; ++i) {
            GenerationRequest r{};
            r.request_id = 200u + i;
            r.prompt_tokens.assign(1036u, static_cast<int32_t>(100 + i));
            r.sampling.max_tokens = 4;
            TEST_ASSERT(sched.enqueue(std::move(r), [](const TokenStreamEvent&) {}).ok(), "enqueue c=4 1K");
        }
        SchedulerStepPlan plan;
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule c=4 1K");
        TEST_ASSERT(plan.prefill_tasks.size() == 4u, "all 4 1K prompts scheduled together");
        uint32_t tot_toks = 0u;
        for (const auto& pt : plan.prefill_tasks) {
            TEST_ASSERT(pt.chunk_tokens == 1036u && pt.is_final_chunk, "each c=4 prompt is final 1036 chunk");
            tot_toks += pt.chunk_tokens;
        }
        TEST_ASSERT(tot_toks == 4144u && tot_toks <= sched.max_chunk_rows(),
                    "c=4 x 1036 = 4144 fits inside 1 single 4224 packed prefill pass");

        // Under strict_rows_exact, peer decoding must NOT throttle chunk size down to busy_chunk (512)
        EngineConfig cfg_strict = cfg;
        cfg_strict.busy_chunk       = 512u;
        cfg_strict.strict_rows_exact = true;
        CpuMockKVCacheManager kv_strict(cfg_strict.max_num_seqs);
        ContinuousBatchScheduler sched_strict(cfg_strict, kv_strict, stream);
        sched_strict.set_max_chunk_rows(4224u);

        GenerationRequest rs0{};
        rs0.request_id = 210u;
        rs0.prompt_tokens.assign(1024u, 11);
        rs0.sampling.max_tokens = 8;
        TEST_ASSERT(sched_strict.enqueue(std::move(rs0), [](const TokenStreamEvent&) {}).ok(), "enqueue strict rs0");
        TEST_ASSERT(sched_strict.schedule_next_step(&plan).ok(), "schedule strict rs0");
        TEST_ASSERT(sched_strict.complete_prefill_chunk(plan.prefill_tasks[0].slot_id, 1024u, 99).ok(), "prefill rs0");

        GenerationRequest rs1{};
        rs1.request_id = 211u;
        rs1.prompt_tokens.assign(1024u, 22);
        rs1.sampling.max_tokens = 8;
        TEST_ASSERT(sched_strict.enqueue(std::move(rs1), [](const TokenStreamEvent&) {}).ok(), "enqueue strict rs1");
        TEST_ASSERT(sched_strict.schedule_next_step(&plan).ok(), "schedule strict rs1 while rs0 decodes");
        TEST_ASSERT(plan.decode_tasks.size() == 1u && plan.prefill_tasks.size() == 1u &&
                    plan.prefill_tasks[0].chunk_tokens == 1024u && plan.prefill_tasks[0].is_final_chunk,
                    "strict_rows_exact must keep prefill chunk=1024 invariant while peers decode");
    }

    // 9c. Deferred capture_prompt_snapshot timing: plain decode (step 3), DFlash2 (step 1), max_tokens=2, prefix restore
    {
        EngineConfig cfg{};
        cfg.max_num_seqs        = 4;
        cfg.max_model_len       = 8192;
        cfg.prefill_chunk       = 4224;
        cfg.enable_prefix_cache = true;
        cfg.spec.mode           = SpecMode::Off;

        CpuMockHipStream      stream;
        CpuMockKVCacheManager kv_mgr(cfg.max_num_seqs);
        ContinuousBatchScheduler sched(cfg, kv_mgr, stream);

        // Plain decode (spec=off): snapshot deferred past Decode Step 1 & 2, fires AFTER Step 3 callback!
        constexpr uint32_t P = 1036u;
        GenerationRequest r1{};
        r1.request_id = 301;
        r1.prompt_tokens.assign(P, 77);
        r1.sampling.max_tokens = 10;

        uint32_t snaps_seen_in_cb = 999u;
        TEST_ASSERT(sched.enqueue(std::move(r1), [&](const TokenStreamEvent& ev) {
            if (!ev.token_ids.empty()) {
                snaps_seen_in_cb = kv_mgr.snapshot_capture_calls;
            }
        }).ok(), "enqueue deferred plain");

        SchedulerStepPlan plan;
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule deferred plain prefill");
        const uint32_t sid1 = plan.prefill_tasks[0].slot_id;
        TEST_ASSERT(sched.complete_prefill_chunk(sid1, P, /*first_tok=*/10).ok(), "complete prefill plain");
        TEST_ASSERT(kv_mgr.snapshot_capture_calls == 0u,
                    "complete_prefill_chunk must NOT synchronously stall TTFT with capture_prompt_snapshot");

        const int32_t t1 = 11, t2 = 12, t3 = 13;
        TEST_ASSERT(sched.commit_decode_tokens(sid1, &t1, 1u).ok(), "plain step 1");
        TEST_ASSERT(kv_mgr.snapshot_capture_calls == 0u, "step 1 still deferred");
        TEST_ASSERT(sched.commit_decode_tokens(sid1, &t2, 1u).ok(), "plain step 2");
        TEST_ASSERT(kv_mgr.snapshot_capture_calls == 0u, "step 2 still deferred");
        TEST_ASSERT(sched.commit_decode_tokens(sid1, &t3, 1u).ok(), "plain step 3");
        TEST_ASSERT(snaps_seen_in_cb == 0u, "client callback for step 3 MUST run BEFORE deferred snapshot");
        TEST_ASSERT(kv_mgr.snapshot_capture_calls == 1u &&
                    kv_mgr.last_snapshot_prompt_len == P &&
                    kv_mgr.last_snapshot_seq_len_at_capture == P + 3u &&
                    kv_mgr.last_snapshot_captured_while_in_use,
                    "deferred snapshot must trigger after step 3 within kRingMargin=16");
        const int32_t eos = kTokEos;
        TEST_ASSERT(sched.commit_decode_tokens(sid1, &eos, 1u).ok(), "finish r1");
        TEST_ASSERT(kv_mgr.snapshot_capture_calls == 1u, "must not duplicate snapshot on finish");

        // Short max_tokens==2 request (finishes on Decode Step 1): MUST capture before slot release!
        GenerationRequest r2{};
        r2.request_id = 302;
        r2.prompt_tokens.assign(512u, 88);
        r2.sampling.max_tokens = 2;
        TEST_ASSERT(sched.enqueue(std::move(r2), [](const TokenStreamEvent&) {}).ok(), "enqueue max_tokens=2");
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule max_tokens=2");
        const uint32_t sid2 = plan.prefill_tasks[0].slot_id;
        TEST_ASSERT(sched.complete_prefill_chunk(sid2, 512u, /*first_tok=*/20).ok(), "prefill max_tokens=2");
        TEST_ASSERT(kv_mgr.snapshot_capture_calls == 1u, "still deferred after prefill");
        const int32_t t2_end = 21;
        TEST_ASSERT(sched.commit_decode_tokens(sid2, &t2_end, 1u).ok(), "step 1 finishes max_tokens=2");
        TEST_ASSERT(kv_mgr.snapshot_capture_calls == 2u &&
                    kv_mgr.last_snapshot_prompt_len == 512u &&
                    kv_mgr.last_snapshot_captured_while_in_use &&
                    sched.num_running() == 0u,
                    "max_tokens==2 must capture snapshot BEFORE release_slot");

        // DFlash2 spec step (R=8 on Step 1): emits visible tokens FIRST, then captures safely (offset=8<=16)!
        EngineConfig cfg_df = cfg;
        cfg_df.spec.mode = SpecMode::DFlash2;
        ContinuousBatchScheduler sched_df(cfg_df, kv_mgr, stream);

        kv_mgr.next_prefix_match_tokens    = 256u;
        kv_mgr.next_prefix_has_draft_state = true;
        GenerationRequest r3{};
        r3.request_id = 303;
        r3.prompt_tokens.assign(1036u, 99);
        r3.sampling.max_tokens = 32;
        uint32_t df_snaps_in_cb = 999u;
        TEST_ASSERT(sched_df.enqueue(std::move(r3), [&](const TokenStreamEvent& ev) {
            if (!ev.token_ids.empty()) df_snaps_in_cb = kv_mgr.snapshot_capture_calls;
        }).ok(), "enqueue dflash deferred");
        TEST_ASSERT(sched_df.schedule_next_step(&plan).ok(), "schedule dflash prefix hit");
        TEST_ASSERT(plan.prefill_tasks.size() == 1u &&
                    plan.prefill_tasks[0].chunk_start == 256u &&
                    plan.prefill_tasks[0].has_restored_dflash_state,
                    "prefix restore with draft_state must propagate has_restored_dflash_state");
        const uint32_t sid3 = plan.prefill_tasks[0].slot_id;
        TEST_ASSERT(sched_df.complete_prefill_chunk(sid3, 1036u - 256u, /*first_tok=*/30).ok(), "prefill dflash");
        TEST_ASSERT(kv_mgr.snapshot_capture_calls == 2u, "dflash snapshot deferred past prefill");

        const int32_t spec5[5] = {31, 32, 33, 34, 35};
        TEST_ASSERT(sched_df.commit_decode_tokens(sid3, spec5, 5u, /*spec_proposed=*/7u, /*spec_accepted=*/4u,
                                                  /*from_suffix=*/false, /*ring_rows_written=*/8u).ok(),
                    "dflash step 1");
        TEST_ASSERT(df_snaps_in_cb == 2u, "dflash step 1 client callback runs BEFORE deferred snapshot");
        TEST_ASSERT(kv_mgr.snapshot_capture_calls == 3u &&
                    kv_mgr.last_snapshot_prompt_len == 1036u &&
                    kv_mgr.last_snapshot_seq_len_at_capture == 1036u + 5u &&
                    kv_mgr.last_snapshot_had_dflash_ring &&
                    kv_mgr.last_snapshot_captured_while_in_use,
                    "dflash step 1 triggers deferred snapshot strictly within kRingMargin");
        TEST_ASSERT(sched_df.commit_decode_tokens(sid3, &eos, 1u).ok(), "finish dflash r3");

        // DFlash2Tree (`ring_rows_written=16` > `spec_proposed+1=8`) + `dflash_state_valid=false`:
        // MUST trigger immediately after Step 1 (offset=16<=16), mask `dflash_kv_rings` during capture,
        // and restore `slot->dflash_kv_rings` immediately after!
        EngineConfig cfg_tree = cfg;
        cfg_tree.spec.mode          = SpecMode::DFlash2Tree;
        cfg_tree.spec.max_tree_rows = 16u;
        ContinuousBatchScheduler sched_tree(cfg_tree, kv_mgr, stream);

        GenerationRequest r4{};
        r4.request_id = 304;
        r4.prompt_tokens.assign(512u, 111);
        r4.sampling.max_tokens = 32;
        TEST_ASSERT(sched_tree.enqueue(std::move(r4), [](const TokenStreamEvent&) {}).ok(), "enqueue tree r4");
        TEST_ASSERT(sched_tree.schedule_next_step(&plan).ok(), "schedule tree r4");
        const uint32_t   sid4  = plan.prefill_tasks[0].slot_id;
        SequenceKVState* slot4 = plan.prefill_tasks[0].kv_slot;
        TEST_ASSERT(slot4->dflash_kv_rings.valid(), "mock slot4 has valid dflash ring");
        TEST_ASSERT(sched_tree.complete_prefill_chunk(sid4, 512u, /*first_tok=*/40, /*dflash_state_valid=*/false).ok(),
                    "complete tree r4 with invalid dflash ring");
        const int32_t tree3[3] = {41, 42, 43};
        TEST_ASSERT(sched_tree.commit_decode_tokens(sid4, tree3, 3u, /*spec_proposed=*/7u, /*spec_accepted=*/2u,
                                                    /*from_suffix=*/false, /*ring_rows_written=*/16u).ok(),
                    "tree step 1 with ring_rows_written=16");
        TEST_ASSERT(kv_mgr.snapshot_capture_calls == 4u &&
                    !kv_mgr.last_snapshot_had_dflash_ring &&
                    slot4->dflash_kv_rings.valid(),
                    "invalid dflash ring must be masked during snapshot and restored after");
        TEST_ASSERT(sched_tree.commit_decode_tokens(sid4, &eos, 1u).ok(), "finish tree r4");
    }

    // 9d. Persisted `safe_max_backoff = kRingMargin - m` encoding in `has_draft_state` (RAM + SSD `.idt`)
    {
        constexpr uint8_t kDeferredFlag = 1u << 7;
        constexpr uint8_t kBackoffShift = 2u;
        constexpr uint8_t kBackoffMask  = 0x1Fu;

        const std::string dir = make_temp_dir("p5b_backoff");
        const Hash256 fp = blake3_hash("magneto-p5b-backoff-fp", 22);
        SsdStore store;
        TEST_ASSERT(store.init(dir, fp, 4ULL << 20, 4).ok(), "init p5b ssd");
        store.set_force_buffered_io(true);

        const uint32_t test_m[4] = {1u, 3u, 8u, 16u};
        for (uint32_t idx = 0u; idx < 4u; ++idx) {
            const uint32_t m = test_m[idx];
            const uint32_t safe_bo = kRingMargin - m;
            std::vector<int32_t> prompt(512u, static_cast<int32_t>(700 + idx));

            LeafRingSnapshotData snap{};
            snap.entry_hash      = compute_leaf_tail_hash(prompt.data(), 512u, fp);
            snap.build_fp        = fp;
            snap.prompt_len      = 512u;
            snap.swa_rows        = 512u;
            snap.draft_ctx_rows  = 512u;
            snap.kv_dtype        = KVDtype::BF16;
            snap.has_draft_state = static_cast<uint8_t>(
                kDraftStateDFlash2 | kDeferredFlag | ((safe_bo & kBackoffMask) << kBackoffShift));
            snap.swa_bytes       = 16ULL * 1024;
            TEST_ASSERT(AlignedBuffer::allocate(snap.swa_bytes, &snap.payload).ok(), "alloc p5b snap");
            std::memset(snap.payload.ptr, static_cast<int>(0x40 + idx), snap.swa_bytes);
            TEST_ASSERT(store.write_leaf_tail(snap).ok(), "write p5b leaf tail");

            LeafRingSnapshotData loaded{};
            uint64_t rbytes = 0;
            double rms = 0.0;
            TEST_ASSERT(store.read_leaf_tail(snap.entry_hash, KVDtype::BF16, &loaded, &rbytes, &rms).ok(),
                        "read p5b leaf tail");
            TEST_ASSERT((loaded.has_draft_state & kDeferredFlag) != 0u, "deferred flag persisted across SSD");
            TEST_ASSERT((loaded.has_draft_state & (kDraftStateDFlash2 | kDraftStateDSpark)) == kDraftStateDFlash2,
                        "draft state bit preserved without corruption");
            const uint32_t decoded_bo =
                static_cast<uint32_t>((loaded.has_draft_state >> kBackoffShift) & kBackoffMask);
            TEST_ASSERT(decoded_bo == safe_bo, "decoded safe_max_backoff must equal kRingMargin - m");

            // Check exact backoff boundary: backoff <= safe_bo accepted, backoff > safe_bo rejected!
            for (uint32_t rem = 1u; rem <= 20u; ++rem) {
                const uint32_t resume = align_resume_len_bitwise(512u + rem, 512u, 512u);
                TEST_ASSERT(resume > 0u, "extension prompt rem >= 1 must align");
                const uint32_t bo = 512u - resume;
                const bool allowed = (bo <= decoded_bo);
                if (rem >= kMinPrefillPassRows) {
                    TEST_ASSERT(bo == 0u && allowed, "multi-turn rem >= 17 must always hit");
                } else {
                    TEST_ASSERT(allowed == ((bo + m) <= kRingMargin),
                                "deferred backoff acceptance must match exact (backoff + m <= kRingMargin)");
                }
            }
        }
        std::filesystem::remove_all(dir);
    }

    // 9e. Async snapshot unroll metadata + double-buffered flat D2H drain roundtrip (CPU mock)
    {
        struct MockEvent final : public HipEvent {
            uint64_t sync_calls = 0;
            Status synchronize() const override {
                const_cast<MockEvent*>(this)->sync_calls += 1u;
                return Status::Ok();
            }
            bool query_complete() const noexcept override { return true; }
            void* native_handle() const noexcept override { return nullptr; }
        };
        struct MemcpyMockStream final : public HipStream {
            uint64_t d2h_calls   = 0;
            uint64_t event_recs  = 0;
            void* native_handle() const noexcept override { return nullptr; }
            Status upload_sync(const void*, const DeviceView&, uint64_t) override { return Status::Ok(); }
            Status upload_async(const PinnedView&, const DeviceView&, uint64_t) override { return Status::Ok(); }
            Status download_sync(const DeviceView& src, void* dst, uint64_t n) override {
                if (n > 0) std::memcpy(dst, src.dev_ptr, static_cast<size_t>(n));
                return Status::Ok();
            }
            Status download_async(const DeviceView& src, const PinnedView& dst, uint64_t n) override {
                if (n > 0) std::memcpy(dst.host_ptr, src.dev_ptr, static_cast<size_t>(n));
                ++d2h_calls;
                return Status::Ok();
            }
            Status copy_d2d_async(const DeviceView&, const DeviceView&, uint64_t) override { return Status::Ok(); }
            Status memset_async(const DeviceView&, uint8_t, uint64_t) override { return Status::Ok(); }
            Status record_event(const HipEvent&) override { ++event_recs; return Status::Ok(); }
            Status wait_event(const HipEvent&) override { return Status::Ok(); }
            Status synchronize() override { return Status::Ok(); }
            Status begin_capture() override { return Status::Err(ErrorCode::Unsupported, "mock"); }
            Status end_capture(std::unique_ptr<HipGraphExec>*) override {
                return Status::Err(ErrorCode::Unsupported, "mock");
            }
            bool is_capturing() const noexcept override { return false; }
            Status launch_graph(const HipGraphExec&) override { return Status::Err(ErrorCode::Unsupported, "mock"); }
        };

        const Hash256 fp = blake3_hash("magneto-p5d-async-snap-fp", 25);
        for (KVDtype dt : {KVDtype::BF16, KVDtype::WHT_KQ8B16_VQ4B32}) {
            const KVPoolGeometry geom = KVPoolGeometry::compute(dt, 256u);
            SequenceKVState slot{};
            slot.kv_dtype        = dt;
            slot.swa_kv_rings    = DeviceView{reinterpret_cast<void*>(0x10000ULL), geom.swa_rings_bytes};
            slot.conv_rings      = DeviceView{reinterpret_cast<void*>(0x20000ULL), geom.conv_rings_bytes};
            slot.full_hot_bf16   = DeviceView{reinterpret_cast<void*>(0x30000ULL), geom.full_hot_bf16_bytes};
            slot.dflash_kv_rings = DeviceView{reinterpret_cast<void*>(0x40000ULL), geom.dflash_kv_rings_bytes};

            std::vector<int32_t> toks(1036u, 42);
            LeafRingSnapshotData snap{};
            KvRingSnapshotDispatch disp{};
            bool can_unroll = false;
            TEST_ASSERT(prepare_leaf_ring_snapshot_unroll(
                            slot, geom, toks.data(), 1036u, fp, &snap, &disp, &can_unroll).ok(),
                        "prepare_leaf_ring_snapshot_unroll with dflash");
            TEST_ASSERT(can_unroll, "must enable GPU unroll when !has_dspark");
            TEST_ASSERT(snap.total_payload_bytes() == compute_leaf_ring_snapshot_bytes(slot, geom, 1036u),
                        "unroll metadata total bytes must match compute_leaf_ring_snapshot_bytes");
            TEST_ASSERT(disp.include_dflash && disp.prompt_len == 1036u && disp.kv_dtype == dt,
                        "unroll dispatch fields must match slot");
            TEST_ASSERT((snap.has_draft_state & kDraftStateDFlash2) != 0u, "dflash flag set");
            TEST_ASSERT(!snap.payload.valid(), "prepare must NOT allocate host payload on compute thread");

            // Masking dflash_kv_rings disables include_dflash cleanly
            slot.dflash_kv_rings = DeviceView{};
            LeafRingSnapshotData snap_nodf{};
            KvRingSnapshotDispatch disp_nodf{};
            TEST_ASSERT(prepare_leaf_ring_snapshot_unroll(
                            slot, geom, toks.data(), 1036u, fp, &snap_nodf, &disp_nodf, &can_unroll).ok(),
                        "prepare_leaf_ring_snapshot_unroll without dflash");
            TEST_ASSERT(can_unroll && !disp_nodf.include_dflash && snap_nodf.draft_bytes == 0ULL &&
                        snap_nodf.has_draft_state == kDraftStateNone,
                        "masked dflash must omit draft_bytes and clear include_dflash");
        }

        // Verify double-buffered `download_flat_snapshot_to_host` across 3x 4 MiB chunks with pre-created events
        constexpr size_t kStagingBytes = 8ULL << 20;  // 8 MiB -> 2 x 4 MiB double buffers
        constexpr size_t kPayloadBytes = (10ULL << 20) + 12345ULL; // > 2 full halves -> forces rotations!
        std::vector<uint8_t> dev_src(kPayloadBytes);
        for (size_t i = 0; i < kPayloadBytes; ++i) {
            dev_src[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
        }
        std::vector<uint8_t> staging_buf(kStagingBytes, 0);
        std::vector<uint8_t> host_dst(kPayloadBytes, 0);

        MemcpyMockStream mstream;
        MockEvent ev0, ev1;
        DeviceView flat_dev{dev_src.data(), kPayloadBytes};
        PinnedView stage_v{staging_buf.data(), kStagingBytes};
        TEST_ASSERT(download_flat_snapshot_to_host(
                        mstream, stage_v, flat_dev, host_dst.data(), kPayloadBytes, &ev0, &ev1).ok(),
                    "double-buffered download_flat_snapshot_to_host");
        TEST_ASSERT(mstream.d2h_calls == 3u && mstream.event_recs == 3u,
                    "10 MiB+ over 2x4 MiB staging must rotate across 3 DMA chunks");
        TEST_ASSERT(ev0.sync_calls >= 1u && ev1.sync_calls >= 1u,
                    "both pre-created double-buffer events must be synchronized");
        TEST_ASSERT(std::memcmp(dev_src.data(), host_dst.data(), kPayloadBytes) == 0,
                    "downloaded flat snapshot bytes must match source verbatim");
    }

    std::printf("  -> PASS\n");
}

void test_phase6_burst_packing_and_no_splinter() {
    std::printf("[TEST 10] Phase 6 whole-prompt burst packing (16x1035 -> 4x4140, DP=2 8x1035 -> 2x4140, zero tiny-tail splinter)...\n");

    // 10a. 16 x 1035 with busy_chunk=2048 & max_chunk_rows=4224:
    //      Even after Batch 1 (4 x 1035) enters Decoding (is_busy=true), remaining 12 prompts MUST
    //      pack into EXACTLY 3 more clean passes of 4 x 1035 = 4140 (4 passes total, ZERO 2048 fracturing
    //      and ZERO 1013+22 prompt splintering!).
    {
        EngineConfig cfg{};
        cfg.max_num_seqs        = 16;
        cfg.max_model_len       = 8192;
        cfg.prefill_chunk       = 2048;
        cfg.busy_chunk          = 2048;
        cfg.enable_prefix_cache = false;

        CpuMockHipStream      stream;
        CpuMockKVCacheManager kv_mgr(cfg.max_num_seqs);
        ContinuousBatchScheduler sched(cfg, kv_mgr, stream);
        sched.set_max_chunk_rows(4224u);

        auto enqueue_prompt = [&](uint64_t id, uint32_t len) {
            GenerationRequest r{};
            r.request_id = id;
            r.prompt_tokens.assign(len, static_cast<int32_t>(100 + (id % 50)));
            r.sampling.max_tokens = 16;
            TEST_ASSERT(sched.enqueue(std::move(r), [](const TokenStreamEvent&) {}).ok(), "enqueue burst prompt");
        };

        // Wave 1: 4 x 1035 arrive first -> Pass 1 (4 x 1035 = 4140) -> enter Decoding
        for (uint32_t i = 0u; i < 4u; ++i) enqueue_prompt(1000u + i, 1035u);
        SchedulerStepPlan plan;
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule pass 1");
        TEST_ASSERT(plan.decode_tasks.empty() && plan.prefill_tasks.size() == 4u, "pass 1 has 4 whole prompts");
        for (const auto& pt : plan.prefill_tasks) {
            TEST_ASSERT(pt.chunk_tokens == 1035u && pt.is_final_chunk, "pass 1 whole 1035");
            TEST_ASSERT(sched.complete_prefill_chunk(pt.slot_id, pt.chunk_tokens, /*first_tok=*/77).ok(),
                        "complete pass 1");
            TEST_ASSERT(pt.kv_slot->seq_len == 1035u, "expected_kv_len == P after first token");
        }

        // Wave 2: remaining 12 x 1035 arrive while Batch 1 is Decoding (is_busy == true!)
        for (uint32_t i = 4u; i < 16u; ++i) enqueue_prompt(1000u + i, 1035u);

        for (uint32_t pass = 2u; pass <= 4u; ++pass) {
            TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule busy packed pass");
            TEST_ASSERT(plan.decode_tasks.size() == (pass - 1u) * 4u, "decoding peer count matches");
            TEST_ASSERT(plan.prefill_tasks.size() == 4u, "busy burst must pack 4 whole 1035 prompts per pass");
            uint32_t pass_toks = 0u;
            for (const auto& pt : plan.prefill_tasks) {
                TEST_ASSERT(pt.chunk_start == 0u && pt.chunk_tokens == 1035u && pt.is_final_chunk,
                            "ZERO prompt splintering (never 1013+22!)");
                pass_toks += pt.chunk_tokens;
                TEST_ASSERT(sched.complete_prefill_chunk(pt.slot_id, pt.chunk_tokens, /*first_tok=*/88).ok(),
                            "complete busy packed pass");
                TEST_ASSERT(pt.kv_slot->seq_len == 1035u, "expected_kv_len == P preserved");
            }
            TEST_ASSERT(pass_toks == 4140u, "each packed pass must be exact 4 x 1035 = 4140");
        }

        // Step 5: all 16 slots are now Decoding, 0 prefill tasks left!
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule all-16 decode");
        TEST_ASSERT(plan.prefill_tasks.empty() && plan.decode_tasks.size() == 16u,
                    "all 16 slots decoding after exactly 4 clean passes");
    }

    // 10b. DP=2 c=16 per-card (8 x 1035) packs into EXACTLY 2 passes of 4140 even across busy boundary,
    //      and c=4 solo wake recovery (1 decoding + 3 x 1035 = 3105) runs in ONE single clean pass!
    {
        EngineConfig cfg{};
        cfg.max_num_seqs        = 8;
        cfg.max_model_len       = 8192;
        cfg.prefill_chunk       = 2048;
        cfg.busy_chunk          = 2048;
        cfg.enable_prefix_cache = false;

        CpuMockHipStream      stream;
        CpuMockKVCacheManager kv_mgr(cfg.max_num_seqs);
        ContinuousBatchScheduler sched(cfg, kv_mgr, stream);
        sched.set_max_chunk_rows(4224u);

        GenerationRequest r0{};
        r0.request_id = 2000u;
        r0.prompt_tokens.assign(1035u, 42);
        r0.sampling.max_tokens = 16;
        TEST_ASSERT(sched.enqueue(std::move(r0), [](const TokenStreamEvent&) {}).ok(), "enqueue solo r0");
        SchedulerStepPlan plan;
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule solo r0");
        TEST_ASSERT(plan.prefill_tasks.size() == 1u && plan.prefill_tasks[0].chunk_tokens == 1035u, "solo r0");
        TEST_ASSERT(sched.complete_prefill_chunk(plan.prefill_tasks[0].slot_id, 1035u, 55).ok(), "finish solo r0");

        // Reqs 1..3 (3 x 1035 = 3105 <= 4224) arrive while r0 is decoding -> ONE pass of 3105!
        for (uint32_t i = 1u; i < 4u; ++i) {
            GenerationRequest ri{};
            ri.request_id = 2000u + i;
            ri.prompt_tokens.assign(1035u, static_cast<int32_t>(42 + i));
            ri.sampling.max_tokens = 16;
            TEST_ASSERT(sched.enqueue(std::move(ri), [](const TokenStreamEvent&) {}).ok(), "enqueue r1..3");
        }
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule r1..3 while r0 decodes");
        TEST_ASSERT(plan.decode_tasks.size() == 1u && plan.prefill_tasks.size() == 3u,
                    "all 3 waiting 1035 prompts pack into ONE single pass (no 2048+1057 split!)");
        for (const auto& pt : plan.prefill_tasks) {
            TEST_ASSERT(pt.chunk_tokens == 1035u && pt.is_final_chunk, "whole 1035 in c=4 recovery");
            TEST_ASSERT(sched.complete_prefill_chunk(pt.slot_id, 1035u, 56).ok(), "finish r1..3");
        }

        // Remaining 4 x 1035 (DP=2 Pass 2) arrive while 4 decode -> ONE single pass of 4140!
        for (uint32_t i = 4u; i < 8u; ++i) {
            GenerationRequest ri{};
            ri.request_id = 2000u + i;
            ri.prompt_tokens.assign(1035u, static_cast<int32_t>(42 + i));
            ri.sampling.max_tokens = 16;
            TEST_ASSERT(sched.enqueue(std::move(ri), [](const TokenStreamEvent&) {}).ok(), "enqueue r4..7");
        }
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule DP=2 pass 2");
        TEST_ASSERT(plan.decode_tasks.size() == 4u && plan.prefill_tasks.size() == 4u,
                    "DP=2 pass 2 packs all 4 x 1035 = 4140");
        for (const auto& pt : plan.prefill_tasks) {
            TEST_ASSERT(pt.chunk_tokens == 1035u && pt.is_final_chunk, "whole 1035 in DP=2 pass 2");
        }
    }

    // 10c. Single giant >4224-tok prompt arriving while an interactive decode is running MUST STILL
    //      respect busy_chunk=2048 cleanly with balanced even chunks and ZERO tiny <256-tok tails!
    {
        EngineConfig cfg{};
        cfg.max_num_seqs        = 4;
        cfg.max_model_len       = 16384;
        cfg.prefill_chunk       = 2048;
        cfg.busy_chunk          = 2048;
        cfg.enable_prefix_cache = false;

        CpuMockHipStream      stream;
        CpuMockKVCacheManager kv_mgr(cfg.max_num_seqs);
        ContinuousBatchScheduler sched(cfg, kv_mgr, stream);
        sched.set_max_chunk_rows(4224u);

        GenerationRequest r_dec{};
        r_dec.request_id = 3000u;
        r_dec.prompt_tokens.assign(512u, 11);
        r_dec.sampling.max_tokens = 32;
        TEST_ASSERT(sched.enqueue(std::move(r_dec), [](const TokenStreamEvent&) {}).ok(), "enqueue interactive dec");
        SchedulerStepPlan plan;
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "sched interactive dec");
        TEST_ASSERT(sched.complete_prefill_chunk(plan.prefill_tasks[0].slot_id, 512u, 12).ok(), "prefill dec");

        // Single giant 5000-tok prompt while r_dec is Decoding -> 3 balanced chunks <= 2048 (1667, 1667, 1666)
        GenerationRequest r_giant{};
        r_giant.request_id = 3001u;
        r_giant.prompt_tokens.assign(5000u, 22);
        r_giant.sampling.max_tokens = 4;
        TEST_ASSERT(sched.enqueue(std::move(r_giant), [](const TokenStreamEvent&) {}).ok(), "enqueue giant 5000");

        std::vector<uint32_t> giant_chunks;
        while (true) {
            TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule giant chunk");
            TEST_ASSERT(plan.decode_tasks.size() == 1u && plan.prefill_tasks.size() == 1u,
                        "giant prefill interleaves with interactive decode");
            const auto pt = plan.prefill_tasks[0];
            TEST_ASSERT(pt.chunk_tokens <= 2048u && pt.chunk_tokens >= 256u,
                        "giant busy chunk must stay <= busy_chunk and avoid tiny <256 tails");
            giant_chunks.push_back(pt.chunk_tokens);
            TEST_ASSERT(sched.complete_prefill_chunk(pt.slot_id, pt.chunk_tokens,
                                                     pt.is_final_chunk ? 33 : -1).ok(),
                        "complete giant chunk");
            if (pt.is_final_chunk) break;
        }
        TEST_ASSERT(giant_chunks.size() == 3u &&
                    giant_chunks[0] == 1667u && giant_chunks[1] == 1667u && giant_chunks[2] == 1666u,
                    "5000-tok giant while busy must split cleanly into 1667/1667/1666");
    }

    // 10d0. Anti-starvation aging: a large waiting prompt that keeps losing the whole-prompt packing race
    //       to a steady stream of small arrivals MUST be scheduled first after `kMaxPrefillSkips` skips.
    {
        EngineConfig cfg{};
        cfg.max_num_seqs        = 4;
        cfg.max_model_len       = 16384;
        cfg.prefill_chunk       = 2048;
        cfg.busy_chunk          = 2048;
        cfg.enable_prefix_cache = false;

        CpuMockHipStream      stream;
        CpuMockKVCacheManager kv_mgr(cfg.max_num_seqs);
        ContinuousBatchScheduler sched(cfg, kv_mgr, stream);
        sched.set_max_chunk_rows(4224u);

        auto enqueue = [&](uint64_t id, uint32_t len, uint32_t max_tokens) {
            GenerationRequest r{};
            r.request_id = id;
            r.prompt_tokens.assign(len, static_cast<int32_t>(10 + (id % 40)));
            r.sampling.max_tokens = max_tokens;
            TEST_ASSERT(sched.enqueue(std::move(r), [](const TokenStreamEvent&) {}).ok(), "enqueue aging prompt");
        };

        // Slot 0: long-running interactive decode keeps `is_busy == true`.
        enqueue(4000u, 256u, 1000u);
        SchedulerStepPlan plan;
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule interactive");
        TEST_ASSERT(sched.complete_prefill_chunk(plan.prefill_tasks[0].slot_id, 256u, 5).ok(), "prefill interactive");

        // Slots 1,2: small 1500-tok prompts (max_tokens=1 -> slot freed right after prefill);
        // Slot 3: large 3000-tok prompt (1500 + 1500 + 3000 > 4224 -> loses the packing race).
        constexpr uint64_t kLargeId = 4100u;
        enqueue(4001u, 1500u, 1u);
        enqueue(4002u, 1500u, 1u);
        enqueue(kLargeId, 3000u, 4u);

        uint64_t next_small = 4003u;
        uint32_t large_pass = 0u;
        for (uint32_t pass = 1u; pass <= 6u && large_pass == 0u; ++pass) {
            TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule aging pass");
            TEST_ASSERT(plan.decode_tasks.size() == 1u, "interactive decode stays active");
            uint32_t pass_toks = 0u;
            for (size_t ti = 0; ti < plan.prefill_tasks.size(); ++ti) {
                const auto& pt = plan.prefill_tasks[ti];
                pass_toks += pt.chunk_tokens;
                if (pt.request_id == kLargeId) {
                    large_pass = pass;
                    TEST_ASSERT(ti == 0u, "aged large prompt must go FIRST in its pass");
                    TEST_ASSERT(pt.chunk_tokens == 3000u && pt.is_final_chunk, "aged large prompt runs whole");
                }
            }
            TEST_ASSERT(pass_toks <= 4224u, "aging pass respects max_chunk_rows budget");
            for (const auto& pt : plan.prefill_tasks) {
                TEST_ASSERT(sched.complete_prefill_chunk(pt.slot_id, pt.chunk_tokens,
                                                         pt.is_final_chunk ? 6 : -1).ok(),
                            "complete aging pass");
            }
            // Steady stream: refill freed slots with 2 new small prompts every pass.
            if (large_pass == 0u) {
                enqueue(next_small++, 1500u, 1u);
                enqueue(next_small++, 1500u, 1u);
            }
        }
        TEST_ASSERT(large_pass == ContinuousBatchScheduler::kMaxPrefillSkips + 1u,
                    "large prompt must be scheduled right after kMaxPrefillSkips skips (no starvation)");
    }

    // 10d. Zero-solo-penalty burst coordination atomics start at 0 cleanly
    TEST_ASSERT(global_inflight_burst_submits().load() == 0u &&
                global_inflight_tokenizing().load() == 0u,
                "burst coordination atomics must idle at 0");

    std::printf("  -> PASS\n");
}

} // namespace

int main() {
    test_blake3_and_xxh64();
    test_wht128_and_geometry();
    test_align_resume_len_bitwise();
    test_ssd_store_odirect_and_lru();
    test_radix_tree();
    test_suffix_automaton();
    test_p12_model_config_and_dynamo_parser();
    test_scheduler_seq_len_lifecycle();
    test_phase5_even_chunking_packing_and_deferred_snapshot();
    test_phase6_burst_packing_and_no_splinter();
    std::printf("ALL CPU CACHE & MODEL TESTS PASSED!\n");
    return 0;
}
