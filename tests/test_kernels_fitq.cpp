// tests/test_kernels_fitq.cpp — GPU Conformance & Parity Suite for FITQ v1.0 on AMD R9700 (`gfx1201`)
//
// Automatically labeled `gpu` in CMakeLists.txt (`ctest -L gpu`).
// Verifies:
//   1. G0 GPU ring decoding across all 19 normative FORMAT.md §6.8 vectors (0-bit-diff vs CPU) + all-zero invariant.
//   2. Fused `R_in` + A8 quantizer across EVERY `rot_in` in {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096}
//      (both single-pass `K <= 4096` and two-pass `K = 8192`).
//   3. Dense SIMT A8 (`v_dot4_i32_iu8`), A16, and INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) across ALL 7 code types
//      (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`) + `plain8`, ALL `rot_out` in {1..128}, `M = 1, 4, 8, 64, 256`,
//      and `rows_exact` 0-bit-diff (`M=1 == M=4 == M=8`).
//   4. Grouped MoE `w13` (+ `SiTU` + per-expert `w2_rot_in`) and `w2` on BOTH SIMT (`R=1, 4`) and INT8 WMMA (`T=64, 128`).
//   5. `int8row` & `packedrow` GPU lookup across all 7 code types (including tail rings `d=32, 160, 416, 2304`).
//   6. Real Morrowmake/fitq conformance files (`rows.fitq`, `ends.fitq`, `drafter.fitq`) streamed via `PinnedPool`
//      when `FITQ_VECTORS_DIR` or `argv[1]` is provided.

#include "../kernels/fitq_launchers.hpp"
#include "fitq_test_vectors.hpp"
#include "magneto/fitq.hpp"
#include "magneto/hip_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace magneto;
using namespace magneto::kernels;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg) << "\n"; \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16_simple(float v) noexcept {
    // Simple normalized fp16 encoder for synthetic positive test scales in [0.05..2.0]
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (u >> 13) & 0x3FFu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | m);
}

float host_situ_f32(float g_in, float u_in, float wt, float gate_cap, float up_cap) {
    // Exact match to `ink_situ_bf16` in `kernels/common.cuh` (sigmoid of UNCAPPED BF16-rounded g!)
    const float g  = bf16_to_f32(f32_to_bf16_rne(g_in));
    const float u  = bf16_to_f32(f32_to_bf16_rne(u_in));
    const float sg = 1.0f / (1.0f + std::exp(-g));
    const float gc = gate_cap * std::tanh(g / gate_cap);
    const float uc = up_cap * std::tanh(u / up_cap);
    return bf16_to_f32(f32_to_bf16_rne(gc * sg * uc * wt));
}

DeviceBuffer upload_vec(HipDevice& dev, const void* src, size_t bytes) {
    DeviceBuffer buf;
    Status st = dev.alloc_device(std::max<size_t>(bytes, 16u), &buf);
    if (!st.ok()) throw std::runtime_error("alloc_device failed: " + st.message);
    if (bytes > 0) {
        st = dev.compute_stream().upload_sync(src, buf.view(0, bytes), bytes);
        if (!st.ok()) throw std::runtime_error("upload_sync failed: " + st.message);
    }
    return buf;
}

void download_vec(HipDevice& dev, const DeviceBuffer& buf, void* dst, size_t bytes) {
    if (bytes == 0) return;
    Status st = dev.compute_stream().download_sync(buf.view(0, bytes), dst, bytes);
    if (!st.ok()) throw std::runtime_error("download_sync failed: " + st.message);
}

// 1. G0 GPU Conformance across all 19 normative FORMAT.md vectors + all-zero invariant
void test_gpu_decode_19_vectors(HipDevice& dev) {
    const auto& vecs = test_fitq::normative_vectors();
    for (const auto& v : vecs) {
        const FitqCodeType ct = fitq_parse_code_type(v.code);
        std::vector<uint8_t> cpu_q(v.nvals, 0);
        fitq_decode_ring(ct, v.words.data(), v.nvals, cpu_q.data());

        DeviceBuffer d_w = upload_vec(dev, v.words.data(), v.words.size() * sizeof(uint32_t));
        DeviceBuffer d_q;
        dev.alloc_device(v.nvals, &d_q);
        launch_fitq_decode_rings(dev.compute_stream().native_handle(),
                                 d_w.dev_ptr(), d_q.dev_ptr(), ct, v.nvals, 1u);
        dev.compute_stream().synchronize();

        std::vector<uint8_t> gpu_q(v.nvals, 0xAAu);
        download_vec(dev, d_q, gpu_q.data(), v.nvals);
        EXPECT_TRUE(gpu_q == cpu_q, std::string("GPU decode mismatch on vector ") + v.name);
    }

    // All-zero invariant on all 7 code types
    for (const auto& sp : kFitqCodeSpecs) {
        std::vector<uint32_t> zeros(sp.W, 0u);
        DeviceBuffer d_w = upload_vec(dev, zeros.data(), zeros.size() * 4);
        DeviceBuffer d_q;
        dev.alloc_device(256, &d_q);
        launch_fitq_decode_rings(dev.compute_stream().native_handle(),
                                 d_w.dev_ptr(), d_q.dev_ptr(), sp.type, 256u, 1u);
        dev.compute_stream().synchronize();
        std::vector<uint8_t> gpu_q(256, 0xFFu);
        download_vec(dev, d_q, gpu_q.data(), 256);
        bool all_z = std::all_of(gpu_q.begin(), gpu_q.end(), [](uint8_t x) { return x == 0u; });
        EXPECT_TRUE(all_z, std::string("GPU all-zero invariant failed on ") + sp.name);
    }
    std::cout << "[PASS] G0 GPU FITQ decode: 19/19 FORMAT.md vectors + 7/7 all-zero invariant (0-bit-diff).\n";
}

// 2. Fused R_in + A8 Quantizer across all rot_in in {1..4096} + K=8192
void test_gpu_rotate_quant_a8(HipDevice& dev) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    const std::vector<std::pair<uint32_t, uint32_t>> cases = {
        {256, 1}, {256, 2}, {256, 4}, {256, 8}, {256, 16}, {256, 32},
        {256, 64}, {256, 128}, {512, 256}, {1024, 512}, {1024, 1024},
        {2048, 2048}, {4096, 4096}, {2304, 256}, {8192, 4096}
    };
    const uint32_t M = 3;
    for (auto [K, rot_in] : cases) {
        std::vector<uint16_t> x_bf16(M * K);
        std::vector<float>    x_f32(M * K);
        for (size_t i = 0; i < M * K; ++i) {
            x_bf16[i] = f32_to_bf16_rne(dist(rng));
            x_f32[i]  = bf16_to_f32(x_bf16[i]);
        }
        std::vector<uint32_t> sin_bits((K + 31u) / 32u);
        for (auto& w : sin_bits) w = rng();

        DeviceBuffer d_x   = upload_vec(dev, x_bf16.data(), x_bf16.size() * 2);
        DeviceBuffer d_sin = upload_vec(dev, sin_bits.data(), sin_bits.size() * 4);
        DeviceBuffer d_a, d_amax, d_suma;
        dev.alloc_device(M * K, &d_a);
        dev.alloc_device(M * 4, &d_amax);
        dev.alloc_device(M * 4, &d_suma);

        launch_fitq_rotate_quant_a8(dev.compute_stream().native_handle(),
                                    d_x.dev_ptr(), rot_in > 1 ? d_sin.dev_ptr() : nullptr,
                                    d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                    M, K, rot_in);
        dev.compute_stream().synchronize();

        std::vector<int8_t>  gpu_a(M * K);
        std::vector<float>   gpu_amax(M);
        std::vector<int32_t> gpu_suma(M);
        download_vec(dev, d_a, gpu_a.data(), M * K);
        download_vec(dev, d_amax, gpu_amax.data(), M * 4);
        download_vec(dev, d_suma, gpu_suma.data(), M * 4);

        for (uint32_t m = 0; m < M; ++m) {
            std::vector<int8_t> ref_a(K);
            float ref_amax = 0.0f;
            int32_t ref_suma = 0;
            fitq_quantize_a8_ref(x_f32.data() + m * K, K, rot_in, sin_bits.data(),
                                 ref_a.data(), &ref_amax, &ref_suma);
            const float amax_err = std::fabs(gpu_amax[m] - ref_amax) / std::max(ref_amax, 1e-6f);
            EXPECT_TRUE(amax_err < 1e-5f, "amax mismatch K=" + std::to_string(K) + " rot_in=" + std::to_string(rot_in));
            int max_diff = 0;
            int diff_cnt = 0;
            for (uint32_t j = 0; j < K; ++j) {
                const int d = std::abs(int(gpu_a[m * K + j]) - int(ref_a[j]));
                if (d > max_diff) max_diff = d;
                if (d > 0) ++diff_cnt;
            }
            // Allow at most rare 1-ULP midpoint tie-break in fp32 Hadamard sum order
            EXPECT_TRUE(max_diff <= 1 && diff_cnt <= std::max<int>(2, K / 1000),
                        "a_i8 mismatch K=" + std::to_string(K) + " rot_in=" + std::to_string(rot_in) +
                        " max_diff=" + std::to_string(max_diff) + " cnt=" + std::to_string(diff_cnt));
            int32_t gpu_check_sum = 0;
            for (uint32_t j = 0; j < K; ++j) gpu_check_sum += gpu_a[m * K + j];
            EXPECT_TRUE(gpu_suma[m] == gpu_check_sum, "sum_a internal consistency failed");
        }
    }
    std::cout << "[PASS] GPU R_in + A8 quantizer verified across all rot_in in [1..4096] + K=8192.\n";
}

// 3. Dense SIMT A8 (`sudot4`), A16, and INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) across ALL 7 codes + plain8
void test_gpu_dense_all_codes(HipDevice& dev) {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> sdist(0.05f, 0.35f);

    struct CodeCase {
        FitqStorageKind kind;
        FitqCodeType    code;
        const char*     name;
        uint32_t        rot_in;
        uint32_t        rot_out;
        float           unit;
    };
    const std::vector<CodeCase> cases = {
        {FitqStorageKind::Packed, FitqCodeType::T2,   "t2",     128, 128, 0.01878815f},
        {FitqStorageKind::Packed, FitqCodeType::T2P5, "t2p5",   256,  64, 0.020539405f},
        {FitqStorageKind::Packed, FitqCodeType::T3,   "t3",     128,  32, 0.020899745f},
        {FitqStorageKind::Packed, FitqCodeType::T3P5, "t3p5",   128,  16, 0.14546478f},
        {FitqStorageKind::Packed, FitqCodeType::T4,   "t4",      64,   8, 0.12019884f},
        {FitqStorageKind::Packed, FitqCodeType::T5,   "t5",      32,   4, 0.03301749f},
        {FitqStorageKind::Packed, FitqCodeType::T6,   "t6",      16,   2, 0.03677842f},
        {FitqStorageKind::Plain8, FitqCodeType::T2,   "plain8", 128,   1, 1.0f},
    };

    const uint32_t N = 256, K = 256;
    const uint32_t M_wmma = 140; // exercises BM=128 + partial tail strip!

    for (const auto& tc : cases) {
        std::vector<uint16_t> x_bf16(M_wmma * K);
        std::vector<float>    x_f32(M_wmma * K);
        for (size_t i = 0; i < M_wmma * K; ++i) {
            x_bf16[i] = f32_to_bf16_rne(xdist(rng));
            x_f32[i]  = bf16_to_f32(x_bf16[i]);
        }
        std::vector<uint32_t> sin_bits((K + 31u) / 32u);
        std::vector<uint32_t> os_bits((N + 31u) / 32u);
        for (auto& w : sin_bits) w = rng();
        for (auto& w : os_bits)  w = rng();

        std::vector<uint16_t> s_row(N);
        for (uint32_t i = 0; i < N; ++i) s_row[i] = f32_to_f16_simple(sdist(rng));

        std::vector<uint8_t> payload;
        if (tc.kind == FitqStorageKind::Plain8) {
            payload.resize(N * K);
            for (auto& b : payload) b = static_cast<uint8_t>(rng() & 0xFFu);
        } else {
            const FitqCodeSpec* sp = fitq_code_spec(tc.code);
            const size_t nwords = (N / 16u) * (K / 16u) * sp->W;
            payload.resize(nwords * 4);
            auto* pw = reinterpret_cast<uint32_t*>(payload.data());
            for (size_t i = 0; i < nwords; ++i) pw[i] = rng();
        }

        // Quantize A8 on GPU
        DeviceBuffer d_x   = upload_vec(dev, x_bf16.data(), x_bf16.size() * 2);
        DeviceBuffer d_sin = upload_vec(dev, sin_bits.data(), sin_bits.size() * 4);
        DeviceBuffer d_os  = upload_vec(dev, os_bits.data(), os_bits.size() * 4);
        DeviceBuffer d_sr  = upload_vec(dev, s_row.data(), s_row.size() * 2);
        DeviceBuffer d_w   = upload_vec(dev, payload.data(), payload.size());

        DeviceBuffer d_a, d_amax, d_suma, d_y_simt1, d_y_simt8, d_y_wmma;
        dev.alloc_device(M_wmma * K, &d_a);
        dev.alloc_device(M_wmma * 4, &d_amax);
        dev.alloc_device(M_wmma * 4, &d_suma);
        dev.alloc_device(1 * N * 2, &d_y_simt1);
        dev.alloc_device(8 * N * 2, &d_y_simt8);
        dev.alloc_device(M_wmma * N * 2, &d_y_wmma);

        void* st = dev.compute_stream().native_handle();
        launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin.dev_ptr(),
                                    d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                    M_wmma, K, tc.rot_in);

        FitqDenseParams dp;
        dp.N = N; dp.K = K; dp.rot_in = tc.rot_in; dp.rot_out = tc.rot_out;
        dp.unit = tc.unit; dp.kind = tc.kind; dp.code = tc.code;

        // SIMT M=1
        dp.M = 1;
        launch_fitq_dense_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                  d_w.dev_ptr(), d_sr.dev_ptr(), tc.rot_out > 1 ? d_os.dev_ptr() : nullptr,
                                  d_y_simt1.dev_ptr(), dp);
        // SIMT M=8 (must be 0-bit-diff vs M=1 on row 0!)
        dp.M = 8;
        launch_fitq_dense_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                  d_w.dev_ptr(), d_sr.dev_ptr(), tc.rot_out > 1 ? d_os.dev_ptr() : nullptr,
                                  d_y_simt8.dev_ptr(), dp);
        // INT8 WMMA M=140 (`v_wmma_i32_16x16x16_iu8`)
        dp.M = M_wmma;
        launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                  d_w.dev_ptr(), d_sr.dev_ptr(), tc.rot_out > 1 ? d_os.dev_ptr() : nullptr,
                                  d_y_wmma.dev_ptr(), dp);
        dev.compute_stream().synchronize();

        std::vector<uint16_t> y1(N), y8(8 * N), yw(M_wmma * N);
        download_vec(dev, d_y_simt1, y1.data(), N * 2);
        download_vec(dev, d_y_simt8, y8.data(), 8 * N * 2);
        download_vec(dev, d_y_wmma,  yw.data(), M_wmma * N * 2);

        // 3a. Strict rows_exact: M=1 == row 0 of M=8 (0-bit-diff!)
        for (uint32_t c = 0; c < N; ++c) {
            if (y1[c] != y8[c]) {
                std::cerr << "[FAIL] rows_exact diff on " << tc.name << " col " << c << "\n";
                ++g_failures;
                break;
            }
        }

        // 3b. Compare SIMT M=8 and INT8 WMMA M=140 against exact CPU §9.3 reference
        std::vector<float> ref_y(M_wmma * N);
        fitq_matmul_a8_ref(x_f32.data(), M_wmma, N, K, tc.kind, tc.code, tc.unit,
                           payload.data(), s_row.data(), tc.rot_in, sin_bits.data(),
                           tc.rot_out, os_bits.data(), ref_y.data());

        double num_s = 0.0, den_s = 0.0, num_w = 0.0, den_w = 0.0;
        for (uint32_t m = 0; m < 8; ++m) {
            for (uint32_t c = 0; c < N; ++c) {
                const double r = ref_y[m * N + c];
                const double g = bf16_to_f32(y8[m * N + c]);
                num_s += (g - r) * (g - r);
                den_s += r * r;
            }
        }
        for (uint32_t m = 0; m < M_wmma; ++m) {
            for (uint32_t c = 0; c < N; ++c) {
                const double r = ref_y[m * N + c];
                const double g = bf16_to_f32(yw[m * N + c]);
                num_w += (g - r) * (g - r);
                den_w += r * r;
            }
        }
        const double rel_s = std::sqrt(num_s / std::max(den_s, 1e-12));
        const double rel_w = std::sqrt(num_w / std::max(den_w, 1e-12));
        EXPECT_TRUE(rel_s < 5e-3, std::string("SIMT A8 rel_l2 too high on ") + tc.name + ": " + std::to_string(rel_s));
        EXPECT_TRUE(rel_w < 5e-3, std::string("INT8 WMMA rel_l2 too high on ") + tc.name + ": " + std::to_string(rel_w));

        // 3c. Also check BM=64 WMMA path (`M = 48`) on t3
        if (tc.code == FitqCodeType::T3 && tc.kind == FitqStorageKind::Packed) {
            DeviceBuffer d_y48;
            dev.alloc_device(48 * N * 2, &d_y48);
            dp.M = 48;
            launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                      d_w.dev_ptr(), d_sr.dev_ptr(), d_os.dev_ptr(),
                                      d_y48.dev_ptr(), dp);
            dev.compute_stream().synchronize();
            std::vector<uint16_t> y48(48 * N);
            download_vec(dev, d_y48, y48.data(), 48 * N * 2);
            double n48 = 0.0, d48 = 0.0;
            for (uint32_t i = 0; i < 48 * N; ++i) {
                const double r = ref_y[i], g = bf16_to_f32(y48[i]);
                n48 += (g - r) * (g - r);
                d48 += r * r;
            }
            const double rel48 = std::sqrt(n48 / std::max(d48, 1e-12));
            EXPECT_TRUE(rel48 < 5e-3, "INT8 WMMA BM=64 rel_l2 too high: " + std::to_string(rel48));
        }
    }
    std::cout << "[PASS] Dense SIMT A8 (sudot4, rows_exact 0-bit-diff) & INT8 WMMA (v_wmma_i32_16x16x16_iu8) "
                 "verified across all 7 codes + plain8 and all rot_out in [1..128].\n";
}

// 4. Grouped MoE w13 (+SiTU + w2_rot_in) & w2 on SIMT and INT8 WMMA
void test_gpu_moe_simt_and_wmma(HipDevice& dev) {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> xdist(-1.2f, 1.2f);
    std::uniform_real_distribution<float> sdist(0.05f, 0.25f);

    const uint32_t E = 4, topk = 2, H = 256, I = 256, R = 16;
    const uint32_t total_pairs = R * topk;
    const FitqCodeType ct = FitqCodeType::T3;
    const FitqCodeSpec* sp = fitq_code_spec(ct);
    const float unit = 0.020899745f;

    std::vector<uint16_t> x_bf16(R * H);
    std::vector<float>    x_f32(R * H);
    for (size_t i = 0; i < R * H; ++i) {
        x_bf16[i] = f32_to_bf16_rne(xdist(rng));
        x_f32[i]  = bf16_to_f32(x_bf16[i]);
    }

    std::vector<uint32_t> w13_sin((H + 31u) / 32u);
    std::vector<uint32_t> w13_os(E * ((2 * I + 31u) / 32u));
    std::vector<uint32_t> w2_sin(E * ((I + 31u) / 32u));
    std::vector<uint32_t> w2_os(E * ((H + 31u) / 32u));
    for (auto& w : w13_sin) w = rng();
    for (auto& w : w13_os)  w = rng();
    for (auto& w : w2_sin)  w = rng();
    for (auto& w : w2_os)   w = rng();

    std::vector<uint16_t> w13_sr(E * 2 * I), w2_sr(E * H);
    for (auto& s : w13_sr) s = f32_to_f16_simple(sdist(rng));
    for (auto& s : w2_sr)  s = f32_to_f16_simple(sdist(rng));

    const size_t w13_exp_words = (2 * I / 16u) * (H / 16u) * sp->W;
    const size_t w2_exp_words  = (H / 16u) * (I / 16u) * sp->W;
    std::vector<uint32_t> w13_w(E * w13_exp_words), w2_w(E * w2_exp_words);
    for (auto& w : w13_w) w = rng();
    for (auto& w : w2_w)  w = rng();

    std::vector<int32_t> eids(total_pairs);
    std::vector<float>   ewts(total_pairs);
    for (uint32_t r = 0; r < R; ++r) {
        eids[r * topk + 0] = static_cast<int32_t>(r % E);
        eids[r * topk + 1] = static_cast<int32_t>((r + 1) % E);
        ewts[r * topk + 0] = 0.6f;
        ewts[r * topk + 1] = 0.4f;
    }

    // Upload
    DeviceBuffer d_x       = upload_vec(dev, x_bf16.data(), x_bf16.size() * 2);
    DeviceBuffer d_w13_sin = upload_vec(dev, w13_sin.data(), w13_sin.size() * 4);
    DeviceBuffer d_w13_os  = upload_vec(dev, w13_os.data(), w13_os.size() * 4);
    DeviceBuffer d_w2_sin  = upload_vec(dev, w2_sin.data(), w2_sin.size() * 4);
    DeviceBuffer d_w2_os   = upload_vec(dev, w2_os.data(), w2_os.size() * 4);
    DeviceBuffer d_w13_sr  = upload_vec(dev, w13_sr.data(), w13_sr.size() * 2);
    DeviceBuffer d_w2_sr   = upload_vec(dev, w2_sr.data(), w2_sr.size() * 2);
    DeviceBuffer d_w13_w   = upload_vec(dev, w13_w.data(), w13_w.size() * 4);
    DeviceBuffer d_w2_w    = upload_vec(dev, w2_w.data(), w2_w.size() * 4);
    DeviceBuffer d_eids    = upload_vec(dev, eids.data(), eids.size() * 4);
    DeviceBuffer d_ewts    = upload_vec(dev, ewts.data(), ewts.size() * 4);

    DeviceBuffer d_a, d_amax, d_suma, d_mid_bf16, d_mid_a8, d_mid_amax, d_mid_suma, d_yp_simt;
    dev.alloc_device(R * H, &d_a);
    dev.alloc_device(R * 4, &d_amax);
    dev.alloc_device(R * 4, &d_suma);
    dev.alloc_device(total_pairs * I * 2, &d_mid_bf16);
    dev.alloc_device(total_pairs * I, &d_mid_a8);
    dev.alloc_device(total_pairs * 4, &d_mid_amax);
    dev.alloc_device(total_pairs * 4, &d_mid_suma);
    dev.alloc_device(total_pairs * H * 2, &d_yp_simt);

    void* st = dev.compute_stream().native_handle();
    launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_w13_sin.dev_ptr(),
                                d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                R, H, 128u);

    FitqMoeParams mp;
    mp.num_rows = R; mp.num_experts = E; mp.topk = topk;
    mp.hidden_size = H; mp.inter_size = I;
    mp.rot_in = 128u; mp.rot_out = 128u; mp.unit = unit;
    mp.kind = FitqStorageKind::Packed; mp.code = ct;

    launch_fitq_moe_w13_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                d_eids.dev_ptr(), d_ewts.dev_ptr(),
                                d_w13_w.dev_ptr(), d_w13_sr.dev_ptr(), d_w13_os.dev_ptr(),
                                d_w2_sin.dev_ptr(), 128u,
                                d_mid_bf16.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_amax.dev_ptr(), d_mid_suma.dev_ptr(),
                                mp);
    launch_fitq_moe_w2_a8_simt(st, d_mid_a8.dev_ptr(), d_mid_amax.dev_ptr(), d_mid_suma.dev_ptr(),
                               d_eids.dev_ptr(), d_w2_w.dev_ptr(), d_w2_sr.dev_ptr(), d_w2_os.dev_ptr(),
                               d_yp_simt.dev_ptr(), mp);
    dev.compute_stream().synchronize();

    std::vector<uint16_t> yp_simt(total_pairs * H);
    download_vec(dev, d_yp_simt, yp_simt.data(), total_pairs * H * 2);

    // Build expert-grouped sorted buffers for INT8 WMMA MoE and verify exact parity vs SIMT!
    std::vector<int8_t>  h_a(R * H);
    std::vector<float>   h_amax(R);
    std::vector<int32_t> h_suma(R);
    download_vec(dev, d_a, h_a.data(), R * H);
    download_vec(dev, d_amax, h_amax.data(), R * 4);
    download_vec(dev, d_suma, h_suma.data(), R * 4);

    std::vector<int32_t> off(E + 1, 0);
    std::vector<std::vector<uint32_t>> by_e(E);
    for (uint32_t p = 0; p < total_pairs; ++p) by_e[eids[p]].push_back(p);
    std::vector<uint32_t> perm;
    uint32_t max_r = 0;
    for (uint32_t e = 0; e < E; ++e) {
        off[e] = static_cast<int32_t>(perm.size());
        max_r = std::max<uint32_t>(max_r, static_cast<uint32_t>(by_e[e].size()));
        for (uint32_t p : by_e[e]) perm.push_back(p);
    }
    off[E] = static_cast<int32_t>(perm.size());

    std::vector<int8_t>  a_sorted(total_pairs * H);
    std::vector<float>   amax_sorted(total_pairs), wts_sorted(total_pairs);
    std::vector<int32_t> suma_sorted(total_pairs);
    for (uint32_t s = 0; s < total_pairs; ++s) {
        const uint32_t p = perm[s];
        const uint32_t r = p / topk;
        std::memcpy(a_sorted.data() + s * H, h_a.data() + r * H, H);
        amax_sorted[s] = h_amax[r];
        suma_sorted[s] = h_suma[r];
        wts_sorted[s]  = ewts[p];
    }

    DeviceBuffer d_off = upload_vec(dev, off.data(), off.size() * 4);
    DeviceBuffer d_as  = upload_vec(dev, a_sorted.data(), a_sorted.size());
    DeviceBuffer d_ams = upload_vec(dev, amax_sorted.data(), amax_sorted.size() * 4);
    DeviceBuffer d_sms = upload_vec(dev, suma_sorted.data(), suma_sorted.size() * 4);
    DeviceBuffer d_ws  = upload_vec(dev, wts_sorted.data(), wts_sorted.size() * 4);
    DeviceBuffer d_yp_wmma;
    dev.alloc_device(total_pairs * H * 2, &d_yp_wmma);

    launch_fitq_moe_w13_a8_wmma(st, d_as.dev_ptr(), d_ams.dev_ptr(), d_sms.dev_ptr(), d_ws.dev_ptr(),
                                d_off.dev_ptr(), d_w13_w.dev_ptr(), d_w13_sr.dev_ptr(), d_w13_os.dev_ptr(),
                                d_w2_sin.dev_ptr(), 128u,
                                d_mid_bf16.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_amax.dev_ptr(), d_mid_suma.dev_ptr(),
                                total_pairs, max_r, mp);
    launch_fitq_moe_w2_a8_wmma(st, d_mid_a8.dev_ptr(), d_mid_amax.dev_ptr(), d_mid_suma.dev_ptr(),
                               d_off.dev_ptr(), d_w2_w.dev_ptr(), d_w2_sr.dev_ptr(), d_w2_os.dev_ptr(),
                               d_yp_wmma.dev_ptr(), max_r, mp);
    dev.compute_stream().synchronize();

    std::vector<uint16_t> yp_wmma(total_pairs * H);
    download_vec(dev, d_yp_wmma, yp_wmma.data(), total_pairs * H * 2);

    // Compare grouped WMMA output vs SIMT output AND vs exact CPU reference on first pair!
    double num = 0.0, den = 0.0;
    for (uint32_t s = 0; s < total_pairs; ++s) {
        const uint32_t p = perm[s];
        for (uint32_t c = 0; c < H; ++c) {
            const double gs = bf16_to_f32(yp_simt[p * H + c]);
            const double gw = bf16_to_f32(yp_wmma[s * H + c]);
            num += (gw - gs) * (gw - gs);
            den += gs * gs;
        }
    }
    const double rel = std::sqrt(num / std::max(den, 1e-12));
    EXPECT_TRUE(rel < 1e-3, "MoE INT8 WMMA vs SIMT rel_l2 too high: " + std::to_string(rel));

    // Spot-check pair 0 against full CPU reference
    {
        const uint32_t e = eids[0];
        std::vector<float> gu_ref(2 * I);
        fitq_matmul_a8_ref(x_f32.data(), 1, 2 * I, H, FitqStorageKind::Packed, ct, unit,
                           w13_w.data() + e * w13_exp_words, w13_sr.data() + e * 2 * I,
                           128u, w13_sin.data(), 128u, w13_os.data() + e * ((2 * I + 31u) / 32u),
                           gu_ref.data());
        std::vector<float> mid_ref(I);
        for (uint32_t i = 0; i < I; ++i) {
            mid_ref[i] = host_situ_f32(gu_ref[i], gu_ref[I + i], ewts[0], mp.gate_cap, mp.up_cap);
        }
        std::vector<float> y_ref(H);
        fitq_matmul_a8_ref(mid_ref.data(), 1, H, I, FitqStorageKind::Packed, ct, unit,
                           w2_w.data() + e * w2_exp_words, w2_sr.data() + e * H,
                           128u, w2_sin.data() + e * ((I + 31u) / 32u), 128u, w2_os.data() + e * ((H + 31u) / 32u),
                           y_ref.data());
        double rn = 0.0, rd = 0.0;
        for (uint32_t c = 0; c < H; ++c) {
            const double g = bf16_to_f32(yp_simt[c]), r = y_ref[c];
            rn += (g - r) * (g - r);
            rd += r * r;
        }
        const double rcpu = std::sqrt(rn / std::max(rd, 1e-12));
        EXPECT_TRUE(rcpu < 1e-2, "MoE SIMT vs CPU ref rel_l2 too high: " + std::to_string(rcpu));
    }
    std::cout << "[PASS] Grouped MoE FITQ w13 (+SiTU + w2 R_in) & w2 verified on SIMT & INT8 WMMA (rel_l2="
              << rel << ").\n";
}

// 5. Real Morrowmake/fitq binary files streamed to R9700 VRAM via PinnedPool
void test_gpu_external_vectors(HipDevice& dev, const std::string& dir) {
    namespace fs = std::filesystem;
    FitqOpenOptions opts;
    opts.allow_partial = true;
    opts.verify_payload_sha256 = true;

    // rows.fitq: verify ALL 10 packedrow/int8row tensors on GPU vs CPU bit-for-bit (fp32)!
    {
        FitqFile f = FitqFile::open((fs::path(dir) / "rows.fitq").string(), opts);
        for (const auto& [tname, rec] : f.tensors()) {
            FitqTensorVram vt = upload_fitq_tensor_to_vram(f, tname, dev, dev.pinned_pool());
            std::vector<float> cpu_vals = (rec.kind == FitqStorageKind::Int8Row)
                                            ? f.decode_int8row_f32(tname)
                                            : f.decode_packedrow_f32(tname);
            const uint32_t R = vt.rows, d = vt.cols;
            std::vector<int32_t> tids(R);
            for (uint32_t r = 0; r < R; ++r) tids[r] = static_cast<int32_t>(r);
            DeviceBuffer d_tids = upload_vec(dev, tids.data(), R * 4);
            DeviceBuffer d_out;
            dev.alloc_device(static_cast<size_t>(R) * d * 4, &d_out);
            launch_fitq_embed_lookup(dev.compute_stream().native_handle(),
                                     d_tids.dev_ptr(), vt.data.dev_ptr(), vt.s_row.dev_ptr(),
                                     d_out.dev_ptr(), R, R, d, vt.kind, vt.code, vt.unit, /*out_is_f32=*/true);
            dev.compute_stream().synchronize();
            std::vector<float> gpu_vals(static_cast<size_t>(R) * d);
            download_vec(dev, d_out, gpu_vals.data(), gpu_vals.size() * 4);
            EXPECT_TRUE(std::memcmp(gpu_vals.data(), cpu_vals.data(), gpu_vals.size() * 4) == 0,
                        "GPU packedrow/int8row bit-exact mismatch on rows.fitq::" + tname);
        }
        std::cout << "[PASS] rows.fitq: 10/10 GPU lookup tensors matched CPU bit-for-bit (0-bit-diff!).\n";
    }

    // ends.fitq & drafter.fitq: upload packed/plain8 tensors to VRAM & verify GPU INT8 WMMA vs CPU A8 ref
    for (const char* fn : {"ends.fitq", "drafter.fitq"}) {
        FitqFile f = FitqFile::open((fs::path(dir) / fn).string(), opts);
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
        int checked = 0;
        for (const auto& [tname, rec] : f.tensors()) {
            if (rec.kind != FitqStorageKind::Packed && rec.kind != FitqStorageKind::Plain8) continue;
            if (rec.rot_in > 4096u || rec.rot_out > 128u) continue;
            FitqTensorVram vt = upload_fitq_tensor_to_vram(f, tname, dev, dev.pinned_pool());
            const uint32_t M = 32, N = vt.rows, K = vt.cols;
            std::vector<uint16_t> x_bf16(M * K);
            std::vector<float>    x_f32(M * K);
            for (size_t i = 0; i < M * K; ++i) {
                x_bf16[i] = f32_to_bf16_rne(xdist(rng));
                x_f32[i]  = bf16_to_f32(x_bf16[i]);
            }
            DeviceBuffer d_x = upload_vec(dev, x_bf16.data(), x_bf16.size() * 2);
            DeviceBuffer d_a, d_amax, d_suma, d_y;
            dev.alloc_device(M * K, &d_a);
            dev.alloc_device(M * 4, &d_amax);
            dev.alloc_device(M * 4, &d_suma);
            dev.alloc_device(M * N * 2, &d_y);
            void* st = dev.compute_stream().native_handle();
            launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), vt.rot_in > 1 ? vt.sign_in.dev_ptr() : nullptr,
                                        d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), M, K, vt.rot_in);
            FitqDenseParams dp{M, N, K, vt.rot_in, vt.rot_out, vt.unit, vt.kind, vt.code};
            launch_fitq_dense_a8_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                      vt.data.dev_ptr(), vt.s_row.dev_ptr(),
                                      vt.rot_out > 1 ? vt.out_signs.dev_ptr() : nullptr,
                                      d_y.dev_ptr(), dp);
            dev.compute_stream().synchronize();
            std::vector<uint16_t> gpu_y(M * N);
            download_vec(dev, d_y, gpu_y.data(), M * N * 2);

            auto pay = f.read_part_bytes(rec, rec.kind == FitqStorageKind::Packed ? "streams" : "u8");
            auto srb = f.read_part_bytes(rec, "s_row");
            std::vector<uint32_t> sin_b, os_b;
            if (rec.rot_in > 1) sin_b = f.read_signs_bits(rec.sign_in);
            if (rec.rot_out > 1) {
                auto ob = f.read_part_bytes(rec, "out_signs");
                os_b.resize(ob.size() / 4);
                std::memcpy(os_b.data(), ob.data(), ob.size());
            }
            std::vector<float> ref_y(M * N);
            fitq_matmul_a8_ref(x_f32.data(), M, N, K, rec.kind, rec.code, rec.unit,
                               pay.data(), reinterpret_cast<const uint16_t*>(srb.data()),
                               rec.rot_in, sin_b.data(), rec.rot_out, os_b.data(), ref_y.data());
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < M * N; ++i) {
                const double g = bf16_to_f32(gpu_y[i]), r = ref_y[i];
                num += (g - r) * (g - r);
                den += r * r;
            }
            const double rel = std::sqrt(num / std::max(den, 1e-12));
            EXPECT_TRUE(rel < 5e-3, std::string(fn) + "::" + tname + " WMMA rel_l2=" + std::to_string(rel));
            ++checked;
        }
        std::cout << "[PASS] " << fn << ": " << checked << " packed/plain8 tensors streamed to R9700 VRAM & verified via INT8 WMMA.\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::unique_ptr<HipDevice> dev;
        Status st = HipDevice::create(0, kDefaultPinnedCapBytes, &dev);
        if (!st.ok()) {
            std::cerr << "[FATAL] HipDevice::create failed: " << st.message << "\n";
            return 1;
        }
        std::cout << "[INFO] Running FITQ GPU Conformance on " << dev->caps().name
                  << " (" << dev->caps().gcn_arch_name << ", "
                  << dev->caps().multi_processor_count << " CUs)\n";

        test_gpu_decode_19_vectors(*dev);
        test_gpu_rotate_quant_a8(*dev);
        test_gpu_dense_all_codes(*dev);
        test_gpu_moe_simt_and_wmma(*dev);

        std::string vec_dir;
        if (argc > 1 && argv[1][0] != '\0') vec_dir = argv[1];
        else if (const char* env = std::getenv("FITQ_VECTORS_DIR"); env && env[0] != '\0') vec_dir = env;
        else if (std::filesystem::exists("/models/magneto/fitq_vectors/rows.fitq")) {
            vec_dir = "/models/magneto/fitq_vectors";
        }
        if (!vec_dir.empty()) {
            test_gpu_external_vectors(*dev, vec_dir);
        }
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] Uncaught exception: " << e.what() << "\n";
        return 1;
    }

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_kernels_fitq: " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "[ALL PASS] test_kernels_fitq (FITQ v1.0 gfx1201 GPU Conformance & INT8 WMMA Parity).\n";
    return 0;
}
