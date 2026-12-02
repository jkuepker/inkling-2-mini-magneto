// src/server/metrics.cpp — Prometheus `/metrics` serializer (`localeval`-compliant)
//
// Emits vLLM-compatible gauges & counters read by `localeval` (`client.py`, `protocol.py`, `agent.py`):
//   - Always: `vllm:num_requests_running`, `vllm:num_requests_waiting`,
//             `vllm:prompt_tokens_total`, `vllm:generation_tokens_total`,
//             `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total`.
//   - ONLY when `snap.spec_enabled == true` (CRITICAL: omitted when false so `localeval`
//     `ENGINES["vllm"]` `absent_is_off: True` classifies plain lane and grants `lane-counters`!):
//             `vllm:spec_decode_num_draft_tokens_total`,
//             `vllm:spec_decode_num_accepted_tokens_total`,
//             `vllm:spec_decode_num_drafts_total`.
//   - Always: `magneto_*` internal telemetry (never collides with `localeval` ENGINES prefixes).

#include "dp_router_engine.hpp"
#include "server_internal.hpp"

#include <fmt/format.h>

#include <atomic>
#include <cmath>
#include <iterator>
#include <string>

namespace magneto::server {
namespace {

std::atomic<uint32_t> g_prometheus_dp_size{1u};

double safe_finite(double v) noexcept {
    return std::isfinite(v) ? v : 0.0;
}

void append_u64_metric(std::string* out,
                       const char* name,
                       const char* type,
                       const char* help,
                       uint64_t value) {
    fmt::format_to(std::back_inserter(*out),
                   "# HELP {} {}\n"
                   "# TYPE {} {}\n"
                   "{} {}\n",
                   name, help, name, type, name, value);
}

void append_f64_metric(std::string* out,
                       const char* name,
                       const char* type,
                       const char* help,
                       double value) {
    fmt::format_to(std::back_inserter(*out),
                   "# HELP {} {}\n"
                   "# TYPE {} {}\n"
                   "{} {:.6f}\n",
                   name, help, name, type, name, safe_finite(value));
}

} // namespace

std::string format_prometheus_metrics(const PrometheusSnapshot& snap) {
    std::string out;
    out.reserve(3072);

    // Always-present vLLM-compatible gauges & counters.
    append_u64_metric(&out, "vllm:num_requests_running", "gauge",
                      "Number of requests currently running on GPU.",
                      snap.requests_running);
    append_u64_metric(&out, "vllm:num_requests_waiting", "gauge",
                      "Number of requests waiting to be processed.",
                      snap.requests_waiting);
    append_u64_metric(&out, "vllm:prompt_tokens_total", "counter",
                      "Number of prefill tokens processed.",
                      snap.prompt_tokens_total);
    append_u64_metric(&out, "vllm:generation_tokens_total", "counter",
                      "Number of generation tokens processed.",
                      snap.generation_tokens_total);
    append_u64_metric(&out, "vllm:prefix_cache_hits_total", "counter",
                      "Prefix cache hits, in terms of number of cached tokens.",
                      snap.prefix_cache_hits_total);
    append_u64_metric(&out, "vllm:prefix_cache_queries_total", "counter",
                      "Prefix cache queries, in terms of number of queried tokens.",
                      snap.prefix_cache_queries_tot);

    // Conditional speculative decoding counters: emitted ONLY when spec_enabled == true!
    if (snap.spec_enabled) {
        append_u64_metric(&out, "vllm:spec_decode_num_draft_tokens_total", "counter",
                          "Number of speculative draft tokens proposed.",
                          snap.spec_draft_tokens_total);
        append_u64_metric(&out, "vllm:spec_decode_num_accepted_tokens_total", "counter",
                          "Number of speculative draft tokens accepted.",
                          snap.spec_accepted_total);
        append_u64_metric(&out, "vllm:spec_decode_num_drafts_total", "counter",
                          "Number of speculative verification passes executed.",
                          snap.spec_drafts_total);
    }

    // Magneto-specific internal telemetry (`magneto_*` prefix — matches include/magneto/engine.hpp).
    append_u64_metric(&out, "magneto_suffix_draft_tokens_total", "counter",
                      "Stage-0 Suffix Automaton proposed tokens.",
                      snap.suffix_draft_tokens_tot);
    append_u64_metric(&out, "magneto_suffix_accepted_tokens_total", "counter",
                      "Stage-0 Suffix Automaton accepted tokens.",
                      snap.suffix_accepted_tot);
    append_u64_metric(&out, "magneto_ssd_cache_hits_total", "counter",
                      "Number of NVMe SSD prefix cache hits.",
                      snap.ssd_cache_hits_total);
    append_u64_metric(&out, "magneto_ssd_cache_read_bytes_total", "counter",
                      "Total bytes read from NVMe SSD prefix cache.",
                      snap.ssd_cache_read_bytes_tot);
    append_f64_metric(&out, "magneto_ssd_cache_read_seconds_total", "counter",
                      "Cumulative seconds spent reading from NVMe SSD prefix cache.",
                      snap.ssd_cache_read_secs_tot);
    append_u64_metric(&out, "magneto_kv_pages_used", "gauge",
                      "Currently allocated paged full-attention KV pages.",
                      snap.kv_pages_used);
    append_u64_metric(&out, "magneto_kv_pages_total", "gauge",
                      "Total paged full-attention KV pages in pool.",
                      snap.kv_pages_total);
    append_u64_metric(&out, "magneto_vram_used_bytes", "gauge",
                      "Discrete GPU VRAM currently allocated in bytes.",
                      snap.vram_used_bytes);
    append_u64_metric(&out, "magneto_vram_total_bytes", "gauge",
                      "Total discrete GPU VRAM capacity in bytes.",
                      snap.vram_total_bytes);
    append_u64_metric(&out, "magneto_hip_graph_hits_total", "counter",
                      "Total HIP Graph replay cache hits.",
                      snap.hip_graph_hits_total);
    append_u64_metric(&out, "magneto_hip_graph_misses_total", "counter",
                      "Total HIP Graph capture/replay misses.",
                      snap.hip_graph_misses_total);
    append_f64_metric(&out, "magneto_gpu_step_seconds_sum", "counter",
                      "Cumulative GPU execution step seconds.",
                      snap.gpu_step_seconds_sum);
    append_u64_metric(&out, "magneto_gpu_step_seconds_count", "counter",
                      "Total GPU execution steps completed.",
                      snap.gpu_step_count);
    append_u64_metric(&out, "magneto_dp_size", "gauge",
                      "Number of data-parallel engine replicas.",
                      static_cast<uint64_t>(g_prometheus_dp_size.load(std::memory_order_relaxed)));

    return out;
}

void set_prometheus_dp_size(uint32_t dp_size) noexcept {
    g_prometheus_dp_size.store(dp_size > 0u ? dp_size : 1u, std::memory_order_relaxed);
}

uint32_t get_prometheus_dp_size() noexcept {
    return g_prometheus_dp_size.load(std::memory_order_relaxed);
}

} // namespace magneto::server
