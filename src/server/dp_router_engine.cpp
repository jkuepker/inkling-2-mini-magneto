// src/server/dp_router_engine.cpp — Multi-Card Data-Parallel (`DP=N`) Engine Router
//
// Pure C++20 implementation — zero `<hip/hip_runtime.h>`, zero UMA assumptions.

#include "dp_router_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace magneto {

struct DpRouterEngine::InFlightEntry {
    size_t                             replica_idx = 0;
    uint64_t                           request_id  = 0;
    std::shared_ptr<std::atomic<bool>> cancel_flag;
    std::atomic<bool>                  released{false};

    InFlightEntry(size_t idx, uint64_t rid, std::shared_ptr<std::atomic<bool>> cflag)
        : replica_idx(idx), request_id(rid), cancel_flag(std::move(cflag)) {}
};

struct DpRouterEngine::SharedRouterState {
    struct alignas(64) ReplicaCounters {
        std::atomic<uint32_t> active_requests{0};
        std::atomic<uint64_t> routed_total{0};
    };

    size_t                                                       num_replicas = 0;
    std::unique_ptr<ReplicaCounters[]>                           counters;
    mutable std::mutex                                           route_mu;
    std::unordered_map<uint64_t, std::shared_ptr<InFlightEntry>> active_routes;

    explicit SharedRouterState(size_t n)
        : num_replicas(n),
          counters(n > 0 ? std::make_unique<ReplicaCounters[]>(n) : nullptr) {}

    static void release(const std::shared_ptr<SharedRouterState>& router,
                        const std::shared_ptr<InFlightEntry>& entry) noexcept {
        if (!router || !entry) return;
        if (entry->released.exchange(true, std::memory_order_acq_rel)) {
            return;
        }
        if (entry->replica_idx < router->num_replicas) {
            router->counters[entry->replica_idx].active_requests.fetch_sub(
                1u, std::memory_order_acq_rel);
        }
        std::lock_guard<std::mutex> lk(router->route_mu);
        auto it = router->active_routes.find(entry->request_id);
        if (it != router->active_routes.end() && it->second == entry) {
            router->active_routes.erase(it);
        }
    }

    struct CallbackReleaseGuard {
        std::shared_ptr<SharedRouterState> router;
        std::shared_ptr<InFlightEntry>     entry;

        CallbackReleaseGuard(std::shared_ptr<SharedRouterState> r,
                             std::shared_ptr<InFlightEntry> e)
            : router(std::move(r)), entry(std::move(e)) {}

        ~CallbackReleaseGuard() {
            SharedRouterState::release(router, entry);
        }
    };
};

namespace {

struct ActiveCounterScopeGuard {
    std::atomic<uint32_t>* counter = nullptr;
    ~ActiveCounterScopeGuard() {
        if (counter) {
            counter->fetch_sub(1u, std::memory_order_acq_rel);
        }
    }
};

double safe_finite_add(double acc, double val) noexcept {
    return std::isfinite(val) ? (acc + val) : acc;
}

} // namespace

// ============================================================================
// Construction, Destruction & Parallel Multi-Card Factory
// ============================================================================

DpRouterEngine::DpRouterEngine(std::vector<std::unique_ptr<Engine>> replicas,
                               std::vector<int32_t> device_ids,
                               uint32_t max_prefix_skew)
    : replicas_(std::move(replicas)),
      device_ids_(std::move(device_ids)),
      max_prefix_skew_(max_prefix_skew),
      state_(std::make_shared<SharedRouterState>(replicas_.size())) {
    if (device_ids_.size() != replicas_.size()) {
        device_ids_.clear();
        device_ids_.reserve(replicas_.size());
        for (size_t i = 0; i < replicas_.size(); ++i) {
            if (replicas_[i]) {
                device_ids_.push_back(replicas_[i]->server_info().device_id);
            } else {
                device_ids_.push_back(static_cast<int32_t>(i));
            }
        }
    }
    prev_dp_size_ = server::get_prometheus_dp_size();
    server::set_prometheus_dp_size(static_cast<uint32_t>(std::max<size_t>(1u, replicas_.size())));
}

DpRouterEngine::~DpRouterEngine() {
    stop();
    server::set_prometheus_dp_size(prev_dp_size_);
}

Status DpRouterEngine::create_from_replicas(std::vector<std::unique_ptr<Engine>> replicas,
                                            std::unique_ptr<DpRouterEngine>* out,
                                            std::vector<int32_t> device_ids,
                                            uint32_t max_prefix_skew) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create_from_replicas: null out pointer");
    }
    out->reset();
    if (replicas.empty()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create_from_replicas: replicas must not be empty");
    }
    for (size_t i = 0; i < replicas.size(); ++i) {
        if (!replicas[i]) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "DpRouterEngine::create_from_replicas: replica " +
                                   std::to_string(i) + " is null");
        }
    }
    *out = std::make_unique<DpRouterEngine>(
        std::move(replicas), std::move(device_ids), max_prefix_skew);
    return Status::Ok();
}

Status DpRouterEngine::create_with_factory(const EngineConfig& base_cfg,
                                           const std::vector<int32_t>& device_ids,
                                           ReplicaFactory factory,
                                           std::unique_ptr<DpRouterEngine>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create: null out pointer");
    }
    out->reset();
    if (!factory) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create: null replica factory");
    }
    if (device_ids.empty()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create: device_ids must not be empty");
    }

    std::unordered_set<int32_t> seen_devices;
    seen_devices.reserve(device_ids.size());
    for (int32_t dev_id : device_ids) {
        if (dev_id < 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "DpRouterEngine::create: negative device_id " +
                                   std::to_string(dev_id));
        }
        if (!seen_devices.insert(dev_id).second) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "DpRouterEngine::create: duplicate device_id " +
                                   std::to_string(dev_id));
        }
    }

    const size_t n = device_ids.size();
    std::vector<std::unique_ptr<Engine>> replicas(n);
    std::vector<Status> statuses(n, Status::Ok());
    std::vector<std::thread> init_threads;
    init_threads.reserve(n);

    // Initialize every GPU replica in parallel on its own thread (each binds its own hipSetDevice).
    for (size_t i = 0; i < n; ++i) {
        init_threads.emplace_back([&, i]() {
            EngineConfig cfg_i = base_cfg;
            cfg_i.device_id = device_ids[i];
            if (n > 1u) {
                // Keep process-wide pinned staging and host RAM/SSD caches bounded across N cards.
                if (cfg_i.pinned_staging_mb > 0u) {
                    cfg_i.pinned_staging_mb = std::max<uint32_t>(
                        64u, cfg_i.pinned_staging_mb / static_cast<uint32_t>(n));
                }
                if (cfg_i.ram_cache_max_bytes > 0u) {
                    cfg_i.ram_cache_max_bytes = std::max<uint64_t>(
                        256ULL << 20, cfg_i.ram_cache_max_bytes / static_cast<uint64_t>(n));
                }
                if (!cfg_i.ssd_cache_dir.empty()) {
                    cfg_i.ssd_cache_dir =
                        (std::filesystem::path(cfg_i.ssd_cache_dir) /
                         ("dp" + std::to_string(i)))
                            .string();
                    cfg_i.ssd_cache_max_bytes =
                        cfg_i.ssd_cache_max_bytes / static_cast<uint64_t>(n);
                }
            }
            statuses[i] = factory(cfg_i, &replicas[i]);
        });
    }

    for (auto& th : init_threads) {
        if (th.joinable()) {
            th.join();
        }
    }

    for (size_t i = 0; i < n; ++i) {
        if (!statuses[i].ok() || !replicas[i]) {
            const Status err = !statuses[i].ok()
                                   ? Status::Err(statuses[i].code,
                                                 "DP replica " + std::to_string(i) + " (device " +
                                                     std::to_string(device_ids[i]) + "): " +
                                                     statuses[i].message)
                                   : Status::Err(ErrorCode::HipError,
                                                 "DP replica " + std::to_string(i) + " (device " +
                                                     std::to_string(device_ids[i]) +
                                                     "): factory returned null engine");
            // Destroy all successfully initialized replicas cleanly before returning error.
            replicas.clear();
            return err;
        }
    }

    *out = std::make_unique<DpRouterEngine>(std::move(replicas), device_ids);
    return Status::Ok();
}

Status DpRouterEngine::create(const EngineConfig& base_cfg,
                              const std::vector<int32_t>& device_ids,
                              std::unique_ptr<DpRouterEngine>* out) {
    return create_with_factory(
        base_cfg,
        device_ids,
        [](const EngineConfig& cfg, std::unique_ptr<Engine>* eng_out) -> Status {
            return Engine::create(cfg, eng_out);
        },
        out);
}

Status DpRouterEngine::create(const EngineConfig& base_cfg,
                              const std::vector<int32_t>& device_ids,
                              std::unique_ptr<Engine>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create: null out pointer");
    }
    out->reset();
    std::unique_ptr<DpRouterEngine> dp;
    Status st = create(base_cfg, device_ids, &dp);
    if (!st.ok()) {
        return st;
    }
    *out = std::move(dp);
    return Status::Ok();
}

Status create_dp_engine(const EngineConfig& base_cfg,
                        const std::vector<int32_t>& device_ids,
                        std::unique_ptr<Engine>* out) {
    return DpRouterEngine::create(base_cfg, device_ids, out);
}

// ============================================================================
// Prefix Hashing & Replica Selection
// ============================================================================

uint64_t DpRouterEngine::hash_prompt_prefix(const std::vector<int32_t>& prompt_tokens,
                                            size_t max_prefix_tokens) noexcept {
    constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime       = 1099511628211ULL;

    uint64_t h = kFnvOffsetBasis;
    const size_t count = std::min(prompt_tokens.size(), max_prefix_tokens);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t tok = static_cast<uint32_t>(prompt_tokens[i]);
        h ^= static_cast<uint64_t>(tok & 0xFFu);
        h *= kFnvPrime;
        h ^= static_cast<uint64_t>((tok >> 8u) & 0xFFu);
        h *= kFnvPrime;
        h ^= static_cast<uint64_t>((tok >> 16u) & 0xFFu);
        h *= kFnvPrime;
        h ^= static_cast<uint64_t>((tok >> 24u) & 0xFFu);
        h *= kFnvPrime;
    }

    // SplitMix64 finalizer for uniform low-bit distribution across small DP sizes (e.g. N=2).
    h ^= (h >> 30u);
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 27u);
    h *= 0x94D049BB133111EBULL;
    h ^= (h >> 31u);
    return h;
}

size_t DpRouterEngine::select_least_loaded_locked(size_t tie_start_idx) const noexcept {
    const size_t n = state_->num_replicas;
    if (n <= 1u) return 0u;

    const size_t start = tie_start_idx % n;
    size_t best_idx = start;
    uint32_t min_active = state_->counters[start].active_requests.load(std::memory_order_acquire);

    for (size_t step = 1u; step < n; ++step) {
        const size_t idx = (start + step) % n;
        const uint32_t act = state_->counters[idx].active_requests.load(std::memory_order_acquire);
        if (act < min_active) {
            min_active = act;
            best_idx = idx;
        }
    }
    return best_idx;
}

size_t DpRouterEngine::select_replica_locked(size_t preferred_idx) const noexcept {
    const size_t n = state_->num_replicas;
    if (n <= 1u) return 0u;

    const size_t pref = preferred_idx % n;
    const size_t least_idx = select_least_loaded_locked(pref);
    const uint32_t min_active =
        state_->counters[least_idx].active_requests.load(std::memory_order_acquire);
    const uint32_t pref_active =
        state_->counters[pref].active_requests.load(std::memory_order_acquire);

    // Keep post-dispatch skew <= (1 + max_prefix_skew_). With default max_prefix_skew_ == 0,
    // `pref_active <= min_active` preserves 100% prefix stickiness on sequential / balanced traffic
    // while strictly guaranteeing exact `2+2` (c=4) and `8+8` (c=16) splits even on shared prefixes.
    if (pref_active <= min_active + max_prefix_skew_) {
        return pref;
    }
    return least_idx;
}

// ============================================================================
// Engine Lifecycle & Request Routing
// ============================================================================

Status DpRouterEngine::start() {
    if (replicas_.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "DpRouterEngine::start: no replicas");
    }
    stopped_.store(false, std::memory_order_release);

    for (size_t i = 0; i < replicas_.size(); ++i) {
        if (!replicas_[i]) {
            for (size_t j = 0; j < i; ++j) {
                replicas_[j]->stop();
            }
            stopped_.store(true, std::memory_order_release);
            return Status::Err(ErrorCode::InvalidArgument,
                               "DpRouterEngine::start: replica " + std::to_string(i) + " is null");
        }
        Status st = replicas_[i]->start();
        if (!st.ok()) {
            for (size_t j = 0; j < i; ++j) {
                replicas_[j]->stop();
            }
            stopped_.store(true, std::memory_order_release);
            return Status::Err(st.code,
                               "DpRouterEngine::start: replica " + std::to_string(i) + ": " +
                                   st.message);
        }
    }
    return Status::Ok();
}

void DpRouterEngine::stop() {
    if (stopped_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    const size_t n = replicas_.size();
    if (n == 0u) return;

    if (n == 1u) {
        if (replicas_[0]) replicas_[0]->stop();
        return;
    }

    // Stop all replicas in parallel (replica 0 on caller thread, replicas 1..N-1 on worker threads).
    std::vector<std::thread> stop_threads;
    stop_threads.reserve(n - 1u);
    for (size_t i = 1u; i < n; ++i) {
        stop_threads.emplace_back([this, i]() {
            if (replicas_[i]) {
                replicas_[i]->stop();
            }
        });
    }
    if (replicas_[0]) {
        replicas_[0]->stop();
    }
    for (auto& th : stop_threads) {
        if (th.joinable()) {
            th.join();
        }
    }
}

bool DpRouterEngine::is_ready() const noexcept {
    if (replicas_.empty()) return false;
    for (const auto& r : replicas_) {
        if (!r || !r->is_ready()) {
            return false;
        }
    }
    return true;
}

Status DpRouterEngine::submit(GenerationRequest req, TokenCallback on_event) {
    if (replicas_.empty()) {
        return Status::Err(ErrorCode::Busy, "DpRouterEngine has no replicas");
    }
    if (!is_ready()) {
        return Status::Err(ErrorCode::Busy, "DpRouterEngine not ready");
    }

    if (req.request_id == 0u) {
        req.request_id = next_internal_req_id_.fetch_add(1u, std::memory_order_relaxed);
    }
    if (!req.cancel_flag) {
        req.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    }

    const uint64_t prefix_hash = hash_prompt_prefix(req.prompt_tokens, kDefaultPrefixTokens);
    const size_t preferred =
        static_cast<size_t>(prefix_hash % static_cast<uint64_t>(replicas_.size()));

    size_t chosen = 0u;
    std::shared_ptr<InFlightEntry> entry;
    {
        std::lock_guard<std::mutex> lk(state_->route_mu);
        chosen = select_replica_locked(preferred);
        state_->counters[chosen].active_requests.fetch_add(1u, std::memory_order_acq_rel);
        state_->counters[chosen].routed_total.fetch_add(1u, std::memory_order_relaxed);
        entry = std::make_shared<InFlightEntry>(chosen, req.request_id, req.cancel_flag);
        state_->active_routes[req.request_id] = entry;
    }

    auto guard = std::make_shared<SharedRouterState::CallbackReleaseGuard>(state_, entry);
    TokenCallback wrapped_cb = [guard = std::move(guard),
                                cb = std::move(on_event)](const TokenStreamEvent& ev) {
        if (ev.finish_reason != FinishReason::None) {
            SharedRouterState::release(guard->router, guard->entry);
        }
        if (cb) {
            cb(ev);
        }
    };

    Status st = replicas_[chosen]->submit(std::move(req), std::move(wrapped_cb));
    if (!st.ok()) {
        SharedRouterState::release(state_, entry);
    }
    return st;
}

bool DpRouterEngine::cancel(uint64_t request_id) {
    if (!state_) return false;
    std::shared_ptr<InFlightEntry> entry;
    {
        std::lock_guard<std::mutex> lk(state_->route_mu);
        auto it = state_->active_routes.find(request_id);
        if (it == state_->active_routes.end()) {
            return false;
        }
        entry = it->second;
        state_->active_routes.erase(it);
    }
    if (entry->cancel_flag) {
        entry->cancel_flag->store(true, std::memory_order_release);
    }
    SharedRouterState::release(state_, entry);
    return true;
}

std::optional<size_t> DpRouterEngine::replica_for_request(uint64_t request_id) const {
    if (!state_) return std::nullopt;
    std::lock_guard<std::mutex> lk(state_->route_mu);
    auto it = state_->active_routes.find(request_id);
    if (it == state_->active_routes.end() || !it->second) {
        return std::nullopt;
    }
    return it->second->replica_idx;
}

Status DpRouterEngine::eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                            uint32_t top_k,
                                            PromptLogprobsResult* out) {
    if (replicas_.empty()) {
        return Status::Err(ErrorCode::Busy, "DpRouterEngine has no replicas");
    }
    if (!is_ready()) {
        return Status::Err(ErrorCode::Busy, "DpRouterEngine not ready");
    }

    size_t chosen = 0u;
    {
        std::lock_guard<std::mutex> lk(state_->route_mu);
        const size_t tie_start = static_cast<size_t>(
            plp_tie_cursor_.fetch_add(1u, std::memory_order_relaxed) % replicas_.size());
        chosen = select_least_loaded_locked(tie_start);
        state_->counters[chosen].active_requests.fetch_add(1u, std::memory_order_acq_rel);
    }

    ActiveCounterScopeGuard guard{&state_->counters[chosen].active_requests};
    return replicas_[chosen]->eval_prompt_logprobs(prompt_tokens, top_k, out);
}

Status DpRouterEngine::set_runtime_ab_flags(bool spec_enabled,
                                            bool head_screen_enabled,
                                            float cut_override) {
    Status first_err = Status::Ok();
    for (auto& r : replicas_) {
        if (!r) continue;
        Status st = r->set_runtime_ab_flags(spec_enabled, head_screen_enabled, cut_override);
        if (!st.ok() && first_err.ok()) {
            first_err = std::move(st);
        }
    }
    return first_err;
}

// ============================================================================
// Aggregated Observability
// ============================================================================

PrometheusSnapshot DpRouterEngine::metrics_snapshot() const {
    PrometheusSnapshot agg{};
    for (const auto& r : replicas_) {
        if (!r) continue;
        const PrometheusSnapshot s = r->metrics_snapshot();
        agg.requests_running         += s.requests_running;
        agg.requests_waiting         += s.requests_waiting;
        agg.prompt_tokens_total      += s.prompt_tokens_total;
        agg.generation_tokens_total  += s.generation_tokens_total;
        agg.prefix_cache_hits_total  += s.prefix_cache_hits_total;
        agg.prefix_cache_queries_tot += s.prefix_cache_queries_tot;

        agg.spec_enabled             = agg.spec_enabled || s.spec_enabled;
        agg.spec_draft_tokens_total  += s.spec_draft_tokens_total;
        agg.spec_accepted_total      += s.spec_accepted_total;
        agg.spec_drafts_total        += s.spec_drafts_total;

        agg.suffix_draft_tokens_tot  += s.suffix_draft_tokens_tot;
        agg.suffix_accepted_tot      += s.suffix_accepted_tot;
        agg.ssd_cache_hits_total     += s.ssd_cache_hits_total;
        agg.ssd_cache_read_bytes_tot += s.ssd_cache_read_bytes_tot;
        agg.ssd_cache_read_secs_tot   = safe_finite_add(agg.ssd_cache_read_secs_tot, s.ssd_cache_read_secs_tot);
        agg.kv_pages_used            += s.kv_pages_used;
        agg.kv_pages_total           += s.kv_pages_total;
        agg.vram_used_bytes          += s.vram_used_bytes;
        agg.vram_total_bytes         += s.vram_total_bytes;
        agg.hip_graph_hits_total     += s.hip_graph_hits_total;
        agg.hip_graph_misses_total   += s.hip_graph_misses_total;
        agg.gpu_step_seconds_sum      = safe_finite_add(agg.gpu_step_seconds_sum, s.gpu_step_seconds_sum);
        agg.gpu_step_count           += s.gpu_step_count;
    }
    return agg;
}

std::vector<SlotStatus> DpRouterEngine::slots_status() const {
    std::vector<SlotStatus> out;
    for (size_t r_idx = 0; r_idx < replicas_.size(); ++r_idx) {
        if (!replicas_[r_idx]) continue;
        std::vector<SlotStatus> rs = replicas_[r_idx]->slots_status();
        out.reserve(out.size() + rs.size());
        const uint32_t offset = static_cast<uint32_t>(r_idx) * kSlotReplicaStride;
        for (auto& s : rs) {
            s.id = offset + s.id;
            out.push_back(s);
        }
    }
    return out;
}

ServerInfo DpRouterEngine::server_info() const {
    if (replicas_.empty() || !replicas_[0]) {
        return {};
    }
    ServerInfo info = replicas_[0]->server_info();
    uint32_t total_max_seqs = info.max_num_seqs;
    uint32_t min_model_len = info.max_model_len;
    bool all_hip_graphs = info.hip_graphs_enabled;
    bool any_ssd_cache = info.ssd_cache_on;

    for (size_t i = 1u; i < replicas_.size(); ++i) {
        if (!replicas_[i]) continue;
        const ServerInfo ri = replicas_[i]->server_info();
        total_max_seqs += ri.max_num_seqs;
        if (ri.max_model_len > 0u) {
            min_model_len = (min_model_len == 0u) ? ri.max_model_len
                                                  : std::min(min_model_len, ri.max_model_len);
        }
        all_hip_graphs = all_hip_graphs && ri.hip_graphs_enabled;
        any_ssd_cache  = any_ssd_cache || ri.ssd_cache_on;
    }

    info.max_num_seqs       = total_max_seqs;
    info.max_model_len      = min_model_len;
    info.hip_graphs_enabled = all_hip_graphs;
    info.ssd_cache_on       = any_ssd_cache;
    return info;
}

DpHealthSnapshot DpRouterEngine::health() const {
    DpHealthSnapshot h{};
    h.ready   = is_ready();
    h.dp_size = replicas_.size();
    const PrometheusSnapshot snap = metrics_snapshot();
    h.vram_used_bytes  = snap.vram_used_bytes;
    h.vram_total_bytes = snap.vram_total_bytes;
    h.active_requests  = std::max<uint64_t>(total_active_requests(), snap.requests_running);
    h.waiting_requests = snap.requests_waiting;
    return h;
}

uint32_t DpRouterEngine::max_model_len() const {
    return server_info().max_model_len;
}

size_t DpRouterEngine::dp_size() const noexcept {
    return replicas_.size();
}

const std::vector<int32_t>& DpRouterEngine::device_ids() const noexcept {
    return device_ids_;
}

uint32_t DpRouterEngine::active_requests(size_t replica_idx) const noexcept {
    if (!state_ || replica_idx >= state_->num_replicas) {
        return 0u;
    }
    return state_->counters[replica_idx].active_requests.load(std::memory_order_acquire);
}

uint64_t DpRouterEngine::total_active_requests() const noexcept {
    if (!state_) return 0u;
    uint64_t sum = 0u;
    for (size_t i = 0; i < state_->num_replicas; ++i) {
        sum += state_->counters[i].active_requests.load(std::memory_order_acquire);
    }
    return sum;
}

uint64_t DpRouterEngine::routed_count(size_t replica_idx) const noexcept {
    if (!state_ || replica_idx >= state_->num_replicas) {
        return 0u;
    }
    return state_->counters[replica_idx].routed_total.load(std::memory_order_acquire);
}

ServerInfo DpRouterEngine::replica_server_info(size_t replica_idx) const {
    if (replica_idx >= replicas_.size() || !replicas_[replica_idx]) {
        return {};
    }
    return replicas_[replica_idx]->server_info();
}

PrometheusSnapshot DpRouterEngine::replica_metrics_snapshot(size_t replica_idx) const {
    if (replica_idx >= replicas_.size() || !replicas_[replica_idx]) {
        return {};
    }
    return replicas_[replica_idx]->metrics_snapshot();
}

} // namespace magneto
