// src/q4lite/q4_elastic.cu - see q4_elastic.hpp.
#include "q4_elastic.hpp"
#include "q4_bw.hpp"
#include "q4_halo.hpp"
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
#include "strata/opt/elastic_placement.hpp"
#include "strata/opt/execution_policy.hpp"
#include "strata/opt/async_transfer_dag.hpp"
#include "strata/opt/unified_memory_arbiter.hpp"
#include "q4_moe.hpp"
#include "q4_moe_cpu.hpp"
#include "q4_moe_cpu_rdna23.hpp"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include "strata/opt/hardware_cost_model.hpp"
#include "strata/opt/prefetch_controller.hpp"
#include "strata/opt/ssd_prefetch_gate.hpp"
#include <fstream>
#endif

#include "strata/core/vmm.hpp"
#include "strata/platform/direct_file.hpp"
#include "strata/q4lite/q4_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <unordered_map>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <map>
#include <numeric>

namespace strata::q4lite {

__global__ void count_route_kernel(const int* ridx, int n_pairs, int base, int n_exp, float* cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    const int e = ridx[i];
    if (e >= 0 && e < n_exp) atomicAdd(cnt + base + e, 1.0f);
}

void elastic_count_route(const int* ridx, int n_pairs, int il, int n_exp, float* d_cnt, cudaStream_t s) {
    count_route_kernel<<<(n_pairs + 127) / 128, 128, 0, s>>>(ridx, n_pairs, il * n_exp, n_exp, d_cnt);
}

namespace {
std::string cu_msg(cudaError_t e, const char* what) { return std::string(what) + ": " + cudaGetErrorString(e); }
constexpr size_t kStage = 64ull << 20;
}  // namespace

namespace {
constexpr float kDecayShort = 0.97857206f;      // 2^(-1/32) per token
constexpr float kDecayLong = 0.99996534f;       // 2^(-1/20000) per token
constexpr uint32_t kUsageMagic = 0x53553451u;   // "Q4US"

// the profile: magic, version 1, n, total expert bytes, tokens behind it, then n floats (the long-term decayed picks)
bool usage_load(const std::string& path, size_t n, uint64_t total, std::vector<float>& lt, float& tokens) {
    if (path.empty()) return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t hdr[3];
    uint64_t tb = 0;
    float tk = 0;
    bool ok = std::fread(hdr, sizeof hdr, 1, f) == 1 && hdr[0] == kUsageMagic && hdr[1] == 1 && hdr[2] == n && std::fread(&tb, 8, 1, f) == 1 && tb == total && std::fread(&tk, 4, 1, f) == 1;
    if (ok) {
        lt.resize(n);
        ok = std::fread(lt.data(), 4, n, f) == n;
    }
    std::fclose(f);
    if (ok) tokens = tk;
    return ok;
}

bool usage_save(const std::string& path, const std::vector<float>& lt, uint64_t total, float tokens) {
    if (path.empty()) return false;
    const size_t slash = path.find_last_of("/\\");
    if (slash != std::string::npos) {
        std::error_code ec;
        std::filesystem::create_directories(path.substr(0, slash), ec);
    }
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const uint32_t hdr[3] = {kUsageMagic, 1u, static_cast<uint32_t>(lt.size())};
    bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(&total, 8, 1, f) == 1 && std::fwrite(&tokens, 4, 1, f) == 1 && std::fwrite(lt.data(), 4, lt.size(), f) == lt.size();
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) { std::remove(tmp.c_str()); return false; }
    std::remove(path.c_str());
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}
}  // namespace

struct ElasticExperts::Impl {
    GpuModel* m = nullptr;
    core::VmmRange range;
    uint8_t* arena = nullptr;                  // pinned copy of the pool bytes [arena_lo, arena_hi): behind the card prefix (and the bytes of experts that left the card)
    uint8_t* arena_dev = nullptr;              // STRATA_HALO_Q4: zero-copy coherent GTT device pointer for `arena` (nullptr -> use `arena`)
    bool halo_uma = false;                     // STRATA_HALO_Q4: coherent GTT overflow slabs + swaps_per_round = 0
    uint64_t arena_lo = 0, arena_hi = 0;
    uint8_t* ap(uint64_t o) const { return arena + (o - arena_lo); }
    // Blackwell B7 fix: incremental host-pinned complement slabs (avoids 23.3 GiB all-at-once cudaMallocHost on take())
    struct EvictSeg { uint64_t lo = 0, hi = 0; uint8_t* ptr = nullptr; };
    std::vector<EvictSeg> evict_segs;
    uint8_t* evict_ptr_for(uint64_t o, uint64_t e) const {
        for (const auto& sg : evict_segs) if (o >= sg.lo && e <= sg.hi) return sg.ptr + (o - sg.lo);
        return nullptr;
    }
    const uint8_t* ap_dev(uint64_t o) const { return (arena_dev ? arena_dev : arena) + (o - arena_lo); }
    const uint8_t** d_tab = nullptr;           // device table [layer * n_exp + expert] -> slab address (model.d_slab_ptrs)
    const uint8_t** h_tab = nullptr;           // its pinned host mirror
    // ---- the SSD tier: experts beyond the RAM budget stay in the file; a pinned ring holds the ones the current layers selected
    std::vector<uint8_t> is_ssd;
    int n_ssd = 0, n_exp = 0;
    std::vector<uint64_t> file_off;            // per key: offset in Section 4 of the file
    uint64_t file_base = 0;
    platform::DirectFile df;
    uint32_t align = 4096;
    uint8_t* ring = nullptr;
    size_t stride = 0;
    int slots = 0, hand = 0;
    std::vector<int32_t> slot_owner, slot_of;
    std::vector<uint64_t> slot_stamp;
    uint64_t tick = 0;
    int* ridx_host = nullptr;
    size_t ridx_cap = 0;
    uint64_t st_reads = 0, st_bytes = 0, st_hits = 0, st_calls = 0;
    double st_wait_s = 0;
    std::vector<uint64_t> off, end;            // per expert key: byte offset in the pool, offset + slab bytes
    std::vector<uint64_t> starts;              // the slab offsets, ascending (pool order)
    // the start of the slab that contains byte pos (pos itself when it is a slab boundary): a chunk boundary can cut a slab, and the part below it moves with it
    uint64_t slab_floor(uint64_t pos) const {
        auto it = std::upper_bound(starts.begin(), starts.end(), pos);
        return it == starts.begin() ? pos : *(it - 1);
    }
    uint64_t total = 0;
    int64_t n_exp_total = 0;
    bool quiet = false;
    // ---- the runtime usage tracking
    std::vector<float> score;                  // decayed picks (half-life 32 tokens): what the swaps decide on
    std::vector<float> longterm;               // decayed picks (half-life about 20000 tokens): the per-user profile
    std::vector<float> h_delta;                // the picks since the last tick (read from the device)
    float lt_tokens = 0.0f;                    // tokens behind `longterm` (decayed the same way)
    uint8_t* swap_stage = nullptr;             // pinned, one slab
    int swaps_per_round = 0;
    int prev_n = 0, calls_since = 0;
    double tokens_pending = 0, tokens_seen = 0;
    uint64_t rounds = 0, swaps = 0, picks = 0, picks_card = 0, picks_card_first = 0, picks_first = 0, picks_last = 0, picks_card_last = 0;
    uint64_t kv_reserve = 0;
    std::string usage_path;
    bool track_on = false;
    std::unordered_map<int, uint32_t> ssd_inflight;
    int pick_ring_slot() {
        // 8-choice score-aware eviction: prefer empty slots, else lowest all-token I.score[owner]
        int best = -1;
        float best_score = 1e30f;
        uint64_t best_stamp = UINT64_MAX;
        int checked = 0;
        for (int t = 0; t < slots && checked < 8; ++t) {
            const int c = (hand + t) % slots;
            if (slot_stamp[static_cast<size_t>(c)] == tick) continue;
            if (ssd_inflight.count(c)) continue;
            const int32_t owner = slot_owner[static_cast<size_t>(c)];
            if (owner < 0) {
                hand = (c + 1) % slots;
                return c;
            }
            const float sc = (track_on && static_cast<size_t>(owner) < score.size()) ? score[static_cast<size_t>(owner)] : 0.0f;
            const uint64_t st = slot_stamp[static_cast<size_t>(c)];
            if (best < 0 || sc < best_score || (sc == best_score && st < best_stamp)) {
                best = c;
                best_score = sc;
                best_stamp = st;
            }
            ++checked;
        }
        if (best >= 0) hand = (best + 1) % slots;
        return best;
    }
    bool drain_ssd_inflight(cudaStream_t s, std::string& err) {
        if (ssd_inflight.empty()) return true;
        std::vector<platform::Completion> comp(64);
        std::vector<uint32_t> ready;
        ready.reserve(ssd_inflight.size());
        while (!ssd_inflight.empty()) {
            const int r = df.wait(comp.data(), static_cast<int>(comp.size()), 20000);
            if (r <= 0) { err = "SSD prefetch: read timed out"; return false; }
            for (int i = 0; i < r; ++i) {
                if (comp[static_cast<size_t>(i)].tag == platform::DirectFile::WAKE_TAG) continue;
                const int slot = static_cast<int>(comp[static_cast<size_t>(i)].tag);
                auto it = ssd_inflight.find(slot);
                if (it == ssd_inflight.end()) continue;
                const uint32_t k = it->second;
                ssd_inflight.erase(it);
                if (comp[static_cast<size_t>(i)].ok &&
                    comp[static_cast<size_t>(i)].bytes >= static_cast<uint32_t>(m->experts[k].body_bytes) &&
                    slot_owner[static_cast<size_t>(slot)] == static_cast<int32_t>(k)) {
                    h_tab[k] = ring + static_cast<size_t>(slot) * stride;
                    ready.push_back(k);
                } else if (slot_owner[static_cast<size_t>(slot)] == static_cast<int32_t>(k)) {
                    slot_owner[static_cast<size_t>(slot)] = -1;
                    slot_of[k] = -1;
                }
            }
        }
        for (uint32_t k : ready) {
            if (m && k < m->rdna23_host_slabs.size()) m->rdna23_host_slabs[k] = h_tab[k];
            if (s != nullptr) {
                cudaError_t e = cudaMemcpyAsync(d_tab + k, h_tab + k, sizeof(void*), cudaMemcpyHostToDevice, s);
                if (e != cudaSuccess) { err = cu_msg(e, "SSD prefetch: table update"); return false; }
            }
        }
        return true;
    }
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    bool opt_cost_placement = false;
    uint64_t opt_attempted = 0, opt_rejected = 0;
    double opt_copy_us = 0.0;
    std::unique_ptr<opt::ExecutionPolicy> live_policy;
    opt::PrefetchController live_prefetch;
    opt::SsdPrefetchGate live_ssd_gate;
    opt::HardwareCostModel live_cost;
    std::ofstream live_trace;
    int* live_ids = nullptr;
    float* live_weights = nullptr;
    std::vector<float> live_recent;
    int live_top_k = 0, live_layers = 0;
    bool live_capture = false, live_complete = false;
    uint64_t live_step = 0, live_plans = 0, live_swaps = 0, live_ram_prefetch = 0, live_ssd_prefetch = 0;
    uint64_t live_unapplied = 0, live_cpu_requested = 0, live_pcie_requested = 0;
    double live_solver_us = 0.0, live_copy_us = 0.0;
    static constexpr int dispatch_max_rows = 4;
    struct LiveCpuPool {
        std::mutex mtx;
        std::condition_variable cv, done_cv;
        std::vector<std::thread> threads;
        std::function<void(size_t)> fn;
        uint64_t gen = 0;
        size_t active = 0, done = 0;
        bool running = false, stop = false;
        ~LiveCpuPool() { shutdown(); }
        void ensure_started(size_t n) {
            if (threads.size() >= n) return;
            const size_t cur = threads.size();
            for (size_t tid = cur; tid < n; ++tid) {
                threads.emplace_back([this, tid] {
                    uint64_t seen = 0;
                    for (;;) {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv.wait(lk, [&] { return stop || gen != seen; });
                        if (stop) return;
                        seen = gen;
                        const bool run = tid < active;
                        auto job = run ? fn : std::function<void(size_t)>{};
                        lk.unlock();
                        if (run && job) job(tid);
                        if (run) {
                            std::lock_guard<std::mutex> dlk(mtx);
                            if (++done == active) {
                                running = false;
                                done_cv.notify_one();
                            }
                        }
                    }
                });
            }
        }
        void submit(size_t n_workers, std::function<void(size_t)> job) {
            if (n_workers == 0) return;
            ensure_started(n_workers);
            {
                std::lock_guard<std::mutex> lk(mtx);
                fn = std::move(job);
                active = n_workers;
                done = 0;
                running = true;
                ++gen;
            }
            cv.notify_all();
        }
        void wait() {
            std::unique_lock<std::mutex> lk(mtx);
            done_cv.wait(lk, [&] { return !running; });
        }
        void shutdown() {
            wait();
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop = true;
            }
            cv.notify_all();
            for (auto& t : threads) if (t.joinable()) t.join();
            threads.clear();
            stop = false;
        }
    };
    LiveCpuPool live_cpu_pool;
    std::unique_ptr<cpu::Rdna23CpuMoePool> live_avx512_pool;
    std::vector<cpu::ExpertSlab> live_avx512_slabs;
    std::vector<uint8_t> live_avx512_mask;
    std::vector<int> live_avx512_missed;
    std::vector<uint8_t> live_dest;
    std::vector<uint8_t> live_layer_active;
    bool live_has_active_dispatch = false;
    std::vector<uint16_t> live_workers;
    std::vector<cudaEvent_t> live_dma_ready;
    cudaStream_t live_dma = nullptr;
    cudaEvent_t live_swap_ready = nullptr;
    cudaEvent_t live_capture_ready = nullptr;
    std::unique_ptr<opt::HardwareCostCalibrator> live_calibrator;
    cudaEvent_t live_dma_begin = nullptr, live_dma_end = nullptr;
    uint32_t live_pending_dma = 0;
    uint64_t live_pending_dma_bytes = 0;
    bool live_cost_probed = false;
    uint64_t live_native_plans = 0, live_native_batch_fallbacks = 0;
    bool probe_live_cost(cudaStream_t s, std::string& err);
    uint64_t live_cpu_observations = 0, live_dma_observations = 0;
    void flush_live_measurements() {
        if (!live_calibrator || live_pending_dma == 0) return;
        if (cudaEventQuery(live_dma_end) != cudaSuccess) return;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, live_dma_begin, live_dma_end) == cudaSuccess && ms > 0.0f) {
            live_calibrator->observe_q4_dma(live_pending_dma_bytes, live_pending_dma, 1000.0 * ms);
            live_cost = live_calibrator->model();
            ++live_dma_observations;
        }
        live_pending_dma = 0;
    }
    uint8_t* live_swap_temp = nullptr;
    uint8_t* live_gpu_stage = nullptr;
    size_t live_stage_pairs = 0;
    size_t live_slab_stride = 0;
    const uint8_t** live_h_tab = nullptr;
    const uint8_t** live_d_tab = nullptr;
    int* live_dispatch_ids = nullptr;
    float* live_dispatch_xr = nullptr;
    float* live_dispatch_ye = nullptr;
    bool live_steady_native = false;
    uint64_t live_cpu_executed = 0, live_pcie_executed = 0, live_staged_slabs = 0;
    uint64_t live_dag_layers = 0, live_zero_host_swaps = 0, live_reused = 0;
    uint64_t live_ssd_ram_promotions = 0, live_ssd_async_prefetched = 0;
    bool ensure_live_stage_buffers(std::string& err) {
        if (live_gpu_stage && live_d_tab) return true;
        const size_t n_tot = static_cast<size_t>(n_exp_total);
        cudaError_t rc = cudaSuccess;
        if (!live_gpu_stage) rc = cudaMalloc(&live_gpu_stage, live_stage_pairs * live_slab_stride);
        if (rc == cudaSuccess && !live_d_tab) rc = cudaMalloc(reinterpret_cast<void**>(&live_d_tab), n_tot * sizeof(void*));
        if (rc != cudaSuccess) { err = cu_msg(rc, "opt-live lazy stage buffers"); return false; }
        return true;
    }
#endif

    uint64_t prefix_bytes(int64_t mapped, uint64_t G) const { return std::min<uint64_t>(total, static_cast<uint64_t>(mapped) * G); }

    // writes the table from the current prefix and uploads it (optionally async on stream)
    bool publish(uint64_t prefix, std::string& err, cudaStream_t async_stream = nullptr) {
        const uint8_t* vbase = range.base();
        for (int64_t k = 0; k < n_exp_total; ++k) {
            const size_t z = static_cast<size_t>(k);
            if (end[z] <= prefix) h_tab[z] = vbase + off[z];
            else if (!is_ssd.empty() && is_ssd[z]) h_tab[z] = slot_of[z] >= 0 ? ring + static_cast<size_t>(slot_of[z]) * stride : nullptr;
            else if (uint8_t* ep = evict_ptr_for(off[z], end[z])) h_tab[z] = ep;
            else h_tab[z] = ap_dev(off[z]);
        }
        cudaError_t e = async_stream
            ? cudaMemcpyAsync(d_tab, h_tab, static_cast<size_t>(n_exp_total) * sizeof(void*), cudaMemcpyHostToDevice, async_stream)
            : cudaMemcpy(d_tab, h_tab, static_cast<size_t>(n_exp_total) * sizeof(void*), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cu_msg(e, "slab table upload"); return false; }
        int nv = 0;
        uint64_t bv = 0;
        m->rdna23_host_slabs.resize(static_cast<size_t>(n_exp_total));
        m->rdna23_vram_slabs.resize(static_cast<size_t>(n_exp_total));
        for (int64_t k = 0; k < n_exp_total; ++k) {
            const size_t z = static_cast<size_t>(k);
            const bool in = end[z] <= prefix;
            m->expert_in_vram[z] = in ? 1 : 0;
            m->rdna23_vram_slabs[z] = in ? h_tab[z] : nullptr;
            m->rdna23_host_slabs[z] = in ? nullptr : h_tab[z];
            if (in) { ++nv; bv += m->experts[z].body_bytes; }
        }
        m->experts_vram = nv;
        m->experts_host = static_cast<int>(n_exp_total) - nv;
        m->expert_vram_bytes = bv;
        m->expert_host_bytes = total - bv;
        if (!m->sync_rdna23_slab_split(err)) return false;
        return true;
    }
    int64_t resident_count(uint64_t prefix) const {
        int64_t n = 0;
        for (int64_t k = 0; k < n_exp_total; ++k) n += end[static_cast<size_t>(k)] <= prefix ? 1 : 0;
        return n;
    }
};


#ifdef Q4LITE_HAVE_OPT_PLACEMENT
bool ElasticExperts::Impl::probe_live_cost(cudaStream_t s, std::string& err) {
    // Sample real slabs. A bounded probe uses zero scratch outside model
    // state; a few held-out slabs are scored before any online updates.
    const int E=n_exp,K=live_top_k,D=m->cfg.D,F=m->cfg.I_moe;
    using Clock=std::chrono::steady_clock;
    auto us=[](auto t) {return std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
    std::vector<int> host;
    int sample=-1,max_host=0;
    for (int l=0; l<live_layers; ++l) {
        int h=0,available=0;
        for (int e=0; e<E; ++e) {
            const int i=l*E+e;
            if (!h_tab[i]) continue;
            ++available;
            if (!m->expert_in_vram[i]) {
                ++h;
                if (host.size()<6) host.push_back(i);
            }
        }
        if (available>=K && h>max_host) {max_host=h;sample=l;}
    }
    if (sample<0 || host.empty()) return true;
    auto& c=live_calibrator->mutable_model();
    const auto old=c;
    std::vector<float> x(D,0.03125f),y(D);
    uint64_t cpu_bytes=0;
    double cpu_us=0, launch_us=0, before=0, after=0;
    size_t held=0;
    live_cpu_pool.ensure_started(1);
    for (size_t k=0; k<host.size(); ++k) {
        const int i=host[k];
        const auto& e=m->experts[i];
        double dt=0.0;
        const auto at=Clock::now();
        live_cpu_pool.submit(1, [&](size_t) {
            const auto start=Clock::now();
            if (live_avx512_pool) {
                cpu::ExpertSlab slab{h_tab[i],e.gu_code,e.dn_code,static_cast<uint32_t>(e.dn_off)};
                int ridx_one = 0, missed_one = 0;
                live_avx512_pool->run_layer(&slab, 1, &ridx_one, 1, 1, D, F, x.data(), y.data(), &missed_one);
            } else {
                cpu::expert_forward({h_tab[i],e.gu_code,e.dn_code,static_cast<uint32_t>(e.dn_off)},
                                    D,F,x.data(),0.0f,false,false,y.data());
            }
            dt = us(start);
        });
        live_cpu_pool.wait();
        const double setup=std::max(0.0,us(at)-dt);
        if (k < std::min<size_t>(3,host.size())) {
            cpu_bytes+=e.body_bytes; cpu_us+=dt; launch_us+=setup;
            live_calibrator->observe_q4_cpu(cpu_bytes,cpu_us,true);
            c.cpu_pool_dispatch_us=launch_us/(k+1);
        } else {
            before+=std::abs(old.estimate_cpu_pool_us(e.body_bytes,1)-dt)/dt;
            after+=std::abs(c.estimate_cpu_pool_us(e.body_bytes,1)-dt)/dt;
            ++held;
        }
    }

    struct SampleBuffers {
        int* ids=nullptr; float* f=nullptr; uint8_t* stage=nullptr; const uint8_t** dtab=nullptr; cudaEvent_t a=nullptr,b=nullptr;
        ~SampleBuffers() {
            if(ids) cudaFree(ids); if(f) cudaFree(f); if(stage) cudaFree(stage);
            if(dtab) cudaFree(dtab); if(a) cudaEventDestroy(a); if(b) cudaEventDestroy(b);
        }
    } buf;
    auto rc=cudaMalloc(&buf.ids,K*sizeof(int));
    if (rc==cudaSuccess) rc=cudaMalloc(&buf.f,(D+K*(3*F+D))*sizeof(float));
    if (rc==cudaSuccess) rc=cudaMalloc(&buf.stage,static_cast<size_t>(K)*live_slab_stride);
    if (rc==cudaSuccess) rc=cudaMalloc(reinterpret_cast<void**>(&buf.dtab),static_cast<size_t>(n_exp_total)*sizeof(void*));
    if (rc==cudaSuccess) rc=cudaEventCreate(&buf.a);
    if (rc==cudaSuccess) rc=cudaEventCreate(&buf.b);
    if (rc!=cudaSuccess) {err=cu_msg(rc,"opt probe scratch");return false;}
    const int base=sample*E;
    std::vector<int> routes;
    for(int e=0; e<E && (int)routes.size()<K; ++e)
        if(h_tab[base+e] && !m->expert_in_vram[base+e]) routes.push_back(e);
    const int H=routes.size();
    for(int e=0; e<E && (int)routes.size()<K; ++e)
        if(h_tab[base+e] && m->expert_in_vram[base+e]) routes.push_back(e);
    rc=cudaMemcpy(buf.ids,routes.data(),K*sizeof(int),cudaMemcpyHostToDevice);
    if (rc==cudaSuccess) rc=cudaMemsetAsync(buf.f,0,(D+K*(3*F+D))*sizeof(float),s);
    if (rc==cudaSuccess) rc=cudaStreamSynchronize(s);
    if (rc!=cudaSuccess) {err=cu_msg(rc,"opt probe inputs");return false;}
    double sync_us=0;
    for(int i=0;i<3;++i) {
        const auto start=Clock::now();
        rc=cudaMemcpyAsync(live_dispatch_ids,buf.ids,K*sizeof(int),cudaMemcpyDeviceToHost,s);
        if(rc==cudaSuccess) rc=cudaMemcpyAsync(live_dispatch_xr,buf.f,D*sizeof(float),cudaMemcpyDeviceToHost,s);
        if(rc==cudaSuccess) rc=cudaStreamSynchronize(s);
        if(rc!=cudaSuccess) {err=cu_msg(rc,"opt probe route copy");return false;}
        if(i) sync_us+=us(start);
    }
    std::copy_n(h_tab+base,E,live_h_tab);
    uint64_t bytes=0;
    for(int j=0;j<H;++j) {
        const auto e=routes[j];
        bytes+=m->experts[base+e].body_bytes;
        live_h_tab[e]=buf.stage+j*live_slab_stride;
    }
    auto measure=[&](cudaStream_t stream, auto&& body, double& out) {
        rc=cudaEventRecord(buf.a,stream);
        if(rc==cudaSuccess) rc=body();
        if(rc==cudaSuccess) rc=cudaEventRecord(buf.b,stream);
        if(rc==cudaSuccess) rc=cudaEventSynchronize(buf.b);
        float ms=0;
        if(rc==cudaSuccess) rc=cudaEventElapsedTime(&ms,buf.a,buf.b);
        if(rc!=cudaSuccess) {err=cu_msg(rc,"opt probe events");return false;}
        out=1000.0*ms;
        return true;
    };
    auto dma=[&](int first,int last,size_t max_bytes,double& dt) {
        return measure(live_dma,[&]() {
            for(int j=first;j<last;++j) {
                const auto e=routes[j]; const auto i=base+e;
                auto a=cudaMemcpyAsync(buf.stage+j*live_slab_stride,h_tab[i],
                                       std::min<size_t>(m->experts[i].body_bytes,max_bytes),cudaMemcpyHostToDevice,live_dma);
                if(a!=cudaSuccess) return a;
                a=cudaEventRecord(live_dma_ready[j],live_dma);
                if(a!=cudaSuccess) return a;
            }
            return cudaSuccess;
        },dt);
    };
    double dma_tiny=0,dma_seed=0,dma_hold=0,dma_all=0;
    const int train=H>1?H-1:H;
    const uint64_t hold_bytes=m->experts[base+routes.back()].body_bytes;
    uint64_t trained=H>1? bytes-hold_bytes:bytes;
    if(!dma(0,H,SIZE_MAX,dma_all) || !dma(0,train,64,dma_tiny) ||
       !dma(0,train,SIZE_MAX,dma_seed) || !dma(H-1,H,SIZE_MAX,dma_hold) ||
       !dma(0,H,SIZE_MAX,dma_all)) return false;
    c.pcie_transfer_overhead_us=std::max(0.0,std::min(dma_tiny/train,0.5*dma_seed/train));
    live_calibrator->observe_q4_dma(trained,train,dma_seed,true);
    rc=cudaMemcpy(const_cast<uint8_t**>(buf.dtab+base),live_h_tab,E*sizeof(void*),cudaMemcpyHostToDevice);
    if (rc!=cudaSuccess) {err=cu_msg(rc,"opt probe slab table");return false;}
    float* gu=buf.f+D; float* a=gu+K*2*F; float* ye=a+K*F;
    auto gpu_time=[&](const uint8_t* const* table,bool single,double& dt) {
        return measure(s,[&](){
            int group=single?1:K;
            for(int j=0;j<K;j+=group) {
                gpu::moe_gu(m->d_sec4,m->d_experts,base,buf.ids+j,1,group,E,D,F,buf.f,false,gu+j*2*F,s,table);
                gpu::moe_act(m->d_sec4,m->d_experts,base,buf.ids+j,gu+j*2*F,1,group,F,0.0f,false,a+j*F,false,s,table);
                gpu::moe_dn(m->d_sec4,m->d_experts,base,buf.ids+j,1,group,E,D,F,a+j*F,false,ye+j*D,s,table);
            }
            return cudaGetLastError();
        },dt);
    };
    double mapped=0,resident=0,separate=0;
    for(int i=0;i<3;++i) {
        double v=0,g=0,u=0;
        if(!gpu_time(d_tab,false,v)||!gpu_time(buf.dtab,false,g)||!gpu_time(buf.dtab,true,u)) return false;
        if(i) {mapped+=v/2;resident+=g/2;separate+=u/2;}
    }
    c.q4_gpu_batch_us_per_pair=std::max(0.1,resident/K);
    c.q4_mapped_us_per_mb=std::max(0.0,mapped-resident)/(bytes/1e6);
    c.gpu_kernel_launch_us=std::max(c.q4_gpu_batch_us_per_pair,separate/K);
    c.q4_route_and_submit_us=sync_us/2+8.0; // minimum post-router host setup beyond the measured readback
    // Mixed GPU/host routing is not linear: the GPU sees different PCIe
    // overlap and tail latency for 1/4, 1/2 and all-host top-k. Fit the
    // measured monotone piecewise curve without touching the model table.
    int previous=0;
    double previous_us=0.0;
    for (int count : {std::max(1,H/4),std::max(1,H/2),H}) {
        if (count<=previous) continue;
        uint64_t host_bytes=0;
        double total_us=mapped;
        if (count<H) {
            for(int j=0;j<H;++j) {
                const int e=routes[j];
                live_h_tab[e]=j<count?h_tab[base+e]:buf.stage+j*live_slab_stride;
            }
            rc=cudaMemcpy(const_cast<uint8_t**>(buf.dtab+base),live_h_tab,E*sizeof(void*),cudaMemcpyHostToDevice);
            if (rc!=cudaSuccess) {err=cu_msg(rc,"opt probe mixed table");return false;}
            double samples[3]{},warm=0;
            if (!gpu_time(buf.dtab,false,warm)) return false;
            for (auto& v:samples) if(!gpu_time(buf.dtab,false,v)) return false;
            std::sort(samples,samples+3);
            total_us=samples[1];
        }
        for(int j=0;j<count;++j) host_bytes+=m->experts[base+routes[j]].body_bytes;
        previous_us=std::max(previous_us,(total_us-resident)/K);
        c.q4_host_curve[c.q4_host_curve_points++]={host_bytes/(1e6*K),previous_us};
        previous=count;
    }
    // Check the calibrated native objective on a different mapped/VRAM
    // mixture, not the sample used to fit the two GPU terms.
    std::vector<int> hold;
    uint64_t hold_mapped_bytes=0;
    for (int e=E-1;e>=0 && (int)hold.size()<(K+3)/4;--e)
        if (h_tab[base+e] && !m->expert_in_vram[base+e]) {
            hold.push_back(e);
            hold_mapped_bytes+=m->experts[base+e].body_bytes;
        }
    for (int e=E-1;e>=0 && (int)hold.size()<K;--e)
        if (h_tab[base+e] && m->expert_in_vram[base+e]) hold.push_back(e);
    if (K>1 && hold.size()==static_cast<size_t>(K) && hold!=routes) {
        rc=cudaMemcpy(buf.ids,hold.data(),K*sizeof(int),cudaMemcpyHostToDevice);
        if(rc!=cudaSuccess) {err=cu_msg(rc,"opt probe holdout routes");return false;}
        double actual=0, warm=0;
        if(!gpu_time(d_tab,false,warm) || !gpu_time(d_tab,false,actual)) return false;
        std::fprintf(stderr,"[opt-probe-gpu] holdout_pairs=%d host_bytes=%llu actual_us=%.2f linear_us=%.2f predicted_us=%.2f\n",
                     K,(unsigned long long)hold_mapped_bytes,actual,
                     resident + c.q4_mapped_us_per_mb*(hold_mapped_bytes/1e6),c.q4_layer_us(K,hold_mapped_bytes));
    }
    live_cost=c;
    live_cost_probed=true;
    std::fprintf(stderr,"[opt-probe] cpu_worker_gbps=%.4f cpu_launch_us=%.1f cpu_holdout=%zu cpu_old_mape=%.2f cpu_new_mape=%.2f dma_holdout=%d dma_measured_us=%.2f dma_old_us=%.2f dma_new_us=%.2f native_layer_us=%.2f resident_layer_us=%.2f route_us=%.2f\n",
        c.cpu_single_worker_gbps,c.cpu_pool_dispatch_us,held,held?100*before/held:0,held?100*after/held:0,
        H>1,dma_hold,old.q4_dma_us(hold_bytes,1),c.q4_dma_us(hold_bytes,1),mapped,resident,c.q4_route_and_submit_us);
    return true;
}
#endif

ElasticExperts::ElasticExperts() : p_(new Impl) {}
ElasticExperts::~ElasticExperts() { release(); delete p_; }

void ElasticExperts::release() {
    if (!p_) return;
    if (p_->track_on && p_->rounds && !p_->quiet) {
        std::printf("usage tracking: %llu rounds, %llu swaps, %.1f %% of the routed experts were on the card (first round %.1f %%, now %.1f %%)\n", static_cast<unsigned long long>(p_->rounds), static_cast<unsigned long long>(p_->swaps),
                    p_->picks ? 100.0 * static_cast<double>(p_->picks_card) / static_cast<double>(p_->picks) : 0.0, p_->picks_first ? 100.0 * static_cast<double>(p_->picks_card_first) / static_cast<double>(p_->picks_first) : 0.0, p_->picks_last ? 100.0 * static_cast<double>(p_->picks_card_last) / static_cast<double>(p_->picks_last) : 0.0);
    }
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    if (p_->live_policy)
        std::fprintf(stderr, "[opt-live] policy=%s plans=%llu swaps=%llu ram_prefetch=%llu ssd_prefetch=%llu cpu_plan_suggestions=%llu pcie_plan_suggestions=%llu skipped=%llu solver_ms=%.3f copy_ms=%.3f\n",
            p_->live_policy->name().c_str(), static_cast<unsigned long long>(p_->live_plans),
            static_cast<unsigned long long>(p_->live_swaps), static_cast<unsigned long long>(p_->live_ram_prefetch),
            static_cast<unsigned long long>(p_->live_ssd_prefetch), static_cast<unsigned long long>(p_->live_cpu_requested),
            static_cast<unsigned long long>(p_->live_pcie_requested), static_cast<unsigned long long>(p_->live_unapplied),
            p_->live_solver_us / 1000.0, p_->live_copy_us / 1000.0);
    if (p_->live_calibrator && p_->live_cost_probed)
        std::fprintf(stderr, "[opt-objective] native_plans=%llu native_batch_fallbacks=%llu\n",
                     (unsigned long long)p_->live_native_plans, (unsigned long long)p_->live_native_batch_fallbacks);
    if (p_->live_calibrator) {
        p_->flush_live_measurements();
        std::fprintf(stderr, "[opt-calibration] cpu_samples=%llu dma_samples=%llu cpu_gbps=%.3f pcie_gbps=%.3f\n",
            static_cast<unsigned long long>(p_->live_cpu_observations),
            static_cast<unsigned long long>(p_->live_dma_observations),
            p_->live_cost.cpu_ram_saturation_gbps, p_->live_cost.pcie_h2d_gbps);
    }
    if (p_->live_dma)
        std::fprintf(stderr, "[opt-exec] cpu_pairs=%llu pcie_gpu_pairs=%llu dma_slabs=%llu reused=%llu dag_layers=%llu swaps_without_host_memcpy=%llu ssd_ram_promotions=%llu ssd_async_prefetch=%llu\n",
            static_cast<unsigned long long>(p_->live_cpu_executed), static_cast<unsigned long long>(p_->live_pcie_executed),
            static_cast<unsigned long long>(p_->live_staged_slabs), static_cast<unsigned long long>(p_->live_reused),
            static_cast<unsigned long long>(p_->live_dag_layers), static_cast<unsigned long long>(p_->live_zero_host_swaps),
            static_cast<unsigned long long>(p_->live_ssd_ram_promotions), static_cast<unsigned long long>(p_->live_ssd_async_prefetched));
    if (p_->track_on && p_->rounds && p_->opt_cost_placement)
        std::fprintf(stderr, "[opt-placement] rounds=%llu candidates=%llu rejected=%llu swaps=%llu real_copy_ms=%.3f\n",
            static_cast<unsigned long long>(p_->rounds), static_cast<unsigned long long>(p_->opt_attempted),
            static_cast<unsigned long long>(p_->opt_rejected), static_cast<unsigned long long>(p_->swaps),
            p_->opt_copy_us / 1000.0);
#endif
    if (p_->track_on && p_->tokens_seen >= 256 && !p_->usage_path.empty()) usage_save(p_->usage_path, p_->longterm, p_->total, p_->lt_tokens);
    if (!p_->n_ssd && p_->arena_hi && !p_->quiet) std::printf("drive reads of experts: 0 (every expert was in VRAM or pinned RAM)\n");
    if (p_->n_ssd && p_->st_calls && !p_->quiet) std::printf("%s\n", report().c_str());   // what the SSD tier did over the run
    cudaDeviceSynchronize();
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    if (p_->live_ids) { cudaFreeHost(p_->live_ids); p_->live_ids = nullptr; }
    if (p_->live_weights) { cudaFreeHost(p_->live_weights); p_->live_weights = nullptr; }
    p_->live_policy.reset();
    p_->live_calibrator.reset();
    if (p_->live_dma_begin) { cudaEventDestroy(p_->live_dma_begin); p_->live_dma_begin = nullptr; }
    if (p_->live_dma_end) { cudaEventDestroy(p_->live_dma_end); p_->live_dma_end = nullptr; }
    for (auto ev : p_->live_dma_ready) if (ev) cudaEventDestroy(ev);
    p_->live_dma_ready.clear();
    p_->live_cpu_pool.shutdown();
    p_->live_avx512_pool.reset();
    if (p_->live_capture_ready) { cudaEventDestroy(p_->live_capture_ready); p_->live_capture_ready = nullptr; }
    if (p_->live_swap_ready) { cudaEventDestroy(p_->live_swap_ready); p_->live_swap_ready = nullptr; }
    if (p_->live_dma) { cudaStreamDestroy(p_->live_dma); p_->live_dma = nullptr; }
    if (p_->live_swap_temp) { cudaFree(p_->live_swap_temp); p_->live_swap_temp = nullptr; }
    if (p_->live_gpu_stage) { cudaFree(p_->live_gpu_stage); p_->live_gpu_stage = nullptr; }
    if (p_->live_h_tab) { cudaFreeHost(const_cast<uint8_t**>(p_->live_h_tab)); p_->live_h_tab = nullptr; }
    if (p_->live_d_tab) { cudaFree(const_cast<uint8_t**>(p_->live_d_tab)); p_->live_d_tab = nullptr; }
    if (p_->live_dispatch_ids) { cudaFreeHost(p_->live_dispatch_ids); p_->live_dispatch_ids = nullptr; }
    if (p_->live_dispatch_xr) { cudaFreeHost(p_->live_dispatch_xr); p_->live_dispatch_xr = nullptr; }
    if (p_->live_dispatch_ye) { cudaFreeHost(p_->live_dispatch_ye); p_->live_dispatch_ye = nullptr; }
    if (p_->live_trace.is_open()) p_->live_trace.close();
#endif
    p_->range.release();
    for (auto& sg : p_->evict_segs) if (sg.ptr) cudaFreeHost(sg.ptr);
    p_->evict_segs.clear();
    if (p_->arena) { cudaFreeHost(p_->arena); p_->arena = nullptr; }
    p_->arena_dev = nullptr;
    p_->halo_uma = false;
    if (p_->ring) { cudaFreeHost(p_->ring); p_->ring = nullptr; }
    if (p_->h_tab) { cudaFreeHost(const_cast<uint8_t**>(p_->h_tab)); p_->h_tab = nullptr; }
    if (p_->ridx_host) { cudaFreeHost(p_->ridx_host); p_->ridx_host = nullptr; p_->ridx_cap = 0; }
    { std::string derr; p_->drain_ssd_inflight(nullptr, derr); }
    p_->df.close();
    if (p_->m) { p_->m->stager = nullptr; p_->m->tracker = nullptr; }
    if (p_->swap_stage) { cudaFreeHost(p_->swap_stage); p_->swap_stage = nullptr; }
    if (p_->m && p_->m->d_usage) { cudaFree(p_->m->d_usage); p_->m->d_usage = nullptr; }
    if (p_->d_tab) { cudaFree(p_->d_tab); p_->d_tab = nullptr; }
    if (p_->m) { p_->m->d_slab_ptrs = nullptr; p_->m->d_sec4 = nullptr; p_->m = nullptr; }
    mapped_ = total_chunks_ = 0;
}

bool ElasticExperts::init(const Q4File& f, GpuModel& model, const ElasticOptions& opt, std::string& err) {
    release();
    Impl& I = *p_;
    I.m = &model;
    I.quiet = opt.quiet;
    I.halo_uma = halo_q4_on();
    if (!core::vmm_available()) { err = "elastic experts need the driver's virtual memory API (cuMemCreate / cuMemMap): not available on this card or driver"; return false; }
    gran_ = core::vmm_granularity();
    const auto t0 = std::chrono::steady_clock::now();
    const Q4Cfg& cfg = model.cfg;
    I.total = f.section_bytes(4);
    const uint64_t base = f.section_offset(4);
    std::string d_err;
    if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; return false; }

    // ---- descriptors and slab spans (the same fields GpuModel::load fills in Mode A)
    const size_t n = static_cast<size_t>(cfg.n_layers) * cfg.n_exp;
    I.n_exp_total = static_cast<int64_t>(n);
    model.experts.assign(n, ExpertDesc{});
    model.expert_in_vram.assign(n, 0);
    I.off.assign(n, 0);
    I.end.assign(n, 0);
    I.n_exp = cfg.n_exp;
    I.file_base = base;
    if (cudaMallocHost(reinterpret_cast<void**>(const_cast<uint8_t***>(&I.h_tab)), n * sizeof(void*)) != cudaSuccess) { err = "pinned slab table"; return false; }
    for (size_t z = 0; z < n; ++z) I.h_tab[z] = nullptr;
    I.slot_of.assign(n, -1);
    I.is_ssd.assign(n, 0);
    std::vector<uint64_t>& file_off = I.file_off;
    file_off.assign(n, 0);
    for (int il = 0; il < cfg.n_layers; ++il)
        for (int eid = 0; eid < cfg.n_exp; ++eid) {
            const auto& en = f.expert(il, eid);
            ExpertDesc d;
            d.off = en.body_offset;
            d.gu_code = en.gu_code_id;
            d.dn_code = en.dn_code_id;
            d.dn_off = static_cast<int>(en.dn_offset);
            d.body_bytes = static_cast<int>(en.body_bytes);
            const size_t k = static_cast<size_t>(il) * cfg.n_exp + eid;
            model.experts[k] = d;
            file_off[k] = en.body_offset;
            model.min_code = std::min({model.min_code, d.gu_code, d.dn_code});
            model.has_code[d.gu_code & 15] = model.has_code[d.dn_code & 15] = true;
        }
    // ---- the pool layout: the slabs packed in HOT ORDER (opt.order, hottest first; id order when empty), the same offsets in the card range and in the pinned
    // arena, so the experts on the card are always a prefix of the pool and a chunk taken from its tail moves the coldest ones
    {
        std::vector<uint32_t> order = opt.order;
        if (order.size() != n) { order.resize(n); std::iota(order.begin(), order.end(), 0u); }
        // a per-user profile from an earlier run: the experts that run really used go first (the placement starts warm); the others keep the file's STRP order
        std::vector<float> lt;
        float lt_tokens = 0;
        if (opt.swaps_per_round > 0 && usage_load(opt.usage_path, n, I.total, lt, lt_tokens) && lt_tokens >= 256.0f) {
            std::vector<uint32_t> rankpos(n);
            for (size_t i = 0; i < n; ++i) rankpos[order[i]] = static_cast<uint32_t>(i);
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                const float va = lt[a] >= 2.0f ? lt[a] : 0.0f, vb = lt[b] >= 2.0f ? lt[b] : 0.0f;
                if (va != vb) return va > vb;
                return rankpos[a] < rankpos[b];
            });
            I.longterm = lt;
            I.lt_tokens = lt_tokens;
            if (!opt.quiet) std::printf("q4lite tier: the placement starts from the usage profile %s (%.0f tokens)\n", opt.usage_path.c_str(), lt_tokens);
        }
        // a floor of card residents per slab size class: the swaps pair slabs of the same size, so a class with nothing on the card (Balanced: the 1.39 MB class, the coldest by hit per byte) could never swap.
        // The prefix that will be on the card is estimated from the free memory; the hottest members of a class that is short of the floor take the place of the coldest entries at the end of the prefix.
        {
            size_t fr = 0, tb = 0;
            cudaMemGetInfo(&fr, &tb);
            uint64_t av = fr > opt.floor_bytes ? fr - opt.floor_bytes : 0;
            if (opt.vram_cap_bytes) av = std::min<uint64_t>(av, opt.vram_cap_bytes);
            const uint64_t chunks = std::min<uint64_t>((I.total + gran_ - 1) / gran_, av / gran_);
            const uint64_t pest = std::min<uint64_t>(I.total, chunks * gran_);
            const size_t floor_n = static_cast<size_t>(std::max(1, cfg.n_layers));   // one per layer
            std::map<uint32_t, size_t> in_prefix, in_all;
            size_t cut = 0;
            uint64_t acc = 0;
            for (size_t i = 0; i < order.size(); ++i) {
                const uint32_t sz = static_cast<uint32_t>(model.experts[order[i]].body_bytes);
                ++in_all[sz];
                if (cut == i && acc + sz <= pest) { acc += sz; cut = i + 1; ++in_prefix[sz]; }
            }
            if (cut > 0 && cut < order.size()) {
                std::vector<uint32_t> prefix(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(cut)), rest(order.begin() + static_cast<std::ptrdiff_t>(cut), order.end());
                bool changed = false;
                for (const auto& c : in_all) {
                    const uint32_t sz = c.first;
                    const size_t want = std::min(floor_n, c.second);
                    size_t have = in_prefix[sz];
                    while (have < want) {
                        auto it = std::find_if(rest.begin(), rest.end(), [&](uint32_t k) { return static_cast<uint32_t>(model.experts[k].body_bytes) == sz; });
                        if (it == rest.end()) break;
                        const uint32_t k = *it;
                        rest.erase(it);
                        uint64_t freed = 0;
                        std::vector<uint32_t> out;
                        while (freed < sz) {   // the coldest entries of other classes that stay above their own floor make room
                            int found = -1;
                            for (size_t j = prefix.size(); j-- > 0;) {
                                const uint32_t sj = static_cast<uint32_t>(model.experts[prefix[j]].body_bytes);
                                if (sj != sz && in_prefix[sj] > std::min(floor_n, in_all[sj])) { found = static_cast<int>(j); break; }
                            }
                            if (found < 0) break;
                            const uint32_t sj = static_cast<uint32_t>(model.experts[prefix[static_cast<size_t>(found)]].body_bytes);
                            freed += sj;
                            --in_prefix[sj];
                            out.push_back(prefix[static_cast<size_t>(found)]);
                            prefix.erase(prefix.begin() + found);
                        }
                        if (freed < sz) { rest.insert(rest.begin(), k); rest.insert(rest.begin(), out.rbegin(), out.rend()); changed = true; break; }
                        prefix.push_back(k);
                        ++in_prefix[sz];
                        ++have;
                        rest.insert(rest.begin(), out.rbegin(), out.rend());
                        changed = true;
                    }
                }
                if (changed) {
                    order = prefix;
                    order.insert(order.end(), rest.begin(), rest.end());
                    if (!opt.quiet) std::printf("q4lite tier: the placement keeps at least %zu experts of every slab size on the card so the swaps can pair them\n", floor_n);
                }
            }
        }
        uint64_t at = 0;
        I.starts.clear();
        for (uint32_t k : order) {
            I.starts.push_back(at);
            I.off[k] = at;
            at += model.experts[k].body_bytes;
            I.end[k] = at;
        }
        if (at != I.total) { err = "expert bytes do not add up to Section 4"; return false; }
    }
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&model.d_experts), n * sizeof(ExpertDesc));
    if (e == cudaSuccess) e = cudaMemcpy(model.d_experts, model.experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&I.d_tab), n * sizeof(void*));
    if (e != cudaSuccess) { err = cu_msg(e, "expert tables"); return false; }
    model.expert_bytes = I.total;

    // ---- the range and the card prefix
    total_chunks_ = static_cast<int64_t>((I.total + gran_ - 1) / gran_);
    if (!I.range.reserve(static_cast<uint64_t>(total_chunks_) * gran_)) { err = "could not reserve the expert address range"; return false; }
    size_t freeb = 0, totalb = 0;
    cudaMemGetInfo(&freeb, &totalb);
    uint64_t avail = freeb > opt.floor_bytes ? freeb - opt.floor_bytes : 0;
    if (opt.vram_cap_bytes) avail = std::min<uint64_t>(avail, opt.vram_cap_bytes);
    // (a plain comparison, not std::min<int64_t>: on Windows HIP clang's cuda_wrappers/algorithm min<long long> and MSVC's have the same mangled name)
    const int64_t fit_chunks = static_cast<int64_t>(avail / gran_);
    const int64_t want = fit_chunks < total_chunks_ ? fit_chunks : total_chunks_;
    if (want > 0) I.range.map_range(0, want, [] { return 0ull; });
    mapped_ = 0;
    while (mapped_ < total_chunks_ && I.range.mapped(mapped_)) ++mapped_;
    const uint64_t P = I.prefix_bytes(mapped_, gran_);

    // ---- which experts live where: the card prefix [0, P), pinned RAM [P, R) within the budget, the drive beyond R (the coldest ones).  Pinning fails soft (the owner's rule: RAM before the drive, but never
    // a crash): when the driver cannot pin the RAM tier (or the ring) the budget shrinks and the coldest experts of the RAM tier go to the drive instead.
    uint64_t budget = opt.ram_budget_bytes;
    uint64_t max_body0 = 0;
    for (size_t z = 0; z < n; ++z) max_body0 = std::max<uint64_t>(max_body0, model.experts[z].body_bytes);
    const uint64_t slab_align = (max_body0 + 4095) / 4096 * 4096;
    uint64_t R = I.total;
    for (int attempt = 0;; ++attempt) {
        R = I.total;
        I.arena_lo = 0;
        I.n_ssd = 0;
        std::fill(I.is_ssd.begin(), I.is_ssd.end(), 0);
        if (budget) {
            uint64_t lo_raw = P > opt.kv_reserve_bytes ? P - opt.kv_reserve_bytes : 0;   // the experts the KV can evict from the prefix need a home in RAM
            I.arena_lo = I.slab_floor(lo_raw);
            const uint64_t home = P - I.arena_lo;
            const uint64_t room = budget > home ? budget - home : 0;
            uint64_t want_R = std::min<uint64_t>(I.total, P + room);
            if (want_R < I.total) {   // some experts stay on the drive: the pinned ring (default 1024 slots, measured: 256 slots read 2.4 GiB and decoded 40.5 tok/s, 2048 read 0.9 GiB and decoded 48.1) comes out of the same budget
                const uint64_t ring_bytes = static_cast<uint64_t>(std::max<int>(cfg.n_exp, opt.ring_slots > 0 ? opt.ring_slots : 1024)) * slab_align;
                want_R = std::min<uint64_t>(I.total, P + (room > ring_bytes ? room - ring_bytes : 0));
            }
            if (want_R < I.total) {   // the last whole slab that ends within the budget
                R = P;
                for (size_t z = 0; z < n; ++z) if (I.end[z] <= want_R && I.end[z] > R) R = I.end[z];
                for (size_t z = 0; z < n; ++z) if (I.end[z] > R && I.end[z] > P) { I.is_ssd[z] = 1; ++I.n_ssd; }
            }
        }
        I.arena_hi = R;
        // the pinned copy behind the prefix (the drive's experts are left in the file), and the ring of the SSD tier
        bool ok = true;
        const char* what = "";
        I.arena_dev = nullptr;
        if (opt.test_pin_limit_bytes && R - I.arena_lo > opt.test_pin_limit_bytes) {
            e = cudaErrorMemoryAllocation;
        } else if (I.halo_uma) {
#if defined(STRATA_USE_HIP)
            unsigned int flags = hipHostMallocPortable | hipHostMallocMapped;
#ifdef hipHostMallocCoherent
            flags |= hipHostMallocCoherent;
#endif
            void* hp = nullptr;
            e = hipHostMalloc(&hp, static_cast<size_t>(R - I.arena_lo), flags);
            if (e == cudaSuccess) {
                I.arena = static_cast<uint8_t*>(hp);
                void* dp = nullptr;
                e = cudaHostGetDevicePointer(&dp, hp, 0);
                if (e == cudaSuccess) I.arena_dev = static_cast<uint8_t*>(dp);
                else { cudaFreeHost(I.arena); I.arena = nullptr; }
            }
#else
            e = cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(R - I.arena_lo));
#endif
        } else {
            e = cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(R - I.arena_lo));
        }
        if (e != cudaSuccess) { I.arena = nullptr; I.arena_dev = nullptr; (void) cudaGetLastError(); ok = false; what = "the RAM tier"; }
        if (ok && I.n_ssd) {
            I.align = 4096;
            I.stride = static_cast<size_t>(slab_align);
            I.slots = std::max<int>(cfg.n_exp, opt.ring_slots > 0 ? opt.ring_slots : 1024);   // a layer selects at most n_exp distinct experts; more slots keep the experts of earlier tokens
            if ((opt.test_pin_limit_bytes && I.stride * static_cast<size_t>(I.slots) > opt.test_pin_limit_bytes) || cudaMallocHost(reinterpret_cast<void**>(&I.ring), I.stride * static_cast<size_t>(I.slots)) != cudaSuccess) { I.ring = nullptr; (void) cudaGetLastError(); ok = false; what = "the ring of the SSD tier"; }
        }
        if (ok) break;
        if (I.arena) { cudaFreeHost(I.arena); I.arena = nullptr; I.arena_dev = nullptr; }
        if (mapped_ >= total_chunks_ && !I.n_ssd) break;   // everything fits on the card: the host copy is made when the first KV chunk asks (take)
        const uint64_t held = R - I.arena_lo + static_cast<uint64_t>(I.n_ssd ? I.stride * static_cast<size_t>(I.slots) : 0);
        if (attempt >= 14 || held < (256ull << 20)) {
            err = std::string("the driver could not pin RAM for ") + what + " (" + std::to_string(held >> 20) + " MiB); lower --ram-budget-mib or raise --ram-reserve-mib";
            return false;
        }
        budget = held - std::max<uint64_t>(held / 6, 512ull << 20);   // 15 % smaller, at least 512 MiB: the coldest experts of the RAM tier go to the drive
        std::fprintf(stderr, "q4lite tier: pinning %llu MiB of RAM failed for %s: the RAM tier shrinks to %llu MiB and the coldest experts stay on the drive\n", static_cast<unsigned long long>(held >> 20), what, static_cast<unsigned long long>(budget >> 20));
    }
    if (mapped_ >= total_chunks_ && !I.arena) err.clear();
    I.kv_reserve = opt.kv_reserve_bytes;
    if (!opt.quiet) {   // the slab size classes: the swaps pair slabs of the same size, so a class with nothing on the card cannot swap
        std::map<uint32_t, std::pair<int, int>> cls;
        for (size_t z = 0; z < n; ++z) { auto& c = cls[static_cast<uint32_t>(model.experts[z].body_bytes)]; ++c.first; if (I.end[z] <= P) ++c.second; }
        std::printf("q4lite tier: slab size classes (bytes: on the card / all):");
        for (const auto& c : cls) std::printf(" %u: %d / %d;", c.first, c.second.second, c.second.first);
        std::printf("\n");
    }
    if (I.n_ssd) {
        if (!I.df.open(opt.path, err)) { err = "the SSD tier cannot open " + opt.path + ": " + err; return false; }
        I.align = std::max<uint32_t>(4096, I.df.sector_alignment());
        if (I.stride % I.align != 0) { err = "the ring stride is not a multiple of the drive's sector size"; return false; }
        if (reinterpret_cast<uintptr_t>(I.ring) % I.align != 0) { err = "the pinned ring is not sector aligned"; return false; }
        I.slot_owner.assign(static_cast<size_t>(I.slots), -1);
        I.slot_stamp.assign(static_cast<size_t>(I.slots), 0);
    }
    void* stage = nullptr;
    e = cudaMallocHost(&stage, kStage);
    if (e != cudaSuccess) { err = cu_msg(e, "stage buffer"); return false; }
    {   // Section 4 is read in file order, in windows of up to 64 MiB; each slab goes to its place in the pool (card prefix) or the arena
        std::vector<uint32_t> by_file(n);
        std::iota(by_file.begin(), by_file.end(), 0u);
        std::sort(by_file.begin(), by_file.end(), [&](uint32_t a, uint32_t b) { return file_off[a] < file_off[b]; });
        uint8_t* st = static_cast<uint8_t*>(stage);
        size_t i = 0;
        while (i < n) {
            if (I.is_ssd[by_file[i]]) { ++i; continue; }
            const uint64_t w0 = file_off[by_file[i]];
            size_t j = i;
            uint64_t w1 = w0;
            while (j < n && !I.is_ssd[by_file[j]] && file_off[by_file[j]] == w1 && w1 + model.experts[by_file[j]].body_bytes - w0 <= kStage) { w1 += model.experts[by_file[j]].body_bytes; ++j; }
            if (j == i) { err = "slab larger than the staging window"; cudaFreeHost(stage); return false; }
            if (!f.reader().read_at(base + w0, st, static_cast<size_t>(w1 - w0), err)) { cudaFreeHost(stage); return false; }
            for (size_t a = i; a < j; ++a) {
                const uint32_t k = by_file[a];
                const uint8_t* src = st + (file_off[k] - w0);
                const size_t nb = static_cast<size_t>(model.experts[k].body_bytes);
                if (I.end[k] <= P) {
                    e = cudaMemcpy(I.range.base() + I.off[k], src, nb, cudaMemcpyHostToDevice);
                    if (e != cudaSuccess) { err = cu_msg(e, "expert upload"); cudaFreeHost(stage); return false; }
                } else {
                    std::memcpy(I.ap(I.off[k]), src, nb);
                }
            }
            i = j;
        }
    }
    cudaFreeHost(stage);
    if (!I.publish(P, err)) return false;
    model.d_slab_ptrs = I.d_tab;
    model.d_sec4 = I.range.base();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opt.quiet && I.n_ssd)
        std::printf("q4lite tier: %d experts (%.1f %%) stay in the model file (RAM budget %llu MiB): read through a pinned ring of %d slots when a layer selects them\n", I.n_ssd, 100.0 * I.n_ssd / static_cast<double>(n), static_cast<unsigned long long>(opt.ram_budget_bytes >> 20), I.slots);
    if (I.n_ssd) model.stager = this;
    if (!I.halo_uma && opt.swaps_per_round > 0 && I.arena) {   // the usage tracking: only where there is a RAM tier to swap with (the host copy exists; disabled on Strix Halo UMA where carve-out and GTT share LPDDR5X)
        I.swaps_per_round = opt.swaps_per_round;
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
        I.opt_cost_placement = opt.opt_cost_placement;
#endif
        I.usage_path = opt.usage_path;
        I.score.assign(n, 0.0f);
        if (I.longterm.size() != n) { I.longterm.assign(n, 0.0f); I.lt_tokens = 0.0f; }
        I.h_delta.assign(n, 0.0f);
        const bool ok = cudaMalloc(reinterpret_cast<void**>(&model.d_usage), n * sizeof(float)) == cudaSuccess && cudaMemset(model.d_usage, 0, n * sizeof(float)) == cudaSuccess &&
                        cudaMallocHost(reinterpret_cast<void**>(&I.swap_stage), slab_align) == cudaSuccess;
        if (ok) { I.track_on = true; model.tracker = this; }
        else { (void) cudaGetLastError(); std::fprintf(stderr, "q4lite tier: the usage tracking could not allocate its buffers: off\n"); }
    }
    else if (!opt.quiet) std::printf("q4lite tier: every expert is in VRAM or pinned RAM, nothing is read from the drive (RAM budget %llu MiB)\n", static_cast<unsigned long long>(opt.ram_budget_bytes >> 20));
    if (!opt.quiet)
        std::printf("q4lite tier: %lld of %lld MiB of experts on the card (%.1f %% of the experts), the rest in pinned RAM; floor %llu MiB, %.1f s\n", static_cast<long long>(P >> 20),
                    static_cast<long long>(I.total >> 20), 100.0 * resident_fraction(), static_cast<unsigned long long>(opt.floor_bytes >> 20), s);
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    if (!opt.live_policy.empty()) {
        if (!I.track_on || model.cfg.top_k <= 0 || model.cfg.n_layers <= 0 || model.cfg.n_exp <= 0) {
            err = "live opt policy requires an elastic GPU/host tier and route tracking";
            return false;
        }
        try { I.live_policy = opt::create_policy_by_name(opt.live_policy); }
        catch (const std::exception& ex) { err = ex.what(); return false; }
        if (I.live_policy->type() == opt::PolicyType::ORACLE) { err = "oracle requires future routes and is offline only"; return false; }
        I.live_cost = opt::HardwareCostCalibrator::preset_by_name("rtx4070ti");
        I.live_cost.avg_expert_bytes = I.total / n;
        I.live_top_k = model.cfg.top_k;
        I.live_layers = model.cfg.n_layers;
        I.live_recent.assign(n, 0.0f);
        const size_t count = static_cast<size_t>(I.live_top_k) * I.live_layers;
        if (cudaMallocHost(reinterpret_cast<void**>(&I.live_ids), count * sizeof(int)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void**>(&I.live_weights), count * sizeof(float)) != cudaSuccess ||
            cudaEventCreateWithFlags(&I.live_capture_ready, cudaEventDisableTiming) != cudaSuccess) {
            err = "could not allocate pinned live route buffers";
            return false;
        }
        I.live_layer_active.assign(I.live_layers, 0);
        I.live_has_active_dispatch = false;
        if (opt.live_async_dispatch) {
            const size_t pairs = static_cast<size_t>(Impl::dispatch_max_rows) * I.live_top_k;
            I.live_dest.assign(n, 0);
            I.live_workers.assign(I.live_layers, 1);
            I.live_slab_stride = slab_align;
            auto rc = cudaStreamCreateWithFlags(&I.live_dma, cudaStreamNonBlocking);
            if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&I.live_swap_ready, cudaEventDisableTiming);
            if (opt.live_calibration) {
                I.live_cost.max_cpu_workers = 8;  // actual dispatcher cap
                I.live_calibrator.reset(new opt::HardwareCostCalibrator(I.live_cost));
                if (rc == cudaSuccess) rc = cudaEventCreate(&I.live_dma_begin);
                if (rc == cudaSuccess) rc = cudaEventCreate(&I.live_dma_end);
            }
            I.live_stage_pairs = pairs;
            // Allocate only a single 1-slab GPU scratch for async swaps; allocate the
            // full multi-slab staging arena lazily only if CPU/DMA dispatch activates.
            if (rc == cudaSuccess) rc = cudaMalloc(&I.live_swap_temp, slab_align);
            if (rc == cudaSuccess) rc = cudaMallocHost(reinterpret_cast<void**>(&I.live_h_tab), I.n_exp * sizeof(void*));
            if (rc == cudaSuccess) rc = cudaMallocHost(reinterpret_cast<void**>(&I.live_dispatch_ids), pairs * sizeof(int));
            if (rc == cudaSuccess) rc = cudaMallocHost(reinterpret_cast<void**>(&I.live_dispatch_xr), Impl::dispatch_max_rows * model.cfg.D * sizeof(float));
            if (rc == cudaSuccess) rc = cudaMallocHost(reinterpret_cast<void**>(&I.live_dispatch_ye), pairs * model.cfg.D * sizeof(float));
            I.live_dma_ready.assign(pairs, nullptr);
            for (auto& ev : I.live_dma_ready)
                if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            if (rc != cudaSuccess) { err = cu_msg(rc, "opt-live dispatcher buffers"); return false; }
            if (cpu::rdna23_avx512_supported()) {
                auto pool = std::make_unique<cpu::Rdna23CpuMoePool>();
                if (pool->init(Impl::dispatch_max_rows, I.live_top_k, model.cfg.D, model.cfg.I_moe)) {
                    I.live_avx512_pool = std::move(pool);
                    I.live_avx512_slabs.resize(I.n_exp);
                    I.live_avx512_mask.resize(I.n_exp);
                    I.live_avx512_missed.resize(pairs);
                }
            }
            if (I.live_calibrator && !I.live_cost_probed && !I.probe_live_cost(nullptr, err)) return false;
        }
        if (!opt.live_trace.empty()) {
            if (std::filesystem::exists(opt.live_trace)) { err = "--opt-trace-out already exists"; return false; }
            I.live_trace.open(opt.live_trace);
            if (!I.live_trace) { err = "could not open --opt-trace-out"; return false; }
        }
    }
#endif
    return true;
}

double ElasticExperts::resident_fraction() const {
    if (!p_ || p_->n_exp_total == 0) return 0.0;
    return static_cast<double>(p_->resident_count(p_->prefix_bytes(mapped_, gran_))) / static_cast<double>(p_->n_exp_total);
}

// the coldest chunks of the card prefix leave: their experts are copied to the pinned arena first, the table points there, then the chunks are unmapped
bool ElasticExperts::take(int64_t n, std::vector<unsigned long long>& out) {
    Impl& I = *p_;
    if (n <= 0) return true;
    if (n > mapped_) return false;
    {
        const cudaError_t se = cudaDeviceSynchronize();             // nothing may read the chunks that go
        if (se != cudaSuccess) { std::fprintf(stderr, "q4lite elastic: the card reports %s before the KV takes its chunks\n", cudaGetErrorString(se)); return false; }
    }
    const int64_t new_mapped = mapped_ - n;
    uint64_t lo = I.prefix_bytes(new_mapped, gran_);
    const uint64_t hi = I.prefix_bytes(mapped_, gran_);
    if (!I.arena && bw::elastic_on()) {
        // Blackwell B7 fix: allocate ONLY the newly evicted slab range on host (0 duplicate bytes, no 23.3 GiB host-pin bomb!)
        const uint64_t seg_lo = I.slab_floor(lo);
        const uint64_t seg_hi = hi >= I.total ? I.total : I.slab_floor(hi);
        if (seg_hi > seg_lo) {
            uint8_t* seg_ptr = nullptr;
            if (cudaMallocHost(reinterpret_cast<void**>(&seg_ptr), static_cast<size_t>(seg_hi - seg_lo)) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            if (cudaMemcpy(seg_ptr, I.range.base() + seg_lo, static_cast<size_t>(seg_hi - seg_lo), cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaFreeHost(seg_ptr);
                return false;
            }
            I.evict_segs.push_back(Impl::EvictSeg{seg_lo, seg_hi, seg_ptr});
        }
        std::string err;
        if (!I.publish(lo, err)) return false;
        for (int64_t i = mapped_ - 1; i >= new_mapped; --i) {
            const unsigned long long h = I.range.unmap(i);
            if (h) out.push_back(h);
        }
        mapped_ = new_mapped;
        evicted_ += static_cast<uint64_t>(n);
        return true;
    }
    if (!I.arena) {                      // everything was on the card: the host copy is made now, of the whole prefix (one device-to-host pass)
        I.arena_dev = nullptr;
        cudaError_t ae = cudaSuccess;
        if (I.halo_uma) {
#if defined(STRATA_USE_HIP)
            unsigned int flags = hipHostMallocPortable | hipHostMallocMapped;
#ifdef hipHostMallocCoherent
            flags |= hipHostMallocCoherent;
#endif
            void* hp = nullptr;
            ae = hipHostMalloc(&hp, static_cast<size_t>(I.total), flags);
            if (ae == cudaSuccess) {
                I.arena = static_cast<uint8_t*>(hp);
                void* dp = nullptr;
                ae = cudaHostGetDevicePointer(&dp, hp, 0);
                if (ae == cudaSuccess) I.arena_dev = static_cast<uint8_t*>(dp);
                else { cudaFreeHost(I.arena); I.arena = nullptr; }
            }
#else
            ae = cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(I.total));
#endif
        } else {
            ae = cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(I.total));
        }
        if (ae != cudaSuccess) { I.arena = nullptr; I.arena_dev = nullptr; (void) cudaGetLastError(); return false; }
        I.arena_lo = 0;
        I.arena_hi = I.total;
        lo = 0;
    }
    lo = I.slab_floor(lo);               // a slab cut by the chunk boundary goes whole
    if (lo < I.arena_lo) return false;   // the pinned home of the card prefix (--ram-budget-mib) is used up
    // a slab cut by the TOP of the card prefix is on the host already (its card part was never written): only whole slabs below it are copied
    const uint64_t hi_copy = hi >= I.total ? I.total : I.slab_floor(hi);
    if (hi_copy > lo) {
        cudaError_t e = cudaMemcpy(I.ap(lo), I.range.base() + lo, static_cast<size_t>(hi_copy - lo), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return false;
    }
    lo = I.prefix_bytes(new_mapped, gran_);
    std::string err;
    if (!I.publish(lo, err)) return false;
    for (int64_t i = mapped_ - 1; i >= new_mapped; --i) {
        const unsigned long long h = I.range.unmap(i);
        if (h) out.push_back(h);
    }
    mapped_ = new_mapped;
    evicted_ += static_cast<uint64_t>(n);
    return true;
}

// chunks come back (the context ended): the hottest experts of the host copy return to the card
void ElasticExperts::give(const std::vector<unsigned long long>& chunks) {
    Impl& I = *p_;
    cudaDeviceSynchronize();
    size_t used = 0;
    while (used < chunks.size() && mapped_ < total_chunks_ && (I.arena || !I.evict_segs.empty())) {
        const unsigned long long h = chunks[used];
        if (!I.range.map_range(mapped_, mapped_ + 1, [h] { return h; })) break;
        const uint64_t chunk_lo = static_cast<uint64_t>(mapped_) * gran_, hi = std::min<uint64_t>(I.total, chunk_lo + gran_);
        const uint64_t lo = I.slab_floor(chunk_lo);   // the part of a slab cut by the boundary that lies in the chunk below was never written to the card
        if (!I.arena) {
            // Restore bytes from incremental evicted host segments (Blackwell B7 fix)
            bool ok = true;
            for (const auto& sg : I.evict_segs) {
                const uint64_t ov_lo = std::max(lo, sg.lo);
                const uint64_t ov_hi = std::min(hi, sg.hi);
                if (ov_hi > ov_lo) {
                    if (cudaMemcpy(I.range.base() + ov_lo, sg.ptr + (ov_lo - sg.lo), static_cast<size_t>(ov_hi - ov_lo), cudaMemcpyHostToDevice) != cudaSuccess) { ok = false; break; }
                }
            }
            if (!ok) { I.range.unmap(mapped_); break; }
            ++mapped_;
            ++used;
            ++promoted_;
            continue;
        }
        const uint64_t hi_c = std::min<uint64_t>(hi, I.arena_hi);   // the part beyond the RAM budget (the drive's experts) is not promoted
        if (lo < I.arena_lo || hi_c <= lo) { I.range.unmap(mapped_); break; }
        if (cudaMemcpy(I.range.base() + lo, I.ap(lo), static_cast<size_t>(hi_c - lo), cudaMemcpyHostToDevice) != cudaSuccess) {
            I.range.unmap(mapped_);
            break;
        }
        ++mapped_;
        ++used;
        ++promoted_;
    }
    if (!I.arena && !I.evict_segs.empty()) {
        const uint64_t new_prefix = I.prefix_bytes(mapped_, gran_);
        // Free any incremental host segment now completely back on the card
        for (size_t i = 0; i < I.evict_segs.size();) {
            if (I.evict_segs[i].hi <= new_prefix) {
                if (I.evict_segs[i].ptr) cudaFreeHost(I.evict_segs[i].ptr);
                I.evict_segs.erase(I.evict_segs.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }
    for (size_t i = used; i < chunks.size(); ++i) core::vmm_chunk_free(chunks[i]);
    std::string err;
    I.publish(I.prefix_bytes(mapped_, gran_), err);
}


// ExpertTracker: every few dozen forward() calls the stream is synchronised, the routed-expert counts are read and cleared, the decayed scores updated, and hot experts of the RAM tier are swapped
// with cold experts of the card prefix (same slab size, so the slots stay as they are).  The expert on the card goes to the RAM tier's slot first (device to host), then the hot one is copied in.
bool ElasticExperts::tick(int n_tokens, cudaStream_t s, std::string& err) {
    Impl& I = *p_;
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    if (I.live_policy) {
        I.tokens_pending += I.prev_n;
        I.prev_n = n_tokens;
        if (I.live_steady_native) {
            I.live_capture = false;
            if (++I.live_step % 32 == 0) return run_live_global_promote(s, err);
            return true;
        }
        if (I.live_complete && !run_live_policy(s, err)) return false;
        I.live_complete = false;
        I.live_capture = !I.live_steady_native && (++I.live_step % 32 == 0);
        return true;  // d_usage is harvested inside run_live_policy(); skip duplicate 32-call sync below
    }
#endif
    if (!I.track_on) return true;
    I.tokens_pending += I.prev_n;
    I.prev_n = n_tokens;
    ++I.calls_since;
    if (I.calls_since < 32 && I.tokens_pending < 256) return true;
    const size_t n = static_cast<size_t>(I.n_exp_total);
    cudaError_t e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) e = cudaMemcpy(I.h_delta.data(), I.m->d_usage, n * sizeof(float), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemset(I.m->d_usage, 0, n * sizeof(float));
    if (e != cudaSuccess) { err = cu_msg(e, "usage tracking"); return false; }
    const float tk = static_cast<float>(I.tokens_pending);
    const float ds = std::pow(kDecayShort, tk), dl = std::pow(kDecayLong, tk);
    const uint64_t prefix = I.prefix_bytes(mapped_, gran_);
    double picks = 0, on_card = 0;
    for (size_t k = 0; k < n; ++k) {
        const float d = I.h_delta[k];
        I.score[k] = I.score[k] * ds + d;
        I.longterm[k] = I.longterm[k] * dl + d;
        picks += d;
        if (I.end[k] <= prefix) on_card += d;
    }
    I.lt_tokens = I.lt_tokens * dl + tk;
    I.tokens_seen += I.tokens_pending;
    I.picks += static_cast<uint64_t>(picks);
    I.picks_card += static_cast<uint64_t>(on_card);
    I.picks_last = static_cast<uint64_t>(picks);
    I.picks_card_last = static_cast<uint64_t>(on_card);
    if (I.rounds == 0) { I.picks_first = static_cast<uint64_t>(picks); I.picks_card_first = static_cast<uint64_t>(on_card); }
    ++I.rounds;
    I.tokens_pending = 0;
    I.calls_since = 0;
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    if (I.live_policy) return true;  // Never mix upstream's placement decisions into the new policy mode.
#endif
    if (I.swaps_per_round <= 0 || I.tokens_seen < 16) return true;

    // candidates by slab size: card experts of the prefix (not the tail the KV may still take), RAM-tier experts of the pinned copy
    const uint64_t eff_kv_res = bw::elastic_on() ? std::min<uint64_t>(I.kv_reserve, prefix / 4) : I.kv_reserve;
    const uint64_t cardlim = prefix > eff_kv_res ? prefix - eff_kv_res : 0;
    std::map<uint32_t, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> cls;   // size -> (card, host)
    for (size_t k = 0; k < n; ++k) {
        if (!I.is_ssd.empty() && I.is_ssd[k]) continue;
        const uint32_t sz = static_cast<uint32_t>(I.m->experts[k].body_bytes);
        if (I.end[k] <= cardlim) cls[sz].first.push_back(static_cast<uint32_t>(k));
        else if (I.off[k] >= prefix && I.end[k] <= I.arena_hi) cls[sz].second.push_back(static_cast<uint32_t>(k));
    }
    int done = 0;
    for (auto& kv : cls) {
        auto& card = kv.second.first;
        auto& host = kv.second.second;
        std::sort(card.begin(), card.end(), [&](uint32_t a, uint32_t b) { return I.score[a] < I.score[b]; });
        std::sort(host.begin(), host.end(), [&](uint32_t a, uint32_t b) { return I.score[a] > I.score[b]; });
        for (size_t i = 0; i < card.size() && i < host.size() && done < I.swaps_per_round; ++i) {
            const uint32_t A = card[i], B = host[i];
            if (!(I.score[B] >= 1.0f && I.score[B] > I.score[A] * 1.5f + 0.5f)) break;
            const size_t sz = static_cast<size_t>(kv.first);
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
            std::chrono::steady_clock::time_point opt_copy_start;
            if (I.opt_cost_placement) {
                ++I.opt_attempted;
                const auto gate = opt::elastic_placement_estimate(sz, I.score[A], I.score[B], tk);
                if (!gate.admit) {
                    ++I.opt_rejected;
                    // Within a size class later pairs have no larger score surplus.
                    break;
                }
                opt_copy_start = std::chrono::steady_clock::now();
            }
#endif
            std::memcpy(I.swap_stage, I.ap(I.off[B]), sz);                                                    // the hot expert's bytes out of the RAM tier
            e = cudaMemcpy(I.ap(I.off[B]), I.range.base() + I.off[A], sz, cudaMemcpyDeviceToHost);             // the cold expert from the card into that slot
            if (e == cudaSuccess) e = cudaMemcpy(I.range.base() + I.off[A], I.swap_stage, sz, cudaMemcpyHostToDevice);   // the hot expert into the card slot
            if (e != cudaSuccess) { err = cu_msg(e, "expert swap"); return false; }
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
            if (I.opt_cost_placement)
                I.opt_copy_us += std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - opt_copy_start).count();
#endif
            std::swap(I.off[A], I.off[B]);
            std::swap(I.end[A], I.end[B]);
            ++done;
        }
    }
    if (done) {
        if (!I.publish(prefix, err)) return false;
        I.swaps += static_cast<uint64_t>(done);
    }
    return true;
}

bool ElasticExperts::live_policy_enabled() const {
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    return p_->live_policy != nullptr;
#else
    return false;
#endif
}

bool ElasticExperts::needs_eager_step() const {
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    return p_->live_policy != nullptr && (p_->live_capture || p_->live_has_active_dispatch);
#else
    return false;
#endif
}

bool ElasticExperts::dispatch_live_layer(int layer, int N, const int* ids, const float* xr, float* gu,
                                         float* act, float* ye, cudaStream_t s, bool& handled, std::string& err) {
    handled = false;
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    Impl& I = *p_;
    if (!I.live_dma || !I.live_has_active_dispatch || layer < 0 || layer >= I.live_layers ||
        !I.live_layer_active[layer] || N < 1 || N > Impl::dispatch_max_rows) return true;
    const int E = I.n_exp, K = I.live_top_k, D = I.m->cfg.D, F = I.m->cfg.I_moe;
    const int base = layer * E, P = N * K;
    auto rc = cudaMemcpyAsync(I.live_dispatch_ids, ids, P * sizeof(int), cudaMemcpyDeviceToHost, s);
    if (rc == cudaSuccess) rc = cudaMemcpyAsync(I.live_dispatch_xr, xr, N * D * sizeof(float), cudaMemcpyDeviceToHost, s);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(s);  // one fence for real router IDs and activation, not once per expert.
    if (rc != cudaSuccess) { err = cu_msg(rc, "opt-dispatch: router/activation"); return false; }
    I.flush_live_measurements();
    std::vector<int> cpu_pairs;
    std::vector<int> gpu_pairs;
    std::map<int, size_t> staged;
    uint64_t host_pair_bytes = 0, mapped_pair_bytes = 0;
    std::vector<std::vector<opt::ExpertKey>> token_keys(N);
    for (int j=0; j<P; ++j) {
        const int k=I.live_dispatch_ids[j];
        if (k < 0 || k >= E) { err = "opt-dispatch: invalid expert id"; return false; }
        const auto id = static_cast<size_t>(base+k);
        const bool host = I.m->expert_in_vram[id] == 0 && I.h_tab[id];
        const auto dest = I.live_dest[id];
        if (host) host_pair_bytes += I.m->experts[id].body_bytes;
        if (host && dest == 2) cpu_pairs.push_back(j);
        else {
            gpu_pairs.push_back(j);
            if (host && dest == 1) {
                staged.emplace(k, 0);
                token_keys[j/K].push_back({static_cast<uint16_t>(layer), static_cast<uint16_t>(k)});
            } else if (host) mapped_pair_bytes += I.m->experts[id].body_bytes;
        }
    }
    if (cpu_pairs.empty() && staged.empty()) return true;
    const auto idx = [&](int j) { return I.live_dispatch_ids[j]; };
    const size_t workers = std::min<size_t>(cpu_pairs.size(), std::clamp<uint16_t>(I.live_workers[layer], 1, 8));
    // The horizon planner only has the last sampled route. Recheck it on
    // the actual batch, charging exactly one slab transfer per unique key.
    if (I.live_cost.has_q4_measurements()) {
        uint64_t staged_bytes = 0;
        for (const auto& e : staged) staged_bytes += I.m->experts[base+e.first].body_bytes;
        std::array<double,8> work{};
        for (size_t j=0; j<cpu_pairs.size(); ++j)
            work[j%workers] += I.live_cost.estimate_cpu_pool_us(I.m->experts[base+idx(cpu_pairs[j])].body_bytes, 1);
        const double alternative = I.live_cost.q4_dispatched_layer_us(gpu_pairs.size(), mapped_pair_bytes,
            staged_bytes, staged.size(), cpu_pairs.size(), *std::max_element(work.begin(),work.end()));
        if (I.live_cost.q4_layer_us(P,host_pair_bytes) <= alternative + 5.0) {
            ++I.live_native_batch_fallbacks;
            return true;
        }
    }
    if (!I.ensure_live_stage_buffers(err)) return false;
    handled = true;
    std::copy_n(I.h_tab+base, E, I.live_h_tab);
    const auto ranked = opt::UnifiedMemoryArbiter::rank_by_multi_token_reuse(token_keys, I.live_cost.avg_expert_bytes);
    opt::AsyncTransferScheduler tickets(I.live_cost.pcie_h2d_gbps, I.live_cost.pcie_transfer_overhead_us);
    opt::ExpertTaskDag dag;
    std::map<int,uint32_t> dma_nodes;
    std::map<uint32_t,int> compute_nodes;
    std::vector<uint32_t> deps;
    size_t slot = 0;
    uint64_t timed_bytes = 0;
    // Reuse the timing events only after the previous pair was consumed.
    const bool time_dma = I.live_calibrator && !ranked.empty() && I.live_pending_dma == 0;
    if (time_dma) {
        rc = cudaEventRecord(I.live_dma_begin, I.live_dma);
        if (rc != cudaSuccess) { err = cu_msg(rc, "opt-calibration: dma start"); return false; }
    }
    for (const auto& item : ranked) {
        const int expert = item.key.expert_id;
        const auto old = I.h_tab[base+expert];
        const size_t bytes = I.m->experts[base+expert].body_bytes;
        timed_bytes += bytes;
        const uint64_t allocated = I.live_slab_stride;
        if (bytes > allocated || slot >= I.live_dma_ready.size()) { err = "opt-dispatch: bad staging capacity"; return false; }
        auto* dst = I.live_gpu_stage + slot * allocated;
        const auto t = tickets.submit_transfer(item.key, bytes, 0.0);
        rc = cudaMemcpyAsync(dst, old, bytes, cudaMemcpyHostToDevice, I.live_dma);
        if (rc == cudaSuccess) rc = cudaEventRecord(I.live_dma_ready[slot], I.live_dma);
        if (rc != cudaSuccess) { err = cu_msg(rc, "opt-dispatch: expert DMA"); return false; }
        dma_nodes[expert] = dag.add_node(opt::DagNodeKind::PCIE_DMA, item.key, t.ready_time_us - t.submit_time_us);
        I.live_h_tab[expert] = dst;
        staged[expert] = slot++;
        I.live_reused += item.token_reuse_count - 1;
    }
    I.live_staged_slabs += slot;
    if (time_dma) {
        rc = cudaEventRecord(I.live_dma_end, I.live_dma);
        if (rc != cudaSuccess) { err = cu_msg(rc, "opt-calibration: dma end"); return false; }
        I.live_pending_dma = static_cast<uint32_t>(slot);
        I.live_pending_dma_bytes = timed_bytes;
    }
    if (I.live_cost.has_q4_measurements() && cpu_pairs.empty()) {
        // The all-GPU candidate was priced as a batch: do not turn it into
        // three launches per pair. Waiting on the last DMA also covers prior
        // slabs on that stream.
        rc = cudaMemcpyAsync(const_cast<uint8_t**>(I.live_d_tab+base), I.live_h_tab, E*sizeof(void*), cudaMemcpyHostToDevice, s);
        if (rc == cudaSuccess) rc = cudaStreamWaitEvent(s,I.live_dma_ready[slot-1],0);
        if (rc != cudaSuccess) { err = cu_msg(rc,"opt-dispatch: batched slab table"); return false; }
        gpu::moe_gu(I.m->d_sec4,I.m->d_experts,base,ids,N,K,E,D,F,xr,false,gu,s,I.live_d_tab);
        gpu::moe_act(I.m->d_sec4,I.m->d_experts,base,ids,gu,N,K,F,0.0f,false,act,false,s,I.live_d_tab);
        gpu::moe_dn(I.m->d_sec4,I.m->d_experts,base,ids,N,K,E,D,F,act,false,ye,s,I.live_d_tab);
        for (int j : gpu_pairs) I.live_pcie_executed += staged.count(idx(j));
        ++I.live_dag_layers;
        return true;
    }
    // Run CPU-resident experts in parallel with the real CUDA work using the
    // persistent worker pool (or AVX-512 SIMD pool when supported); zero per-layer thread creation.
    std::array<double,8> work_us{};
    std::array<uint64_t,8> work_bytes{};
    if (!cpu_pairs.empty()) {
        if (I.live_avx512_pool) {
            std::fill(I.live_avx512_mask.begin(), I.live_avx512_mask.end(), uint8_t{0});
            uint64_t total_cpu_bytes = 0;
            for (int j : cpu_pairs) {
                const int k = idx(j);
                const auto& d = I.m->experts[base+k];
                I.live_avx512_slabs[k] = {I.h_tab[base+k], d.gu_code, d.dn_code, static_cast<uint32_t>(d.dn_off)};
                I.live_avx512_mask[k] = 1;
                total_cpu_bytes += d.body_bytes;
            }
            I.live_cpu_pool.submit(1, [&, total_cpu_bytes](size_t) {
                const auto start = std::chrono::steady_clock::now();
                I.live_avx512_pool->run_layer(I.live_avx512_slabs.data(), E, I.live_dispatch_ids, N, K, D, F,
                                              I.live_dispatch_xr, I.live_dispatch_ye, I.live_avx512_missed.data(),
                                              I.live_avx512_mask.data());
                work_us[0] = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                work_bytes[0] = total_cpu_bytes;
            });
        } else {
            I.live_cpu_pool.submit(workers, [&](size_t w) {
                const auto start = std::chrono::steady_clock::now();
                for (size_t i=w; i<cpu_pairs.size(); i+=workers) {
                    const int j=cpu_pairs[i], k=idx(j);
                    const auto& d=I.m->experts[base+k];
                    cpu::ExpertSlab slab{I.h_tab[base+k], d.gu_code, d.dn_code, static_cast<uint32_t>(d.dn_off)};
                    cpu::expert_forward(slab, D, F, I.live_dispatch_xr + (j/K)*D, 0.0f, false,
                                        false, I.live_dispatch_ye + j*D);
                    work_bytes[w] += d.body_bytes;
                }
                work_us[w] = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            });
        }
    }
    for (const int j : cpu_pairs) {
        const opt::ExpertKey key{static_cast<uint16_t>(layer),static_cast<uint16_t>(idx(j))};
        deps.push_back(dag.add_node(opt::DagNodeKind::EXPERT_COMPUTE, key,
            I.live_cost.estimate_cpu_pool_us(I.m->experts[base+idx(j)].body_bytes, std::max<size_t>(1,workers))));
    }
    for (const int j : gpu_pairs) {
        const int k=idx(j);
        std::vector<uint32_t> local_deps;
        if (const auto it=dma_nodes.find(k); it!=dma_nodes.end()) local_deps.push_back(it->second);
        const opt::ExpertKey key{static_cast<uint16_t>(layer), static_cast<uint16_t>(k)};
        const auto node=dag.add_node(opt::DagNodeKind::EXPERT_COMPUTE,key,
              I.live_cost.estimate_gpu_resident_us(I.m->experts[base+k].body_bytes),local_deps);
        compute_nodes.emplace(node,j); deps.push_back(node);
    }
    dag.add_node(opt::DagNodeKind::LAYER_REDUCE,{static_cast<uint16_t>(layer),0},0.0,deps);
    const auto schedule=dag.schedule_and_compare();
    rc = cudaMemcpyAsync(const_cast<uint8_t**>(I.live_d_tab+base), I.live_h_tab, E*sizeof(void*), cudaMemcpyHostToDevice, s);
    if (rc != cudaSuccess) { err = cu_msg(rc, "opt-dispatch: slab table"); return false; }
    for (const auto node : schedule.execution_order) {
        const auto it=compute_nodes.find(node);
        if (it==compute_nodes.end()) continue;
        const int j=it->second,k=idx(j);
        if (const auto st=staged.find(k); st!=staged.end()) {
            rc=cudaStreamWaitEvent(s,I.live_dma_ready[st->second],0);
            if (rc!=cudaSuccess) { err=cu_msg(rc,"opt-dispatch: waiting for CUDA expert DMA"); return false; }
            ++I.live_pcie_executed;
        }
        // Preserve the original float accumulation and the original top-k
        // position, so the normal layer reduction receives identical inputs.
        gpu::moe_gu(I.m->d_sec4,I.m->d_experts,base,ids+j,1,1,E,D,F,xr+(j/K)*D,false,gu+j*2*F,s,I.live_d_tab);
        gpu::moe_act(I.m->d_sec4,I.m->d_experts,base,ids+j,gu+j*2*F,1,1,F,0.0f,false,act+j*F,false,s,I.live_d_tab);
        gpu::moe_dn(I.m->d_sec4,I.m->d_experts,base,ids+j,1,1,E,D,F,act+j*F,false,ye+j*D,s,I.live_d_tab);
    }
    if (!cpu_pairs.empty()) I.live_cpu_pool.wait();
    if (I.live_calibrator && !cpu_pairs.empty()) {
        I.live_calibrator->observe_q4_cpu(std::accumulate(work_bytes.begin(),work_bytes.end(),uint64_t{0}),
                                         std::accumulate(work_us.begin(),work_us.end(),0.0));
        I.live_cost = I.live_calibrator->model();
        ++I.live_cpu_observations;
    }
    for (const auto j : cpu_pairs) {
        rc=cudaMemcpyAsync(ye+j*D,I.live_dispatch_ye+j*D,D*sizeof(float),cudaMemcpyHostToDevice,s);
        if (rc!=cudaSuccess) { err=cu_msg(rc,"opt-dispatch: CPU expert result"); return false; }
        ++I.live_cpu_executed;
    }
    ++I.live_dag_layers;
#else
    (void)layer; (void)N; (void)ids; (void)xr; (void)gu; (void)act; (void)ye; (void)s; (void)err;
#endif
    return true;
}

bool ElasticExperts::wants_live_routes() const {
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    return p_->live_capture;
#else
    return false;
#endif
}

bool ElasticExperts::capture_live_route(int layer, const int* ids, const float* weights, cudaStream_t s, std::string& err) {
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    Impl& I = *p_;
    if (!I.live_capture) return true;
    const size_t offset = static_cast<size_t>(layer) * I.live_top_k;
    auto rc = cudaMemcpyAsync(I.live_ids + offset, ids, I.live_top_k * sizeof(int), cudaMemcpyDeviceToHost, s);
    if (rc == cudaSuccess)
        rc = cudaMemcpyAsync(I.live_weights + offset, weights, I.live_top_k * sizeof(float), cudaMemcpyDeviceToHost, s);
    if (rc == cudaSuccess && layer + 1 == I.live_layers && I.live_capture_ready)
        rc = cudaEventRecord(I.live_capture_ready, s);
    if (rc != cudaSuccess) { err = cu_msg(rc, "opt-live routing copy"); return false; }
    I.live_complete = layer + 1 == I.live_layers;
#else
    (void)layer; (void)ids; (void)weights; (void)s; (void)err;
#endif
    return true;
}

bool ElasticExperts::run_live_global_promote(cudaStream_t s, std::string& err) {
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    Impl& I = *p_;
    if (!I.track_on || !I.m->d_usage) return true;
    const uint64_t prefix = I.prefix_bytes(mapped_, gran_);
    const uint64_t reserve = bw::elastic_on() ? std::min<uint64_t>(I.kv_reserve, prefix / 4) : I.kv_reserve;
    const uint64_t cap = prefix > reserve ? prefix - reserve : 0;
    const size_t n_tot = static_cast<size_t>(I.n_exp_total);
    cudaError_t ue = cudaMemcpyAsync(I.h_delta.data(), I.m->d_usage, n_tot * sizeof(float), cudaMemcpyDeviceToHost, s);
    if (ue == cudaSuccess) ue = cudaMemsetAsync(I.m->d_usage, 0, n_tot * sizeof(float), s);
    if (ue == cudaSuccess) ue = cudaStreamSynchronize(s);
    if (ue != cudaSuccess) { err = cu_msg(ue, "opt-live steady usage readback"); return false; }
    const float tk = static_cast<float>(std::max(1.0, I.tokens_pending));
    const float ds = std::pow(kDecayShort, tk), dl = std::pow(kDecayLong, tk);
    double picks = 0, on_card = 0;
    for (size_t k = 0; k < n_tot; ++k) {
        const float d = I.h_delta[k];
        I.score[k] = I.score[k] * ds + d;
        I.longterm[k] = I.longterm[k] * dl + d;
        picks += d;
        if (I.end[k] <= prefix) on_card += d;
    }
    I.lt_tokens = I.lt_tokens * dl + tk;
    I.tokens_seen += I.tokens_pending;
    I.picks += static_cast<uint64_t>(picks);
    I.picks_card += static_cast<uint64_t>(on_card);
    I.picks_last = static_cast<uint64_t>(picks);
    I.picks_card_last = static_cast<uint64_t>(on_card);
    if (I.rounds == 0) { I.picks_first = static_cast<uint64_t>(picks); I.picks_card_first = static_cast<uint64_t>(on_card); }
    ++I.rounds;
    I.tokens_pending = 0;
    I.calls_since = 0;
    if (I.swaps_per_round <= 0 || I.tokens_seen < 16) return true;
    const auto can_admit = [&](size_t k) {
        return (I.is_ssd.empty() || !I.is_ssd[k]) && I.off[k] >= std::max(prefix, I.arena_lo) && I.end[k] <= I.arena_hi;
    };
    std::map<uint32_t, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> cls;
    for (size_t k = 0; k < n_tot; ++k) {
        if (!I.is_ssd.empty() && I.is_ssd[k]) continue;
        const uint32_t sz = static_cast<uint32_t>(I.m->experts[k].body_bytes);
        if (I.end[k] <= cap) cls[sz].first.push_back(static_cast<uint32_t>(k));
        else if (can_admit(k)) cls[sz].second.push_back(static_cast<uint32_t>(k));
    }
    bool changed = false;
    bool swap_dma_fenced = false;
    int g_done = 0;
    for (auto& kv : cls) {
        auto& card = kv.second.first;
        auto& host = kv.second.second;
        if (card.empty() || host.empty()) continue;
        std::sort(card.begin(), card.end(), [&](uint32_t a, uint32_t b) { return I.score[a] < I.score[b]; });
        std::sort(host.begin(), host.end(), [&](uint32_t a, uint32_t b) { return I.score[a] > I.score[b]; });
        for (size_t i = 0; i < card.size() && i < host.size() && g_done < I.swaps_per_round; ++i) {
            const uint32_t A = card[i], B = host[i];
            if (!(I.score[B] >= 1.0f && I.score[B] > I.score[A] * 1.5f + 0.5f)) break;
            const size_t sz = static_cast<size_t>(kv.first);
            cudaError_t e = cudaSuccess;
            if (I.live_dma && I.live_swap_temp) {
                if (!swap_dma_fenced) {
                    e = cudaEventRecord(I.live_swap_ready, s);
                    if (e == cudaSuccess) e = cudaStreamWaitEvent(I.live_dma, I.live_swap_ready, 0);
                    swap_dma_fenced = (e == cudaSuccess);
                }
                auto* gpu = I.range.base() + I.off[A];
                auto* hptr = I.ap(I.off[B]);
                if (e == cudaSuccess) e = cudaMemcpyAsync(I.live_swap_temp, gpu, sz, cudaMemcpyDeviceToDevice, I.live_dma);
                if (e == cudaSuccess) e = cudaMemcpyAsync(gpu, hptr, sz, cudaMemcpyHostToDevice, I.live_dma);
                if (e == cudaSuccess) e = cudaMemcpyAsync(hptr, I.live_swap_temp, sz, cudaMemcpyDeviceToHost, I.live_dma);
                if (e == cudaSuccess) ++I.live_zero_host_swaps;
            } else {
                std::memcpy(I.swap_stage, I.ap(I.off[B]), sz);
                e = cudaMemcpy(I.ap(I.off[B]), I.range.base() + I.off[A], sz, cudaMemcpyDeviceToHost);
                if (e == cudaSuccess) e = cudaMemcpy(I.range.base() + I.off[A], I.swap_stage, sz, cudaMemcpyHostToDevice);
            }
            if (e != cudaSuccess) { err = cu_msg(e, "opt-live steady global swap"); return false; }
            std::swap(I.off[A], I.off[B]);
            std::swap(I.end[A], I.end[B]);
            ++I.swaps;
            ++I.live_swaps;
            ++g_done;
            changed = true;
        }
    }
    if (changed) {
        if (I.live_dma && I.live_swap_temp) {
            cudaError_t rc = cudaEventRecord(I.live_swap_ready, I.live_dma);
            if (rc == cudaSuccess) rc = cudaStreamWaitEvent(s, I.live_swap_ready, 0);
            if (rc != cudaSuccess) { err = cu_msg(rc, "opt-live steady swap fence"); return false; }
            if (!I.publish(prefix, err, s)) return false;
        } else {
            if (!I.publish(prefix, err)) return false;
        }
    }
#else
    (void)s; (void)err;
#endif
    return true;
}

bool ElasticExperts::run_live_policy(cudaStream_t s, std::string& err) {
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    Impl& I = *p_;
    if (!I.drain_ssd_inflight(s, err)) return false;
    auto rc = I.live_capture_ready ? cudaEventSynchronize(I.live_capture_ready) : cudaStreamSynchronize(s);
    if (rc != cudaSuccess) { err = cu_msg(rc, "opt-live synchronize"); return false; }
    I.flush_live_measurements();
    if (I.live_calibrator && !I.live_cost_probed && !I.probe_live_cost(s, err)) return false;
    bool swap_dma_fenced = false;
    const uint64_t prefix = I.prefix_bytes(mapped_, gran_);
    const uint64_t reserve = bw::elastic_on() ? std::min<uint64_t>(I.kv_reserve, prefix / 4) : I.kv_reserve;
    const uint64_t cap = prefix > reserve ? prefix - reserve : 0;
    const int E = I.n_exp;
    const auto index = [E](opt::ExpertKey k) { return static_cast<size_t>(k.layer_id) * E + k.expert_id; };
    const auto valid = [&I, E](opt::ExpertKey k) { return k.layer_id < I.live_layers && k.expert_id < E; };
    const auto can_admit = [&](size_t k) {
        return (I.is_ssd.empty() || !I.is_ssd[k]) && I.off[k] >= std::max(prefix, I.arena_lo) && I.end[k] <= I.arena_hi;
    };
    // Harvest all-token GPU usage counters (d_usage) without an extra stream sync
    // so swap decisions use true all-token hotness instead of a single sampled token.
    if (I.track_on && I.m->d_usage) {
        const size_t n_tot = static_cast<size_t>(I.n_exp_total);
        cudaError_t ue = cudaMemcpyAsync(I.h_delta.data(), I.m->d_usage, n_tot * sizeof(float), cudaMemcpyDeviceToHost, s);
        if (ue == cudaSuccess) ue = cudaMemsetAsync(I.m->d_usage, 0, n_tot * sizeof(float), s);
        if (ue == cudaSuccess) ue = cudaStreamSynchronize(s);
        if (ue != cudaSuccess) { err = cu_msg(ue, "opt-live usage readback"); return false; }
        const float tk = static_cast<float>(std::max(1.0, I.tokens_pending));
        const float ds = std::pow(kDecayShort, tk), dl = std::pow(kDecayLong, tk);
        double picks = 0, on_card = 0;
        for (size_t k = 0; k < n_tot; ++k) {
            const float d = I.h_delta[k];
            I.score[k] = I.score[k] * ds + d;
            I.longterm[k] = I.longterm[k] * dl + d;
            picks += d;
            if (I.end[k] <= prefix) on_card += d;
        }
        I.lt_tokens = I.lt_tokens * dl + tk;
        I.tokens_seen += I.tokens_pending;
        I.picks += static_cast<uint64_t>(picks);
        I.picks_card += static_cast<uint64_t>(on_card);
        I.picks_last = static_cast<uint64_t>(picks);
        I.picks_card_last = static_cast<uint64_t>(on_card);
        if (I.rounds == 0) { I.picks_first = static_cast<uint64_t>(picks); I.picks_card_first = static_cast<uint64_t>(on_card); }
        ++I.rounds;
        I.tokens_pending = 0;
        I.calls_since = 0;
    }
    bool changed = false;
    std::vector<opt::ExpertKey> ssd_next;
    for (auto& v : I.live_recent) v *= 0.95f;
    for (int l = 0; l < I.live_layers; ++l) {
        const size_t base = static_cast<size_t>(l) * E;
        const auto layer = static_cast<uint16_t>(l);
        opt::ExpertRequest req;
        req.step_index = I.live_step;
        req.layer_id = layer;
        std::vector<opt::ExpertKey> routed;
        auto mark = std::vector<uint8_t>(E, 0);
        for (int j = 0; j < I.live_top_k; ++j) {
            const size_t i = static_cast<size_t>(l) * I.live_top_k + j;
            const int id = I.live_ids[i];
            if (id < 0 || id >= E || mark[id]) continue;
            mark[id] = 1;
            const opt::ExpertKey key{layer, static_cast<uint16_t>(id)};
            routed.push_back(key);
            I.live_recent[base+id] += 1.0f;
            req.routed_experts.push_back({key, I.live_weights[i], static_cast<uint64_t>(I.m->experts[base+id].body_bytes)});
        }
        if (routed.empty()) continue;
        opt::RuntimeState state;
        state.step_index = I.live_step;
        state.total_layers = I.live_layers;
        state.experts_per_layer = E;
        for (int i = 0; i < E; ++i) {
            const size_t k = base + i;
            if (I.end[k] > prefix) continue;
            const opt::ExpertKey key{layer, static_cast<uint16_t>(i)};
            state.resident_experts.insert(key);
            // Protect currently selected slabs and the tail reserved for dynamic KV.
            const float slot_score = (I.track_on && k < I.score.size()) ? I.score[k] : I.live_recent[k];
            state.cache_metadata.emplace(key, opt::CacheSlotInfo{key, slot_score, I.live_step, 0,
                                                                      mark[i] != 0 || I.end[k] > cap});
        }
        state.vram_cache_capacity_slots = state.resident_experts.size();
        state.future_horizon_probs = I.live_prefetch.predict_future_probs(layer, routed, 8);
        I.live_prefetch.observe_routing(layer, routed);
        const auto t0 = std::chrono::steady_clock::now();
        const opt::ExecutionPlan plan = I.live_policy->optimize(state, req, I.live_cost);
        const double solver = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t0).count();
        ++I.live_plans;
        I.live_solver_us += solver;
        I.live_native_plans += plan.native_host_fallback;
        if (I.live_dma) {
            std::fill_n(I.live_dest.begin()+base, E, uint8_t{0});
            I.live_layer_active[l] = 0;
            I.live_workers[l] = std::clamp<uint32_t>(plan.recommended_pool_workers, 1, 8);
        }
        bool allow_layer_dispatch = I.live_dma && (!I.live_calibrator || I.live_cost_probed) && !plan.native_host_fallback;
        if (allow_layer_dispatch && I.live_cost.has_q4_measurements()) {
            // Gate every policy (greedy/milp/hybrid/mpc) against the measured native GPU
            // host-mapped cost before enabling per-layer D2H sync in dispatch_live_layer.
            uint64_t host_bytes = 0, staged_bytes = 0, mapped_bytes = 0;
            uint32_t gpu_cnt = 0, staged_cnt = 0, cpu_cnt = 0;
            std::array<double,8> work{};
            const uint32_t w = std::max<uint32_t>(1, I.live_workers[l]);
            for (const auto& a : plan.assignments) {
                if (!valid(a.key) || a.key.layer_id != layer) continue;
                const size_t k = index(a.key);
                const bool is_host = I.m->expert_in_vram[k] == 0 && I.h_tab[k];
                const uint64_t b = I.m->experts[k].body_bytes;
                if (is_host) host_bytes += b;
                if (is_host && a.target == opt::ExecutionTarget::CPU_POOL) {
                    work[cpu_cnt % w] += I.live_cost.estimate_cpu_pool_us(b, 1);
                    ++cpu_cnt;
                } else {
                    ++gpu_cnt;
                    if (is_host && a.target == opt::ExecutionTarget::GPU_PCIE_STREAM) {
                        staged_bytes += b;
                        ++staged_cnt;
                    } else if (is_host) {
                        mapped_bytes += b;
                    }
                }
            }
            if (cpu_cnt == 0 && staged_cnt == 0) {
                allow_layer_dispatch = false;
            } else {
                const double native_us = I.live_cost.q4_layer_us(static_cast<uint32_t>(routed.size()), host_bytes);
                const double alt_us = I.live_cost.q4_dispatched_layer_us(
                    gpu_cnt, mapped_bytes, staged_bytes, staged_cnt, cpu_cnt,
                    *std::max_element(work.begin(), work.end()));
                if (native_us <= alt_us + 5.0) {
                    allow_layer_dispatch = false;
                    ++I.live_native_batch_fallbacks;
                }
            }
        }
        for (const auto& a : plan.assignments) {
            if (allow_layer_dispatch && valid(a.key) && a.key.layer_id == layer) {
                const uint8_t d = a.target == opt::ExecutionTarget::CPU_POOL ? 2 :
                                  a.target == opt::ExecutionTarget::GPU_PCIE_STREAM ? 1 : 0;
                I.live_dest[index(a.key)] = d;
                if (d > 0) I.live_layer_active[l] = 1;
            }
            // Proposals are not execution counters. Report executed CPU and
            // staged GPU pairs separately on the actual dispatch path.
            I.live_cpu_requested += a.target == opt::ExecutionTarget::CPU_POOL;
            I.live_pcie_requested += a.target == opt::ExecutionTarget::GPU_PCIE_STREAM;
        }
        const uint64_t old_swaps = I.live_swaps, old_pf = I.live_ram_prefetch;
        auto swap = [&](size_t A, size_t B, bool prefetch) {
            const size_t sz = I.m->experts[A].body_bytes;
            const auto t1 = std::chrono::steady_clock::now();
            cudaError_t e = cudaSuccess;
            if (I.live_dma) {
                // Fence compute stream -> live_dma once per policy round on the GPU side,
                // then queue all swaps FIFO on live_dma with zero host blocking.
                if (!swap_dma_fenced) {
                    e = cudaEventRecord(I.live_swap_ready, s);
                    if (e == cudaSuccess) e = cudaStreamWaitEvent(I.live_dma, I.live_swap_ready, 0);
                    swap_dma_fenced = (e == cudaSuccess);
                }
                auto* temp = I.live_swap_temp;
                auto* gpu = I.range.base()+I.off[A];
                auto* host = I.ap(I.off[B]);
                if (e == cudaSuccess) e = cudaMemcpyAsync(temp, gpu, sz, cudaMemcpyDeviceToDevice, I.live_dma);
                if (e == cudaSuccess) e = cudaMemcpyAsync(gpu, host, sz, cudaMemcpyHostToDevice, I.live_dma);
                if (e == cudaSuccess) e = cudaMemcpyAsync(host, temp, sz, cudaMemcpyDeviceToHost, I.live_dma);
                if (e == cudaSuccess) ++I.live_zero_host_swaps;
            } else {
                if (!swap_dma_fenced) {
                    e = cudaStreamSynchronize(s);
                    swap_dma_fenced = (e == cudaSuccess);
                }
                if (e == cudaSuccess) {
                    std::memcpy(I.swap_stage, I.ap(I.off[B]), sz);
                    e = cudaMemcpy(I.ap(I.off[B]), I.range.base()+I.off[A], sz, cudaMemcpyDeviceToHost);
                    if (e == cudaSuccess) e = cudaMemcpy(I.range.base()+I.off[A], I.swap_stage, sz, cudaMemcpyHostToDevice);
                }
            }
            if (e != cudaSuccess) { err = cu_msg(e, "opt-live expert swap"); return false; }
            std::swap(I.off[A], I.off[B]); std::swap(I.end[A], I.end[B]);
            I.live_copy_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t1).count();
            ++I.swaps;
            if (prefetch) ++I.live_ram_prefetch;
            else ++I.live_swaps;
            changed = true;
            return true;
        };
        for (const auto& action : plan.cache_swaps) {
            const size_t A = index(action.evict_key), B = index(action.admit_key);
            if (action.evict_key.layer_id != layer || action.admit_key.layer_id != layer ||
                !valid(action.evict_key) || !valid(action.admit_key) || mark[action.evict_key.expert_id] ||
                I.end[A] > cap || !can_admit(B) || I.m->experts[A].body_bytes != I.m->experts[B].body_bytes) {
                ++I.live_unapplied;
                continue;
            }
            // Hysteresis against all-token GPU counts: never evict a genuinely hotter VRAM expert.
            if (I.track_on && A < I.score.size() && B < I.score.size() &&
                !(I.score[B] >= 1.0f && I.score[B] > I.score[A] * 1.25f + 0.5f)) {
                ++I.live_unapplied;
                continue;
            }
            if (!swap(A, B, false)) return false;
            mark[action.admit_key.expert_id] = 1;
        }
        for (const auto& key : plan.prefetch_queue) {
            if (key.layer_id != layer || !valid(key)) { ++I.live_unapplied; continue; }
            const size_t B = index(key);
            if (I.end[B] <= prefix) continue;
            if (!I.is_ssd.empty() && I.is_ssd[B]) {
                if (I.slot_of[B] >= 0) continue;
                const auto it = state.future_horizon_probs.empty() ? nullptr : &state.future_horizon_probs[0];
                const auto q = it ? it->find(key) : decltype(it->find(key)){};
                const double prob = it && q != it->end() ? q->second : 0.0;
                if (ssd_next.size() < 4 && I.live_ssd_gate.evaluate({key, prob, static_cast<uint64_t>(I.m->experts[B].body_bytes)}, {}).should_prefetch)
                    ssd_next.push_back(key);
                else ++I.live_unapplied;
                continue;
            }
            // Only perform speculative RAM->VRAM prefetch swaps when this layer actually has
            // an idle PCIe window (CPU offload active); otherwise speculative swaps thrash VRAM.
            if (!allow_layer_dispatch || !can_admit(B)) { ++I.live_unapplied; continue; }
            size_t A = I.off.size();
            for (int j = 0; j < E; ++j) {
                const size_t k = base + j;
                if (!mark[j] && I.end[k] <= cap && I.m->experts[k].body_bytes == I.m->experts[B].body_bytes &&
                    (A == I.off.size() || I.live_recent[k] < I.live_recent[A])) A = k;
            }
            if (A == I.off.size()) { ++I.live_unapplied; continue; }
            if (!swap(A, B, true)) return false;
            mark[key.expert_id] = 1;
        }
        if (I.live_trace.is_open()) {
            I.live_trace << "{\"step\":" << I.live_step << ",\"layer\":" << l
                         << ",\"routed_experts\":[";
            for (size_t j = 0; j < routed.size(); ++j)
                I.live_trace << (j ? ",[" : "[") << l << ',' << routed[j].expert_id << ']';
            I.live_trace << "],\"solver_us\":" << solver << ",\"actual_swaps\":" << I.live_swaps - old_swaps
                         << ",\"actual_ram_prefetch\":" << I.live_ram_prefetch - old_pf << "}\n";
        }
    }
    // Supplement per-layer policy swaps with global cross-layer hot-expert promotion
    // (using all-token d_usage scores and async live_dma swaps) so VRAM hit rate never trails main.
    if (I.track_on && I.swaps_per_round > 0 && I.tokens_seen >= 16) {
        const size_t n_tot = static_cast<size_t>(I.n_exp_total);
        std::map<uint32_t, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> cls;
        for (size_t k = 0; k < n_tot; ++k) {
            if (!I.is_ssd.empty() && I.is_ssd[k]) continue;
            const uint32_t sz = static_cast<uint32_t>(I.m->experts[k].body_bytes);
            if (I.end[k] <= cap) cls[sz].first.push_back(static_cast<uint32_t>(k));
            else if (can_admit(k)) cls[sz].second.push_back(static_cast<uint32_t>(k));
        }
        int g_done = 0;
        for (auto& kv : cls) {
            auto& card = kv.second.first;
            auto& host = kv.second.second;
            if (card.empty() || host.empty()) continue;
            std::sort(card.begin(), card.end(), [&](uint32_t a, uint32_t b) { return I.score[a] < I.score[b]; });
            std::sort(host.begin(), host.end(), [&](uint32_t a, uint32_t b) { return I.score[a] > I.score[b]; });
            for (size_t i = 0; i < card.size() && i < host.size() && g_done < I.swaps_per_round; ++i) {
                const uint32_t A = card[i], B = host[i];
                if (!(I.score[B] >= 1.0f && I.score[B] > I.score[A] * 1.5f + 0.5f)) break;
                const size_t sz = static_cast<size_t>(kv.first);
                cudaError_t e = cudaSuccess;
                if (I.live_dma) {
                    if (!swap_dma_fenced) {
                        e = cudaEventRecord(I.live_swap_ready, s);
                        if (e == cudaSuccess) e = cudaStreamWaitEvent(I.live_dma, I.live_swap_ready, 0);
                        swap_dma_fenced = (e == cudaSuccess);
                    }
                    auto* temp = I.live_swap_temp;
                    auto* gpu = I.range.base() + I.off[A];
                    auto* hptr = I.ap(I.off[B]);
                    if (e == cudaSuccess) e = cudaMemcpyAsync(temp, gpu, sz, cudaMemcpyDeviceToDevice, I.live_dma);
                    if (e == cudaSuccess) e = cudaMemcpyAsync(gpu, hptr, sz, cudaMemcpyHostToDevice, I.live_dma);
                    if (e == cudaSuccess) e = cudaMemcpyAsync(hptr, temp, sz, cudaMemcpyDeviceToHost, I.live_dma);
                    if (e == cudaSuccess) ++I.live_zero_host_swaps;
                } else {
                    if (!swap_dma_fenced) {
                        e = cudaStreamSynchronize(s);
                        swap_dma_fenced = (e == cudaSuccess);
                    }
                    if (e == cudaSuccess) {
                        std::memcpy(I.swap_stage, I.ap(I.off[B]), sz);
                        e = cudaMemcpy(I.ap(I.off[B]), I.range.base() + I.off[A], sz, cudaMemcpyDeviceToHost);
                        if (e == cudaSuccess) e = cudaMemcpy(I.range.base() + I.off[A], I.swap_stage, sz, cudaMemcpyHostToDevice);
                    }
                }
                if (e != cudaSuccess) { err = cu_msg(e, "opt-live global expert swap"); return false; }
                std::swap(I.off[A], I.off[B]);
                std::swap(I.end[A], I.end[B]);
                ++I.swaps;
                ++I.live_swaps;
                ++g_done;
                changed = true;
            }
        }
    }
    // Two-tier SSD -> Pinned RAM promotion: promote hot SSD experts (preferring those
    // already staged in the ring buffer for zero extra SSD I/O) into cold Pinned RAM slots.
    if (I.n_ssd > 0 && I.arena && I.track_on && I.tokens_seen >= 16) {
        const size_t n_tot = static_cast<size_t>(I.n_exp_total);
        std::map<uint32_t, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> ssd_cls;
        for (size_t k = 0; k < n_tot; ++k) {
            const uint32_t sz = static_cast<uint32_t>(I.m->experts[k].body_bytes);
            if (I.is_ssd[k]) {
                if (I.score[k] >= 1.5f) ssd_cls[sz].second.push_back(static_cast<uint32_t>(k));
            } else if (can_admit(k)) {
                ssd_cls[sz].first.push_back(static_cast<uint32_t>(k));
            }
        }
        int promoted_ram = 0;
        constexpr int kMaxSsdPromotes = 32;
        for (auto& kv : ssd_cls) {
            auto& ram_cold = kv.second.first;
            auto& ssd_hot = kv.second.second;
            if (ram_cold.empty() || ssd_hot.empty()) continue;
            std::sort(ram_cold.begin(), ram_cold.end(), [&](uint32_t a, uint32_t b) { return I.score[a] < I.score[b]; });
            // Prefer hot SSD experts already resident in the ring (0 SSD I/O), then highest score
            std::sort(ssd_hot.begin(), ssd_hot.end(), [&](uint32_t a, uint32_t b) {
                const bool ra = I.slot_of[a] >= 0, rb = I.slot_of[b] >= 0;
                if (ra != rb) return ra;
                return I.score[a] > I.score[b];
            });
            for (size_t i = 0; i < ram_cold.size() && i < ssd_hot.size() && promoted_ram < kMaxSsdPromotes; ++i) {
                const uint32_t A = ram_cold[i], B = ssd_hot[i];
                if (!(I.score[B] >= 1.5f && I.score[B] > I.score[A] * 1.35f + 0.5f)) continue;
                const size_t sz = static_cast<size_t>(kv.first);
                const int rslot = I.slot_of[B];
                if (rslot >= 0) {
                    // Already in ring buffer: zero SSD I/O, just copy into Pinned RAM slot A
                    std::memcpy(I.ap(I.off[A]), I.ring + static_cast<size_t>(rslot) * I.stride, sz);
                    I.slot_owner[static_cast<size_t>(rslot)] = -1;
                    I.slot_of[B] = -1;
                } else {
                    // Read directly from SSD into an aligned ring slot, then copy to Pinned RAM slot A
                    const int tmp_slot = I.pick_ring_slot();
                    if (tmp_slot < 0) break;
                    const int32_t prev_owner = I.slot_owner[static_cast<size_t>(tmp_slot)];
                    if (prev_owner >= 0) {
                        I.slot_of[static_cast<size_t>(prev_owner)] = -1;
                        I.h_tab[static_cast<size_t>(prev_owner)] = nullptr;
                    }
                    I.slot_owner[static_cast<size_t>(tmp_slot)] = -1;
                    uint8_t* dst = I.ring + static_cast<size_t>(tmp_slot) * I.stride;
                    const uint64_t len = (static_cast<uint64_t>(sz) + I.align - 1) / I.align * I.align;
                    std::string serr;
                    if (!I.df.submit(I.file_base + I.file_off[B], dst, static_cast<uint32_t>(len), static_cast<uint64_t>(tmp_slot), serr)) {
                        err = "SSD->RAM promote: " + serr;
                        return false;
                    }
                    platform::Completion c{};
                    while (true) {
                        const int r = I.df.wait(&c, 1, 20000);
                        if (r <= 0) { err = "SSD->RAM promote: read timed out"; return false; }
                        if (c.tag == platform::DirectFile::WAKE_TAG) continue;
                        if (!c.ok || c.bytes < sz) { err = "SSD->RAM promote: short read"; return false; }
                        break;
                    }
                    ++I.st_reads;
                    I.st_bytes += len;
                    std::memcpy(I.ap(I.off[A]), dst, sz);
                }
                std::swap(I.off[A], I.off[B]);
                std::swap(I.end[A], I.end[B]);
                I.is_ssd[A] = 1;
                I.is_ssd[B] = 0;
                ++I.live_ssd_ram_promotions;
                ++promoted_ram;
                changed = true;
            }
        }
    }
    I.live_has_active_dispatch = I.live_dma &&
        std::any_of(I.live_layer_active.begin(), I.live_layer_active.end(), [](uint8_t v) { return v != 0; });
    if (!I.live_has_active_dispatch && I.n_ssd == 0 && !I.live_trace.is_open() &&
        (!I.live_calibrator || I.live_cost_probed)) {
        // Steady-state native GPU: stay 100% in CUDA Graphs and promote globally via d_usage.
        I.live_steady_native = true;
    }
    if (changed) {
        if (I.live_dma) {
            rc = cudaEventRecord(I.live_swap_ready, I.live_dma);
            if (rc == cudaSuccess) rc = cudaStreamWaitEvent(s, I.live_swap_ready, 0);
            if (rc != cudaSuccess) { err = cu_msg(rc, "opt-live swap fence"); return false; }
            if (!I.publish(prefix, err, s)) return false;
        } else {
            if (!I.publish(prefix, err)) return false;
        }
    }
    // Use the existing disk ring and the branch's gate. This is real SSD IO
    // before the next step, not the hypothetical async-overlap backend.
    for (const auto& key : ssd_next) {
        if (I.slot_of[index(key)] >= 0) continue;
        const int id = key.expert_id;
        auto e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) { err = cu_msg(e, "opt-live SSD prefetch synchronize"); return false; }
        if (!stage_host(key.layer_id, 1, &id, s, err)) return false;
        ++I.live_ssd_prefetch;
    }
    if (I.live_trace.is_open() && !I.live_trace) { err = "could not write opt live trace"; return false; }
#else
    (void)s; (void)err;
#endif
    return true;
}

bool ElasticExperts::has_ssd() const { return p_ && p_->n_ssd > 0; }

uint64_t ElasticExperts::pinned_bytes() const {
    if (!p_) return 0;
    return (p_->arena ? p_->arena_hi - p_->arena_lo : 0) + (p_->ring ? static_cast<uint64_t>(p_->stride) * static_cast<uint64_t>(p_->slots) : 0);
}

bool ElasticExperts::stage(int il, int n_pairs, const int* d_ridx, cudaStream_t s, std::string& err) {
    Impl& I = *p_;
    if (I.n_ssd == 0) return true;
    if (static_cast<size_t>(n_pairs) > I.ridx_cap) {
        if (I.ridx_host) cudaFreeHost(I.ridx_host);
        I.ridx_cap = static_cast<size_t>(std::max(n_pairs, 4096));
        if (cudaMallocHost(reinterpret_cast<void**>(&I.ridx_host), I.ridx_cap * sizeof(int)) != cudaSuccess) { I.ridx_host = nullptr; I.ridx_cap = 0; err = "pinned routing buffer"; return false; }
    }
    cudaError_t e = cudaMemcpyAsync(I.ridx_host, d_ridx, static_cast<size_t>(n_pairs) * sizeof(int), cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) { err = cu_msg(e, "SSD tier: routing read-back"); return false; }
    return stage_host(il, n_pairs, I.ridx_host, s, err);
}

bool ElasticExperts::stage_host(int il, int n_pairs, const int* ids, cudaStream_t s, std::string& err) {
    Impl& I = *p_;
    const auto t0 = std::chrono::steady_clock::now();
    if (!I.drain_ssd_inflight(s, err)) return false;
    cudaError_t e;
    const int E = I.n_exp;
    ++I.tick;
    ++I.st_calls;
    std::vector<uint8_t> seen(static_cast<size_t>(E), 0);
    std::vector<uint32_t> miss;
    for (int i = 0; i < n_pairs; ++i) {
        const int ex = ids[i];
        if (ex < 0 || ex >= E || seen[static_cast<size_t>(ex)]) continue;
        seen[static_cast<size_t>(ex)] = 1;
        const uint32_t k = static_cast<uint32_t>(il) * static_cast<uint32_t>(E) + static_cast<uint32_t>(ex);
        if (!I.is_ssd[k]) continue;
        if (I.slot_of[k] >= 0) { I.slot_stamp[static_cast<size_t>(I.slot_of[k])] = I.tick; ++I.st_hits; }
        else miss.push_back(k);
    }
    if (!miss.empty()) {
    std::vector<uint32_t> changed;
    for (uint32_t k : miss) {
        const int slot = I.pick_ring_slot();
        if (slot < 0) { err = "SSD tier: more experts selected by one layer than ring slots"; return false; }
        const int32_t old = I.slot_owner[static_cast<size_t>(slot)];
        if (old >= 0) { I.slot_of[static_cast<size_t>(old)] = -1; I.h_tab[static_cast<size_t>(old)] = nullptr; changed.push_back(static_cast<uint32_t>(old)); }
        I.slot_owner[static_cast<size_t>(slot)] = static_cast<int32_t>(k);
        I.slot_of[k] = slot;
        I.slot_stamp[static_cast<size_t>(slot)] = I.tick;
        uint8_t* dst = I.ring + static_cast<size_t>(slot) * I.stride;
        I.h_tab[k] = dst;
        changed.push_back(k);
        const uint64_t len = (static_cast<uint64_t>(I.m->experts[k].body_bytes) + I.align - 1) / I.align * I.align;
        std::string serr;
        if (!I.df.submit(I.file_base + I.file_off[k], dst, static_cast<uint32_t>(len), static_cast<uint64_t>(slot), serr)) { err = "SSD tier: " + serr; return false; }
        ++I.st_reads;
        I.st_bytes += len;
    }
    // every read of the layer in flight at once; wait for all of them
    size_t done = 0;
    std::vector<platform::Completion> comp(64);
    while (done < miss.size()) {
        const int r = I.df.wait(comp.data(), static_cast<int>(comp.size()), 20000);
        if (r <= 0) { err = "SSD tier: a read did not complete within 20 s"; return false; }
        for (int i = 0; i < r; ++i) {
            if (comp[static_cast<size_t>(i)].tag == platform::DirectFile::WAKE_TAG) continue;
            const int slot = static_cast<int>(comp[static_cast<size_t>(i)].tag);
            const int32_t owner = I.slot_owner[static_cast<size_t>(slot)];
            if (!comp[static_cast<size_t>(i)].ok || owner < 0 || comp[static_cast<size_t>(i)].bytes < static_cast<uint32_t>(I.m->experts[static_cast<size_t>(owner)].body_bytes)) { err = "SSD tier: a read of an expert failed or was short"; return false; }
            ++done;
        }
    }
    for (uint32_t k : changed) {
        if (I.m && k < I.m->rdna23_host_slabs.size()) I.m->rdna23_host_slabs[k] = I.h_tab[k];
        e = cudaMemcpyAsync(I.d_tab + k, I.h_tab + k, sizeof(void*), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) { err = cu_msg(e, "SSD tier: table update"); return false; }
    }
    I.st_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
#ifdef Q4LITE_HAVE_OPT_PLACEMENT
    // Overlap NVMe SSD reads for the next layer's hottest SSD experts with this layer's GPU MoE compute.
    if (I.live_policy && I.track_on && il + 1 < I.live_layers && I.ssd_inflight.empty()) {
        const uint32_t next_base = static_cast<uint32_t>(il + 1) * static_cast<uint32_t>(E);
        std::array<std::pair<float, uint32_t>, 2> top2{{{0.0f, 0u}, {0.0f, 0u}}};
        for (int ex = 0; ex < E; ++ex) {
            const uint32_t k = next_base + static_cast<uint32_t>(ex);
            if (!I.is_ssd[k] || I.slot_of[k] >= 0) continue;
            const float sc = I.score[k];
            if (sc < 1.5f) continue;
            if (sc > top2[0].first) { top2[1] = top2[0]; top2[0] = {sc, k}; }
            else if (sc > top2[1].first) { top2[1] = {sc, k}; }
        }
        for (const auto& cand : top2) {
            if (cand.first < 1.5f) continue;
            const uint32_t k = cand.second;
            const int slot = I.pick_ring_slot();
            if (slot < 0) break;
            const int32_t old = I.slot_owner[static_cast<size_t>(slot)];
            if (old >= 0) {
                I.slot_of[static_cast<size_t>(old)] = -1;
                I.h_tab[static_cast<size_t>(old)] = nullptr;
                if (I.m && static_cast<size_t>(old) < I.m->rdna23_host_slabs.size()) I.m->rdna23_host_slabs[static_cast<size_t>(old)] = nullptr;
                cudaMemcpyAsync(I.d_tab + old, I.h_tab + old, sizeof(void*), cudaMemcpyHostToDevice, s);
            }
            I.slot_owner[static_cast<size_t>(slot)] = static_cast<int32_t>(k);
            I.slot_of[k] = slot;
            I.slot_stamp[static_cast<size_t>(slot)] = I.tick;
            uint8_t* dst = I.ring + static_cast<size_t>(slot) * I.stride;
            const uint64_t len = (static_cast<uint64_t>(I.m->experts[k].body_bytes) + I.align - 1) / I.align * I.align;
            std::string serr;
            if (I.df.submit(I.file_base + I.file_off[k], dst, static_cast<uint32_t>(len), static_cast<uint64_t>(slot), serr)) {
                I.ssd_inflight[slot] = k;
                ++I.st_reads;
                I.st_bytes += len;
                ++I.live_ssd_async_prefetched;
            } else {
                I.slot_owner[static_cast<size_t>(slot)] = -1;
                I.slot_of[k] = -1;
                break;
            }
        }
    }
#endif
    return true;
}

std::string ElasticExperts::report() const {
    char b[400];
    int n = std::snprintf(b, sizeof b, "tier: %lld of %lld chunks of experts on the card (%.1f %% of the experts), %llu chunks given to the KV, %llu taken back", static_cast<long long>(mapped_),
                          static_cast<long long>(total_chunks_), 100.0 * resident_fraction(), static_cast<unsigned long long>(evicted_), static_cast<unsigned long long>(promoted_));
    if (p_ && p_->n_ssd && n > 0 && n < static_cast<int>(sizeof b))
        std::snprintf(b + n, sizeof b - static_cast<size_t>(n), "; SSD tier: %llu layer calls, %llu ring hits, %llu reads (%.2f GiB), %.2f s waiting", static_cast<unsigned long long>(p_->st_calls),
                      static_cast<unsigned long long>(p_->st_hits), static_cast<unsigned long long>(p_->st_reads), p_->st_bytes / 1073741824.0, p_->st_wait_s);
    return b;
}

}  // namespace strata::q4lite
