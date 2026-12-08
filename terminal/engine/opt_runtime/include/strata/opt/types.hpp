#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strata::opt {

// ---------------------------------------------------------------------------
// 基本ID・列挙型
// ---------------------------------------------------------------------------

struct ExpertKey {
    uint16_t layer_id = 0;
    uint16_t expert_id = 0;

    bool operator==(const ExpertKey& other) const noexcept {
        return layer_id == other.layer_id && expert_id == other.expert_id;
    }
};

struct ExpertKeyHash {
    std::size_t operator()(const ExpertKey& k) const noexcept {
        return (static_cast<std::size_t>(k.layer_id) << 16) |
               static_cast<std::size_t>(k.expert_id);
    }
};

enum class ExecutionTarget : uint8_t {
    GPU_RESIDENT = 0,   // VRAMキャッシュ常駐ExpertをGPUで直接演算
    GPU_PCIE_STREAM,    // ホストRAMからPCIe経由で転送してGPU演算 (--pcie-frac 相当)
    CPU_POOL,           // CPU SIMD Expert Poolで演算 (--pool-workers 相当)
    GPU_HOST_MAPPED     // Native GPU kernel reads mapped pinned host weights
};

enum class PolicyType : uint8_t {
    STRATA_ORIGINAL = 0,
    GREEDY,
    MILP,
    MPC,
    HYBRID,
    ORACLE
};

inline const char* policy_type_name(PolicyType type) noexcept {
    switch (type) {
        case PolicyType::STRATA_ORIGINAL: return "strata_original";
        case PolicyType::GREEDY:          return "greedy";
        case PolicyType::MILP:            return "milp";
        case PolicyType::MPC:             return "mpc";
        case PolicyType::HYBRID:          return "hybrid";
        case PolicyType::ORACLE:          return "oracle";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// ハードウェアコストモデル用パラメータ (HardwareCostModel のスナップショット)
// ---------------------------------------------------------------------------

struct HardwareCostModel {
    // 帯域幅 [GB/s]
    double pcie_h2d_gbps = 24.0;          // Host -> Device PCIe実効帯域
    double pcie_d2h_gbps = 22.0;          // Device -> Host PCIe実効帯域
    double vram_bandwidth_gbps = 504.0;   // GPU VRAM帯域 (例: RTX 4070 Ti 504 GB/s)
    double ram_bandwidth_gbps = 55.0;     // Host RAM実効帯域

    // 固定オーバーヘッド [us]
    double gpu_kernel_launch_us = 12.0;
    double pcie_transfer_overhead_us = 18.0;
    double cpu_pool_dispatch_us = 25.0;
    double cpu_pool_repark_us = 10.0;
    double cache_swap_sync_us = 35.0;     // キャッシュ入替に伴う同期・メタデータ更新コスト

    // 演算スループット係数
    double gpu_expert_compute_gbps = 420.0;   // VRAM常駐Expert実効演算帯域
    double cpu_single_worker_gbps = 6.5;      // 1ワーカーあたり実効帯域
    double cpu_ram_saturation_gbps = 48.0;    // RAM帯域飽和上限
    uint32_t max_cpu_workers = 16;

    // 競合ペナルティ (CPU Pool と PCIe DMA が同時にRAM帯域を消費する際の減衰係数)
    double ram_pcie_contention_alpha = 0.18;

    // Only populated by the calibrated Q4 CUDA executor. These are measured
    // path costs, not DRAM peak rates or simulation defaults.
    double q4_gpu_batch_us_per_pair = 0.0; // 3 GPU kernels over a full top-k
    double q4_mapped_us_per_mb = 0.0;      // incremental mapped-host GPU read
    // Measured mixture curve: host MB and incremental GPU microseconds,
    // both per routed pair. Origin is fixed at (0,0).
    struct Q4MixPoint { double host_mb=0.0, extra_us=0.0; };
    std::array<Q4MixPoint,3> q4_host_curve{};
    uint32_t q4_host_curve_points = 0;
    double q4_route_and_submit_us = 0.0;   // synchronization + dispatch setup

    bool has_q4_measurements() const noexcept { return q4_gpu_batch_us_per_pair > 0; }
    double q4_native_host_us(uint64_t weight_bytes) const noexcept {
        const double slope = q4_host_curve_points ? q4_host_curve[0].extra_us / q4_host_curve[0].host_mb
                                                  : q4_mapped_us_per_mb;
        return slope * static_cast<double>(weight_bytes) / 1e6;
    }
    double q4_host_mix_us(uint32_t pairs, uint64_t host_bytes) const noexcept {
        if (!pairs || !host_bytes) return 0.0;
        if (!q4_host_curve_points) return q4_native_host_us(host_bytes);
        const double x = static_cast<double>(host_bytes) / (1e6 * pairs);
        Q4MixPoint prev{};
        for (uint32_t i=0; i<q4_host_curve_points; ++i) {
            const auto& pt = q4_host_curve[i];
            if (x <= pt.host_mb || i+1 == q4_host_curve_points)
                return pairs * (prev.extra_us + (x-prev.host_mb) *
                        (pt.extra_us-prev.extra_us) / (pt.host_mb-prev.host_mb));
            prev=pt;
        }
        return 0.0;
    }
    double q4_dma_us(uint64_t bytes, uint32_t slabs) const noexcept {
        return slabs * pcie_transfer_overhead_us + static_cast<double>(bytes) / (pcie_h2d_gbps * 1e3);
    }
    double q4_layer_us(uint32_t pairs, uint64_t mapped_pair_bytes) const noexcept {
        return q4_gpu_batch_us_per_pair * pairs + q4_host_mix_us(pairs,mapped_pair_bytes);
    }
    double q4_dispatched_layer_us(uint32_t gpu_pairs, uint64_t mapped_pair_bytes,
                                   uint64_t staged_bytes, uint32_t staged_slabs,
                                   uint32_t cpu_pairs, double cpu_work_us) const noexcept {
        // All-GPU keeps the three batched kernels. Mixed CPU/GPU currently
        // submits three kernels per GPU pair and a result copy per CPU pair.
        const double gpu = (cpu_pairs ? gpu_kernel_launch_us : q4_gpu_batch_us_per_pair) * gpu_pairs
                           + q4_host_mix_us(gpu_pairs,mapped_pair_bytes);
        const double cpu = cpu_pairs ? cpu_work_us + cpu_pool_dispatch_us +
                     cpu_pool_repark_us * cpu_pairs : 0.0;
        return q4_route_and_submit_us + std::max(gpu + q4_dma_us(staged_bytes, staged_slabs), cpu);
    }

    // モデル/Expertサイズ [bytes]
    uint64_t avg_expert_bytes = 2'400'000;    // 例: ~2.4 MB (IQ3_XXS相当)

    // 1 Expertあたりの推定処理時間 [us] を計算するヘルパー
    double estimate_gpu_resident_us(uint64_t expert_bytes, uint32_t batch_tokens = 1) const noexcept {
        const double bytes = static_cast<double>(expert_bytes > 0 ? expert_bytes : avg_expert_bytes);
        const double scale = 1.0 + 0.08 * static_cast<double>(batch_tokens > 0 ? batch_tokens - 1 : 0);
        return gpu_kernel_launch_us + (bytes / (gpu_expert_compute_gbps * 1e3)) * scale;
    }

    double estimate_pcie_stream_us(uint64_t expert_bytes, double contention_factor = 1.0) const noexcept {
        const double bytes = static_cast<double>(expert_bytes > 0 ? expert_bytes : avg_expert_bytes);
        const double eff_bw = (pcie_h2d_gbps / (contention_factor > 0.1 ? contention_factor : 1.0));
        return pcie_transfer_overhead_us + (bytes / (eff_bw * 1e3)) +
               (bytes / (gpu_expert_compute_gbps * 1e3)) * 0.25;
    }

    double estimate_cpu_pool_us(uint64_t expert_bytes, uint32_t workers, double contention_factor = 1.0) const noexcept {
        const double bytes = static_cast<double>(expert_bytes > 0 ? expert_bytes : avg_expert_bytes);
        const uint32_t w = workers > 0 ? (workers <= max_cpu_workers ? workers : max_cpu_workers) : 1;
        const double raw_bw = std::min(cpu_ram_saturation_gbps, cpu_single_worker_gbps * static_cast<double>(w));
        const double eff_bw = raw_bw / (contention_factor > 0.1 ? contention_factor : 1.0);
        return (bytes / (eff_bw * 1e3));
    }

    double estimate_cache_swap_us(uint64_t expert_bytes) const noexcept {
        const double bytes = static_cast<double>(expert_bytes > 0 ? expert_bytes : avg_expert_bytes);
        return cache_swap_sync_us + (bytes / (pcie_h2d_gbps * 1e3));
    }
};

// ---------------------------------------------------------------------------
// ランタイム状態 (RuntimeState)
// ---------------------------------------------------------------------------

struct CacheSlotInfo {
    ExpertKey key;
    double score = 0.0;              // 減衰付き頻度スコア / 価値スコア
    uint64_t last_used_step = 0;
    uint32_t hit_count = 0;
    bool pinned = false;
};

struct RuntimeState {
    uint64_t step_index = 0;                 // デコードステップ番号
    uint32_t active_batch_tokens = 1;        // 現在の検証/デコードトークン数 (投機的デコード含む)
    uint32_t total_layers = 48;
    uint32_t experts_per_layer = 128;
    uint32_t vram_cache_capacity_slots = 4096;
    uint64_t vram_free_bytes = 0;
    uint64_t ram_free_bytes = 0;

    // 現在のVRAM常駐Expert集合
    std::unordered_set<ExpertKey, ExpertKeyHash> resident_experts;
    // キャッシュ詳細メタデータ
    std::unordered_map<ExpertKey, CacheSlotInfo, ExpertKeyHash> cache_metadata;

    // 直近の実測テレメトリ（フィードバック制御用）
    double recent_step_latency_us = 25000.0;
    double recent_gpu_busy_us = 12000.0;
    double recent_cpu_drain_us = 11000.0;
    double recent_pcie_busy_us = 9000.0;
    double recent_vram_hit_rate = 0.50;
    double recent_spec_accept_rate = 0.55;

    // 現行の制御パラメータ（既存Strata互換）
    double current_pcie_frac = 0.55;
    double current_spec_min_p = 0.70;
    uint32_t current_pool_workers = 8;
    uint32_t current_adapt_every = 16;
    uint32_t current_adapt_swaps = 4;
    double current_adapt_decay = 0.95;

    // 予測情報（Phase 5/6 MPC・Prefetch用：将来ステップのExpert出現確率）
    // future_horizon_probs[h] = ステップ (step_index + h + 1) の予測確率マップ
    std::vector<std::unordered_map<ExpertKey, double, ExpertKeyHash>> future_horizon_probs;

    // オフラインOracle用（Phase 2：既知の未来ルーター出力）
    std::vector<std::vector<ExpertKey>> oracle_future_trace;
};

// ---------------------------------------------------------------------------
// Expert実行リクエスト (ExpertRequest)
// ---------------------------------------------------------------------------

struct RoutedExpert {
    ExpertKey key;
    float router_weight = 1.0f;
    uint64_t weight_bytes = 2'400'000;
};

struct ExpertRequest {
    uint64_t step_index = 0;
    uint16_t layer_id = 0;
    uint32_t num_tokens = 1;
    std::vector<RoutedExpert> routed_experts;  // Top-K ルーティング結果
    bool is_prefill = false;
    double draft_confidence = 0.80;            // MTPドラフト確信度（投機的デコード制御用）
};

// ---------------------------------------------------------------------------
// 最適化された実行計画 (ExecutionPlan)
// ---------------------------------------------------------------------------

struct ExpertAssignment {
    ExpertKey key;
    ExecutionTarget target = ExecutionTarget::CPU_POOL;
    double estimated_cost_us = 0.0;
};

struct CacheSwapAction {
    ExpertKey evict_key;
    ExpertKey admit_key;
    double expected_net_gain_us = 0.0;  // 期待短縮時間 - スワップコスト
};

struct ExecutionPlan {
    PolicyType policy_used = PolicyType::STRATA_ORIGINAL;

    // 各Expertの実行先割り当て
    std::vector<ExpertAssignment> assignments;

    // A mapped-host GPU layer uses the existing Q4 path, not custom
    // host dispatch. Cache moves and prefetch decisions still apply.
    bool native_host_fallback = false;

    // キャッシュ入れ替え指示（正味ゲインが正のもののみ）
    std::vector<CacheSwapAction> cache_swaps;

    // 非同期先読み指示 (Prefetchキュー)
    std::vector<ExpertKey> prefetch_queue;

    // 統合制御パラメータの推奨値
    double recommended_pcie_frac = 0.55;
    uint32_t recommended_pool_workers = 8;
    double recommended_spec_min_p = 0.70;
    uint32_t recommended_spec_draft_len = 4;

    // 計画全体の予測メトリクス
    double predicted_gpu_time_us = 0.0;
    double predicted_cpu_time_us = 0.0;
    double predicted_pcie_time_us = 0.0;
    double predicted_swap_cost_us = 0.0;
    double predicted_total_latency_us = 0.0;   // max(GPU+PCIe, CPU) + swap + sync
    double solver_overhead_us = 0.0;           // ソルバー自体の計算時間
};

// ---------------------------------------------------------------------------
// Phase 1 テレメトリトレースレコード
// ---------------------------------------------------------------------------

struct TelemetryRecord {
    uint64_t step_index = 0;
    uint16_t layer_id = 0;
    uint32_t num_tokens = 1;
    PolicyType policy = PolicyType::STRATA_ORIGINAL;

    uint32_t routed_count = 0;
    uint32_t vram_hits = 0;
    uint32_t pcie_streamed = 0;
    uint32_t cpu_executed = 0;
    uint32_t cache_swaps = 0;
    uint32_t prefetched = 0;

    double gpu_time_us = 0.0;
    double cpu_drain_us = 0.0;
    double cpu_repark_us = 0.0;
    double pcie_time_us = 0.0;
    double swap_time_us = 0.0;
    double solver_time_us = 0.0;
    double wall_time_us = 0.0;

    std::vector<ExpertKey> routed_experts;
};

}  // namespace strata::opt
