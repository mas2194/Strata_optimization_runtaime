#pragma once

#include <cstdint>
#include <vector>

#include "strata/opt/types.hpp"

namespace strata::opt {

// ---------------------------------------------------------------------------
// 1. PCIe除外バイアスを排除した真のキャッシュ評価指標 (§2 問題①)
// ---------------------------------------------------------------------------
struct TrueCacheMetrics {
    uint64_t total_routed = 0;
    uint64_t vram_hits = 0;
    uint64_t pcie_streamed = 0;
    uint64_t cpu_executed = 0;

    double legacy_reported_hit_rate = 0.0;  // hits / (hits + cpu) : PCIe増で見かけ上上昇する歪んだ指標
    double true_vram_hit_rate = 0.0;        // hits / total_routed
    double avoided_critical_us = 0.0;       // 実際に回避できたクリティカルパス待機時間 [us]
};

TrueCacheMetrics compute_true_cache_metrics(uint64_t vram_hits,
                                            uint64_t pcie_streamed,
                                            uint64_t cpu_executed,
                                            const HardwareCostModel& cost);

// ---------------------------------------------------------------------------
// 2. 層別期待遅延削減量ベースの動的VRAM容量配分 (§2 問題③)
// ---------------------------------------------------------------------------
struct LayerRoutingProfile {
    uint16_t layer_id = 0;
    // その層の各Expertをアクセス確率降順に並べた配列
    std::vector<double> sorted_expert_probs;
    // その層の1ミスあたりクリティカルパス損失 [us]
    double miss_penalty_us = 65.0;
};

struct LayerAllocationResult {
    std::vector<uint32_t> slots_per_layer;
    double expected_miss_latency_equal_us = 0.0;     // 従来の均等配分 (slots / n_layers) の期待ミス損失
    double expected_miss_latency_optimized_us = 0.0; // 最適化後の期待ミス損失
    double latency_reduction_pct = 0.0;
};

class LayerCacheAllocator {
public:
    // 限界期待遅延削減量 (Marginal Gain) 最大化による最適スロット配分
    static LayerAllocationResult allocate(const std::vector<LayerRoutingProfile>& profiles,
                                          uint32_t total_vram_slots,
                                          uint32_t min_slots_per_layer = 1);
};

}  // namespace strata::opt
