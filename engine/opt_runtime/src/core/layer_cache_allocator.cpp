#include "strata/opt/layer_cache_allocator.hpp"

#include <algorithm>
#include <queue>

namespace strata::opt {

TrueCacheMetrics compute_true_cache_metrics(uint64_t vram_hits,
                                            uint64_t pcie_streamed,
                                            uint64_t cpu_executed,
                                            const HardwareCostModel& cost) {
    TrueCacheMetrics m;
    m.vram_hits = vram_hits;
    m.pcie_streamed = pcie_streamed;
    m.cpu_executed = cpu_executed;
    m.total_routed = vram_hits + pcie_streamed + cpu_executed;

    // 既存Strataの報告指標: PCIe経由を分母から除外するためPCIe増で見かけ上上昇する
    const uint64_t legacy_denom = vram_hits + cpu_executed;
    m.legacy_reported_hit_rate =
        (legacy_denom > 0) ? (static_cast<double>(vram_hits) / static_cast<double>(legacy_denom)) : 0.0;
    m.true_vram_hit_rate =
        (m.total_routed > 0) ? (static_cast<double>(vram_hits) / static_cast<double>(m.total_routed)) : 0.0;

    // 実際に回避できたクリティカルパス待機時間: VRAMヒット1回あたりの (PCIe転送/演算 - VRAM演算)
    const double save_per_hit =
        std::max(0.0, cost.estimate_pcie_stream_us(cost.avg_expert_bytes, 1.0) -
                          cost.estimate_gpu_resident_us(cost.avg_expert_bytes, 1));
    m.avoided_critical_us = static_cast<double>(vram_hits) * save_per_hit;
    return m;
}

LayerAllocationResult LayerCacheAllocator::allocate(const std::vector<LayerRoutingProfile>& profiles,
                                                    uint32_t total_vram_slots,
                                                    uint32_t min_slots_per_layer) {
    LayerAllocationResult res;
    const std::size_t L = profiles.size();
    if (L == 0) return res;

    auto eval_miss_latency = [&](const std::vector<uint32_t>& alloc) -> double {
        double total_loss = 0.0;
        for (std::size_t i = 0; i < L; ++i) {
            const auto& probs = profiles[i].sorted_expert_probs;
            double miss_prob = 0.0;
            for (std::size_t e = alloc[i]; e < probs.size(); ++e) {
                miss_prob += probs[e];
            }
            total_loss += miss_prob * profiles[i].miss_penalty_us;
        }
        return total_loss;
    };

    // 1) 従来の均等配分 (expert_cache.cpp: q = slots_ / n_layers_)
    std::vector<uint32_t> equal_alloc(L, total_vram_slots / static_cast<uint32_t>(L));
    uint32_t rem = total_vram_slots % static_cast<uint32_t>(L);
    for (std::size_t i = 0; i < rem; ++i) ++equal_alloc[i];
    res.expected_miss_latency_equal_us = eval_miss_latency(equal_alloc);

    // 2) 限界期待遅延削減量 (Marginal Gain = prob[next_slot] * miss_penalty_us) による最適配分
    const uint32_t safe_min = std::min(min_slots_per_layer, total_vram_slots / static_cast<uint32_t>(L));
    std::vector<uint32_t> opt_alloc(L, safe_min);
    uint32_t used = safe_min * static_cast<uint32_t>(L);

    struct GainItem {
        double gain_us;
        std::size_t layer_idx;
        bool operator<(const GainItem& o) const noexcept { return gain_us < o.gain_us; }
    };
    std::priority_queue<GainItem> pq;
    for (std::size_t i = 0; i < L; ++i) {
        if (opt_alloc[i] < profiles[i].sorted_expert_probs.size()) {
            const double g = profiles[i].sorted_expert_probs[opt_alloc[i]] * profiles[i].miss_penalty_us;
            pq.push(GainItem{g, i});
        }
    }

    while (used < total_vram_slots && !pq.empty()) {
        const auto top = pq.top();
        pq.pop();
        if (top.gain_us <= 0.0) break;
        ++opt_alloc[top.layer_idx];
        ++used;
        const uint32_t next_idx = opt_alloc[top.layer_idx];
        if (next_idx < profiles[top.layer_idx].sorted_expert_probs.size()) {
            const double ng =
                profiles[top.layer_idx].sorted_expert_probs[next_idx] * profiles[top.layer_idx].miss_penalty_us;
            pq.push(GainItem{ng, top.layer_idx});
        }
    }

    res.slots_per_layer = std::move(opt_alloc);
    res.expected_miss_latency_optimized_us = eval_miss_latency(res.slots_per_layer);
    if (res.expected_miss_latency_equal_us > 0.0) {
        res.latency_reduction_pct =
            (res.expected_miss_latency_equal_us - res.expected_miss_latency_optimized_us) /
            res.expected_miss_latency_equal_us * 100.0;
    }
    return res;
}

}  // namespace strata::opt
