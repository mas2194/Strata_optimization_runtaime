#pragma once

#include <cstdint>
#include <vector>

#include "strata/opt/types.hpp"

namespace strata::opt {

// §5: SSDストリーミング先読みの期待時間削減ゲート
// U(e) = p_e * T_saved - (1 - p_e) * T_waste - T_contention > 0
struct SsdHardwareState {
    double ssd_read_gbps = 5.5;             // NVMe実効ランダム読込帯域
    double ram_write_gbps = 45.0;           // RAM書込帯域
    double page_cache_occupancy = 0.50;     // ページキャッシュ占有率 [0, 1]
    uint32_t inflight_io_queue_depth = 2;   // 現在のSSD待ち行列長
    double ssd_latency_us = 120.0;          // 1 I/O あたりの基本遅延
};

struct SsdPrefetchCandidate {
    ExpertKey key;
    double hit_probability = 0.0;           // p_e
    uint64_t bytes = 1'382'400;
};

struct SsdPrefetchDecision {
    ExpertKey key;
    bool should_prefetch = false;
    double expected_utility_us = 0.0;       // U(e)
    double t_saved_us = 0.0;
    double t_waste_us = 0.0;
    double t_contention_us = 0.0;
};

class SsdPrefetchGate {
public:
    explicit SsdPrefetchGate(double min_utility_margin_us = 10.0);

    SsdPrefetchDecision evaluate(const SsdPrefetchCandidate& cand,
                                 const SsdHardwareState& hw) const noexcept;

    std::vector<SsdPrefetchDecision> filter_and_rank(
        const std::vector<SsdPrefetchCandidate>& candidates,
        const SsdHardwareState& hw,
        uint32_t max_prefetches) const;

private:
    double min_utility_margin_us_ = 10.0;
};

}  // namespace strata::opt
