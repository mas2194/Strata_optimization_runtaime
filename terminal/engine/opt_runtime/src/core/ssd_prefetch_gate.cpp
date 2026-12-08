#include "strata/opt/ssd_prefetch_gate.hpp"

#include <algorithm>

namespace strata::opt {

SsdPrefetchGate::SsdPrefetchGate(double min_utility_margin_us)
    : min_utility_margin_us_(min_utility_margin_us) {}

SsdPrefetchDecision SsdPrefetchGate::evaluate(const SsdPrefetchCandidate& cand,
                                              const SsdHardwareState& hw) const noexcept {
    SsdPrefetchDecision dec;
    dec.key = cand.key;

    const double p = std::clamp(cand.hit_probability, 0.0, 1.0);
    const double bytes = static_cast<double>(cand.bytes);
    const double read_us = hw.ssd_latency_us + bytes / (std::max(0.2, hw.ssd_read_gbps) * 1e3);
    const double ram_write_us = bytes / (std::max(1.0, hw.ram_write_gbps) * 1e3);

    // 的中時に回避できるクリティカルパス上のSSD読込待機時間
    dec.t_saved_us = read_us;

    // 外れた場合の無駄コスト: SSD読込 + RAM書込 + ページキャッシュ占有率が高いほど増大する退避ペナルティ
    const double evict_penalty_us =
        (hw.page_cache_occupancy > 0.55)
            ? read_us * (hw.page_cache_occupancy - 0.50) * 1.8
            : 0.0;
    dec.t_waste_us = read_us * 0.65 + ram_write_us + evict_penalty_us;

    // 進行中I/Oキュー長に応じた競合遅延（本当に必要な同期読込を遅らせるペナルティ）
    dec.t_contention_us = static_cast<double>(hw.inflight_io_queue_depth) * 18.0 +
                          (hw.page_cache_occupancy > 0.70 ? 60.0 : 0.0);

    // U(e) = p_e * T_saved - (1 - p_e) * T_waste - T_contention
    dec.expected_utility_us = p * dec.t_saved_us - (1.0 - p) * dec.t_waste_us - dec.t_contention_us;
    dec.should_prefetch = (dec.expected_utility_us > min_utility_margin_us_);
    return dec;
}

std::vector<SsdPrefetchDecision> SsdPrefetchGate::filter_and_rank(
    const std::vector<SsdPrefetchCandidate>& candidates,
    const SsdHardwareState& hw,
    uint32_t max_prefetches) const {
    std::vector<SsdPrefetchDecision> accepted;
    for (const auto& c : candidates) {
        auto dec = evaluate(c, hw);
        if (dec.should_prefetch) accepted.push_back(dec);
    }
    std::sort(accepted.begin(), accepted.end(),
              [](const auto& a, const auto& b) { return a.expected_utility_us > b.expected_utility_us; });
    if (accepted.size() > max_prefetches) accepted.resize(max_prefetches);
    return accepted;
}

}  // namespace strata::opt
