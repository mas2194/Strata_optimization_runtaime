#include "strata/opt/elastic_placement.hpp"
#include "strata/opt/hardware_cost_model.hpp"

#include <algorithm>
#include <cmath>

namespace strata::opt {

ElasticPlacementEstimate elastic_placement_estimate(
    std::uint64_t slab_bytes, double gpu_score, double host_score, double observation_tokens) noexcept {
    if (slab_bytes == 0 || !std::isfinite(gpu_score) || !std::isfinite(host_score) ||
        !std::isfinite(observation_tokens) || observation_tokens <= 0.0 ||
        gpu_score < 0.0 || host_score <= gpu_score) return {};
    static const auto hw = HardwareCostCalibrator::preset_by_name("rtx4070ti");
    // A swap overwrites the only device copy: preserve the old slab in host
    // memory first, then copy the new slab back. Include the pinned staging copy.
    const double bytes = static_cast<double>(slab_bytes);
    const double transfer = hw.estimate_cache_swap_us(slab_bytes) +
        hw.pcie_transfer_overhead_us + bytes / (hw.pcie_d2h_gbps * 1e3) +
        bytes / (hw.ram_bandwidth_gbps * 1e3);
    // The 32-token lookahead matches the engine's short score half-life. Cap
    // the inferred surplus use frequency; a long prefill must not amplify it.
    const double excess = std::min(1.0, (host_score - gpu_score) / std::max(32.0, observation_tokens));
    const double saved = excess * 32.0 *
        std::max(0.0, hw.estimate_pcie_stream_us(slab_bytes) - hw.estimate_gpu_resident_us(slab_bytes));
    return {saved, transfer, saved > 1.25 * transfer};
}

}  // namespace strata::opt
