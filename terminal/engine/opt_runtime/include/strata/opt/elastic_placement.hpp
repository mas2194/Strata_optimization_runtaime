#pragma once

#include <cstdint>

namespace strata::opt {

struct ElasticPlacementEstimate {
    double saved_us = 0.0;
    double transfer_us = 0.0;
    bool admit = false;
};

// Estimate one same-size GPU/host swap on the RTX 4070 Ti cost preset. Counts
// are live router observations; this gate does not change router outputs.
ElasticPlacementEstimate elastic_placement_estimate(
    std::uint64_t slab_bytes, double gpu_score, double host_score, double observation_tokens) noexcept;

}  // namespace strata::opt
