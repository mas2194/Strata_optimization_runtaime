#include "strata/opt/elastic_placement.hpp"

#include <cstdio>
#include <limits>

int main() {
    using strata::opt::elastic_placement_estimate;
    constexpr unsigned bytes = 720896;
    const auto cold = elastic_placement_estimate(bytes, 0, 1, 32);
    const auto hot = elastic_placement_estimate(bytes, 0, 32, 32);
    const auto diluted = elastic_placement_estimate(bytes, 0, 32, 512);
    if (cold.admit || !hot.admit || diluted.admit ||
        hot.transfer_us != cold.transfer_us || hot.saved_us <= cold.saved_us ||
        elastic_placement_estimate(0, 0, 32, 32).admit ||
        elastic_placement_estimate(bytes, 32, 0, 32).admit ||
        elastic_placement_estimate(bytes, 0, std::numeric_limits<double>::infinity(), 32).admit) {
        std::fputs("elastic placement cost gate did not preserve its invariants\n", stderr);
        return 1;
    }
    return 0;
}
