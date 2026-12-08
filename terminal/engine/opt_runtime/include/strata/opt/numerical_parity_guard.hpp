#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace strata::opt {

// §8: カーネル分岐・配置変更・単一vs複数トークン間の数値一貫性検証
// || f_optimized(x, W) - f_reference(x, W) || <= epsilon
struct ParityTolerance {
    double max_abs_tol = 1e-2;
    double rel_l2_tol = 1e-2;
    double min_cosine_sim = 0.999;
    bool require_top1_match = true;
};

struct ParityReport {
    bool passed = false;
    double max_abs_diff = 0.0;
    double rel_l2_diff = 0.0;
    double cosine_similarity = 1.0;
    std::size_t ref_top1_idx = 0;
    std::size_t opt_top1_idx = 0;
    bool top1_matched = true;
    std::string failure_reason;
};

class NumericalParityGuard {
public:
    static ParityReport verify(const std::vector<float>& ref_out,
                               const std::vector<float>& opt_out,
                               const ParityTolerance& tol = ParityTolerance{});
};

}  // namespace strata::opt
