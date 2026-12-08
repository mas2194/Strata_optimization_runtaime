#include "strata/opt/numerical_parity_guard.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace strata::opt {

ParityReport NumericalParityGuard::verify(const std::vector<float>& ref_out,
                                          const std::vector<float>& opt_out,
                                          const ParityTolerance& tol) {
    ParityReport r;
    if (ref_out.size() != opt_out.size() || ref_out.empty()) {
        r.passed = false;
        r.failure_reason = "Size mismatch or empty tensor";
        return r;
    }

    double sum_diff_sq = 0.0;
    double sum_ref_sq = 0.0;
    double sum_opt_sq = 0.0;
    double dot = 0.0;

    float ref_max = ref_out[0];
    float opt_max = opt_out[0];
    r.ref_top1_idx = 0;
    r.opt_top1_idx = 0;

    for (std::size_t i = 0; i < ref_out.size(); ++i) {
        if (!std::isfinite(ref_out[i]) || !std::isfinite(opt_out[i])) {
            r.passed = false;
            r.failure_reason = "Non-finite value (NaN/Inf) detected";
            return r;
        }
        const double a = static_cast<double>(ref_out[i]);
        const double b = static_cast<double>(opt_out[i]);
        const double diff = std::abs(a - b);
        r.max_abs_diff = std::max(r.max_abs_diff, diff);
        sum_diff_sq += diff * diff;
        sum_ref_sq += a * a;
        sum_opt_sq += b * b;
        dot += a * b;

        if (ref_out[i] > ref_max) { ref_max = ref_out[i]; r.ref_top1_idx = i; }
        if (opt_out[i] > opt_max) { opt_max = opt_out[i]; r.opt_top1_idx = i; }
    }

    const double ref_norm = std::sqrt(sum_ref_sq);
    const double opt_norm = std::sqrt(sum_opt_sq);
    r.rel_l2_diff = (ref_norm > 1e-12) ? (std::sqrt(sum_diff_sq) / ref_norm) : std::sqrt(sum_diff_sq);
    r.cosine_similarity = (ref_norm > 1e-12 && opt_norm > 1e-12) ? (dot / (ref_norm * opt_norm)) : 1.0;
    r.top1_matched = (r.ref_top1_idx == r.opt_top1_idx);

    std::ostringstream oss;
    if (r.max_abs_diff > tol.max_abs_tol) oss << "max_abs_diff exceeded; ";
    if (r.rel_l2_diff > tol.rel_l2_tol) oss << "rel_l2_diff exceeded; ";
    if (r.cosine_similarity < tol.min_cosine_sim) oss << "cosine_similarity below threshold; ";
    if (tol.require_top1_match && !r.top1_matched) oss << "top1 token mismatch; ";

    r.failure_reason = oss.str();
    r.passed = r.failure_reason.empty();
    return r;
}

}  // namespace strata::opt
