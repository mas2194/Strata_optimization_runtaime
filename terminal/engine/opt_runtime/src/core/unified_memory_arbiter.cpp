#include "strata/opt/unified_memory_arbiter.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace strata::opt {

UnifiedMemoryDecision UnifiedMemoryArbiter::optimize(const MemoryArbiterInput& in,
                                                     const HardwareCostModel& cost) {
    UnifiedMemoryDecision best;
    best.effective_tok_per_sec = -1.0;

    struct KvProfile {
        KvQuantFormat fmt;
        double mem_ratio;
        double extra_overhead_ms;
        double ppl_degradation_pct;
    };
    const std::vector<KvProfile> kv_profiles = {
        {KvQuantFormat::INT8, 1.00, 0.00, 0.0},
        {KvQuantFormat::K8V4, 0.77, 0.45, 1.8},
        {KvQuantFormat::Q4_0, 0.50, 0.90, 10.0},
    };

    const double p = std::clamp(in.token_accept_prob, 0.05, 0.98);

    for (const auto& kv : kv_profiles) {
        // 精度制約チェック (Perplexity劣化上限を超えるKV量子化は除外)
        if (kv.ppl_degradation_pct > in.max_ppl_degradation_pct) continue;

        const uint64_t kv_bytes = static_cast<uint64_t>(static_cast<double>(in.kv_int8_bytes) * kv.mem_ratio);
        for (bool use_mtp : {false, true}) {
            const uint64_t mtp_bytes = use_mtp ? in.mtp_draft_vram_bytes : 0ULL;
            const uint64_t fixed_bytes = in.dense_and_runtime_bytes + kv_bytes + mtp_bytes;
            if (fixed_bytes >= in.total_vram_bytes) continue;

            const uint64_t expert_vram_bytes = in.total_vram_bytes - fixed_bytes;
            const uint32_t slots = static_cast<uint32_t>(
                std::min<uint64_t>(in.total_model_experts,
                                   expert_vram_bytes / std::max<uint64_t>(1, in.expert_blob_bytes)));

            // Zipf的カバレッジ曲線によるVRAMヒット率推定: hit ~ (slots / total)^0.42
            const double slot_ratio =
                std::clamp(static_cast<double>(slots) / std::max<double>(1.0, in.total_model_experts), 0.0, 1.0);
            const double hit_rate = std::clamp(std::pow(slot_ratio, 0.42), 0.05, 0.99);

            const uint32_t max_d = use_mtp ? std::max<uint32_t>(1, in.max_draft_depth) : 0u;
            const uint32_t min_d = use_mtp ? 1u : 0u;

            for (uint32_t d = min_d; d <= max_d; ++d) {
                // 期待確定トークン数: 1 + E[N_accepted] = (1 - p^(d+1)) / (1 - p)
                const double expected_committed =
                    (d == 0) ? 1.0
                             : ((p > 0.999) ? static_cast<double>(d + 1)
                                            : (1.0 - std::pow(p, static_cast<double>(d + 1))) / (1.0 - p));

                // ステップ時間: T_draft + T_verify + T_I/O + T_kv_overhead
                const double t_draft_ms = (d == 0) ? 0.0 : (0.55 * static_cast<double>(d));
                // 複数トークン検証時のユニークExpert数増加（重複再利用あり: (1 + d)^0.58）
                const double unique_expert_scale = std::pow(static_cast<double>(1 + d), 0.58);
                const double base_gpu_ms = 6.5 * (1.0 + 0.08 * static_cast<double>(d));
                const double base_io_ms = (1.0 - hit_rate) * 28.0 * unique_expert_scale *
                                          (24.0 / std::max(4.0, cost.pcie_h2d_gbps));
                const double t_step_ms = t_draft_ms + base_gpu_ms + base_io_ms + kv.extra_overhead_ms;
                const double eff_tok_s = (expected_committed / t_step_ms) * 1000.0;

                if (eff_tok_s > best.effective_tok_per_sec) {
                    best.kv_format = kv.fmt;
                    best.enable_mtp = use_mtp;
                    best.draft_depth = d;
                    best.expert_cache_slots = slots;
                    best.expected_committed_tokens = expected_committed;
                    best.estimated_step_time_ms = t_step_ms;
                    best.effective_tok_per_sec = eff_tok_s;
                    best.estimated_vram_hit_rate = hit_rate;
                }
            }
        }
    }
    return best;
}

std::vector<MultiTokenExpertScore> UnifiedMemoryArbiter::rank_by_multi_token_reuse(
    const std::vector<std::vector<ExpertKey>>& window_token_experts,
    uint64_t expert_bytes) {
    std::unordered_map<ExpertKey, uint32_t, ExpertKeyHash> reuse_counts;
    for (const auto& token_exps : window_token_experts) {
        for (const auto& k : token_exps) {
            ++reuse_counts[k];
        }
    }

    const double mb = std::max(0.01, static_cast<double>(expert_bytes) / (1024.0 * 1024.0));
    std::vector<MultiTokenExpertScore> scores;
    scores.reserve(reuse_counts.size());
    for (const auto& [k, cnt] : reuse_counts) {
        scores.push_back(MultiTokenExpertScore{k, cnt, static_cast<double>(cnt) / mb});
    }
    std::sort(scores.begin(), scores.end(),
              [](const auto& a, const auto& b) { return a.token_reuse_count > b.token_reuse_count; });
    return scores;
}

}  // namespace strata::opt
