#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "strata/opt/types.hpp"

namespace strata::opt {

// §6, §7: KV量子化 × MTPドラフト有無 × ドラフト深度 × Expert Cache容量の統合最適化

enum class KvQuantFormat : uint8_t {
    INT8 = 0,   // 100% 容量, 標準精度
    K8V4,       // ~77% 容量, Prefill 2-5%低速
    Q4_0        // ~50% 容量, 長文でPerplexity 8-12%悪化リスク
};

inline const char* kv_format_name(KvQuantFormat f) noexcept {
    switch (f) {
        case KvQuantFormat::INT8: return "INT8";
        case KvQuantFormat::K8V4: return "K8V4";
        case KvQuantFormat::Q4_0: return "Q4_0";
    }
    return "UNKNOWN";
}

struct MemoryArbiterInput {
    uint64_t total_vram_bytes = 12ULL * 1024 * 1024 * 1024;  // 例: RTX 4070 Ti 12 GiB
    uint64_t dense_and_runtime_bytes = 2'600ULL * 1024 * 1024;
    uint64_t kv_int8_bytes = 2'048ULL * 1024 * 1024;
    uint64_t mtp_draft_vram_bytes = 850ULL * 1024 * 1024;    // 0.7〜1.0 GiB 競合
    uint64_t expert_blob_bytes = 1'382'400;
    uint32_t total_model_experts = 48 * 128;

    double token_accept_prob = 0.65;         // 1ドラフトトークンあたりの条件付き受理確率
    double max_ppl_degradation_pct = 5.0;    // 許容Perplexity劣化上限 (5%未満ならQ4_0を自動除外)
    uint32_t max_draft_depth = 6;
};

struct UnifiedMemoryDecision {
    KvQuantFormat kv_format = KvQuantFormat::INT8;
    bool enable_mtp = true;
    uint32_t draft_depth = 3;
    uint32_t expert_cache_slots = 0;

    double expected_committed_tokens = 1.0;  // 1 + E[N_accepted]
    double estimated_step_time_ms = 0.0;     // T_draft + T_verify + T_I/O
    double effective_tok_per_sec = 0.0;      // (1 + E[N_accepted]) / T_step
    double estimated_vram_hit_rate = 0.0;
};

// 複数トークン検証時のExpert再利用スコア (§7 問題③)
struct MultiTokenExpertScore {
    ExpertKey key;
    uint32_t token_reuse_count = 1;  // 検証ウィンドウ内で何トークンがこのExpertを使うか
    double utility_per_byte = 0.0;
};

class UnifiedMemoryArbiter {
public:
    // 目的関数 max (1 + E[N_accepted]) / (T_draft + T_verify + T_I/O) を最大化する統合構成を探索
    static UnifiedMemoryDecision optimize(const MemoryArbiterInput& in,
                                          const HardwareCostModel& cost);

    // 検証ウィンドウ内の複数トークン間Expert再利用回数で転送優先度をランク付け
    static std::vector<MultiTokenExpertScore> rank_by_multi_token_reuse(
        const std::vector<std::vector<ExpertKey>>& window_token_experts,
        uint64_t expert_bytes);
};

}  // namespace strata::opt
