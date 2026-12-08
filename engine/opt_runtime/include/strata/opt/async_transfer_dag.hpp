#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "strata/opt/types.hpp"

namespace strata::opt {

// ---------------------------------------------------------------------------
// 1. Event単位転送チケット (Mutex外待機によるストリーム全体同期の排除)
// ---------------------------------------------------------------------------
struct TransferTicket {
    uint64_t ticket_id = 0;
    ExpertKey key;
    uint64_t bytes = 0;
    double submit_time_us = 0.0;
    double ready_time_us = 0.0;
    bool completed = false;
};

class AsyncTransferScheduler {
public:
    explicit AsyncTransferScheduler(double pcie_h2d_gbps = 24.0, double launch_overhead_us = 12.0);

    // ロック保持を最小限にして非同期コピーを発行し、チケットを返す
    TransferTicket submit_transfer(ExpertKey key, uint64_t bytes, double now_us);

    // 必要になった時点で個別Eventの完了のみを待機（戻り値: 実際にブロックした待機時間[us]）
    double wait_ticket(uint64_t ticket_id, double now_us);

    bool is_ready(uint64_t ticket_id, double now_us) const;
    uint64_t total_submitted() const noexcept { return next_id_ - 1; }

private:
    double pcie_h2d_gbps_ = 24.0;
    double launch_overhead_us_ = 12.0;
    double stream_tail_us_ = 0.0;
    uint64_t next_id_ = 1;
    std::unordered_map<uint64_t, TransferTicket> tickets_;
};

// ---------------------------------------------------------------------------
// 2. ゼロコピー所有権交換プール (STRATA_EXCHANGE_ROTATE 相当)
// ---------------------------------------------------------------------------
struct BufferSlot {
    uint32_t buffer_id = 0;
    ExpertKey owner_key;
    bool in_vram = false;
};

class ExchangeOwnershipPool {
public:
    ExchangeOwnershipPool(uint32_t vram_slots, uint32_t pinned_host_slots);

    // データコピーなしにVRAMスロットとHostスロットの所有権IDを入れ替える
    bool rotate_ownership(uint32_t vram_slot_idx, uint32_t host_slot_idx, ExpertKey incoming_key);

    uint64_t zero_copy_swaps() const noexcept { return zero_copy_swaps_; }
    uint64_t saved_copy_bytes(uint64_t avg_expert_bytes) const noexcept {
        return zero_copy_swaps_ * avg_expert_bytes;
    }

private:
    std::vector<BufferSlot> vram_slots_;
    std::vector<BufferSlot> host_slots_;
    uint64_t zero_copy_swaps_ = 0;
};

// ---------------------------------------------------------------------------
// 3. Expert単位完了管理DAG (全体バリア排除・読込済みExpertの先行実行)
// ---------------------------------------------------------------------------
enum class DagNodeKind : uint8_t {
    SSD_LOAD = 0,
    PCIE_DMA,
    EXPERT_COMPUTE,
    ACT_QUANTIZE,
    LAYER_REDUCE
};

struct DagTaskNode {
    uint32_t id = 0;
    DagNodeKind kind = DagNodeKind::EXPERT_COMPUTE;
    ExpertKey key;
    double duration_us = 0.0;
    std::vector<uint32_t> deps;
};

struct DagScheduleResult {
    double dag_makespan_us = 0.0;         // Expert単位DAG実行のクリティカルパス長
    double barrier_makespan_us = 0.0;     // 従来型の全体バリア同期を入れた場合の所要時間
    double saved_barrier_us = 0.0;        // 削減された待機時間
    std::vector<uint32_t> execution_order;
};

class ExpertTaskDag {
public:
    uint32_t add_node(DagNodeKind kind, ExpertKey key, double duration_us,
                      std::vector<uint32_t> deps = {});

    // DAGクリティカルパスと従来型ステージ別バリア同期の比較シミュレーション
    DagScheduleResult schedule_and_compare() const;

private:
    std::vector<DagTaskNode> nodes_;
};

}  // namespace strata::opt
