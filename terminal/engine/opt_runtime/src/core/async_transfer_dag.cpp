#include "strata/opt/async_transfer_dag.hpp"

#include <algorithm>
#include <queue>
#include <unordered_map>

namespace strata::opt {

// ---------------------------------------------------------------------------
// AsyncTransferScheduler (Event単位転送チケット)
// ---------------------------------------------------------------------------

AsyncTransferScheduler::AsyncTransferScheduler(double pcie_h2d_gbps, double launch_overhead_us)
    : pcie_h2d_gbps_(std::max(1.0, pcie_h2d_gbps)),
      launch_overhead_us_(std::max(0.0, launch_overhead_us)) {}

TransferTicket AsyncTransferScheduler::submit_transfer(ExpertKey key, uint64_t bytes, double now_us) {
    const double start_us = std::max(now_us, stream_tail_us_);
    const double xfer_us = launch_overhead_us_ + (static_cast<double>(bytes) / (pcie_h2d_gbps_ * 1e3));
    TransferTicket t;
    t.ticket_id = next_id_++;
    t.key = key;
    t.bytes = bytes;
    t.submit_time_us = now_us;
    t.ready_time_us = start_us + xfer_us;
    t.completed = false;
    stream_tail_us_ = t.ready_time_us;
    tickets_.emplace(t.ticket_id, t);
    return t;
}

double AsyncTransferScheduler::wait_ticket(uint64_t ticket_id, double now_us) {
    auto it = tickets_.find(ticket_id);
    if (it == tickets_.end()) return 0.0;
    it->second.completed = true;
    return std::max(0.0, it->second.ready_time_us - now_us);
}

bool AsyncTransferScheduler::is_ready(uint64_t ticket_id, double now_us) const {
    auto it = tickets_.find(ticket_id);
    if (it == tickets_.end()) return true;
    return it->second.completed || now_us >= it->second.ready_time_us;
}

// ---------------------------------------------------------------------------
// ExchangeOwnershipPool (ゼロコピー所有権交換)
// ---------------------------------------------------------------------------

ExchangeOwnershipPool::ExchangeOwnershipPool(uint32_t vram_slots, uint32_t pinned_host_slots) {
    vram_slots_.resize(vram_slots);
    for (uint32_t i = 0; i < vram_slots; ++i) {
        vram_slots_[i] = BufferSlot{i, ExpertKey{0, static_cast<uint16_t>(i)}, true};
    }
    host_slots_.resize(pinned_host_slots);
    for (uint32_t i = 0; i < pinned_host_slots; ++i) {
        host_slots_[i] = BufferSlot{vram_slots + i, ExpertKey{}, false};
    }
}

bool ExchangeOwnershipPool::rotate_ownership(uint32_t vram_slot_idx,
                                             uint32_t host_slot_idx,
                                             ExpertKey incoming_key) {
    if (vram_slot_idx >= vram_slots_.size() || host_slot_idx >= host_slots_.size()) return false;
    std::swap(vram_slots_[vram_slot_idx].buffer_id, host_slots_[host_slot_idx].buffer_id);
    host_slots_[host_slot_idx].owner_key = vram_slots_[vram_slot_idx].owner_key;
    vram_slots_[vram_slot_idx].owner_key = incoming_key;
    ++zero_copy_swaps_;
    return true;
}

// ---------------------------------------------------------------------------
// ExpertTaskDag (Expert単位完了管理DAG vs 全体バリア比較)
// ---------------------------------------------------------------------------

uint32_t ExpertTaskDag::add_node(DagNodeKind kind, ExpertKey key, double duration_us,
                                 std::vector<uint32_t> deps) {
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back(DagTaskNode{id, kind, key, std::max(0.0, duration_us), std::move(deps)});
    return id;
}

DagScheduleResult ExpertTaskDag::schedule_and_compare() const {
    DagScheduleResult res;
    const std::size_t n = nodes_.size();
    if (n == 0) return res;

    // 1) DAGクリティカルパス（トポロジカル順で最早完了時刻を計算）
    std::vector<uint32_t> indeg(n, 0);
    std::vector<std::vector<uint32_t>> adj(n);
    for (const auto& node : nodes_) {
        for (uint32_t d : node.deps) {
            if (d < n) {
                adj[d].push_back(node.id);
                ++indeg[node.id];
            }
        }
    }

    std::queue<uint32_t> q;
    std::vector<double> earliest_start(n, 0.0);
    std::vector<double> earliest_finish(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        if (indeg[i] == 0) q.push(static_cast<uint32_t>(i));
    }

    while (!q.empty()) {
        const uint32_t u = q.front();
        q.pop();
        res.execution_order.push_back(u);
        earliest_finish[u] = earliest_start[u] + nodes_[u].duration_us;
        res.dag_makespan_us = std::max(res.dag_makespan_us, earliest_finish[u]);
        for (uint32_t v : adj[u]) {
            earliest_start[v] = std::max(earliest_start[v], earliest_finish[u]);
            if (--indeg[v] == 0) q.push(v);
        }
    }

    // 2) 従来型ステージ全体バリア同期: 各 DagNodeKind の最大完了時間を直列合算
    std::unordered_map<uint8_t, double> stage_max;
    for (const auto& node : nodes_) {
        const auto k = static_cast<uint8_t>(node.kind);
        stage_max[k] = std::max(stage_max[k], node.duration_us);
    }
    double barrier_sum = 0.0;
    for (const auto& [k, dur] : stage_max) {
        barrier_sum += dur;
    }
    res.barrier_makespan_us = std::max(res.dag_makespan_us, barrier_sum);
    res.saved_barrier_us = std::max(0.0, res.barrier_makespan_us - res.dag_makespan_us);
    return res;
}

}  // namespace strata::opt
