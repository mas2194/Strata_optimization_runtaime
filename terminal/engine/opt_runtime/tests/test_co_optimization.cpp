#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "strata/opt/async_transfer_dag.hpp"
#include "strata/opt/hardware_cost_model.hpp"
#include "strata/opt/layer_cache_allocator.hpp"
#include "strata/opt/numerical_parity_guard.hpp"
#include "strata/opt/ssd_prefetch_gate.hpp"
#include "strata/opt/unified_memory_arbiter.hpp"

using namespace strata::opt;

int main() {
    const HardwareCostModel hw = HardwareCostCalibrator::preset_rtx4070ti();

    // 1. Event単位転送チケット & ゼロコピー所有権交換 & Expert単位DAG
    {
        AsyncTransferScheduler sched(24.0, 10.0);
        auto t1 = sched.submit_transfer(ExpertKey{0, 1}, hw.avg_expert_bytes, 0.0);
        auto t2 = sched.submit_transfer(ExpertKey{0, 2}, hw.avg_expert_bytes, 5.0);
        assert(t2.ready_time_us > t1.ready_time_us);
        // 他の独立処理に 80us 使った後に t1 を待てば待機時間ゼロ
        assert(sched.wait_ticket(t1.ticket_id, 80.0) == 0.0);

        ExchangeOwnershipPool pool(4, 4);
        assert(pool.rotate_ownership(0, 0, ExpertKey{1, 7}));
        assert(pool.zero_copy_swaps() == 1);
        assert(pool.saved_copy_bytes(hw.avg_expert_bytes) == hw.avg_expert_bytes);

        ExpertTaskDag dag;
        // Expert A (遅いSSD読込 120us -> 演算 30us -> 量子化 10us)
        auto a_load = dag.add_node(DagNodeKind::SSD_LOAD, {0, 1}, 120.0);
        auto a_comp = dag.add_node(DagNodeKind::EXPERT_COMPUTE, {0, 1}, 30.0, {a_load});
        auto a_q = dag.add_node(DagNodeKind::ACT_QUANTIZE, {0, 1}, 10.0, {a_comp});
        // Expert B (速いDMA 40us -> 重い演算 90us -> 量子化 10us)
        auto b_load = dag.add_node(DagNodeKind::PCIE_DMA, {0, 2}, 40.0);
        auto b_comp = dag.add_node(DagNodeKind::EXPERT_COMPUTE, {0, 2}, 90.0, {b_load});
        auto b_q = dag.add_node(DagNodeKind::ACT_QUANTIZE, {0, 2}, 10.0, {b_comp});
        dag.add_node(DagNodeKind::LAYER_REDUCE, {0, 0}, 8.0, {a_q, b_q});

        auto res = dag.schedule_and_compare();
        assert(res.dag_makespan_us < res.barrier_makespan_us);
        assert(res.saved_barrier_us > 0.0);
        std::cout << "[PASS] test_async_dag_and_zero_copy (dag=" << res.dag_makespan_us
                  << "us vs barrier=" << res.barrier_makespan_us << "us, saved=" << res.saved_barrier_us << "us)\n";
    }

    // 2. PCIe除外バイアスの検出 & 層別動的VRAM容量配分
    {
        auto state_a = compute_true_cache_metrics(60, 10, 30, hw);
        auto state_b = compute_true_cache_metrics(50, 40, 10, hw);
        // 状態Bは真のヒット率・回避時間ともに悪化しているのに、旧報告ヒット率は上昇してしまう
        assert(state_b.legacy_reported_hit_rate > state_a.legacy_reported_hit_rate);
        assert(state_b.true_vram_hit_rate < state_a.true_vram_hit_rate);
        assert(state_b.avoided_critical_us < state_a.avoided_critical_us);

        // 層0は超偏り(上位4個に集中)、層1は一様に近い分布
        LayerRoutingProfile p0;
        p0.layer_id = 0;
        p0.miss_penalty_us = 90.0;
        p0.sorted_expert_probs = {0.30, 0.25, 0.20, 0.15, 0.04, 0.03, 0.02, 0.01};

        LayerRoutingProfile p1;
        p1.layer_id = 1;
        p1.miss_penalty_us = 40.0;
        p1.sorted_expert_probs = {0.14, 0.14, 0.13, 0.13, 0.12, 0.12, 0.11, 0.11};

        auto alloc = LayerCacheAllocator::allocate({p0, p1}, 6, 1);
        assert(alloc.slots_per_layer[0] > alloc.slots_per_layer[1]);
        assert(alloc.expected_miss_latency_optimized_us < alloc.expected_miss_latency_equal_us);
        std::cout << "[PASS] test_true_metrics_and_layer_allocator (slots=[" << alloc.slots_per_layer[0]
                  << "," << alloc.slots_per_layer[1] << "], miss_loss_reduction=" << alloc.latency_reduction_pct << "%)\n";
    }

    // 3. KV × MTP × Expert Cache 統合メモリ配分 & 複数トークン間Expert再利用
    {
        MemoryArbiterInput in;
        in.total_vram_bytes = 12ULL * 1024 * 1024 * 1024;
        in.max_ppl_degradation_pct = 5.0;  // Q4_0 (10%劣化) を除外
        in.token_accept_prob = 0.65;
        auto dec = UnifiedMemoryArbiter::optimize(in, hw);
        assert(dec.kv_format != KvQuantFormat::Q4_0);
        assert(dec.effective_tok_per_sec > 0.0);
        assert(dec.expert_cache_slots > 0);

        // 受理率が極端に低い(0.10)環境ではMTP無効化の方が速くなること
        MemoryArbiterInput low_acc = in;
        low_acc.token_accept_prob = 0.10;
        auto dec_low = UnifiedMemoryArbiter::optimize(low_acc, hw);
        assert(!dec_low.enable_mtp && dec_low.draft_depth == 0);

        std::vector<std::vector<ExpertKey>> window = {
            {{0, 1}, {0, 2}},
            {{0, 1}, {0, 3}},
            {{0, 1}, {0, 4}},
            {{0, 1}, {0, 2}},
        };
        auto ranked = UnifiedMemoryArbiter::rank_by_multi_token_reuse(window, hw.avg_expert_bytes);
        assert(ranked[0].key == (ExpertKey{0, 1}) && ranked[0].token_reuse_count == 4);
        std::cout << "[PASS] test_unified_memory_arbiter (kv=" << kv_format_name(dec.kv_format)
                  << ", mtp=" << (dec.enable_mtp ? "ON" : "OFF") << ", depth=" << dec.draft_depth
                  << ", eff_tok_s=" << dec.effective_tok_per_sec << ")\n";
    }

    // 4. SSD先読みコストベースゲート
    {
        SsdPrefetchGate gate(10.0);
        SsdHardwareState healthy_ssd;
        healthy_ssd.page_cache_occupancy = 0.40;
        healthy_ssd.inflight_io_queue_depth = 1;

        SsdHardwareState congested_ssd;
        congested_ssd.page_cache_occupancy = 0.85;
        congested_ssd.inflight_io_queue_depth = 12;

        SsdPrefetchCandidate high_p{{0, 5}, 0.85, hw.avg_expert_bytes};
        SsdPrefetchCandidate low_p{{0, 6}, 0.20, hw.avg_expert_bytes};

        assert(gate.evaluate(high_p, healthy_ssd).should_prefetch);
        assert(!gate.evaluate(low_p, healthy_ssd).should_prefetch);
        assert(!gate.evaluate(high_p, congested_ssd).should_prefetch);
        std::cout << "[PASS] test_ssd_prefetch_gate\n";
    }

    // 5. カーネル数値一貫性検証 (NumericalParityGuard)
    {
        std::vector<float> ref = {0.1f, -0.5f, 2.4f, 0.8f, -1.2f};
        std::vector<float> ok_opt = {0.101f, -0.499f, 2.402f, 0.799f, -1.201f};
        std::vector<float> broken_scale = {0.01f, -0.05f, 0.24f, 1.50f, -0.12f};

        auto rep_ok = NumericalParityGuard::verify(ref, ok_opt);
        auto rep_bad = NumericalParityGuard::verify(ref, broken_scale);
        assert(rep_ok.passed && rep_ok.top1_matched);
        assert(!rep_bad.passed && !rep_bad.top1_matched);
        std::cout << "[PASS] test_numerical_parity_guard (ok_rel_l2=" << rep_ok.rel_l2_diff
                  << ", bad_detected=" << rep_bad.failure_reason << ")\n";
    }

    std::cout << "Summary: 5/5 co-optimization tests passed.\n";
    return 0;
}
