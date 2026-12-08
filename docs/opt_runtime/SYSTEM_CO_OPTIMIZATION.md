# Strata 全体最適化（System-Wide Co-Optimization）設計書

## 1. 背景と最終目的関数

Strata は個別の高速化技術（動的Expertキャッシュ、CPU/GPU協調、非同期PCIe、SSDストリーミング、KV量子化、Speculative Decoding、アーキテクチャ別カーネル）を高度に備える一方、**個別最適化同士のメモリ・帯域・同期の干渉**が未解決である。

本設計では、キャッシュヒット率や受理率といった局所指標ではなく、単一の全体目的関数（1確定トークンあたりの壁時計時間最小化）を導入する。

$$
\min_{\pi} \; \frac{\mathbb{E}[T_{\mathrm{wall}}(\pi)]}{\mathbb{E}[N_{\mathrm{committed}}(\pi)]}
$$

制約条件：VRAM総容量 $B_{\mathrm{VRAM}}$、ホストRAM容量 $B_{\mathrm{RAM}}$、層間/タスク間DAG依存関係、PCIe/RAM/SSD帯域上限、および数値誤差上限 $\lVert f_{\mathrm{opt}} - f_{\mathrm{ref}} \rVert \le \epsilon$。

---

## 2. 3段階改良アーキテクチャとモジュール対応

```mermaid
flowchart TB
    subgraph P1["Stage 1: 不要処理・過剰同期の排除"]
        DAG["AsyncTransferDAG (Event単位TransferTicket / Expert完了DAG)"]
        ZeroCopy["ExchangeOwnershipPool (ゼロコピー所有権交換)"]
        Parity["NumericalParityGuard (||f_opt - f_ref|| <= eps)"]
    end

    subgraph P2["Stage 2: 資源・帯域のコストベース制御"]
        LayerAlloc["LayerCacheAllocator (層別限界遅延削減量ベース配分)"]
        SSDGate["SsdPrefetchGate (U(e) = p*T_saved - (1-p)*T_waste - T_cont)"]
    end

    subgraph P3["Stage 3: 予測型統合最適化"]
        Arbiter["UnifiedMemoryArbiter (KV形式 x MTP有無 x Expert容量 同時決定)"]
        MPC["MPCPolicy / HybridPolicy (Makespan + Horizon + Multi-Token Reuse)"]
    end

    P1 --> P2 --> P3
```

### 2.1 Stage 1: 不要な同期とメモリコピーの排除（優先度 1）
- **Event単位転送チケット (`TransferTicket`)**: `remote_experts.cpp` のような Mutex 内 `cudaStreamSynchronize` を排除し、発行と待機を分離。
- **所有権ローテーション (`ExchangeOwnershipPool`)**: `STRATA_EXCHANGE_ROTATE=1` 相当のポインタ所有権交換により、ホスト側バッファコピーをゼロ化。
- **Expert単位完了DAG (`AsyncTaskDag`)**: CPUスレッド全体バリアやSSDステージングの粗い Condition Variable 待機を廃し、読み込み・演算完了したExpertから即座に後続量子化・集約へ進む。

### 2.2 Stage 2: 時間コストベースのキャッシュ配分・SSD先読み（優先度 2〜3）
- **真の評価指標（クリティカルパス回避時間）**: PCIe経由Expertを除外する報告ヒット率の歪みを排し、実際に回避できた待機時間 $\Delta T_{\mathrm{crit}}$ と正味期待利得 $G(e) = \sum_{t=1}^{H} P_t(e)\Delta T_t(e) - T_{\mathrm{migration}}(e)$ を採用。
- **層別動的容量配分 (`LayerCacheAllocator`)**: `expert_cache.cpp` の均等分割 `q = slots_ / n_layers_` を、層ごとのエントロピー・ミス損失に応じた限界利得貪欲配分へ置換。
- **SSD先読みコストゲート (`SsdPrefetchGate`)**: 固定 55%/65% ページキャッシュ閾値を、期待時間削減量 $U(e) = p_e T_{\mathrm{saved}} - (1 - p_e) T_{\mathrm{waste}} - T_{\mathrm{contention}} > 0$ に置換。

### 2.3 Stage 3: KV・Expert・Speculative の統合最適化（優先度 4〜5）
- **統合VRAMアービタ (`UnifiedMemoryArbiter`)**: 単一VRAM枠内で、KV量子化形式（`INT8` / `K8V4` / `Q4_0`）、MTPドラフト有効/無効（約 0.7〜1.0 GiB 競合）、ドラフト深度 $L$、および残余Expert Cacheスロット数を同時に探索し、
  $$\max \frac{1 + \mathbb{E}[N_{\mathrm{accepted}}]}{T_{\mathrm{draft}} + T_{\mathrm{verify}}(\text{cache}, \text{kv}) + T_{\mathrm{I/O}}}$$
  を最大化する構成を選択。
- **複数トークン間Expert再利用**: 検証ウィンドウ内で $m$ トークンから共有されるExpertの転送優先度を $m$ 倍（1転送あたりの利用回数）で評価。

### 2.4 数値的一貫性の保証（優先度 6 / 安全基盤）
- **`NumericalParityGuard`**: CPU単一トークン vs 複数トークン、GPU vs CPU、量子化経路（IQ / NVFP4 等）の出力を共通 Reference 実装と比較し、L2相対誤差・最大絶対誤差・コサイン類似度・Top-1トークン一致を自動検査。

---

## 3. 並列タスク分割（独立ワークストリーム）

| タスクID | 独立モジュール | 依存関係 | 検証方法 |
|---|---|---|---|
| **T1** | `async_transfer_dag.{hpp,cpp}` | `types.hpp` のみ | Mutex外Event待機・ゼロコピー交換・DAG先行実行テスト |
| **T2** | `layer_cache_allocator.{hpp,cpp}` | `types.hpp` のみ | 均等配分 vs 限界利得配分のミス遅延削減比較テスト |
| **T3** | `unified_memory_arbiter.{hpp,cpp}` | `types.hpp` のみ | RTX 4070 Ti (12GB) 条件での KV×MTP×Expert 同時最適解テスト |
| **T4** | `ssd_prefetch_gate.{hpp,cpp}` | `types.hpp` のみ | I/O飽和・低予測精度時の先読み抑止＆高確信時発火テスト |
| **T5** | `numerical_parity_guard.{hpp,cpp}` | 標準ライブラリのみ | 許容誤差内PASS・スケーリング漏れ/発散検出FAILテスト |
