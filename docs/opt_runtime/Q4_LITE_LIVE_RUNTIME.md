# Q4 LiteでOpt Runtimeを実行

公式配布版とは別のCUDAローカルビルドで検証する。ビルド時は `-DQ4LITE_OPT_RUNTIME=ON`。このPCでは `terminal/engine/q4-opt-live/` に実行ファイル、照合済みMTPサイドカー、実ルーターから得た参照プロファイルを配置した。

```bash
# PCのこのリポジトリ内で実行
python3 terminal/tools/serve_q4_opt.py --all
# AdaのネイティブEXACT経路と、物理SSD階層も明示的に試す
python3 terminal/tools/serve_q4_opt.py --all --ada-exact --ram-budget 1536
```

ローカルURLは `http://127.0.0.1:18095/`。順番に起動し、Ctrl+Cで停止。 `--all` は、既存MPC、CPU/GPU実ディスパッチ、CUDAイベントでのPCIeステージ、メモリ配分、適応MTP、層別配置プロファイルをまとめて選ぶ。 `--policy greedy|milp|hybrid|strata_original` で別の既存方策を指定できる。確認用 `--trace FILE` は既存ファイルを上書きしない。

| 機能 | 実機経路・制約 |
|---|---|
| Greedy / MILP / MPC / Hybrid / StrataOriginal | 8 forward呼び出しごとにルーターを観測（検証窓では確定する先頭の行のみ学習）。次のサンプルまで該当Expertの指示を保持。 |
| CPU/GPU/PCIeの再割り当て | 1–4行のfloat Expert経路。CPUはピン留めホスト上でExpert出力を実計算し、GPUは常駐またはDMAステージした重みで実行。複数トークンで同一Expertの重みを再利用。 |
| 非同期DAG | 既存のDAGと転送チケットを計画に使用し、実際の転送はCUDA専用ストリーム、依存はExpertごとのCUDAイベントで反映。CPUとCUDAは並行。旧AsyncOverlapBackend単体の時間は合成推定であり、この実経路のタイムスタンプではない。 |
| 所有権とコピー | Expert入れ替え時はGPU一時領域と転送イベントを使い、ホストの`memcpy`を省く。D2D、H2D、D2Hの物理移動は残るため、転送ゼロではない。 |
| 層別配分 / SSD / メモリ | LayerCacheAllocatorの配置順、SsdPrefetchGateと実SSDリング、UnifiedMemoryArbiterによるKV・MTP・Expert容量の起動時選択。SSD読み出し完了を待つ層はあり、すべてがGPU演算に隠れるわけではない。 |
| 適応MTP | 実際の受理率を既存SpeculativeControllerへ戻し、次の要求のドラフト深さとmin-pを適用。先頭ドラフトは常に最低1個検証し、min-pによる間引きは後続ドラフトに適用。Q4 Liteの検証はライブ方策と併用時にグラフではなくeager。 |
| コスト校正 | 物理ディスパッチ時は起動後の最初の方策更新で実モデルのExpertを少数測る。CPUはワーカーごとの実バイト数と演算時間、PCIeは実際に送った重複なしのバイト数とCUDAイベントを使う。MPCはバッチGPU実行（ホストRAM直読を含む）も候補に加える。 |
| Oracle・正しさ | Oracleは未来のルートが必要なため実ルートのオフライン再生専用。NumericalParityGuardは出力検査。 |

GPU側Q8経路、4行を超えるバッチ、Vision、Loop、DFlash2はこの実験のCPU分担の対象外。SSDを強制する設定は、ホスト常駐Expert向けの別のネイティブprefillステージと同時に有効にならない。状況に応じたオプションであり、全パスが毎回発火するものではない。

校正には同じExpertのGPUホスト直読／VRAM常駐の比較も含む。ホスト上のExpertが少数の場合と多数の場合ではGPU待ちが比例しないため、複数の混在率を測って区分線形で補間する。CPU・転送とGPUの保留サンプルは `[opt-probe]` / `[opt-probe-gpu]` に出す。推定CPUコストに固定の最低帯域を置かず、実行可能なワーカー数とバッチ内の同一スラブ再利用を反映する。予測上の差が5 µs以内なら標準GPU経路を選ぶ。標準経路の選択は機能無効化ではなく最適化結果で、層別のExpert配置・先読み・MTPは引き続き有効。

ログ `[opt-exec]` の `cpu_pairs`、`pcie_gpu_pairs`、`dma_slabs`、`reused` が実行実績。`[opt-live]` の提案件数とは別。実際に転送されたサイズや完了を検証し、推定速度は実測に混ぜない。

Debugテストでは、既存のMPC先読みキューとOracle比較が失敗した。方策の入れ替えやテストの期待値調整で隠していない。現在のCPU経路は数値検証用のスカラー実装で、`--all` は速度を最大化する設定ではない。
