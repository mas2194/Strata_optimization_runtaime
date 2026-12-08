# 既存Opt Runtime方策とQ4 Lite

CUDA用の実験アダプターは `-DQ4LITE_OPT_RUNTIME=ON` でビルドする。従来の公式配布エンジンは置き換えない。RTX 4070 Ti上のテスト用バイナリは `terminal/engine/q4-opt-live/strata-q4-lite` に配置した。

```sh
python3 terminal/tools/serve_q4_opt.py --policy mpc
python3 terminal/tools/serve_q4_opt.py --policy hybrid --memory-auto
python3 terminal/tools/serve_q4_opt.py --draft-adapt
```

上記は同じポートを使うため、順番に実行する。検証済みMTPサイドカーはローカル実験バイナリの隣に保存している。別フォルダでは `--mtp-file` で指定できる。既定は `http://127.0.0.1:18095/`、Ctrl+Cで停止。

| 機能 | 接続状況 |
|---|---|
| 既存StrataOriginal / Greedy / MILP / MPC / Hybrid | 実ルーターを1トークン解読の8回に1回観測。既存の方策実装をそのまま呼ぶ。ネイティブの入れ替え判定は止め、選択された実行可能な同サイズExpertの入れ替えとRAM先読みを実行する。 |
| SSD先読み | 既存のSsdPrefetchGateと物理SSDリングを接続。予測候補で実際に読み込む。計算と重ねる実装ではない。 |
| KV・MTP・Expert容量 | 既存UnifiedMemoryArbiterによる起動時選択。KV形式、MTPとその初期深さ、Expertバイト上限に反映。候補決定のtok/sは推定。ランタイム途中でKV形式は変更しない。 |
| MTP適応 | 既存SpeculativeControllerに前要求の受理実績を入力し、次の要求の深さを変更。推奨min-pはログのみ。ライブ方策と同時にはオンにできない。 |
| 層別配分 | `--layer-profile` に既存のルータートレースを渡すと、LayerCacheAllocatorの出力を実際の初期配置順に反映する。推定スロット数と実際のVRAM常駐は、スラブサイズが異なるため一致を保証しない。 |
| Oracle | 未来のルートが必要なのでオフライン専用。ライブトレースを `strata_oracle_replay` に入力できる。出力速度は推定。 |
| CPU/GPU演算の再割り当て・独自AsyncOverlapBackend/DAG・ゼロコピー交換 | 未接続。CUDAのGPU/ホスト読み取りは既存のカーネルのまま。対応しない提案はログに数える。 |

`--trace /path/to/new.jsonl` は既存ファイルを上書きしない。ログ `[opt-live]` に実際に実行した入れ替え数、RAM/SSD先読み数、未適用のCPU提案を分けて出す。公開モデル・公式エンジンのデータを変更しない。

## 検証

生成速度の計測と、Oracleや非同期バックエンドの推定値は別扱い。成立条件が重なる全機能の同時運用はまだ検証していない。既存DebugテストのMPC先読みキューとOracle基準比較は失敗し、改修で期待値や検査を緩めていない。
