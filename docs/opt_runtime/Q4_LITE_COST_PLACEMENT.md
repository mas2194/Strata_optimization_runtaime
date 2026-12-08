# Q4 Liteで独自Expert配置を動かす

CUDA版のQ4 Liteに、Opt RuntimeのRTX 4070 Ti向けコストモデルを接続した実験。既定は従来どおりで、ビルド時に `Q4LITE_OPT_RUNTIME=ON`、実行時に `--opt-placement cost` を指定したときだけ有効。GPUで観測したルーターの使用回数を基に、同サイズExpertの実際のVRAM/ホストRAM入れ替えが、コピー時間を回収できそうな場合にのみ許可する。ルーターの選択や数値演算は変更しない。MPC、SSD先読み、CPU/GPU割当、投機デコードの統合ではない。

CMake 3.24以上、CUDA Toolkit、対応C++コンパイラを用意して、RTX 4070 Tiでは次の設定でビルドする。

```sh
cmake -S engine/src/q4lite -B terminal/engine/q4-opt-build \
  -DCMAKE_BUILD_TYPE=Release -DQ4LITE_CUDA_ARCH=89 \
  -DQ4LITE_BW_Q4=ON -DQ4LITE_OPT_RUNTIME=ON
cmake --build terminal/engine/q4-opt-build --target strata-q4-lite -j 6
```

ダウンロード済みCompactとPLE-Q4を使って、ローカルだけで起動する。

```sh
python3 terminal/tools/serve_q4_opt.py \
  --engine terminal/engine/q4-opt-build/strata-q4-lite --mode cost
```

デフォルトURLは `http://127.0.0.1:18095/`。このPCへ配置済みのローカル実行ファイルを使う場合、`--engine` は省略できる。基準値は同じ実行ファイルで `--mode stock`。どちらも同じVRAM予約量で順番に測る。起動ログの `[opt-placement] cost active` と、停止時の `candidates`、`rejected`、`swaps`、`real_copy_ms` で実際に方策を使ったのか判断できる。使用回数の計測が有効にできない環境ではcostモードは起動を拒否し、公式版に切り替わることはない。
