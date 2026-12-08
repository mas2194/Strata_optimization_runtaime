"""Serve the locally built Q4 Lite experiment on loopback, without touching the desktop install."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main() -> int:
    terminal = Path(__file__).resolve().parents[1]
    repo = terminal.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=terminal / "engine/q4-opt-local/strata-q4-lite")
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "GitHub/Strata-data")
    parser.add_argument("--mode", choices=("stock", "cost"), default="cost")
    parser.add_argument("--port", type=int, default=18095)
    parser.add_argument("--vram-reserve", type=int, default=2048, metavar="MiB")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535 or args.vram_reserve < 0:
        parser.error("port must be 1024..65535 and VRAM reserve must be nonnegative")
    exe = args.engine.expanduser().resolve()
    data = args.data_dir.expanduser().resolve()
    models = data / "models/qwen4-35b-a3b"
    model = models / "Qwen4-35B-A3B-Compact.strata"
    ple = models / "Qwen4-35B-A3B-PLE-Q4.gguf"
    tokenizer = data / "packs/qwen4-35b-a3b-compact/tokenizer"
    for needed in (exe, model, ple, tokenizer / "tokenizer.json"):
        if not needed.is_file():
            parser.error(f"missing local file: {needed}")
    if not os.access(exe, os.X_OK):
        parser.error(f"not executable: {exe}")
    server = terminal / "serve/server.py"
    config = {
        "exe": str(exe), "arch": "qwen4exp_q4_lite", "backend": "cuda",
        "tokenizer": str(tokenizer), "model_name": "qwen4-35b-a3b-compact",
        "args": ["--model", str(model), "--ple-gguf", str(ple), "--max-ctx", "4096",
                 "--device", "0", "--vram-reserve", str(args.vram_reserve),
                 "--opt-placement", args.mode],
        "host": "127.0.0.1", "port": args.port, "open_browser": False,
        "parallel": 1, "qwen4_mtp": False, "thinking": False,
    }
    with tempfile.TemporaryDirectory(prefix="strata-q4-opt-") as temp:
        root = Path(temp)
        log = exe.parent / f"engine-{args.mode}-{args.port}.log"
        config["log"] = str(log)
        config_path = root / "run.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", STRATA_HOME=temp,
                   STRATA_DATA_DIR=temp, XDG_STATE_HOME=temp)
        libs = exe.parent / "lib"
        if libs.is_dir():
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(libs), env.get("LD_LIBRARY_PATH", ""))))
        print(f"Q4 Lite {args.mode}: http://127.0.0.1:{args.port}/  engine log: {log}", flush=True)
        p = subprocess.Popen(
            [sys.executable, "-u", str(server), "--engine", "strata", "--config", str(config_path),
             "--host", "127.0.0.1", "--port", str(args.port), "--no-api-key", "--offline"],
            cwd=repo, env=env)
        try:
            return p.wait()
        except KeyboardInterrupt:
            try:
                return p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.terminate()
                return p.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
