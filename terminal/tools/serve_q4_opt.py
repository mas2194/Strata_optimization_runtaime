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
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "GitHub/Strata-data")
    parser.add_argument("--mode", choices=("stock", "cost"), default="cost")
    parser.add_argument("--all", action="store_true", help="use existing MPC, physical dispatch, memory and adaptive MTP together")
    parser.add_argument("--async-overlap", action="store_true")
    parser.add_argument("--ram-budget", type=int, metavar="MiB")
    parser.add_argument("--ada-exact", action="store_true", help="enable the native exact NVIDIA kernels")
    parser.add_argument("--policy", choices=("strata_original", "greedy", "milp", "mpc", "hybrid"))
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--layer-profile", type=Path)
    parser.add_argument("--memory-auto", action="store_true")
    parser.add_argument("--draft-adapt", action="store_true")
    parser.add_argument("--mtp-file", type=Path)
    parser.add_argument("--spec", type=int, metavar="K")
    parser.add_argument("--port", type=int, default=18095)
    parser.add_argument("--vram-reserve", type=int, default=1024, metavar="MiB")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535 or args.vram_reserve < 0:
        parser.error("port must be 1024..65535 and VRAM reserve must be nonnegative")
    if args.all:
        args.policy = args.policy or "mpc"
        args.async_overlap = args.memory_auto = args.draft_adapt = True
    if args.ram_budget is not None and args.ram_budget < 0:
        parser.error("--ram-budget must be nonnegative")
    if args.async_overlap and not args.policy:
        parser.error("--async-overlap requires --policy")
    if args.trace and not args.policy:
        parser.error("--trace requires --policy")
    new_mode = args.policy or args.memory_auto or args.draft_adapt or args.mtp_file or args.layer_profile
    default = terminal / "engine" / ("q4-opt-live" if new_mode else "q4-opt-local") / "strata-q4-lite"
    exe = (args.engine or default).expanduser().resolve()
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
    mtp_file = args.mtp_file
    if (args.draft_adapt or args.memory_auto) and mtp_file is None:
        bundled_mtp = exe.parent / "Qwen4-35B-A3B-MTP.strata"
        if bundled_mtp.is_file():
            mtp_file = bundled_mtp
    if args.draft_adapt and mtp_file is None:
        parser.error("--draft-adapt needs a verified local --mtp-file")
    if mtp_file is not None:
        mtp_file = mtp_file.expanduser().resolve()
        if not mtp_file.is_file():
            parser.error(f"missing MTP file: {mtp_file}")
    engine_args = ["--model", str(model), "--ple-gguf", str(ple), "--max-ctx", "4096",
                   "--device", "0", "--vram-reserve", str(args.vram_reserve),
                   "--opt-placement", "stock" if new_mode else args.mode]
    if args.policy:
        engine_args += ["--opt-policy", args.policy]
    if args.trace:
        engine_args += ["--opt-trace-out", str(args.trace.expanduser().resolve())]
    if args.all and args.layer_profile is None:
        default_profile = exe.parent / "qwen4-opt-reference-routes.jsonl"
        if default_profile.is_file():
            args.layer_profile = default_profile
        else:
            parser.error("--all needs an existing --layer-profile")
    if args.layer_profile:
        layer_profile = args.layer_profile.expanduser().resolve()
        if not layer_profile.is_file():
            parser.error(f"missing route trace: {layer_profile}")
        engine_args += ["--opt-layer-profile", str(layer_profile)]
    if args.async_overlap:
        engine_args.append("--opt-async-overlap")
        if args.all:
            engine_args.append("--opt-telemetry-calibration")
    if args.ram_budget is not None:
        engine_args += ["--ram-budget-mib", str(args.ram_budget)]
    if args.memory_auto:
        engine_args.append("--opt-memory-auto")
    if args.draft_adapt:
        engine_args.append("--opt-draft-adapt")
    if mtp_file is not None:
        spec_k = args.spec if args.spec is not None else (4 if args.draft_adapt else 3)
        engine_args += ["--mtp", str(mtp_file), "--spec", str(spec_k)]
    server = terminal / "serve/server.py"
    config = {
        "exe": str(exe), "arch": "qwen4exp_q4_lite", "backend": "cuda",
        "tokenizer": str(tokenizer), "model_name": "qwen4-35b-a3b-compact",
        "args": engine_args,
        "host": "127.0.0.1", "port": args.port, "open_browser": False,
        "parallel": 1, "qwen4_mtp": str(mtp_file) if mtp_file else False, "qwen4_mtp_mode": "on" if mtp_file else "off", "thinking": False,
    }
    label = ("all-" + args.policy) if args.all else args.policy or ("auto-memory" if args.memory_auto else "draft-adapt" if args.draft_adapt else args.mode)
    with tempfile.TemporaryDirectory(prefix="strata-q4-opt-") as temp:
        root = Path(temp)
        log = exe.parent / f"engine-{label}-{args.port}.log"
        config["log"] = str(log)
        config_path = root / "run.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", STRATA_HOME=temp,
                   STRATA_DATA_DIR=temp, XDG_STATE_HOME=temp)
        if args.ada_exact:
            env.update(STRATA_NV_Q4="1", STRATA_NV_Q4_EXACT="1")
        libs = exe.parent / "lib"
        if libs.is_dir():
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(libs), env.get("LD_LIBRARY_PATH", ""))))
        print(f"Q4 Lite {label}: http://127.0.0.1:{args.port}/  engine log: {log}", flush=True)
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
