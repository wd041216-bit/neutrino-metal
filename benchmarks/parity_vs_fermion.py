#!/usr/bin/env python3
"""Cross-engine greedy parity & prefill/decode benchmark: neutrino-metal vs Fermion 0.3.39."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_SPLASH = Path("/Users/dawei/Documents/Codex/2026-12-26/new-chat-3/work/splash")
TEXT_MODEL_ROOT = Path((WORK_SPLASH / "run/text.path").read_text().strip())
PREFIX_FILE = WORK_SPLASH / "run/prefix.txt"
FERMION_PY = Path("/Users/dawei/.local/share/uv/tools/fermion-research/bin/python")
FERMION_MODELS = Path.home() / ".fermion/models"


def ensure_gpu_idle() -> None:
    proc = subprocess.run(["pgrep", "-fl", "app.fermion.neutrino2"], capture_output=True, text=True)
    if proc.returncode == 0 and proc.stdout.strip():
        raise RuntimeError(f"Live Fermion service is active; aborting benchmark:\n{proc.stdout.strip()}")


def make_prompt_tokens(base_ids: list[int], target_len: int) -> list[int]:
    if len(base_ids) >= target_len:
        return base_ids[:target_len]
    # Keep BOS/header at start and repeat body cleanly, preserving final assistant turn tokens.
    head = base_ids[:16]
    tail = base_ids[-16:]
    body = base_ids[16:-16] if len(base_ids) > 32 else base_ids
    out = list(head)
    while len(out) + len(tail) < target_len:
        need = target_len - len(tail) - len(out)
        out.extend(body[:need])
    out.extend(tail)
    return out


def run_neutrino(prompt_file: Path, max_new_tokens: int, metallib: Path, env_extra: dict[str, str]) -> dict:
    env = os.environ.copy()
    env.update(env_extra)
    cmd = [
        str(REPO_ROOT / "build/engine-tests/neutrino-greedy"),
        str(metallib),
        str(TEXT_MODEL_ROOT),
        "--prompt",
        str(prompt_file),
        "--max-new-tokens",
        str(max_new_tokens),
        "--kv-format",
        "int8",
        "--step-rows",
        "1",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"neutrino-greedy failed:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_fermion(prompt_file: Path, max_new_tokens: int) -> dict:
    code = r"""
import json, sys, time
from pathlib import Path
from fermion._neutrino2.engine import ColliderNativeEngine

prompt_ids = [int(x) for x in Path(sys.argv[1]).read_text().split()]
max_new = int(sys.argv[2])
m = Path.home() / ".fermion/models"
eng = ColliderNativeEngine(
    m / "neutrino-2-mac.weights",
    max_seq=262144,
    spec_path=m / "neutrino-2-draft-mac-v4.weights",
    kv_mode="k3v2",
    quiet=True,
)
try:
    # Warm up small chunk once so cold shader compilation doesn't distort prefill timing.
    _ = eng.prefill_tokens(prompt_ids[:min(64, len(prompt_ids))], True)
    eng.reset() if hasattr(eng, "reset") else None
    t0 = time.perf_counter()
    tok = eng.prefill_tokens(prompt_ids, True)[0]
    t1 = time.perf_counter()
    prefill_wall_ms = (t1 - t0) * 1e3
    prefill_gpu_ms = eng.last_gpu_ms() if hasattr(eng, "last_gpu_ms") else prefill_wall_ms
    generated = [int(tok)]
    decode_wall_ms = []
    decode_gpu_ms = []
    for _ in range(max_new - 1):
        d0 = time.perf_counter()
        tok = eng.step_token(tok, False)[0]
        d1 = time.perf_counter()
        decode_wall_ms.append((d1 - d0) * 1e3)
        decode_gpu_ms.append(eng.last_gpu_ms() if hasattr(eng, "last_gpu_ms") else (d1 - d0) * 1e3)
        generated.append(int(tok))
    print(json.dumps({
        "prompt_tokens": len(prompt_ids),
        "prefill_gpu_ms": round(prefill_gpu_ms, 3),
        "prefill_wall_ms": round(prefill_wall_ms, 3),
        "prefill_tok_s": round(len(prompt_ids) / (prefill_wall_ms / 1e3), 2),
        "generated_tokens": generated,
        "decode_gpu_ms": [round(x, 3) for x in decode_gpu_ms],
        "decode_wall_ms": [round(x, 3) for x in decode_wall_ms],
    }))
finally:
    eng.close()
"""
    proc = subprocess.run([str(FERMION_PY), "-c", code, str(prompt_file), str(max_new_tokens)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Fermion runner failed:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def compare_tokens(a: list[int], b: list[int]) -> dict:
    n = min(len(a), len(b))
    matches = sum(1 for i in range(n) if a[i] == b[i])
    first_diff = next((i for i in range(n) if a[i] != b[i]), None)
    return {"compared": n, "matches": matches, "match_rate": round(matches / n, 4) if n else 0.0, "first_diff": first_diff}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--metallib", default=str(REPO_ROOT / "build/neutrino.metallib"))
    parser.add_argument("--skip-fermion", action="store_true")
    parser.add_argument("--env-mpp", choices=["auto", "0", "1"], default="auto")
    args = parser.parse_args()

    ensure_gpu_idle()
    base_ids = [int(x) for x in PREFIX_FILE.read_text().split()]
    cases = [
        ("p397", 397, 32),
        ("p2048", 2048, 16),
        ("p8192", 8192, 4),
    ]
    env_extra = {}
    if args.env_mpp != "auto":
        env_extra["NEUTRINO_FV51_MPP"] = args.env_mpp

    results = {"metallib": args.metallib, "env_mpp": args.env_mpp, "cases": {}}
    with tempfile.TemporaryDirectory(prefix="neutrino_parity_") as tmp:
        tmp_dir = Path(tmp)
        for name, length, max_new in cases:
            ids = make_prompt_tokens(base_ids, length)
            pfile = tmp_dir / f"{name}.txt"
            pfile.write_text(" ".join(map(str, ids)))
            print(f"=== Case {name} (prompt={length}, max_new={max_new}) ===", flush=True)
            n_res = run_neutrino(pfile, max_new, Path(args.metallib), env_extra)
            entry: dict = {"neutrino": n_res}
            print(
                f"  neutrino-metal: prefill={n_res['prefill_wall_ms']:.1f}ms ({n_res['prefill_tok_s']:.1f} tok/s), "
                f"gpu={n_res['prefill_gpu_ms']:.1f}ms, toks={n_res['generated_tokens'][:8]}",
                flush=True,
            )
            if not args.skip_fermion:
                f_res = run_fermion(pfile, max_new)
                cmp_res = compare_tokens(n_res["generated_tokens"], f_res["generated_tokens"])
                entry["fermion"] = f_res
                entry["parity"] = cmp_res
                print(
                    f"  fermion 0.3.39: prefill={f_res['prefill_wall_ms']:.1f}ms ({f_res['prefill_tok_s']:.1f} tok/s), "
                    f"gpu={f_res['prefill_gpu_ms']:.1f}ms, toks={f_res['generated_tokens'][:8]}",
                    flush=True,
                )
                print(f"  parity: {cmp_res}", flush=True)
            results["cases"][name] = entry

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
