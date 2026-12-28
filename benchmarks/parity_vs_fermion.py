#!/usr/bin/env python3
"""Cross-engine greedy parity & prefill/decode benchmark: neutrino-metal vs Fermion 0.3.39."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def require_path(value: str | None, env_name: str, label: str) -> Path:
    raw = value or os.environ.get(env_name, "")
    if not raw:
        raise SystemExit(f"error: {label} is required (pass CLI flag or set {env_name})")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"error: {label} does not exist: {path}")
    return path


def resolve_fermion_python(value: str | None) -> Path:
    raw = value or os.environ.get("FERMION_PYTHON", "") or shutil.which("python3") or ""
    if not raw:
        raise SystemExit("error: Fermion Python interpreter not found (pass --fermion-python or set FERMION_PYTHON)")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"error: --fermion-python does not exist: {path}")
    return path


def make_prompt_tokens(base_ids: list[int], target_len: int) -> list[int]:
    if len(base_ids) >= target_len:
        return base_ids[:target_len]
    # Keep BOS/header at start and repeat body cleanly, preserving final assistant turn tokens.
    head = base_ids[:16]
    tail = base_ids[-16:]
    body = base_ids[16:-16] if len(base_ids) > 32 else base_ids
    out = list(head)
    while len(out) + len(tail) < target_len:
        need = target_len - len(tail) - out.__len__()
        out.extend(body[:need])
    out.extend(tail)
    return out


def run_neutrino(
    prompt_file: Path, max_new_tokens: int, metallib: Path, model_root: Path, env_extra: dict[str, str]
) -> dict:
    env = os.environ.copy()
    env.update(env_extra)
    cmd = [
        str(REPO_ROOT / "build/engine-tests/neutrino-greedy"),
        str(metallib),
        str(model_root),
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


def run_fermion(prompt_file: Path, max_new_tokens: int, fermion_py: Path, fermion_models: Path) -> dict:
    code = r"""
import json, sys, time
from pathlib import Path
from fermion._neutrino2.engine import ColliderNativeEngine

prompt_ids = [int(x) for x in Path(sys.argv[1]).read_text().split()]
max_new = int(sys.argv[2])
m = Path(sys.argv[3])
eng = ColliderNativeEngine(
    m / "neutrino-2-mac.weights",
    max_seq=262144,
    spec_path=m / "neutrino-2-draft-mac-v4.weights",
    kv_mode="k3v2",
    quiet=True,
)
try:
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
    proc = subprocess.run(
        [str(fermion_py), "-c", code, str(prompt_file), str(max_new_tokens), str(fermion_models)],
        capture_output=True,
        text=True,
    )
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
    parser.add_argument("--model-root", default=None, help="Prepared text model root (or NEUTRINO_MODEL_ROOT)")
    parser.add_argument("--prompt-file", default=None, help="Space-separated token IDs file (or NEUTRINO_PROMPT_FILE)")
    parser.add_argument("--fermion-python", default=None, help="Python executable with fermion installed (or FERMION_PYTHON)")
    parser.add_argument(
        "--fermion-models",
        default=None,
        help="Directory holding neutrino-2-mac.weights (or FERMION_MODELS, default ~/.fermion/models)",
    )
    parser.add_argument("--metallib", default=str(REPO_ROOT / "build/neutrino.metallib"))
    parser.add_argument("--skip-fermion", action="store_true")
    parser.add_argument("--env-mpp", choices=["auto", "0", "1"], default="auto")
    args = parser.parse_args()

    model_root = require_path(args.model_root, "NEUTRINO_MODEL_ROOT", "--model-root")
    prefix_file = require_path(args.prompt_file, "NEUTRINO_PROMPT_FILE", "--prompt-file")
    fermion_py = None
    fermion_models = Path(os.environ.get("FERMION_MODELS", str(Path.home() / ".fermion/models"))).expanduser()
    if args.fermion_models:
        fermion_models = Path(args.fermion_models).expanduser().resolve()
    if not args.skip_fermion:
        fermion_py = resolve_fermion_python(args.fermion_python)

    base_ids = [int(x) for x in prefix_file.read_text().split()]
    cases = [
        ("p397", 397, 32),
        ("p2048", 2048, 16),
        ("p8192", 8192, 4),
    ]
    env_extra = {}
    if args.env_mpp != "auto":
        env_extra["NEUTRINO_FV51_MPP"] = args.env_mpp

    results = {"metallib": os.path.relpath(args.metallib, REPO_ROOT), "env_mpp": args.env_mpp, "cases": {}}
    with tempfile.TemporaryDirectory(prefix="neutrino_parity_") as tmp:
        tmp_dir = Path(tmp)
        for name, length, max_new in cases:
            ids = make_prompt_tokens(base_ids, length)
            pfile = tmp_dir / f"{name}.txt"
            pfile.write_text(" ".join(map(str, ids)))
            print(f"=== Case {name} (prompt={length}, max_new={max_new}) ===", flush=True)
            n_res = run_neutrino(pfile, max_new, Path(args.metallib), model_root, env_extra)
            entry: dict = {"neutrino": n_res}
            print(
                f"  neutrino-metal: prefill={n_res['prefill_wall_ms']:.1f}ms ({n_res['prefill_tok_s']:.1f} tok/s), "
                f"gpu={n_res['prefill_gpu_ms']:.1f}ms, toks={n_res['generated_tokens'][:8]}",
                flush=True,
            )
            if fermion_py is not None:
                f_res = run_fermion(pfile, max_new, fermion_py, fermion_models)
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
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
