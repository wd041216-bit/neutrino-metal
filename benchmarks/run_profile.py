#!/usr/bin/env python3
"""Run decode-profile across M=1, Verify M=8, Prefill 2048, and Vision grids."""

from __future__ import annotations

import argparse
import json
import os
import re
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


def make_prompt(prefix_file: Path, target_len: int, dest: Path) -> Path:
    base_ids = [int(x) for x in prefix_file.read_text().split()]
    if target_len <= len(base_ids):
        out = base_ids[:target_len]
    else:
        head, tail = base_ids[:16], base_ids[-16:]
        body = base_ids[16:-16]
        out = list(head)
        while len(out) + len(tail) < target_len:
            out.extend(body[: target_len - len(tail) - len(out)])
        out.extend(tail)
    dest.write_text(" ".join(map(str, out)))
    return dest


def parse_sections(text: str) -> list[dict]:
    sections = []
    current = None
    for line in text.splitlines():
        m = re.match(r"^== (.+?): ([\d.]+) ms fused, ([\d.]+) ms as (\d+) separate dispatches ==$", line)
        if m:
            current = {
                "title": m.group(1),
                "fused_ms": float(m.group(2)),
                "replay_ms": float(m.group(3)),
                "dispatches": int(m.group(4)),
                "kernels": [],
            }
            sections.append(current)
            continue
        if current is not None:
            km = re.match(r"^(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%$", line)
            if km:
                current["kernels"].append(
                    {
                        "pipeline": km.group(1),
                        "count": float(km.group(2)),
                        "gpu_ms": float(km.group(3)),
                        "share_pct": float(km.group(4)),
                    }
                )
    return sections


def run_profile(args: list[str], env_extra: dict[str, str]) -> dict:
    env = os.environ.copy()
    env.update(env_extra)
    cmd = [str(REPO_ROOT / "build/engine-tests/decode-profile"), *args]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"decode-profile failed:\n{proc.stderr}\n{proc.stdout}")
    return {"stdout": proc.stdout, "sections": parse_sections(proc.stdout)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-root", default=None, help="Prepared text model root (or NEUTRINO_MODEL_ROOT)")
    parser.add_argument(
        "--vision-model-root",
        default=None,
        help="Prepared vision model root (or NEUTRINO_VISION_MODEL_ROOT)",
    )
    parser.add_argument("--prompt-file", default=None, help="Space-separated token IDs file (or NEUTRINO_PROMPT_FILE)")
    parser.add_argument("--metallib", default=str(REPO_ROOT / "build/neutrino.metallib"))
    parser.add_argument("--env-mpp", choices=["auto", "0", "1"], default="auto")
    parser.add_argument("--skip-vision", action="store_true")
    args = parser.parse_args()

    text_model_root = require_path(args.model_root, "NEUTRINO_MODEL_ROOT", "--model-root")
    prefix_file = require_path(args.prompt_file, "NEUTRINO_PROMPT_FILE", "--prompt-file")
    vision_model_root = None
    if not args.skip_vision:
        vision_model_root = require_path(
            args.vision_model_root, "NEUTRINO_VISION_MODEL_ROOT", "--vision-model-root"
        )

    env_extra = {}
    if args.env_mpp != "auto":
        env_extra["NEUTRINO_FV51_MPP"] = args.env_mpp

    data: dict = {"metallib": os.path.relpath(args.metallib, REPO_ROOT), "env_mpp": args.env_mpp, "runs": {}}
    with tempfile.TemporaryDirectory(prefix="neutrino_prof_") as tmp:
        p2048 = make_prompt(prefix_file, 2048, Path(tmp) / "p2048.txt")
        runs = [
            (
                "text_397_m1",
                [args.metallib, str(text_model_root), "--prompt", str(prefix_file), "--prompt-tokens", "397", "--step-rows", "1", "--cycles", "4", "--widths", "1", "--kv-format", "int8"],
            ),
            (
                "text_397_v8",
                [args.metallib, str(text_model_root), "--prompt", str(prefix_file), "--prompt-tokens", "397", "--verify-rows", "all", "--cycles", "4", "--widths", "1", "--kv-format", "int8"],
            ),
            (
                "text_2048_prefill",
                [args.metallib, str(text_model_root), "--prompt", str(p2048), "--prompt-tokens", "2048", "--step-rows", "1", "--cycles", "1", "--widths", "1", "--kv-format", "int8"],
            ),
        ]
        if vision_model_root is not None:
            runs.append(("vision", [args.metallib, str(vision_model_root), "--images", "20x40,20x56,40x60", "--cycles", "5"]))
        for name, cmd_args in runs:
            print(f"=== Profiling {name} ===", flush=True)
            res = run_profile(cmd_args, env_extra)
            data["runs"][name] = res["sections"]
            for sec in res["sections"]:
                top = ", ".join(f"{k['pipeline']}={k['gpu_ms']:.2f}ms" for k in sec["kernels"][:5])
                print(f"  {sec['title']}: {sec['fused_ms']:.2f} ms fused ({sec['dispatches']} dispatches) | {top}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
