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
WORK_SPLASH = Path("/Users/dawei/Documents/Codex/2026-12-26/new-chat-3/work/splash")
TEXT_MODEL_ROOT = Path((WORK_SPLASH / "run/text.path").read_text().strip())
VISION_MODEL_ROOT = Path((WORK_SPLASH / "run/vision.path").read_text().strip())
PREFIX_FILE = WORK_SPLASH / "run/prefix.txt"


def ensure_gpu_idle() -> None:
    proc = subprocess.run(["pgrep", "-fl", "app.fermion.neutrino2"], capture_output=True, text=True)
    if proc.returncode == 0 and proc.stdout.strip():
        raise RuntimeError(f"Live Fermion service is active; aborting profile:\n{proc.stdout.strip()}")


def make_prompt(target_len: int, dest: Path) -> Path:
    base_ids = [int(x) for x in PREFIX_FILE.read_text().split()]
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
    parser.add_argument("--metallib", default=str(REPO_ROOT / "build/neutrino.metallib"))
    parser.add_argument("--env-mpp", choices=["auto", "0", "1"], default="auto")
    parser.add_argument("--skip-vision", action="store_true")
    args = parser.parse_args()

    ensure_gpu_idle()
    env_extra = {}
    if args.env_mpp != "auto":
        env_extra["NEUTRINO_FV51_MPP"] = args.env_mpp

    data: dict = {"metallib": args.metallib, "env_mpp": args.env_mpp, "runs": {}}
    with tempfile.TemporaryDirectory(prefix="neutrino_prof_") as tmp:
        p2048 = make_prompt(2048, Path(tmp) / "p2048.txt")
        runs = [
            (
                "text_397_m1",
                [args.metallib, str(TEXT_MODEL_ROOT), "--prompt", str(PREFIX_FILE), "--prompt-tokens", "397", "--step-rows", "1", "--cycles", "4", "--widths", "1", "--kv-format", "int8"],
            ),
            (
                "text_397_v8",
                [args.metallib, str(TEXT_MODEL_ROOT), "--prompt", str(PREFIX_FILE), "--prompt-tokens", "397", "--verify-rows", "all", "--cycles", "4", "--widths", "1", "--kv-format", "int8"],
            ),
            (
                "text_2048_prefill",
                [args.metallib, str(TEXT_MODEL_ROOT), "--prompt", str(p2048), "--prompt-tokens", "2048", "--step-rows", "1", "--cycles", "1", "--widths", "1", "--kv-format", "int8"],
            ),
        ]
        if not args.skip_vision:
            runs.append(("vision", [args.metallib, str(VISION_MODEL_ROOT), "--images", "20x40,20x56,40x60", "--cycles", "5"]))
        for name, cmd_args in runs:
            print(f"=== Profiling {name} ===", flush=True)
            res = run_profile(cmd_args, env_extra)
            data["runs"][name] = res["sections"]
            for sec in res["sections"]:
                top = ", ".join(f"{k['pipeline']}={k['gpu_ms']:.2f}ms" for k in sec["kernels"][:5])
                print(f"  {sec['title']}: {sec['fused_ms']:.2f} ms fused ({sec['dispatches']} dispatches) | {top}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2))
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
