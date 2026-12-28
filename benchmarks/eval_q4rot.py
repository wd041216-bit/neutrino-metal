#!/usr/bin/env python3
"""Evaluate M4 Q4Rot KV cache vs INT8 on real Neutrino-2 weights:
1. Exact KV VRAM footprint (32K / 131K / 262K)
2. Token agreement & prefill/decode speed on p397 / p2048 / p8192
3. Long-context needle-in-a-haystack recall (16K & 32K at 25% and 75% depth)
4. Long-context decode latency & attention kernel profile (4K & 16K & 32K)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
METALLIB = REPO_ROOT / "build/neutrino.metallib"
GREEDY_BIN = REPO_ROOT / "build/engine-tests/neutrino-greedy"
PROFILE_BIN = REPO_ROOT / "build/engine-tests/decode-profile"


def require_path(value: str | None, env_name: str, label: str) -> Path:
    raw = value or os.environ.get(env_name, "")
    if not raw:
        raise SystemExit(f"error: {label} is required (pass CLI flag or set {env_name})")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"error: {label} does not exist: {path}")
    return path


def make_prompt_tokens(base_ids: list[int], target_len: int) -> list[int]:
    if len(base_ids) >= target_len:
        return base_ids[:target_len]
    head, tail, body = base_ids[:16], base_ids[-16:], base_ids[16:-16]
    out = list(head)
    while len(out) + len(tail) < target_len:
        out.extend(body[: target_len - len(tail) - len(out)])
    out.extend(tail)
    return out


def run_greedy(pfile: Path, model_root: Path, kv_fmt: str, max_new: int) -> dict:
    cmd = [
        str(GREEDY_BIN),
        str(METALLIB),
        str(model_root),
        "--prompt",
        str(pfile),
        "--max-new-tokens",
        str(max_new),
        "--kv-format",
        kv_fmt,
        "--step-rows",
        "1",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"neutrino-greedy ({kv_fmt}) failed:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_profile_decode(pfile: Path, model_root: Path, prompt_tokens: int, kv_fmt: str) -> dict:
    cmd = [
        str(PROFILE_BIN),
        str(METALLIB),
        str(model_root),
        "--prompt",
        str(pfile),
        "--prompt-tokens",
        str(prompt_tokens),
        "--step-rows",
        "1",
        "--cycles",
        "4",
        "--widths",
        "1",
        "--kv-format",
        kv_fmt,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"decode-profile ({kv_fmt}) failed:\n{proc.stderr}\n{proc.stdout}")
    sec = proc.stdout.split("== ")[-1]
    fm = re.search(r"([\d.]+) ms fused", sec)
    attn = {}
    for m in re.finditer(r"^(relative_attention_\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%$", sec, re.M):
        attn[m.group(1)] = float(m.group(3))
    return {"fused_ms": float(fm.group(1)) if fm else None, "attention_kernels": attn}


def make_needle_ids(tok: Tokenizer, target_tokens: int, depth: float, passkey: str) -> list[int]:
    sentences = [
        "The weather along the northern coast stayed mild throughout early autumn with steady western breezes.",
        "Archival ledgers from the municipal library document timber shipments, harbor repairs, and rail schedules.",
        "Botanical surveys recorded fourteen species of alpine fern growing between limestone ridges and glacial streams.",
        "Workshop notes describe how brass gears, copper springs, and calibrated pendulums kept the clocktower accurate.",
        "Field geologists mapped basalt flows across the eastern plateau while cataloging quartz veins near the quarry.",
        "Agricultural cooperatives reported stable grain yields after adopting crop rotation and drip irrigation systems.",
    ]
    needle_text = f"\n\nIMPORTANT NOTE: The unique secret passkey for vault alpha is {passkey}. Remember the exact code {passkey}.\n\n"
    question_text = "\n\nQuestion: What is the unique secret passkey for vault alpha mentioned in the notes above?\nAnswer: The unique secret passkey for vault alpha is "
    needle_ids = tok.encode(needle_text).ids
    q_ids = tok.encode(question_text).ids
    filler_ids: list[int] = []
    idx = 0
    budget = target_tokens - len(needle_ids) - len(q_ids)
    while len(filler_ids) < budget:
        chunk = tok.encode(f" Entry {idx}: " + sentences[idx % len(sentences)]).ids
        filler_ids.extend(chunk)
        idx += 1
    filler_ids = filler_ids[:budget]
    split = int(len(filler_ids) * depth)
    return filler_ids[:split] + needle_ids + filler_ids[split:] + q_ids


def compare_tokens(a: list[int], b: list[int]) -> dict:
    n = min(len(a), len(b))
    matches = sum(1 for i in range(n) if a[i] == b[i])
    first_diff = next((i for i in range(n) if a[i] != b[i]), None)
    return {"compared": n, "matches": matches, "match_rate": round(matches / n, 4) if n else 0.0, "first_diff": first_diff}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(REPO_ROOT / "benchmarks/results/m4_kv.json"))
    parser.add_argument("--model-root", default=None, help="Prepared text model root (or NEUTRINO_MODEL_ROOT)")
    parser.add_argument("--prompt-file", default=None, help="Space-separated token IDs file (or NEUTRINO_PROMPT_FILE)")
    args = parser.parse_args()

    text_model_root = require_path(args.model_root, "NEUTRINO_MODEL_ROOT", "--model-root")
    prefix_file = require_path(args.prompt_file, "NEUTRINO_PROMPT_FILE", "--prompt-file")
    tok = Tokenizer.from_file(str(text_model_root / "tokenizer/tokenizer.json"))
    base_ids = [int(x) for x in prefix_file.read_text().split()]

    # Exact KV VRAM for 48 effective layers x 8 KV heads x 128 head_dim (K + V).
    layers, kv_heads, head_dim = 48, 8, 128
    vram = {}
    for fmt, b_per_th in [("int8", 132), ("q4rot", 66)]:
        b_per_tok = layers * 2 * kv_heads * b_per_th
        vram[fmt] = {
            "bytes_per_tok_head": b_per_th,
            "bytes_per_token": b_per_tok,
            "gb_32k": round(b_per_tok * 32768 / 1e9, 4),
            "gb_131k": round(b_per_tok * 131072 / 1e9, 4),
            "gb_262k": round(b_per_tok * 262144 / 1e9, 4),
        }
    vram["reduction_ratio"] = round(vram["int8"]["bytes_per_token"] / vram["q4rot"]["bytes_per_token"], 4)
    print(f"=== KV VRAM: INT8 {vram['int8']['gb_262k']:.3f} GB vs Q4Rot {vram['q4rot']['gb_262k']:.3f} GB @262K ({vram['reduction_ratio']}x) ===", flush=True)

    report: dict = {"vram": vram, "agreement": {}, "needle": {}, "latency": {}}
    with tempfile.TemporaryDirectory(prefix="neutrino_m4_") as td:
        tdir = Path(td)

        print("=== Token Agreement (int8 vs q4rot) ===", flush=True)
        for name, length, max_new in [("p397", 397, 32), ("p2048", 2048, 16), ("p8192", 8192, 16)]:
            pfile = tdir / f"{name}.txt"
            pfile.write_text(" ".join(map(str, make_prompt_tokens(base_ids, length))))
            r_i8 = run_greedy(pfile, text_model_root, "int8", max_new)
            r_q4 = run_greedy(pfile, text_model_root, "q4rot", max_new)
            cmp_r = compare_tokens(r_i8["generated_tokens"], r_q4["generated_tokens"])
            med_i8 = statistics.median(r_i8["decode_gpu_ms"]) if r_i8["decode_gpu_ms"] else None
            med_q4 = statistics.median(r_q4["decode_gpu_ms"]) if r_q4["decode_gpu_ms"] else None
            report["agreement"][name] = {
                "int8": {**r_i8, "median_decode_gpu_ms": round(med_i8, 3) if med_i8 else None},
                "q4rot": {**r_q4, "median_decode_gpu_ms": round(med_q4, 3) if med_q4 else None},
                "comparison": cmp_r,
            }
            print(
                f"  {name}: prefill int8={r_i8['prefill_wall_ms']:.1f}ms q4rot={r_q4['prefill_wall_ms']:.1f}ms | "
                f"decode int8={med_i8:.2f}ms q4rot={med_q4:.2f}ms | agreement={cmp_r}",
                flush=True,
            )

        print("=== Needle-in-a-Haystack Recall (16K & 32K) ===", flush=True)
        needle_cases = [
            ("n16k_d25", 16384, 0.25, "739412"),
            ("n16k_d75", 16384, 0.75, "582904"),
            ("n32k_d25", 32768, 0.25, "814627"),
            ("n32k_d75", 32768, 0.75, "461953"),
        ]
        for name, length, depth, passkey in needle_cases:
            ids = make_needle_ids(tok, length, depth, passkey)
            pfile = tdir / f"{name}.txt"
            pfile.write_text(" ".join(map(str, ids)))
            entry = {"length": len(ids), "depth": depth, "passkey": passkey}
            for fmt in ("int8", "q4rot"):
                res = run_greedy(pfile, text_model_root, fmt, 24)
                text = tok.decode(res["generated_tokens"])
                hit = passkey in text
                med_ms = statistics.median(res["decode_gpu_ms"]) if res["decode_gpu_ms"] else None
                entry[fmt] = {
                    "hit": hit,
                    "decoded": text[:120],
                    "prefill_wall_ms": res["prefill_wall_ms"],
                    "prefill_tok_s": res["prefill_tok_s"],
                    "median_decode_gpu_ms": round(med_ms, 3) if med_ms else None,
                    "decode_tok_s": round(1000.0 / med_ms, 2) if med_ms else None,
                }
            report["needle"][name] = entry
            print(
                f"  {name} (len={len(ids)}, key={passkey}): "
                f"int8={'PASS' if entry['int8']['hit'] else 'FAIL'} ({entry['int8']['decoded'].strip()!r}) | "
                f"q4rot={'PASS' if entry['q4rot']['hit'] else 'FAIL'} ({entry['q4rot']['decoded'].strip()!r})",
                flush=True,
            )

        print("=== Long-Context Decode Profile (4K & 16K & 32K) ===", flush=True)
        for name, length in [("4k", 4096), ("16k", 16384), ("32k", 32768)]:
            pfile = tdir / f"lat_{name}.txt"
            pfile.write_text(" ".join(map(str, make_prompt_tokens(base_ids, length))))
            entry = {}
            for fmt in ("int8", "q4rot"):
                if length <= 16384:
                    prof = run_profile_decode(pfile, text_model_root, length, fmt)
                    entry[fmt] = prof
                else:
                    res = run_greedy(pfile, text_model_root, fmt, 16)
                    med_ms = statistics.median(res["decode_gpu_ms"])
                    entry[fmt] = {
                        "fused_ms": round(med_ms, 3),
                        "decode_tok_s": round(1000.0 / med_ms, 2),
                        "prefill_wall_ms": res["prefill_wall_ms"],
                    }
            report["latency"][name] = entry
            print(f"  {name}: int8={entry['int8']} | q4rot={entry['q4rot']}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
