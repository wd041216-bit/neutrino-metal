#!/usr/bin/env python3
"""End-to-end live HTTP test suite for bin/neutrino-serve on isolated 127.0.0.1:8088."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_BIN = REPO_ROOT / "bin/neutrino-serve"
PORT = 8088
BASE = f"http://127.0.0.1:{PORT}"


def require_path(value: str | None, env_name: str, label: str) -> Path:
    raw = value or os.environ.get(env_name, "")
    if not raw:
        raise SystemExit(f"error: {label} is required (pass CLI flag or set {env_name})")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"error: {label} does not exist: {path}")
    return path


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def http_json(path: str, payload: dict | None = None, timeout: float = 120.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(BASE + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8", errors="replace"))


def http_sse(path: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first_tok_t = None
    chunks = 0
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    done = False
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                done = True
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                rpiece = delta.get("reasoning_content") or ""
                if piece or rpiece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
                    if piece:
                        text_parts.append(piece)
                    if rpiece:
                        reasoning_parts.append(rpiece)
    t1 = time.perf_counter()
    comp_toks = (usage or {}).get("completion_tokens", chunks)
    ttft_ms = (first_tok_t - t0) * 1e3 if first_tok_t else (t1 - t0) * 1e3
    decode_s = max(t1 - (first_tok_t or t0), 1e-6)
    return {
        "done": done,
        "text": "".join(text_parts),
        "reasoning": "".join(reasoning_parts)[:200],
        "usage": usage,
        "chunks": chunks,
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round((t1 - t0) * 1e3, 2),
        "decode_tok_s": round(max(comp_toks - 1, 1) / decode_s, 2),
    }


def make_test_image_url() -> str:
    img = Image.new("RGB", (960, 640), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Large crisp geometric shapes + clear text for visual verification.
    draw.rectangle([40, 40, 340, 340], fill=(220, 30, 30))
    draw.ellipse([380, 40, 680, 340], fill=(30, 90, 220))
    draw.rectangle([720, 40, 920, 340], fill=(20, 170, 60))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 120)
    except Exception:
        font = ImageFont.load_default()
    draw.text((80, 410), "CODE 749", fill=(0, 0, 0), font=font)
    # Subtle textured border stripes so auto detail keeps crisp legibility.
    for x in range(0, 960, 12):
        draw.rectangle([x, 590, x + 5, 620], fill=(40, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def wait_ready(proc: subprocess.Popen, timeout: float = 180.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            code, body = http_json("/v1/models", timeout=2.0)
            if code == 200 and body.get("data"):
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("server did not become ready in time")


def run_suite(kv_fmt: str, vision_model_root: Path, image_url: str, full_suite: bool) -> dict:
    assert not port_open(PORT), f"port {PORT} already in use before starting {kv_fmt}"
    log_name = f"neutrino_serve_{kv_fmt}.log"
    log_path = Path(tempfile.gettempdir()) / log_name
    log_file = log_path.open("w")
    cmd = [
        str(SERVE_BIN),
        "--model-root",
        str(vision_model_root),
        "--port",
        str(PORT),
        "--kv-format",
        kv_fmt,
        "--vision-budget",
        "auto",
        "--max-context",
        "65536",
        "--default-reasoning-effort",
        "none",
    ]
    print(f"=== Starting server ({kv_fmt}) on 127.0.0.1:{PORT} ===", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
    result: dict = {"kv_format": kv_fmt, "log": log_name}
    try:
        wait_ready(proc)
        code, models = http_json("/v1/models")
        assert code == 200, f"/v1/models HTTP {code}"
        model_id = models["data"][0]["id"]
        result["models"] = models
        print(f"  /v1/models OK: {model_id}", flush=True)

        # 1. Non-streaming text completion
        if full_suite:
            code, resp = http_json(
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Explain in one short sentence what Metal 4 is on Apple Silicon."}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                },
            )
            assert code == 200, f"non-stream chat HTTP {code}: {resp}"
            result["chat_non_stream"] = {
                "text": resp["choices"][0]["message"]["content"],
                "usage": resp.get("usage"),
                "finish_reason": resp["choices"][0].get("finish_reason"),
            }
            print(f"  chat non-stream OK: {result['chat_non_stream']['text']!r}", flush=True)

        # 2. SSE streaming benchmark
        sse = http_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Write a concise Python function implementing binary search with a brief docstring."}],
                "max_tokens": 160,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert sse["done"] and len(sse["text"]) > 20, f"SSE failed: {sse}"
        result["chat_stream"] = sse
        print(
            f"  chat SSE OK: TTFT={sse['ttft_ms']:.1f}ms, decode={sse['decode_tok_s']:.1f} tok/s, "
            f"usage={sse['usage']}",
            flush=True,
        )

        # 3. Multimodal vision check (detail: auto vs detail: low)
        for detail in (["auto", "low"] if full_suite else ["auto"]):
            code, vresp = http_json(
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "What shapes and colors are at the top, and what exact text/code is printed below them? Be concise."},
                                {"type": "image_url", "image_url": {"url": image_url, "detail": detail}},
                            ],
                        }
                    ],
                    "max_tokens": 96,
                    "temperature": 0.0,
                },
            )
            assert code == 200, f"vision ({detail}) HTTP {code}: {vresp}"
            vtxt = (vresp["choices"][0]["message"].get("content") or "").strip()
            if not vtxt:
                vtxt = (vresp["choices"][0]["message"].get("reasoning_content") or "").strip()
            result[f"vision_{detail}"] = {
                "text": vtxt,
                "usage": vresp.get("usage"),
                "saw_749": "749" in vtxt,
            }
            print(
                f"  vision ({detail}) OK: prompt_toks={vresp.get('usage', {}).get('prompt_tokens')} "
                f"saw_749={'749' in vtxt} | {vtxt[:120]!r}",
                flush=True,
            )

        # 4. Tool calling schema check
        if full_suite:
            code, tresp = http_json(
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "What is the current weather in Seattle?"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "description": "Get the current weather for a city.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                    "required": ["city"],
                                },
                            },
                        }
                    ],
                    "max_tokens": 128,
                    "temperature": 0.0,
                },
            )
            assert code == 200, f"tool calling HTTP {code}: {tresp}"
            msg = tresp["choices"][0]["message"]
            result["tool_call"] = {
                "finish_reason": tresp["choices"][0].get("finish_reason"),
                "tool_calls": msg.get("tool_calls"),
                "content": msg.get("content"),
            }
            print(f"  tool_call OK: finish={result['tool_call']['finish_reason']} calls={result['tool_call']['tool_calls']}", flush=True)

        # 5. Server status snapshot (DFlash2 + KV format + image cache)
        code, status = http_json("/status")
        if code == 200:
            result["status"] = status
            print(f"  /status keys={list(status.keys())} kv={status.get('kv_cache')}", flush=True)
        else:
            result["status_http"] = code
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
        log_file.close()
        for _ in range(20):
            if not port_open(PORT):
                break
            time.sleep(0.2)
        assert not port_open(PORT), f"port {PORT} still open after shutdown!"
        print(f"=== Stopped server ({kv_fmt}); port {PORT} closed ===", flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(REPO_ROOT / "benchmarks/results/m6_e2e.json"))
    parser.add_argument(
        "--vision-model-root",
        default=None,
        help="Prepared vision model root (or NEUTRINO_VISION_MODEL_ROOT)",
    )
    args = parser.parse_args()

    vision_model_root = require_path(
        args.vision_model_root, "NEUTRINO_VISION_MODEL_ROOT", "--vision-model-root"
    )
    image_url = make_test_image_url()
    report = {
        "vision_profile_ms": {
            "20x40_800p_200t": 55.38,
            "20x56_1120p_280t": 76.98,
            "48x48_2304p_576t": 187.26,
            "40x60_2400p_600t": 191.12,
            "64x64_4096p_1024t": 402.35,
        },
        "servers": {},
    }
    report["servers"]["int8"] = run_suite("int8", vision_model_root, image_url, full_suite=True)
    report["servers"]["q4rot"] = run_suite("q4rot", vision_model_root, image_url, full_suite=False)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
