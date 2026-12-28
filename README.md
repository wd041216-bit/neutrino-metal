# neutrino-metal: Metal 4 Inference Engine for Neutrino-2 on Apple Silicon

[![CI](https://github.com/wd041216-bit/neutrino-metal/actions/workflows/ci.yml/badge.svg)](https://github.com/wd041216-bit/neutrino-metal/actions/workflows/ci.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Neutrino--2--Vision--Metal-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/wd01216-bit/Neutrino-2-Vision-Metal)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-macOS%2026.4%2B%20%C2%B7%20Metal%204.0-111827.svg)](#prerequisites)

**English** | [简体中文](README.zh-CN.md)

`neutrino-metal` is a standalone Apache-2.0 **Metal 4** inference engine for **Neutrino-2** (`FV51MAC1` / `Inkling-2-Mini` MoE vision-language model) on **Apple Silicon**. The GPU hot path runs in native C++/Objective-C++ and Metal 4 shaders with no Python runtime; Python runs only the optional OpenAI-compatible HTTP server, staging script, and benchmark scripts. On an M4 Max (32-core GPU, 36 GB), it reaches **853.8 tok/s prefill at 2K** (`1.29x` vs Fermion `0.3.39`) and **828.3 tok/s at 8K** (`1.35x` vs Fermion `0.3.39`) with exact greedy parity on tested tokens. With **DFlash2 speculative decoding**, HTTP SSE decode reaches **149.9 tok/s** (`196.9-221.7 tok/s` in CLI). Enabling **Q4Rot** 4-bit KV cache halves KV memory at `+1.8-2.5 ms` per single-step `B1` decode.

![neutrino-metal Benchmarks on Apple M4 Max](docs/assets/benchmarks-m4max.svg)

> **Release branch note:** `main` keeps only the final release snapshot and final benchmark JSONs. The [`history`](https://github.com/wd041216-bit/neutrino-metal/tree/history) branch holds the full optimization progression and intermediate benchmark dumps.
>
> **Weights & licenses:** This repository contains no model weights. Pair it with the pure Apache-2.0 vision bundle [`wd01216-bit/Neutrino-2-Vision-Metal`](https://huggingface.co/wd01216-bit/Neutrino-2-Vision-Metal) using `./bin/neutrino-prepare`, which pulls `FermionResearch/Neutrino-2` directly from Fermion under the Fermion Community License 1.1 (`"Powered by Neutrino, Fermion Research"`) and `incoai/Inkling-2-Mini-DFlash2` under Apache-2.0 (see [NOTICE](NOTICE)).

## Key Features: Metal 4 MoE, DFlash2 Speculative Decoding, and Q4Rot KV Cache

- **Custom Metal 4 `matmul2d` (MPP) kernels:** Attention projections use `MPP32`/`MPP128` (`~10.2-11.0 TFLOP/s` on M4 Max); MoE uses contiguous sorted-route direct-A `MPP32` (`~8.2 TFLOP/s`).
- **Single-wave LPT V8 MoE verification:** Parallel 4-SIMD-group top-8 routing + grouping feeds a single indirect `4r -> 2r -> 1r` wave, cutting **144 dispatches per DFlash2 V8 verify step** (`1,119 -> 975`: 96 indirect + 48 direct).
- **DFlash2 speculative decoding on by default:** Both `neutrino-greedy` (`--step-rows auto`) and `bin/neutrino-serve` (`--verify-rows auto`) default to speculative decoding with exact greedy verification (verify ceiling is 16 rows).
- **Q4Rot 4-bit paged KV cache (`--kv-format q4rot`):** Orthogonal 128-point Walsh-Hadamard rotation in registers with symmetric signed `int4` storage halves KV memory (`66 B` vs `132 B` per token-head), keeps `100%` `B1` greedy agreement on short continuations and `4/4` needle passkey recall at 16K/32K, and adds `+1.8-2.5 ms` per `B1` decode step.
- **Native Inkling 318M vision + adaptive visual token budget:** Scores image edge complexity in `<2 ms` on CPU, honors OpenAI `image_url.detail` (`auto`, `low`, `high`), and shares token budgets across multi-image prompts.
- **Isolated OpenAI-compatible server (`bin/neutrino-serve`):** Binds to `127.0.0.1:8088` and refuses port `8000` so you can run it beside an existing local service.

## Benchmarks (Apple M4 Max, 32-core GPU, 36 GB, ~345 GB/s)

Measured on macOS 27.0.1, Metal 4.0. Release benchmark JSONs are in `benchmarks/results/{prefill_parity,kernel_profile,e2e_server,q4rot_kv}.json`.

### Prefill vs Fermion `0.3.39` (Exact Greedy Parity on Tested Tokens)

| Prompt | Splash `#1489` Baseline | Fermion `0.3.39` | `neutrino-metal` | Speedup vs Fermion / `#1489` | Parity |
|---|---:|---:|---:|---|---|
| `p397` | `1,369.3 ms` (`289.9 t/s`) | `585.3 ms` (`678.3 t/s`) | **`554.2 ms` (`716.4 t/s`)** | **1.06x / 2.47x** | `32/32` |
| `p2048` | `6,873.1 ms` (`298.0 t/s`) | `3,084.1 ms` (`664.0 t/s`) | **`2,398.6 ms` (`853.8 t/s`)** | **1.29x / 2.87x** | `16/16` |
| `p8192` | `27,662.8 ms` (`296.1 t/s`) | `13,324.0 ms` (`614.8 t/s`) | **`9,890.3 ms` (`828.3 t/s`)** | **1.35x / 2.80x** | `4/4` |

Note: single-step non-speculative `B1` decode in `prefill_parity.json` is faster in Fermion `0.3.39` (`13.5-13.9 ms` median) than in `neutrino-metal` (`17.4-18.3 ms` median). We did not measure a Fermion speculative-decode baseline.

### Decode Throughput (DFlash2 Speculative Decoding On by Default)

| Workload | Mode | Throughput | Latency / Notes | Source |
|---|---|---:|---|---|
| Raw single-step `B1` (`text_397_m1`) | `--step-rows 1`, `int8` | **`56.6 tok/s`** | `17.66 ms/tok` fused (`19.84 ms` replay, `926` dispatches; `~4.6-4.7 ms` weight floor @ 345 GB/s) | `kernel_profile.json` |
| DFlash2 verify step (`text_397_v8`) | `--verify-rows all` (`V8`), `int8` | n/a | **`45.28 ms` fused** (`47.35 ms` replay, **`975` dispatches**; down from `49.16 ms` / `1,119` before `v8_any`) | `kernel_profile.json` |
| Live HTTP SSE (`127.0.0.1:8088`) | `auto`, `q4rot` | **`140.5 tok/s`** | Cold prefix (`cached_tokens=0`), `TTFT 153.2 ms`, `129` tok; suite aggregate `138.4 tok/s` | `e2e_server.json` |
| Live HTTP SSE (`127.0.0.1:8088`) | `auto`, `int8` | **`149.9 tok/s`** | Warm prefix (`cached_tokens=32`), `TTFT 92.0 ms`, `124` tok; suite aggregate `116.9 tok/s` | `e2e_server.json` |
| CLI `neutrino-greedy` (`p397`, 64 tok) | `auto`, `int8` | **`196.9 tok/s`** | `avg_cyc=45.70 ms`, `9.00 tok/cyc`, exact `64/64` vs `B1` | Release CLI run |
| CLI `neutrino-greedy` (`p2048`, 32 tok) | `auto`, `int8` | **`221.7 tok/s`** | `avg_cyc=46.62 ms`, `10.33 tok/cyc`, exact `32/32` vs `B1` | Release CLI run |

### Q4Rot 4-bit Paged KV Cache (`--kv-format q4rot`)

Orthogonal in-register 128-point Walsh-Hadamard transform (`H_128`) on clipped `K`, RMS-normed `V`, `Q` stage, and `O` finish; symmetric signed `int4 [-7..+7]` plus `half` scale (`q4rot_kv.json`, all `--step-rows 1`).

| Metric | `int8` | `q4rot` | Delta |
|---|---:|---:|---|
| Bytes / token-head | `132 B` | **`66 B`** | **2.00x smaller** |
| Hybrid active KV @ 262K (8 full + 40 `w=1023`) | `4.52 GB` | **`2.26 GB`** | **-2.26 GB (2.00x)** |
| Dense upper bound @ 262K (48 full) | `26.58 GB` | **`13.29 GB`** | **-13.29 GB (2.00x)** |
| Greedy agreement (`p397` / `p2048` / `p8192`, `B1`) | ref | `32/32`, `16/16`, `16/16` | **100% exact** |
| Needle passkey recall (16K & 32K, 25% & 75% depth) | `4/4 PASS` | **`4/4 PASS`** | **100% recall** (post-key prose differs on 3/4) |
| Long-context `B1` decode (`4K` / `16K` / `32K`) | `18.21 / 19.35 / 20.28 ms` | `19.98 / 21.23 / 22.78 ms` | `+1.8-2.5 ms` |

`4K`/`16K` latencies use `decode-profile` (`fused_ms`); `32K` uses `neutrino-greedy` median `decode_gpu_ms`. Under `q4rot`, attention kernels run `1.64-1.99x` slower and long-context prefill slows slightly (`p8192`: `-1.8%`, `32K`: `-2.6%` throughput / `+2.7%` latency).

### Native Inkling 318M Vision & Adaptive Visual Token Budget

| Patch Grid | Patches | Merged Tokens | Fused Encode (`decode-profile`) |
|---|---:|---:|---:|
| `20x40` | `800` | `200` | `55.38 ms` |
| `20x56` | `1,120` | `280` | `76.98 ms` |
| `48x48` | `2,304` | `576` | `187.26 ms` |
| `40x60` | `2,400` | `600` | `191.12 ms` |
| `64x64` | `4,096` | `1,024` | `402.35 ms` |

`--vision-budget auto` (default) caps smooth images at `576` tokens, UI/slides at `1,024`, and dense OCR/code at `2,048+`. Passing OpenAI `image_url.detail: "low"` caps at `256` tokens (`446 -> 309` prompt tokens on the live `CODE 749` E2E image test, preserving recognition). Multi-image turns share budget down to a `256`-token floor per image.

## Quick Start

### Prerequisites

- Apple Silicon Mac (tested on M4 Max 32-core / 36 GB)
- macOS 26.4+ with Metal 4.0 support
- Xcode Command Line Tools (`clang++`, `metal`, `metallib`)
- Python 3.11+ with `tokenizers`, `pillow`, `numpy`, and `jinja2` (for staging, HTTP serving, and benchmarks)

### 1. Build & Verify (No Weights Needed)

```bash
git clone https://github.com/wd041216-bit/neutrino-metal.git
cd neutrino-metal
make -j all tests bench

MTL_SHADER_VALIDATION=1 ./build/engine-tests/fv51 build/neutrino.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/relative-attention build/neutrino.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/inkling-vision-metal build/neutrino.metallib
python3 dev/tests/test_adaptive_vision.py
```

### 2. Stage Weights & Vision Tower (`wd01216-bit/Neutrino-2-Vision-Metal`)

`./bin/neutrino-prepare` downloads only missing files from their upstream Hugging Face repos, verifies SHA-256 checksums, validates the vision tower with `build/neutrino vision-check`, and prints the resolved `--model-root`:

```bash
./bin/neutrino-prepare
```

- Reuses `~/.fermion/models` read-only if present (pass `--no-fermion-cache` to download into `~/.cache/neutrino-metal/bundle`).
- Pass `--vision-dir /path/to/Neutrino-2-Vision-Metal`, `--target-dir`, or `--draft-dir` with `--offline` for air-gapped setup, or `--text-only` to omit the vision tower.

### 3. Run the OpenAI-Compatible Server (`127.0.0.1:8088`)

```bash
./bin/neutrino-serve \
  --model-root /path/printed-by-neutrino-prepare \
  --port 8088 \
  --kv-format q4rot \
  --vision-budget auto \
  --verify-rows auto \
  --max-context 65536
```

Both `bin/neutrino-prepare` and `bin/neutrino-serve` accept `NEUTRINO_PYTHON` if your dependencies sit in a virtualenv other than `.venv/`. The server defaults to `--kv-format int8` and refuses port `8000` to avoid colliding with a running Fermion instance. Use `--verify-rows all` to verify all available drafted rows per cycle, or pass `--step-rows 1` to `build/engine-tests/neutrino-greedy` for raw `M=1` numbers.

### Reproducing Benchmarks

```bash
export NEUTRINO_MODEL_ROOT=/path/to/prepared-text-model
export NEUTRINO_VISION_MODEL_ROOT=/path/to/prepared-vision-model
export NEUTRINO_PROMPT_FILE=/path/to/prompt_token_ids.txt

python3 benchmarks/run_profile.py --skip-vision --out benchmarks/results/local_fast.local.json
python3 benchmarks/parity_vs_fermion.py --skip-fermion --out benchmarks/results/local_parity.local.json
python3 benchmarks/eval_q4rot.py --out benchmarks/results/local_kv.local.json
python3 benchmarks/e2e_server_test.py --out benchmarks/results/local_e2e.local.json
```

Pass `--fermion-python /path/to/fermion/bin/python` (and drop `--skip-fermion`) to cross-check token parity against Fermion.

## Architecture & M4 Max Hardware Roof Findings

### Active Optimization Stack

1. **Prefill & large-batch rotations:** `fv51_attn_qkv_nf4_mpp{,128}`, `fv51_nf4_g128_o_mpp{,128}`, `fv51_attn_kv_nf5_mpp{,128}` (`rows >= 17` / `>= 512`), contiguous sorted-route direct-A MoE `MPP32` (`fv51_moe_group_tiles_v4_m32`, `fv51_moe_gather_sorted_x`, `fv51_moe_{gu,dn}_mpp32_direct`), single-read `fv51_r51_{qkv_2304,3072}_v2` (`rows >= 32`), and `fv51_moe_swiglu_r51_v2` (`totalRoutes >= 32`, i.e., `rows >= 4`, active in both V8 verify and prefill).
2. **Decode `M=1`:** Fused `fv51_moe_r51_router_topk_m1` (`-48` dispatches per token using `coherent(device)` and `split_reduce.h`).
3. **Verify `V8` (`2 <= rows <= 16`):** Single-wave LPT `fv51_moe_topk_group_v8_any` + `fv51_moe_{gu,dn}_any` (mandatory FP32 accumulators in `dn_any`; cuts `gu+dn` `32.03 -> 28.08 ms`, `-12.3%`), pairwise `kNf4H2[256]` in `fv51_nf4_g128_o_m` (`1.775 -> 1.676 ms`, `-5.6%`), low-reg `fv51_lmhead_t2_nf3_m8` (`kNf3H2[64]`, `1.074 -> 1.045 ms` across 2 calls, `-2.7%`), and 8-row `fv51_lmhead_t3_trellis_m8` (`0.901 -> 0.800 ms` per call, `-11.2%`).
4. **Branchless XOR Trellis:** Eliminates sign-flip divergence in `trellis_acc4_1r` (`fv51_mpp.metal`) and `trellis_acc4_2r` (`fv51.metal`, `fv51_mpp.metal`).

Runtime A/B toggles in `runtime/ops/Fv51.cpp`: `NEUTRINO_FV51_MPP` (`0|1`, default `1`) and `NEUTRINO_FV51_MOE_V8_MODE` (`any|legacy`, default `any`).

### Trellis Codebook L1 Roof on M4 Max

| Placement / Size | Relative Speed vs `cb128k` | Bottleneck |
|---|---:|---|
| **`cb128k` (`128 KB`, `constant`)** | **`1.00x` (optimum)** | Fits M4 Max constant/L1 cache |
| `cb32k` (`32 KB`, `constant`) | `1.15x` slower | Extra sign-flip ALU |
| `device cb128k` (`4r`) | `1.36x` slower | Bypasses constant path |
| `cb256k` (`256 KB`, `constant`) | `1.61x` slower | L1 cache pressure |
| `cb16k_i8` (`16 KB`, `constant`) | `1.80x` slower | Unpack ALU bound |
| `lut4k` (`4 KB`, `constant`) | `2.06x` slower | Unpack ALU bound |
| `cb512k` (`512 KB`, `constant`/`device`) | `2.8x` slower | Thrashes L1 (`91.5-92.8 ms` V8) |
| `texture2d` / `texture_buffer` | `3.5x` slower | Sampler latency |

### Rejected Experiments (Measured, Do Not Re-Apply)

- **Single-wave `any8` (`8r -> 4r -> 2r -> 1r`):** `+2.5 ms` slower than `any`. Metal allocates the maximum register count across all branches inside one PSO, cutting occupancy for `1r/2r/4r` tiles.
- **`Q4Rot Form<8, 4>` in shared `RelativeAttentionScratch`:** Cut `M=1` `4K w1023` by `24.1%`, but increased TG memory from `24,208 B` to `32,400 B` and regressed `V8` `4K full` attention by `+0.313 ms` (`2 -> 1` TG/core). Potential follow-up: split `Form<8, 4>` into an `M=1`-only kernel.
- **Other losing micro-opts pruned from the tree:** `kNf5H2[1024]`, `R51_V2` at `rows=8`, `MPP8`/split-K attention at `rows=8`, `attn_*_m8`, `PF8`, `DN_FUSE`, `MSG_WIDE`, `LUT4K`/`TGLUT`, `K128`, `m64`/`m128` direct MoE MPP.

## Limitations & Trade-offs

- **macOS 26.4+ only:** Prefill and MoE kernels require Metal 4.0 `matmul2d`; older macOS releases cannot compile or run them.
- **Single-hardware tuning:** We tuned and measured every benchmark and L1 cache table on one M4 Max (32-core GPU, 36 GB). Other Apple Silicon chips may prefer different tile sizes.
- **Fermion `B1` lead:** Raw non-speculative `B1` decode is faster in Fermion `0.3.39` (`13.5-13.9 ms`) than here (`17.4-18.3 ms`); we have not benchmarked Fermion speculative decoding.
- **No bundled weights:** Obtain Neutrino-2 text weights directly from `FermionResearch/Neutrino-2` under Fermion Community License 1.1; the vision bundle and DFlash2 draft are Apache-2.0.
- **Python required for staging and HTTP serving:** The GPU hot path is pure C++/Objective-C++ and Metal 4, while `bin/neutrino-prepare`, `bin/neutrino-serve`, and benchmark scripts require Python 3.11+.
- **CPU-only CI:** `.github/workflows/ci.yml` runs on `ubuntu-latest` (Python syntax, adaptive vision unit tests, benchmark JSON parsing, and path checks). It does not compile Metal shaders or run GPU tests.
- **Draft-dependent decode speed:** DFlash2 throughput drops when prompt content reduces draft acceptance, and HTTP SSE adds framing and chat-template overhead compared to CLI runs.
- **Small parity sample:** `prefill_parity.json` checks one tiled prompt (`32` tokens at `p397`, `16` at `p2048`, `4` at `p8192`).

## FAQ

**Why does `neutrino-metal` require macOS 26.4+ and Metal 4.0?**
The prefill and MoE kernels use `mpp::tensor_ops::matmul2d` from Metal Performance Primitives (`-std=metal4.0`). Earlier macOS versions lack the Metal 4 compiler and tensor ops API.

**Where do I get the weights and vision tower?**
Run `./bin/neutrino-prepare`. It downloads the pure Apache-2.0 vision bundle [`wd01216-bit/Neutrino-2-Vision-Metal`](https://huggingface.co/wd01216-bit/Neutrino-2-Vision-Metal), the Apache-2.0 DFlash2 draft `incoai/Inkling-2-Mini-DFlash2`, and fetches `FermionResearch/Neutrino-2` directly from Fermion under Fermion Community License 1.1 (which requires displaying `"Powered by Neutrino, Fermion Research"` to end users).

**Where are the earlier iterative versions and intermediate benchmarks?**
The [`history`](https://github.com/wd041216-bit/neutrino-metal/tree/history) branch archives them so `main` stays a single-commit release.

**How does this relate to `incoai/splash`?**
`neutrino-metal` started from `incoai/splash` PR #1489 (`35bb5db3`). We submit upstream improvements as focused PRs to `incoai/splash` ([PR #1579](https://github.com/incoai/splash/pull/1579) adaptive vision budgeting, [PR #1582](https://github.com/incoai/splash/pull/1582) flag-free FV51 Metal 4 kernels).

**Should I use `int8` or `q4rot` KV cache?**
Use `int8` for lower short-context decode latency (`+1.8-2.5 ms` faster `B1` than `q4rot`). Use `q4rot` for long contexts or tighter RAM budgets: it halves KV VRAM (`2.26 GB` vs `4.52 GB` hybrid at 262K) with `100%` short-continuation `B1` token agreement and `4/4` needle passkey recall at 16K/32K.

**Why is CLI DFlash2 (`196.9-221.7 tok/s`) faster than HTTP SSE (`140.5-149.9 tok/s`)?**
Draft acceptance varies with prompt content. The CLI run tests structured code continuations (`9.0-10.3 tok/cyc` under the 16-row verify ceiling), while the HTTP SSE benchmark measures end-to-end streaming with HTTP framing and chat templating.

**Which Apple Silicon Macs work?**
Any Apple Silicon Mac running macOS 26.4+ with enough unified memory for the target (~4.9 GB), draft (~0.99 GB BF16 safetensors), and optional vision weights (~0.64 GB) plus KV cache. We measured every published timing on an M4 Max (32-core GPU, 36 GB).

## License & Attribution

Code in this repository uses the **Apache License 2.0** ([LICENSE](LICENSE)). Portions derive from [`incoai/splash`](https://github.com/incoai/splash) PR #1489 (commit `35bb5db3f2b64168af91e421315cabcb9c434064`). See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) for full attribution.
