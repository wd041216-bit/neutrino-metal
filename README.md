# neutrino-metal

Standalone open-source Metal 4 inference engine for **Neutrino-2** (`FV51MAC1` / `Inkling-2-Mini` architecture) on Apple Silicon (macOS 26.4+, Metal 4.0).

Built from the Apache-2.0 Splash PR #1489 FV51 baseline, stripped to the Neutrino-2 runtime, DFlash2 speculative drafting, and Inkling-2-Mini 318M vision tower, with custom Metal 4 `mpp::tensor_ops::matmul2d` prefill/MoE kernels, Hadamard-rotated 4-bit (`Q4Rot`) paged KV cache, adaptive visual token budgeting, and an isolated OpenAI-compatible HTTP server (`127.0.0.1:8088`).

> **Weights notice:** No model weights, tokenizers, or checkpoints are included in this repo. Load your own locally staged `neutrino-2-mac.weights`, DFlash2 draft, and Inkling-2-Mini vision tower at runtime. See [NOTICE](NOTICE) for license attribution (Apache-2.0 code; Fermion Community License 1.1 applies to Neutrino-2 weights).

## Benchmark Dashboard (Apple M4 Max 32-core GPU, 36 GB, ~345 GB/s)

### Prefill vs Fermion `0.3.39` (100% Exact Greedy Parity Across All Cases)

| Prompt | M1 Baseline | Fermion `0.3.39` | M2 Tuned (`matmul2d`) | M3 (`R51_V2`) | M3.5 (`7f08576`) | Speedup vs Fermion / M1 | Parity |
|---|---:|---:|---:|---:|---:|---|---|
| **`p397`** | `1,369.3 ms` (`289.9 t/s`) | `588.4 ms` (`674.7 t/s`) | `641.7 ms` (`618.7 t/s`) | `620.1 ms` (`640.2 t/s`) | **`554.6 ms` (`715.9 t/s`)** | **1.06× / 2.47×** | `32/32` (`100%`) |
| **`p2048`** | `6,873.1 ms` (`298.0 t/s`) | `3,110.2 ms` (`658.5 t/s`) | `2,859.4 ms` (`716.2 t/s`) | `2,734.5 ms` (`749.0 t/s`) | **`2,429.4 ms` (`843.0 t/s`)** | **1.28× / 2.83×** | `16/16` (`100%`) |
| **`p8192`** | `27,662.8 ms` (`296.1 t/s`) | `13,361.4 ms` (`613.1 t/s`) | `11,648.3 ms` (`703.3 t/s`) | `11,179.3 ms` (`732.8 t/s`) | **`9,976.8 ms` (`821.1 t/s`)** | **1.34× / 2.77×** | `4/4` (`100%`) |

- Per-kernel `text_2048_prefill`: attention linear `MPP128` reaches `~10.2–11.0 TFLOP/s` (`qkv=298 ms`, `o=137 ms`, `kv_nf5=68 ms`); contiguous sorted-route direct-A MoE `MPP32` reaches `~8.2 TFLOP/s` (`gu=1,037 ms`, `dn=530 ms`).
- Single-step `decode-profile` (`text_397`, `int8`): **B1 decode** `17.69 ms` (`926` dispatches; active weight floor at 345 GB/s is `~4.6–4.7 ms`), **V8 verify** `49.16 ms` (`1,119` dispatches; `fv51_lmhead_t1_nf4_m8` improved tier-1 head `0.26 → 0.245 ms`).
- **Live HTTP E2E with DFlash2 speculative decoding (`127.0.0.1:8088`)**:
  - `int8`: **`141.0 tok/s`** SSE decode (`TTFT 90.5 ms`, `72.9%` draft acceptance across `240` drafted tokens)
  - `q4rot`: **`140.1 tok/s`** SSE decode (`TTFT 150.3 ms`, `87.5%` draft acceptance across `152` drafted tokens)

### M4 Compact Rotated 4-bit KV Cache (`--kv-format q4rot`)

Orthogonal in-register 128-pt Walsh-Hadamard transform (`H_128`) on clipped `K`, RMS-normed `V`, `Q` stage, and `O` finish; symmetric signed `int4 [-7..+7]` + `half` scale (`66 B/tok-head` vs `132 B` `int8` = exact **2.00× VRAM cut**).

| Metric | `int8` | `q4rot` | Delta |
|---|---:|---:|---|
| Bytes / token-head | `132 B` | **`66 B`** | **2.00× smaller** |
| Hybrid active KV @ 262K (8 full + 40 sliding `w=1023`) | `4.516 GB` | **`2.258 GB`** | **-2.258 GB (2.00×)** |
| Dense unwindowed upper bound @ 262K (48 full) | `26.575 GB` | **`13.288 GB`** | **-13.288 GB (2.00×)** |
| Greedy agreement (`p397` / `p2048` / `p8192`) | ref | `32/32`, `16/16`, `16/16` | **100% exact** |
| Needle-in-a-haystack recall (16K & 32K, 25% & 75% depth) | `4/4 PASS` | **`4/4 PASS`** | **100% recall** |
| Long-context `B1` decode (`4K` / `16K` / `32K`) | `18.21 / 19.35 / 20.28 ms` | `19.98 / 21.23 / 22.78 ms` | `+1.8–2.5 ms` |

### M5 Native Inkling 318M Vision & Adaptive Visual Token Budget

| Patch Grid | Patches | Merged Tokens | Fused Encode (`decode-profile`) |
|---|---:|---:|---:|
| `20×40` | `800` | `200` | `55.38 ms` |
| `20×56` | `1,120` | `280` | `76.98 ms` |
| `48×48` | `2,304` | `576` | `187.26 ms` |
| `40×60` | `2,400` | `600` | `191.12 ms` |
| `64×64` | `4,096` | `1,024` | `402.35 ms` |

- `--vision-budget auto` (default) scores edge/gradient density on a ≤256 px thumbnail (<2 ms CPU) and caps smooth images at `576` tokens, UI/slides at `1,024` tokens, and dense OCR/code up to `2,048+` tokens; OpenAI `image_url.detail: "low"` caps at `256` tokens and `"high"` uses the full `--max-image-pixels` ceiling. Multi-image turns share budget down to a `256`-token floor per image.
- Verified live on `127.0.0.1:8088`: synthetic `"CODE 749"` + geometric shapes recognized accurately under both `detail: "auto"` (`446` prompt tokens) and `detail: "low"` (`309` prompt tokens, `-137` tokens saved).

## Milestones

- **M1 (`2fd150f`):** Standalone repo, pruned `neutrino.metallib`, parity verifier vs Fermion `0.3.39`, baseline `decode-profile`.
- **M2 (`8a69122`):** Metal 4 `matmul2d` FV51 prefill/verify kernels (`nf4_g128`, `nf5_g64`) + grouped MoE GEMM (`gu` / `dn`).
- **M3 (`97de642`):** Single-read multi-block `R51_V2` & `swiglu_r51_v2`, fused M=1 router+top-k (`-48` dispatches); rejected `LUT4K`/`TGLUT`/`K128` via A/B.
- **M3.5 (`8b70b0a`, `7f08576`):** Contiguous sorted-route direct-A MoE `MPP32`, attention `MPP128` (`rows >= 512`), 8-row `lmhead_t1_nf4_m8`, branchless XOR trellis.
- **M4 (`3273657`):** Compact Hadamard-rotated 4-bit `Q4Rot` paged KV cache (`2.00×` VRAM cut, `4/4` 16K/32K needle recall).
- **M5:** Native Inkling 318M vision + adaptive visual token budget + isolated OpenAI-compatible HTTP server (`bin/neutrino-serve`, `127.0.0.1:8088`).

## Build & Verification

Requires Apple Silicon Mac, Xcode command line tools (`clang++`, `metal`, `metallib`), and macOS 26.4+.

```bash
make -j14 all tests bench

MTL_SHADER_VALIDATION=1 ./build/engine-tests/fv51 build/neutrino.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/relative-attention build/neutrino.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/inkling-vision-metal build/neutrino.metallib
python3 dev/tests/test_adaptive_vision.py
```

## Run the Isolated OpenAI-Compatible Server (`127.0.0.1:8088`)

```bash
./bin/neutrino-serve \
  --model-root /path/to/prepared-neutrino-2-vision-model \
  --port 8088 \
  --kv-format q4rot \
  --vision-budget auto \
  --verify-rows auto \
  --max-context 65536
```

`bin/neutrino-serve` binds strictly to `127.0.0.1:8088` by default, enables DFlash2 speculative decoding by default (`--verify-rows auto`, overridable to `all` to verify 8 drafted rows per cycle), and refuses port `8000` so it never collides with an existing Fermion service. `neutrino-greedy` also defaults to DFlash2 speculative decoding (`--step-rows auto`; pass `--step-rows 1` for raw M=1 measurements).

## Benchmarks & Tuning Flags

```bash
python3 benchmarks/run_profile.py --out benchmarks/results/m35_fast.json --skip-vision
python3 benchmarks/parity_vs_fermion.py --out benchmarks/results/m35_parity.json
python3 benchmarks/eval_q4rot.py --out benchmarks/results/m4_kv.json
python3 benchmarks/e2e_server_test.py --out benchmarks/results/m5_e2e.json
```

Useful env toggles in `runtime/ops/Fv51.cpp`: `NEUTRINO_FV51_MPP` (`0|1`), `NEUTRINO_FV51_MPP128` (`0|1`), `NEUTRINO_FV51_MOE_DIRECT` (`0|1`), `NEUTRINO_FV51_LMHEAD_M8` (`0|1`, tier-1 NF4 8-row batch). Opt-in non-winners kept default-off for experimentation: `NEUTRINO_FV51_PF8`, `NEUTRINO_FV51_DN_FUSE` (`0|256|512`), `NEUTRINO_FV51_MSG_WIDE` (`0|1|2`), `NEUTRINO_FV51_LMHEAD_T2_M8`.
