# neutrino-metal

Standalone open-source Metal 4 inference engine for **Neutrino-2** (`FV51MAC1` / `Inkling-2-Mini` architecture) on Apple Silicon (macOS 26.4+, Metal 4.0).

Built from the Apache-2.0 Splash PR #1489 FV51 baseline, stripped to only the Neutrino-2 runtime, DFlash2 speculative drafting, and Inkling-2-Mini vision encoder, and progressively rewritten around Metal 4 `mpp::tensor_ops::matmul2d` kernels and fused decoding.

> **Weights notice:** No model weights, tokenizers, or checkpoints are included in this repo. Load your own locally staged `neutrino-2-mac.weights`, DFlash2 draft, and Inkling-2-Mini vision tower at runtime. See [NOTICE](NOTICE) for license attribution (Apache-2.0 code; Fermion Community License 1.1 applies to Neutrino-2 weights).

## Roadmap

- **M1:** Clean standalone compiling repo, pruned `neutrino.metallib`, cross-engine greedy parity verifier vs Fermion `0.3.39`, and baseline per-kernel GPU profile.
- **M2:** Metal 4 `mpp::tensor_ops::matmul2d` FV51 prefill/verify linear kernels (`nf4_g128`, `nf5_g64`) + expert-bucketed grouped MoE GEMM (`gu` / `dn`).
- **M3:** M=1 single-step fused decode & barrier reduction.
- **M4:** 3–4 bit rotated Paged KV cache with block-level prefix reuse.
- **M5:** Native Inkling 318M vision + adaptive visual token budget + speculative decoding + isolated OpenAI-compatible HTTP server (`127.0.0.1:8088`).

## Build & Test

Requires Apple Silicon Mac, Xcode command line tools (`clang++`, `metal`, `metallib`), and macOS 26.4+.

```bash
make -j14 all tests bench

MTL_SHADER_VALIDATION=1 ./build/engine-tests/fv51 build/neutrino.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/relative-attention build/neutrino.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/inkling-vision-metal build/neutrino.metallib
```

## Profiling & Parity

```bash
python3 benchmarks/run_profile.py --out benchmarks/results/m1_baseline.json
python3 benchmarks/parity_vs_fermion.py --out benchmarks/results/m1_parity.json
```

Set `NEUTRINO_FV51_MPP=0` to force the legacy scalar/1r/2r FV51 kernels for side-by-side A/B comparison against the Metal 4 MPP kernels.
