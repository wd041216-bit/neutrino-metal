# Contributing to neutrino-metal

Thanks for contributing. This repo stays focused on fast, verified Metal 4 inference for Neutrino-2 (`FV51MAC1` / `Inkling-2-Mini`) on Apple Silicon.

## Ground Rules

- **No weights or personal paths.** Never commit `.weights`, `.safetensors`, `.gguf`, `.metallib`, `build/`, or hardcoded macOS/Linux home paths.
- **Verify numerically before optimizing.** Run the weightless Metal tests under `MTL_SHADER_VALIDATION=1` and keep greedy parity exact against the reference path.
- **Measure with A/B data.** Include before/after timings and hardware specs (chip, core count, RAM, macOS version) for kernel changes. Delete losing variants instead of gating them behind flags.
- **Keep upstream attribution intact.** Respect `LICENSE` (Apache-2.0) and `NOTICE` (attribution to `incoai/splash` PR #1489).

## Local Checks

```bash
make -j all tests bench
MTL_SHADER_VALIDATION=1 ./build/engine-tests/fv51 build/neutrino.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/relative-attention build/neutrino.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/inkling-vision-metal build/neutrino.metallib
python3 dev/tests/test_adaptive_vision.py
python3 -m py_compile benchmarks/*.py server/*.py server/dialects/*.py install/*.py dev/benchmarks/*.py dev/tools/*.py dev/tests/test_adaptive_vision.py
bash -n bin/neutrino-serve
```

If you have staged weights locally, also run:

```bash
python3 benchmarks/run_profile.py \
  --model-root "$NEUTRINO_MODEL_ROOT" \
  --prompt-file "$NEUTRINO_PROMPT_FILE" \
  --skip-vision \
  --out benchmarks/results/local.local.json
```

Files matching `benchmarks/results/*.local.*` are gitignored.

## Pull Requests

1. Fork the repo and branch off `main`.
2. Keep each PR focused on one change (kernel, vision budget, server, or docs).
3. Summarize what changed, why, and the exact commands you ran with results.
