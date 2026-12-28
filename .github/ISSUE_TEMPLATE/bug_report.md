---
name: Bug report
about: Report a crash, incorrect output, or build failure
title: "[bug] "
labels: bug
---

## Environment

- Mac / chip / GPU cores / unified memory:
- macOS version:
- Xcode / CLT version (`metal --version`):
- Commit SHA:

## Command Run

```bash
# Exact command, with local paths replaced by <model-root>
```

## Expected vs Actual Behavior

Describe what happened, including any error output or token mismatch.

## Validation Check

- [ ] Fails under `MTL_SHADER_VALIDATION=1` (paste log if applicable)
- [ ] Reproduces with `--kv-format int8` / `--kv-format q4rot`
