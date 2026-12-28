# neutrino-metal：面向 Apple Silicon 的 Neutrino-2 Metal 4 推理引擎

[![CI](https://github.com/wd041216-bit/neutrino-metal/actions/workflows/ci.yml/badge.svg)](https://github.com/wd041216-bit/neutrino-metal/actions/workflows/ci.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Neutrino--2--Vision--Metal-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/wd01216-bit/Neutrino-2-Vision-Metal)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-macOS%2026.4%2B%20%C2%B7%20Metal%204.0-111827.svg)](#运行环境要求)

[English](README.md) | **简体中文**

`neutrino-metal` 是面向 **Apple Silicon** 的 Apache-2.0 独立 **Metal 4** 推理引擎，用于本地运行 **Neutrino-2**（`FV51MAC1` / `Inkling-2-Mini` MoE 视觉语言模型）。GPU 热路径由 C++/Objective-C++ 与 Metal 4 shader 实现，不依赖 Python；Python 只用于可选的 OpenAI 兼容 HTTP 服务、权重准备脚本和基准脚本。在 M4 Max（32 核 GPU，36 GB）上，Prefill 在 2K 达到 **853.8 tok/s**（较 Fermion `0.3.39` 快 **`1.29x`**），在 8K 达到 **828.3 tok/s**（较 Fermion `0.3.39` 快 **`1.35x`**），已测 token 全部保持精确 greedy 对齐。启用 **DFlash2 投机解码**后，HTTP SSE 解码为 **149.9 tok/s**，CLI 为 **`196.9-221.7 tok/s`**。开启 **Q4Rot** 4-bit KV 缓存可将 KV 显存减半，代价是单步 `B1` 解码增加 `+1.8-2.5 ms`。

![Apple M4 Max 上的 neutrino-metal 基准测试](docs/assets/benchmarks-m4max.svg)

> **分支说明**：`main` 仅保留最终发布版本与最终基准 JSON；完整迭代演进与中间基准文件已归档至 [`history`](https://github.com/wd041216-bit/neutrino-metal/tree/history) 分支。
>
> **权重与许可声明**：本仓库不包含任何模型权重。请配合纯 Apache-2.0 的视觉塔整合包 [`wd01216-bit/Neutrino-2-Vision-Metal`](https://huggingface.co/wd01216-bit/Neutrino-2-Vision-Metal) 运行 `./bin/neutrino-prepare`，脚本会直接从官方仓库拉取受 Fermion Community License 1.1 约束的 `FermionResearch/Neutrino-2`（需展示 `"Powered by Neutrino, Fermion Research"`）及 Apache-2.0 许可的 `incoai/Inkling-2-Mini-DFlash2`（详见 [NOTICE](NOTICE)）。

## 核心特性：Metal 4 MoE、DFlash2 投机解码与 Q4Rot KV 缓存

- **自定义 Metal 4 `matmul2d`（MPP）算子**：Attention 投影采用 `MPP32`/`MPP128`（M4 Max 实测 `~10.2-11.0 TFLOP/s`）；MoE 采用连续排序路由 direct-A `MPP32`（`~8.2 TFLOP/s`）。
- **单波次 LPT V8 MoE 验证**：4-SIMD-group 并行 top-8 路由与分组，配合单波次 `4r -> 2r -> 1r` 间接调度，每个 DFlash2 V8 验证步削减 **144 次 dispatch**（`1,119 -> 975`：96 次间接 + 48 次直接）。
- **默认开启 DFlash2 投机解码**：`neutrino-greedy`（`--step-rows auto`）与 `bin/neutrino-serve`（`--verify-rows auto`）默认启用精确 greedy 验证（验证上限 16 行）。
- **Q4Rot 4-bit 分页 KV 缓存（`--kv-format q4rot`）**：寄存器内正交 128 点 Walsh-Hadamard 旋转 + 对称有符号 `int4`，KV 显存减半（`66 B` vs `132 B` / token-head），短续写 `B1` 保持 `100%` greedy 一致，16K/32K 大海捞针 `4/4` 命中，单步 `B1` 解码增加 `+1.8-2.5 ms`。
- **原生 Inkling 318M 视觉与自适应视觉 Token 预算**：CPU 侧 `<2 ms` 计算图像边缘复杂度，支持 OpenAI `image_url.detail`（`auto` / `low` / `high`）与多图预算共享。
- **隔离的 OpenAI 兼容服务（`bin/neutrino-serve`）**：默认绑定 `127.0.0.1:8088` 并拒绝 `8000` 端口，避免与现有 Fermion 服务冲突。

## 基准测试（Apple M4 Max，32 核 GPU，36 GB，~345 GB/s）

测试环境：macOS 27.0.1，Metal 4.0。最终发布基准文件位于 `benchmarks/results/{prefill_parity,kernel_profile,e2e_server,q4rot_kv}.json`。

### Prefill 对比 Fermion `0.3.39`（已测 token 精确 Greedy 对齐）

| Prompt | Splash `#1489` 基线 | Fermion `0.3.39` | `neutrino-metal` | 对比 Fermion / `#1489` | 一致率 |
|---|---:|---:|---:|---|---|
| `p397` | `1,369.3 ms` (`289.9 t/s`) | `585.3 ms` (`678.3 t/s`) | **`554.2 ms` (`716.4 t/s`)** | **1.06x / 2.47x** | `32/32` |
| `p2048` | `6,873.1 ms` (`298.0 t/s`) | `3,084.1 ms` (`664.0 t/s`) | **`2,398.6 ms` (`853.8 t/s`)** | **1.29x / 2.87x** | `16/16` |
| `p8192` | `27,662.8 ms` (`296.1 t/s`) | `13,324.0 ms` (`614.8 t/s`) | **`9,890.3 ms` (`828.3 t/s`)** | **1.35x / 2.80x** | `4/4` |

说明：在 `prefill_parity.json` 中，无投机的单步 `B1` 解码由 Fermion `0.3.39` 领先（中位数 `13.5-13.9 ms`，对比本引擎 `17.4-18.3 ms`）；本轮未测量 Fermion 投机解码。

### Decode 吞吐（默认开启 DFlash2 投机解码）

| 场景 | 模式 | 吞吐 | 延迟与说明 | 数据来源 |
|---|---|---:|---|---|
| 单步 `B1` 无投机（`text_397_m1`） | `--step-rows 1`, `int8` | **`56.6 tok/s`** | `17.66 ms/tok` fused（replay `19.84 ms`，`926` dispatches；345 GB/s 下权重下限约 `4.6-4.7 ms`） | `kernel_profile.json` |
| DFlash2 验证步（`text_397_v8`） | `--verify-rows all` (`V8`), `int8` | n/a | **`45.28 ms` fused**（replay `47.35 ms`，**`975` dispatches**；引入 `v8_any` 前为 `49.16 ms` / `1,119`） | `kernel_profile.json` |
| 实时 HTTP SSE（`127.0.0.1:8088`） | `auto`, `q4rot` | **`140.5 tok/s`** | 冷前缀（`cached_tokens=0`），`TTFT 153.2 ms`，`129` tok；整套平均 `138.4 tok/s` | `e2e_server.json` |
| 实时 HTTP SSE（`127.0.0.1:8088`） | `auto`, `int8` | **`149.9 tok/s`** | 热前缀（`cached_tokens=32`），`TTFT 92.0 ms`，`124` tok；整套平均 `116.9 tok/s` | `e2e_server.json` |
| CLI `neutrino-greedy`（`p397`, 64 tok） | `auto`, `int8` | **`196.9 tok/s`** | `avg_cyc=45.70 ms`, `9.00 tok/cyc`，与 `B1` 精确一致 `64/64` | 最终 CLI 实测 |
| CLI `neutrino-greedy`（`p2048`, 32 tok） | `auto`, `int8` | **`221.7 tok/s`** | `avg_cyc=46.62 ms`, `10.33 tok/cyc`，与 `B1` 精确一致 `32/32` | 最终 CLI 实测 |

### Q4Rot 4-bit 分页 KV 缓存（`--kv-format q4rot`）

对截断后的 `K`、RMS 归一化后的 `V`、`Q` 阶段与 `O` 阶段执行寄存器内正交 128 点 Walsh-Hadamard 旋转，采用对称有符号 `int4 [-7..+7]` + `half` scale 存储（数据见 `q4rot_kv.json`，均为 `--step-rows 1`）。

| 指标 | `int8` | `q4rot` | 变化 |
|---|---:|---:|---|
| 每 token-head 字节数 | `132 B` | **`66 B`** | **缩小 2.00x** |
| 262K 混合活跃 KV（8 full + 40 `w=1023`） | `4.52 GB` | **`2.26 GB`** | **-2.26 GB（2.00x）** |
| 262K 全量无窗口上限（48 full） | `26.58 GB` | **`13.29 GB`** | **-13.29 GB（2.00x）** |
| Greedy 一致率（`p397` / `p2048` / `p8192`, `B1`） | 基准 | `32/32`, `16/16`, `16/16` | **100% 精确** |
| 大海捞针 passkey 召回（16K & 32K，25% & 75% 深度） | `4/4 PASS` | **`4/4 PASS`** | **100% 命中**（3/4 样例在 passkey 后文本有差异） |
| 长上下文 `B1` 解码（`4K` / `16K` / `32K`） | `18.21 / 19.35 / 20.28 ms` | `19.98 / 21.23 / 22.78 ms` | `+1.8-2.5 ms` |

`4K`/`16K` 延迟来自 `decode-profile`（`fused_ms`），`32K` 来自 `neutrino-greedy` 的 `decode_gpu_ms` 中位数。`q4rot` 下 attention kernel 变慢 `1.64-1.99x`，长上下文 prefill 略慢（`p8192`：`-1.8%`，`32K`：吞吐 `-2.6%` / 耗时 `+2.7%`）。

### 原生 Inkling 318M 视觉与自适应视觉 Token 预算

| Patch 网格 | Patch 数 | 合并后 Token | 融合编码耗时（`decode-profile`） |
|---|---:|---:|---:|
| `20x40` | `800` | `200` | `55.38 ms` |
| `20x56` | `1,120` | `280` | `76.98 ms` |
| `48x48` | `2,304` | `576` | `187.26 ms` |
| `40x60` | `2,400` | `600` | `191.12 ms` |
| `64x64` | `4,096` | `1,024` | `402.35 ms` |

`--vision-budget auto`（默认）将平滑图片限制在 `576` token、界面/幻灯片限制在 `1,024`、高密度 OCR/代码放宽至 `2,048+`。传入 OpenAI `image_url.detail: "low"` 时上限为 `256` token（实测 `CODE 749` 端到端图像 prompt token 从 `446 -> 309`，识别准确）。多图对话按数量均摊预算并保留单图 `256` token 下限。

## 快速开始

### 运行环境要求

- Apple Silicon Mac（已在 M4 Max 32 核 / 36 GB 验证）
- macOS 26.4+（支持 Metal 4.0）
- Xcode Command Line Tools（`clang++`、`metal`、`metallib`）
- Python 3.11+，安装 `tokenizers`、`pillow`、`numpy`、`jinja2`（用于权重准备、HTTP 服务与基准脚本）

### 1. 编译与无权重验证

```bash
git clone https://github.com/wd041216-bit/neutrino-metal.git
cd neutrino-metal
make -j all tests bench

MTL_SHADER_VALIDATION=1 ./build/engine-tests/fv51 build/neutrino.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/relative-attention build/neutrino.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/inkling-vision-metal build/neutrino.metallib
python3 dev/tests/test_adaptive_vision.py
```

### 2. 一键准备权重与视觉塔（`wd01216-bit/Neutrino-2-Vision-Metal`）

`./bin/neutrino-prepare` 会自动拉取缺失文件、校验 SHA-256、调用 `build/neutrino vision-check` 完成视觉塔核验，并打印最终 `--model-root` 路径：

```bash
./bin/neutrino-prepare
```

- 本机若已存在 `~/.fermion/models`，默认以只读方式复用（加 `--no-fermion-cache` 则下载到 `~/.cache/neutrino-metal/bundle`）。
- 支持 `--vision-dir` / `--target-dir` / `--draft-dir` 配合 `--offline` 离线组装，或加 `--text-only` 仅准备纯文本模型。

### 3. 启动独立 OpenAI 兼容服务（`127.0.0.1:8088`）

```bash
./bin/neutrino-serve \
  --model-root /path/printed-by-neutrino-prepare \
  --port 8088 \
  --kv-format q4rot \
  --vision-budget auto \
  --verify-rows auto \
  --max-context 65536
```

若依赖安装在 `.venv/` 之外，请为 `bin/neutrino-prepare` 与 `bin/neutrino-serve` 设置 `NEUTRINO_PYTHON`。服务默认 `--kv-format int8`，并拒绝绑定 `8000` 端口以保护已有 Fermion 服务。传 `--verify-rows all` 可验证每轮全部可用草稿行；向 `build/engine-tests/neutrino-greedy` 传 `--step-rows 1` 可测无投机单步 `M=1`。

### 复现基准测试

```bash
export NEUTRINO_MODEL_ROOT=/path/to/prepared-text-model
export NEUTRINO_VISION_MODEL_ROOT=/path/to/prepared-vision-model
export NEUTRINO_PROMPT_FILE=/path/to/prompt_token_ids.txt

python3 benchmarks/run_profile.py --skip-vision --out benchmarks/results/local_fast.local.json
python3 benchmarks/parity_vs_fermion.py --skip-fermion --out benchmarks/results/local_parity.local.json
python3 benchmarks/eval_q4rot.py --out benchmarks/results/local_kv.local.json
python3 benchmarks/e2e_server_test.py --out benchmarks/results/local_e2e.local.json
```

如需与 Fermion 交叉核验 token 对齐，移除 `--skip-fermion` 并传入 `--fermion-python /path/to/fermion/bin/python`。

## 架构与 M4 Max 硬件边界实测

### 现役优化栈

1. **Prefill 与多行旋转**：`fv51_attn_qkv_nf4_mpp{,128}`、`fv51_nf4_g128_o_mpp{,128}`、`fv51_attn_kv_nf5_mpp{,128}`（`rows >= 17` / `>= 512`）、连续排序路由 direct-A MoE `MPP32`（`fv51_moe_group_tiles_v4_m32`、`fv51_moe_gather_sorted_x`、`fv51_moe_{gu,dn}_mpp32_direct`）、单次读取 `fv51_r51_{qkv_2304,3072}_v2`（`rows >= 32`），以及 `fv51_moe_swiglu_r51_v2`（`totalRoutes >= 32`，即 `rows >= 4`，同时服务 V8 验证与 prefill）。
2. **Decode `M=1`**：融合 `fv51_moe_r51_router_topk_m1`（基于 `coherent(device)` 与 `split_reduce.h`，每 token 减少 48 次 dispatch）。
3. **Verify `V8`（`2 <= rows <= 16`）**：单波次 LPT `fv51_moe_topk_group_v8_any` + `fv51_moe_{gu,dn}_any`（`dn_any` 强制 FP32 累加器；`gu+dn` 从 `32.03 -> 28.08 ms`，`-12.3%`）、并入 `kNf4H2[256]` 的 `fv51_nf4_g128_o_m`（`1.775 -> 1.676 ms`，`-5.6%`）、低寄存器 `fv51_lmhead_t2_nf3_m8`（`kNf3H2[64]`，2 次调用合计 `1.074 -> 1.045 ms`，`-2.7%`）以及 8 行 `fv51_lmhead_t3_trellis_m8`（`0.901 -> 0.800 ms`，`-11.2%`）。
4. **无分支 XOR Trellis**：消除 `trellis_acc4_1r`（`fv51_mpp.metal`）与 `trellis_acc4_2r`（`fv51.metal`、`fv51_mpp.metal`）中的符号翻转分支。

保留的 A/B 环境变量（`runtime/ops/Fv51.cpp`）：`NEUTRINO_FV51_MPP`（`0|1`，默认 `1`）、`NEUTRINO_FV51_MOE_V8_MODE`（`any|legacy`，默认 `any`）。

### M4 Max Trellis 码表 L1 性能边界

| 位置与大小 | 相对 `cb128k` 耗时 | 瓶颈 |
|---|---:|---|
| **`cb128k`（`128 KB`，`constant`）** | **`1.00x`（最优）** | 刚好命中 M4 Max constant/L1 缓存 |
| `cb32k`（`32 KB`，`constant`） | 慢 `1.15x` | 额外符号翻转 ALU |
| `device cb128k`（`4r`） | 慢 `1.36x` | 绕开 constant 通道 |
| `cb256k`（`256 KB`，`constant`） | 慢 `1.61x` | L1 缓存压力上升 |
| `cb16k_i8`（`16 KB`，`constant`） | 慢 `1.80x` | 解包 ALU 瓶颈 |
| `lut4k`（`4 KB`，`constant`） | 慢 `2.06x` | 解包 ALU 瓶颈 |
| `cb512k`（`512 KB`，`constant`/`device`） | 慢 `2.8x` | 击穿 L1（V8 跌至 `91.5-92.8 ms`） |
| `texture2d` / `texture_buffer` | 慢 `3.5x` | 采样器延迟 |

### 已实测并拒绝/清理的方案

- **单波次 `any8`（`8r -> 4r -> 2r -> 1r`）**：比 `any` 慢 `+2.5 ms`。Metal 在单个 PSO 内按全部分支最大寄存器分配，拉低了 `1r/2r/4r` tile 的驻留率。
- **共用 `RelativeAttentionScratch` 的 `Q4Rot Form<8, 4>`**：`M=1` `4K w1023` 快了 `24.1%`，但 TG 共享内存从 `24,208 B` 升至 `32,400 B`，导致 `V8` `4K full` attention 慢 `+0.313 ms`（`2 -> 1` TG/core）。后续可拆成独立 `M=1` 专用 kernel。
- **已移除的其余落败实验**：`kNf5H2[1024]`、`rows=8` 下 `R51_V2`、`rows=8` 下 `MPP8`/split-K attention、`attn_*_m8`、`PF8`、`DN_FUSE`、`MSG_WIDE`、`LUT4K`/`TGLUT`、`K128`、`m64`/`m128` direct MoE MPP。

## 局限与权衡

- **仅支持 macOS 26.4+**：Prefill 与 MoE kernel 依赖 Metal 4.0 `matmul2d`，旧版 macOS 无法编译或运行。
- **单一硬件调优**：所有公开基准与 L1 缓存表均测自一台 M4 Max（32 核 GPU，36 GB），其他 Apple Silicon 芯片的最优 tile 尺寸可能不同。
- **Fermion `B1` 仍领先**：无投机单步 `B1` 解码速度上 Fermion `0.3.39`（`13.5-13.9 ms`）快于本引擎（`17.4-18.3 ms`）；本轮未对比 Fermion 投机解码。
- **不含模型权重**：`FermionResearch/Neutrino-2` 由准备脚本直接从官方拉取（Fermion Community License 1.1），视觉塔整合包与 DFlash2 草稿均为 Apache-2.0。
- **准备脚本与 HTTP 服务依赖 Python**：GPU 热路径为纯 C++/Objective-C++ 与 Metal 4，但 `bin/neutrino-prepare`、`bin/neutrino-serve` 与基准脚本需要 Python 3.11+。
- **CI 仅覆盖 CPU 检查**：`.github/workflows/ci.yml` 运行在 `ubuntu-latest`，覆盖 Python 语法、自适应视觉单测、基准 JSON 解析与路径检查，不编译 Metal shader。
- **投机解码速度随草稿接受率波动**：低接受率文本会降低吞吐，且 HTTP SSE 较 CLI 多出协议帧与聊天模板开销。
- **对齐样本量有限**：`prefill_parity.json` 基于单条拼接 prompt 验证（`p397` 32 token、`p2048` 16 token、`p8192` 4 token）。

## 常见问题（FAQ）

**为什么要求 macOS 26.4+ 和 Metal 4.0？**
Prefill 与 MoE kernel 使用了 Metal Performance Primitives 的 `mpp::tensor_ops::matmul2d`（`-std=metal4.0`），旧版 macOS 不包含对应编译器与 tensor ops API。

**如何获取权重与视觉塔？**
运行 `./bin/neutrino-prepare`。它会下载纯 Apache-2.0 的视觉整合包 [`wd01216-bit/Neutrino-2-Vision-Metal`](https://huggingface.co/wd01216-bit/Neutrino-2-Vision-Metal) 与草稿模型 `incoai/Inkling-2-Mini-DFlash2`，并直接从 Fermion 官方仓库拉取受 Fermion Community License 1.1 约束的 `FermionResearch/Neutrino-2`（界面或文档需保留 `"Powered by Neutrino, Fermion Research"`）。

**之前的迭代版本与中间基准数据在哪里？**
已完整归档至 [`history`](https://github.com/wd041216-bit/neutrino-metal/tree/history) 分支，`main` 分支仅保留单提交最终发布版。

**本仓库与 `incoai/splash` 是什么关系？**
`neutrino-metal` 基于 `incoai/splash` PR #1489（`35bb5db3`）演进而来；通用改进已通过独立 PR 回馈上游 `incoai/splash`（[PR #1579](https://github.com/incoai/splash/pull/1579) 自适应视觉 Token 预算、[PR #1582](https://github.com/incoai/splash/pull/1582) 无环境变量 flag 的 FV51 Metal 4 优化）。

**应该选 `int8` 还是 `q4rot` KV 缓存？**
追求最低短上下文延迟选 `int8`（`B1` 较 `q4rot` 快 `1.8-2.5 ms`）。长上下文或内存紧张选 `q4rot`：262K 混合活跃 KV 仅 `2.26 GB`（对比 `4.52 GB`），短续写 `B1` 保持 `100%` greedy 一致，16K/32K 大海捞针 `4/4` 命中。

**为什么 CLI DFlash2（`196.9-221.7 tok/s`）比 HTTP SSE（`140.5-149.9 tok/s`）更快？**
草稿接受率随文本内容波动：CLI 测试使用结构化/代码续写（16 行验证上限下达到 `9.0-10.3 tok/cyc`），而 HTTP SSE 还包含聊天模板处理、HTTP 协议与实时流式输出开销。

**支持哪些 Apple Silicon 芯片？**
任何运行 macOS 26.4+ 且统一内存足以容纳目标权重（约 4.9 GB）、草稿权重（约 0.99 GB BF16 safetensors）、可选视觉权重（约 0.64 GB）及 KV 缓存的 Apple Silicon Mac。所有公开数据均实测于 M4 Max（32 核 GPU，36 GB）。

## 许可与致谢

本仓库代码采用 **Apache License 2.0**（[LICENSE](LICENSE)），部分代码源自 [`incoai/splash`](https://github.com/incoai/splash) PR #1489（commit `35bb5db3f2b64168af91e421315cabcb9c434064`）。完整归属见 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)。
