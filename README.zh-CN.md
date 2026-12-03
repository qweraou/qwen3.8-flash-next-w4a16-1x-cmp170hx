[English](README.md) | **简体中文**

# Qwen3.8-Flash-Next-W4A16 (Marlin INT4 + TokenPLE) 单卡 CMP 170HX 80GB 部署指南

本仓库记录如何在单张 **NVIDIA CMP 170HX（80GB HBM2e, `sm_80`）** 上部署 **`VnimanieAI/Qwen3.8-Flash-Next-W4A16`**（对称 INT4、`compressed-tensors` 格式），并通过嫁接 **`TokenPLE`（1.27 GB `model-per_token_table.safetensors`）** 替代原版 102.4 GB 的 n-gram PLE 表，实现**纯显存常驻、Marlin Tensor Core 加速、256K 上下文 2 并发**。

## 实测性能（单卡 NVIDIA CMP 170HX 80GB）

| 配置项 | 实测结果 |
|---|---|
| 推理引擎 | `ghcr.io/morrowmake/vllm-cmp170hx:nju` (vLLM `0.32.0rc1`) |
| MoE & Linear 算子 | `MARLIN` WNA16 MoE + `MarlinLinearKernel`（MoE + `self_attn` 全走 Marlin） |
| 模型显存占用 | `68.78 GiB`（加载耗时 ~77s） |
| KV Cache（`--kv-cache-dtype fp8`） | `6.97 GiB`（**`542,471` tokens**，256K 上下文并发 **`2.07x`**） |
| 单并发解码速度（`fp8` KV） | **`94.40 ~ 95.66 tokens/s`**，TTFT `0.280s`（76 prompt tokens） |
| 单并发解码速度（`auto`/BF16 KV） | **`98.55 ~ 99.47 tokens/s`**，TTFT `0.258s`（`270,700` tokens，1× 256K） |
| 2 并发编码速度（Prefill，`fp8` KV） | 聚合 **`2,425.3 tokens/s`**（单路 `3,581` tokens，共 `7,162` tokens，TTFT `2.718s ~ 2.953s`） |
| 2 并发解码速度（Decode，`fp8` KV） | 聚合 **`164.59 tokens/s`**（单路平均 **`82.30 tokens/s`**：`84.71` / `79.88 tokens/s`，各生成 `300` tokens） |

---

## 一、模型下载（跳过 89.41 GiB 纯 PLE 分片）

原版 [`VnimanieAI/Qwen3.8-Flash-Next-W4A16`](https://huggingface.co/VnimanieAI/Qwen3.8-Flash-Next-W4A16) 总计 167.49 GiB，其中 `model-00002.safetensors` ~ `model-00016.safetensors`（共 15 个文件，89.41 GiB）全部为 n-gram PLE 表，**可直接跳过不下载**。

1. **从 `VnimanieAI/Qwen3.8-Flash-Next-W4A16` 下载以下文件（约 78.12 GiB）**：
   - `model-00001.safetensors`
   - `model-00017.safetensors` ~ `model-00030.safetensors`
   - 所有非 `.safetensors` 文件（`config.json`、`model.safetensors.index.json`、`tokenizer*`、`vocab.json`、`merges.txt` 等）
2. **从 [`amd/Qwen3.8-Flash-Next-Quark-TokenPLE-AWQ-UINT4`](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-TokenPLE-AWQ-UINT4) 单独下载**：
   - `model-per_token_table.safetensors`（1.27 GB）

---

## 二、嫁接 TokenPLE（剔除残留 n-gram PLE）

`model-00001.safetensors` 和 `model-00017.safetensors` 中仍混有 5.96 GiB 的 n-gram PLE 张量。使用容器内 Python 环境运行 `scripts/graft_tokenple.py` 即可自动完成分片瘦身、索引更新和配置修改：

```bash
docker run --rm \
  -v /path/to/Qwen3.8-Flash-Next-W4A16:/model \
  -v /path/to/model-per_token_table.safetensors:/per_token.safetensors:ro \
  -v "$(pwd)/scripts:/scripts:ro" \
  --entrypoint /opt/venv/bin/python \
  ghcr.io/morrowmake/vllm-cmp170hx:nju \
  /scripts/graft_tokenple.py --model-dir /model --per-token-table /per_token.safetensors
```

---

## 三、关键补丁说明（`patches/`）

1. `patches/qwen4_exp_nvidia_ple_layer.py`：在 NVIDIA 后端实现 `Qwen4ExpPerTokenEmbedding`（对应 vLLM PR #64369 的 `ple_embedding_mode: "per_token"`），直接从 `model-per_token_table.safetensors` 加载 `[vocab_size, ple_embed_dim]` 嵌入表。
2. `patches/qwen4_exp_nvidia_model.py` 与 `patches/qwen4_exp_nvidia_qsa.py`：将 `qkv_proj`（Marlin INT4）与 `indexer.index_qk_proj`（BF16）拆分开，避免 `compressed-tensors` 报 `Found different quantization schemes for the shards of qkv_proj` 错误。

---

## 四、启动服务

1. 克隆依赖的 `qwen38-recipe` 基础补丁仓库（提供 `gdn_recover` 与 `sm_80` 辅助文件，与本仓库同级存放即可）：
   ```bash
   git clone https://github.com/ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe.git ../qwen38-recipe
   ```
2. 复制并配置 `.env`：
   ```bash
   cp .env.example .env
   # 编辑 .env 设置 MODEL_DIR、QWEN38_RECIPE_DIR（默认 ../qwen38-recipe）和 VLLM_API_KEY
   mkdir -p cache/tmp
   ```
3. 启动容器：
   ```bash
   docker compose up -d
   docker logs -f qwen38-w4a16-tokenple-1x
   ```
4. 测试接口（OpenAI 兼容，模型 ID 为 `qwen3.8-flash-next`）：
   ```bash
   curl http://127.0.0.1:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer $VLLM_API_KEY" \
     -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
   ```

---

## 五、致谢与上游版权声明（Acknowledgements）

本项目的部署方案与补丁基于以下开源项目与社区成果构建，在此表示感谢：

- **[ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe](https://github.com/ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe)**（MIT 许可证，引用元数据：[CITATION.cff](https://github.com/ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe/blob/main/CITATION.cff)）：提供了 NVIDIA CMP 170HX (`sm_80`) 下 `qwen4_exp` 的核心适配补丁（`patches/` 中的 `model.py`、`ple_layer.py`、`gdn_recover` 等均基于该项目修改）。
- **[VnimanieAI/Qwen3.8-Flash-Next-W4A16](https://huggingface.co/VnimanieAI/Qwen3.8-Flash-Next-W4A16)**：提供了兼容 Marlin 内核的对称 INT4（`compressed-tensors`）量化权重。
- **[amd/Qwen3.8-Flash-Next-Quark-TokenPLE-AWQ-UINT4](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-TokenPLE-AWQ-UINT4)** 与 **[vLLM PR #64369](https://github.com/vllm-project/vllm/pull/64369)**：提供了 `1.27 GB` `per_token` PLE 嵌入表（`model-per_token_table.safetensors`）及 `Qwen4ExpPerTokenEmbedding` 的实现思路。

### 上游 `qwen38-flash-next-3bpw-1x-cmp170hx-recipe` 声明的致谢与引用

- **[Morrowmake](https://github.com/Morrowmake)** — 本程序运行所依赖的 [vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx) 引擎和镜像（`ghcr.io/morrowmake/vllm-cmp170hx:nju`），以及 [Qwen3.8-Flash-Next 配方](https://github.com/Morrowmake/qwen38-flash-next-cmp170hx-recipe)（MIT 许可证），`qwen38-recipe` 的脚本均源自该配方。
- **[Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** — `Qwen3.8-Flash-Next`（Qwen 社区许可证 1.0）。
- **[vLLM](https://github.com/vllm-project/vllm)** — Morrowmake 引擎所基于的上游项目（Apache-2.0）。
- **[klee100](https://huggingface.co/klee100/Qwen3.8-Flash-Next-AutoRound-3bpw-MTP)**（`3 bpw AutoRound 检查点`）、**[halt95](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin)**（`W4A16 检查点`）、**[RadixArk](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4)**（`FP8 n-gram 表`）、**Intel**（`AutoRound` 量化方法）、**MiaAI-Lab**（基准协议）以及 **[inco.ai](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)**（`DFlash 2` 草稿模型，Apache-2.0）— 见 `ElectroHobo` 仓库的 [CITATION.cff](https://github.com/ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe/blob/main/CITATION.cff)。

### 版权与许可声明

- 本仓库整体采用 **Apache License 2.0**（见 `LICENSE`）。
- 仓库中基于 `ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe`（MIT License，`Copyright (c) 2026 ElectroHobo`、`Copyright (c) 2026 Morrowmake`）及 `vLLM` / `Morrowmake/vllm-cmp170hx`（Apache-2.0）衍生修改的文件，其完整版权与许可声明详见 [NOTICE](NOTICE)。
