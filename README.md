**English** | [简体中文](README.zh-CN.md)

# Qwen3.8-Flash-Next-W4A16 (Marlin INT4 + TokenPLE) on Single CMP 170HX 80GB

Deploy [`VnimanieAI/Qwen3.8-Flash-Next-W4A16`](https://huggingface.co/VnimanieAI/Qwen3.8-Flash-Next-W4A16) (symmetric INT4 in `compressed-tensors` format) on a single **NVIDIA CMP 170HX (80GB HBM2e, `sm_80`)** by replacing the 102.4 GB n-gram PLE table with the 1.27 GB `TokenPLE` (`model-per_token_table.safetensors`). Everything stays GPU-resident with **Marlin Tensor Core acceleration** and **2× 256K concurrent context**.

## Measured Performance (Single NVIDIA CMP 170HX 80GB)

| Metric | Result |
|---|---|
| Inference Engine | `ghcr.io/morrowmake/vllm-cmp170hx:nju` (vLLM `0.32.0rc1`) |
| MoE & Linear Kernels | `MARLIN` WNA16 MoE + `MarlinLinearKernel` (both MoE & `self_attn` run on Marlin) |
| Model VRAM Footprint | `68.78 GiB` (~77s load time) |
| KV Cache (`--kv-cache-dtype fp8`) | `6.97 GiB` (**`542,471` tokens**, **`2.07x`** concurrency at 256K) |
| Single-Stream Decode (`fp8` KV) | **`94.40 ~ 95.66 tokens/s`**, TTFT `0.280s` (76 prompt tokens) |
| Single-Stream Decode (`auto`/BF16 KV) | **`98.55 ~ 99.47 tokens/s`**, TTFT `0.258s` (`270,700` tokens, 1× 256K) |
| 2-Concurrency Prefill (`fp8` KV) | **`2,425.3 tokens/s`** aggregate (`3,581` tokens/stream, `7,162` total, TTFT `2.718s ~ 2.953s`) |
| 2-Concurrency Decode (`fp8` KV) | **`164.59 tokens/s`** aggregate (**`82.30 tokens/s`** avg/stream: `84.71` / `79.88 tokens/s`, 300 tokens each) |

---

## 1. Download Weights (Skip 89.41 GiB of Pure PLE Shards)

The full [`VnimanieAI/Qwen3.8-Flash-Next-W4A16`](https://huggingface.co/VnimanieAI/Qwen3.8-Flash-Next-W4A16) repo is 167.49 GiB, of which `model-00002.safetensors` through `model-00016.safetensors` (15 files, 89.41 GiB) contain **only** the n-gram PLE table and can be skipped.

1. **From `VnimanieAI/Qwen3.8-Flash-Next-W4A16` (~78.12 GiB total)**:
   - `model-00001.safetensors`
   - `model-00017.safetensors` ~ `model-00030.safetensors`
   - All non-`.safetensors` files (`config.json`, `model.safetensors.index.json`, `tokenizer*`, `vocab.json`, `merges.txt`, etc.)
2. **From [`amd/Qwen3.8-Flash-Next-Quark-TokenPLE-AWQ-UINT4`](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-TokenPLE-AWQ-UINT4)**:
   - `model-per_token_table.safetensors` (1.27 GB)

---

## 2. Graft TokenPLE (Strip Residual n-gram PLE Tensors)

`model-00001.safetensors` and `model-00017.safetensors` still contain 5.96 GiB of n-gram PLE tensors. Run `scripts/graft_tokenple.py` using the container's Python environment to strip them, copy `model-per_token_table.safetensors`, and update `model.safetensors.index.json` and `config.json`:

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

## 3. Patch Overview (`patches/`)

1. `patches/qwen4_exp_nvidia_ple_layer.py`: Implements `Qwen4ExpPerTokenEmbedding` on the NVIDIA backend (porting `ple_embedding_mode: "per_token"` from vLLM PR #64369) to load `[vocab_size, ple_embed_dim]` from `model-per_token_table.safetensors`.
2. `patches/qwen4_exp_nvidia_model.py` & `patches/qwen4_exp_nvidia_qsa.py`: Separates `qkv_proj` (Marlin INT4) from `indexer.index_qk_proj` (BF16) so `compressed-tensors` does not raise `Found different quantization schemes for the shards of qkv_proj`.

---

## 4. Launch the Server

1. Clone the companion `qwen38-recipe` repo (provides `gdn_recover` and `sm_80` helper files) alongside this repo:
   ```bash
   git clone https://github.com/ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe.git ../qwen38-recipe
   ```
2. Configure `.env`:
   ```bash
   cp .env.example .env
   # Edit .env to set MODEL_DIR, QWEN38_RECIPE_DIR (default ../qwen38-recipe), and VLLM_API_KEY
   mkdir -p cache/tmp
   ```
3. Start the container:
   ```bash
   docker compose up -d
   docker logs -f qwen38-w4a16-tokenple-1x
   ```
4. Test the OpenAI-compatible API (model ID: `qwen3.8-flash-next`):
   ```bash
   curl http://127.0.0.1:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer $VLLM_API_KEY" \
     -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
   ```

---

## 5. Acknowledgements & Upstream Credits

This deployment recipe and its patches build upon the following open-source projects and community work:

- **[ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe](https://github.com/ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe)** (MIT License, [CITATION.cff](https://github.com/ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe/blob/main/CITATION.cff)): Provides the `sm_80` / CMP 170HX adaptation patches for `qwen4_exp` (`patches/model.py`, `patches/ple_layer.py`, `gdn_recover`, etc. are derived from this repository).
- **[VnimanieAI/Qwen3.8-Flash-Next-W4A16](https://huggingface.co/VnimanieAI/Qwen3.8-Flash-Next-W4A16)**: Provides the Marlin-compatible symmetric INT4 (`compressed-tensors`) weights used in this recipe.
- **[amd/Qwen3.8-Flash-Next-Quark-TokenPLE-AWQ-UINT4](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-TokenPLE-AWQ-UINT4)** & **[vLLM PR #64369](https://github.com/vllm-project/vllm/pull/64369)**: Provide the `1.27 GB` `per_token` PLE table (`model-per_token_table.safetensors`) and the `Qwen4ExpPerTokenEmbedding` design.

### Upstream Credits from `qwen38-flash-next-3bpw-1x-cmp170hx-recipe`

- **[Morrowmake](https://github.com/Morrowmake)** — the [vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx) engine and image (`ghcr.io/morrowmake/vllm-cmp170hx:nju`), and the [Qwen3.8-Flash-Next recipe](https://github.com/Morrowmake/qwen38-flash-next-cmp170hx-recipe) (MIT License) from which the `qwen38-recipe` scripts descend.
- **[Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** — `Qwen3.8-Flash-Next` (Qwen Community License 1.0).
- **[vLLM](https://github.com/vllm-project/vllm)** — the upstream project (Apache-2.0) that Morrowmake's engine forks.
- **[klee100](https://huggingface.co/klee100/Qwen3.8-Flash-Next-AutoRound-3bpw-MTP)** (`3 bpw AutoRound checkpoint`), **[halt95](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin)** (`W4A16 checkpoint`), **[RadixArk](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4)** (`FP8 n-gram table`), **Intel** (`AutoRound`), **MiaAI-Lab** (`benchmark protocol`), and **[inco.ai](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)** (`DFlash 2 drafter`, Apache-2.0) — credited by `ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe` ([CITATION.cff](https://github.com/ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe/blob/main/CITATION.cff)).

### License & Copyright Notice

- This repository is licensed under the **Apache License 2.0** (see `LICENSE`).
- Derivative files based on `ElectroHobo/qwen38-flash-next-3bpw-1x-cmp170hx-recipe` (MIT License, `Copyright (c) 2026 ElectroHobo`, `Copyright (c) 2026 Morrowmake`) and `vLLM` / `Morrowmake/vllm-cmp170hx` (Apache-2.0) retain their original copyright and license notices; see [NOTICE](NOTICE) for full details.
