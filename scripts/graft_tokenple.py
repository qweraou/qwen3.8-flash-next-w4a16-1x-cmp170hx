#!/usr/bin/env python3
"""Strip n-gram PLE tensors from VnimanieAI/Qwen3.8-Flash-Next-W4A16 and graft TokenPLE."""

import argparse
import json
import os
import shutil
from safetensors import safe_open
from safetensors.torch import save_file


def is_ngram_ple(key: str) -> bool:
    return (
        ".ple.ple_embedding." in key
        or "ngram" in key
        or "hashstats" in key
        or "token_lookup" in key
    )


def strip_shard(shard_path: str) -> None:
    tmp_path = shard_path + ".tmp"
    tensors = {}
    removed = []
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            if is_ngram_ple(k):
                removed.append(k)
            else:
                tensors[k] = f.get_tensor(k)
    print(f"{os.path.basename(shard_path)}: kept {len(tensors)}, removed {len(removed)}")
    save_file(tensors, tmp_path, metadata=meta)
    os.replace(tmp_path, shard_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="Path to VnimanieAI/Qwen3.8-Flash-Next-W4A16")
    parser.add_argument("--per-token-table", required=True, help="Path to model-per_token_table.safetensors")
    args = parser.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    for fn in ("model-00001.safetensors", "model-00017.safetensors"):
        p = os.path.join(model_dir, fn)
        if os.path.exists(p):
            strip_shard(p)

    dst_table = os.path.join(model_dir, "model-per_token_table.safetensors")
    if os.path.abspath(args.per_token_table) != os.path.abspath(dst_table):
        shutil.copy2(args.per_token_table, dst_table)
        print(f"Copied per_token_table -> {dst_table}")

    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx_path, "r", encoding="utf-8") as f:
        idx = json.load(f)
    wm = idx["weight_map"]
    new_wm = {k: v for k, v in wm.items() if not is_ngram_ple(k)}
    new_wm["model.language_model.layers.1.ple.ple_embedding.per_token_table.weight"] = (
        "model-per_token_table.safetensors"
    )
    idx["weight_map"] = new_wm
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(idx, f, indent=2)
    print(f"Updated {idx_path} (total keys: {len(new_wm)})")

    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["text_config"]["ple_embedding_mode"] = "per_token"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"Updated {cfg_path} (ple_embedding_mode='per_token')")


if __name__ == "__main__":
    main()
