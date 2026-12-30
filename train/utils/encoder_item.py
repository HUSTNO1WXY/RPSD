"""Encode every item title with the SFT model (mean-pooled last hidden states), then
PCA to 128-d. Writes data/<dataset>/item_emb_128.npy and item_emb_ids.json, used by
utils/ot_retrieval.py. Titles carry no interaction data.

Usage:
  python train/utils/encoder_item.py --root $ROOT --dataset netflix \
      --model_path $ROOT/checkpoints/netflix/Qwen3-4B-COT-SFT
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def encode_titles(model, tokenizer, titles, batch_size=64, max_length=32):
    embs = []
    for i in range(0, len(titles), batch_size):
        batch = tokenizer(
            titles[i:i + batch_size], return_tensors="pt",
            padding=True, truncation=True, max_length=max_length,
        ).to(model.device)
        h = model(**batch, output_hidden_states=True).hidden_states[-1]
        m = batch["attention_mask"].unsqueeze(-1).float()
        embs.append(((h * m).sum(1) / m.sum(1).clamp(min=1.0)).float().cpu())
        if (i // batch_size) % 20 == 0:
            print(f"encoded {i + len(batch['input_ids'])}/{len(titles)}")
    E = torch.cat(embs)
    E = torch.nn.functional.normalize(E, dim=-1)
    return E.numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    titles_path = f"{args.root}/data/{args.dataset}/{args.dataset}_titles.csv"
    df = pd.read_csv(titles_path)
    item_col, title_col = df.columns[0], df.columns[1]
    ids = [str(x) for x in df[item_col]]
    titles = [str(x) for x in df[title_col]]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    model.eval()

    E = encode_titles(model, tokenizer, titles, args.batch_size)

    # PCA 2560-d -> 128-d

    out_emb = f"{args.root}/data/{args.dataset}/item_emb.npy"
    out_ids = f"{args.root}/data/{args.dataset}/item_emb_ids.json"

    import numpy as np
    E = E - E.mean(axis=0)
    U, S, Vt = np.linalg.svd(E, full_matrices=False)
    E128 = U[:, :128] * S[:128]
    E128 /= (np.linalg.norm(E128, axis=1, keepdims=True) + 1e-12)
    np.save(f"{args.root}/data/{args.dataset}/item_emb_128.npy", E128.astype(np.float32))

    np.save(out_emb, E)
    with open(out_ids, "w", encoding="utf-8") as f:
        json.dump(ids, f)
    # print(f"saved {E.shape} -> {out_emb}")


if __name__ == "__main__":
    main()