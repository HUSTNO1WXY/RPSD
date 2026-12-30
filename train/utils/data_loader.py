import os
import json
import random
from typing import Optional

import pandas as pd
from torch.utils.data import Dataset

from .ot_retrieval import OTEvidenceRetriever


class InteractionDataset(Dataset):
    """Reads data/<dataset>/<split>.tsv (user_id \\t item_seq); one sample per user:
    the last history_len items as history and the next item as target."""

    def __init__(self, root_path: str, dataset_name: str = "movielens", split: str = "train",
                 min_interactions: int = 10, history_len: int = 9):
        tsv_path = f"{root_path}/data/{dataset_name}/{split}.tsv"
        df = pd.read_csv(tsv_path, sep="\t", header=None, names=["user_id", "item_seq"])

        self.samples = []
        for _, row in df.iterrows():
            items = [str(x) for x in str(row["item_seq"]).split()]
            if len(items) < min_interactions:
                continue
            seq = items[-(history_len + 1):]
            self.samples.append({
                "user_id": str(row["user_id"]),
                "history_ids": seq[:-1],
                "target_id": seq[-1],
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class RecSFTDataset(Dataset):
    """SFT (mode="train") / generation (mode="generate") dataset.

    - prompt: student prompt (history + candidates), never contains CoT or evidence.
    - teacher_prompt: same prompt, optionally with the DeepSeek CoT (use_cot, cot_prob).
    - retrieval_evidence: OT evidence block E_u (use_retrieval_evidence), built only from
      the training corpus and the visible candidates.
    Samples are cached under data/<dataset>/processed/.
    """

    def __init__(
        self,
        root_path: str,
        dataset_name: str = "movielens",
        split: str = "train",
        num_neg: int = 9,
        min_interactions: int = 10,
        mode: str = "train",
        seed: int = 42,
        use_cot: bool = False,
        cot_prob: float = 0.1,
        use_retrieval_evidence: bool = False,
        retrieval_top_m: int = 8,
    ):
        self.num_neg = num_neg
        self.min_interactions = min_interactions
        # Train prompts keep min_interactions-1 history items; test prompts keep up to
        # min_interactions (the evaluation protocol of the reported results).
        self.history_len = min_interactions if split == "test" else min_interactions - 1
        self.mode = mode
        self.use_cot = use_cot
        self.cot_prob = cot_prob
        self.use_retrieval_evidence = use_retrieval_evidence

        processed_dir = f"{root_path}/data/{dataset_name}/processed"
        os.makedirs(processed_dir, exist_ok=True)
        retrieval_tag = f"_otpop_{dataset_name}_{int(retrieval_top_m)}" if use_retrieval_evidence else ""
        if use_cot:
            name = (f"{split}_{mode}_seed{seed}_neg{num_neg}_teacher_cot_{cot_prob}"
                    f"_int_{min_interactions}{retrieval_tag}.json")
        else:
            name = f"{split}_{mode}_seed{seed}_neg{num_neg}_int_{min_interactions}{retrieval_tag}.json"
        self.cache_file = os.path.join(processed_dir, name)

        if os.path.exists(self.cache_file):
            print(f"[LOAD FIXED DATA] {self.cache_file}")
            with open(self.cache_file, "r", encoding="utf-8") as f:
                self.samples = json.load(f)
            return

        print(f"[BUILD DATA FIRST TIME] {self.cache_file}")
        self.rng = random.Random(seed)
        self.inter_ds = InteractionDataset(root_path, dataset_name, split,
                                           min_interactions, self.history_len)

        titles_df = pd.read_csv(f"{root_path}/data/{dataset_name}/{dataset_name}_titles.csv")
        item_col, title_col = titles_df.columns[0], titles_df.columns[1]
        self.id2title = {str(row[item_col]): str(row[title_col]) for _, row in titles_df.iterrows()}
        self.all_item_ids = list(self.id2title.keys())

        self.idx2reasoning = {}
        cot_path = f"{root_path}/data/{dataset_name}/{dataset_name}_deepseek_cot.json"
        if use_cot and os.path.exists(cot_path):
            with open(cot_path, "r", encoding="utf-8") as f:
                for row in json.load(f):
                    if "line_idx" in row:
                        self.idx2reasoning[int(row["line_idx"])] = str(row.get("reasoning", ""))

        if use_retrieval_evidence:
            self.ot_retriever = OTEvidenceRetriever(
                tsv_path=f"{root_path}/data/{dataset_name}/train.tsv",
                emb_path=f"{root_path}/data/{dataset_name}/item_emb_128.npy",
                emb_ids_path=f"{root_path}/data/{dataset_name}/item_emb_ids.json",
                id2title=self.id2title,
                history_len=self.history_len,
                min_interactions=self.min_interactions,
                top_m=int(retrieval_top_m),
            )

        self.samples = []
        self._build_all_samples()
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(self.samples, f, ensure_ascii=False, indent=2)
        print(f"[SAVE FIXED DATA] {self.cache_file}")

    def _sample_negatives(self, history_ids, target_id):
        forbidden = set([str(x) for x in history_ids] + [str(target_id)])
        neg_ids = []
        while len(neg_ids) < self.num_neg:
            cand = str(self.rng.choice(self.all_item_ids))
            if cand not in forbidden:
                neg_ids.append(cand)
                forbidden.add(cand)
        return neg_ids

    def _build_prompt(self, history_ids, candidates, reasoning: str = "", include_cot: bool = False):
        lines = ["You are a movie recommendation assistant.",
                 "Here are the user's most recently watched movies sequence:"]
        for i, iid in enumerate(history_ids, 1):
            lines.append(f"{i}. [ITEM_{iid}] {self.id2title.get(str(iid), 'Unknown Title')}")
        lines.append("")
        lines.append("Candidate movies:")
        for iid in candidates:
            lines.append(f"[ITEM_{iid}] {self.id2title.get(str(iid), 'Unknown Title')}")
        lines.append("")
        if include_cot and reasoning:
            lines.append("Possible reasoning process to help predict the next item, for reference ONLY.")
            lines.append("<think>")
            lines.append(reasoning)
            lines.append("</think>")
            lines.append("")
        lines.append(
            "Now answer the following question.\n"
            "Only output in format [ITEM_xxxx] Movie Title.\n"
            "No additional caption, summary, comments, or explanation."
        )
        return "\n".join(lines)

    def _build_all_samples(self):
        for sample_idx, rec in enumerate(self.inter_ds):
            user_id = str(rec.get("user_id", ""))
            history_ids = [str(x) for x in rec["history_ids"]]
            target_id = str(rec["target_id"])

            candidates = [target_id] + [str(n) for n in self._sample_negatives(history_ids, target_id)]
            self.rng.shuffle(candidates)
            reasoning = self.idx2reasoning.get(sample_idx, "")

            retrieval_evidence = (
                self.ot_retriever.build_evidence(history_ids=history_ids, candidates=candidates,
                                                 user_id=user_id)
                if self.use_retrieval_evidence else "")

            prompt = self._build_prompt(history_ids, candidates)
            use_teacher_cot = bool(self.use_cot) and bool(reasoning) and (self.rng.random() < self.cot_prob)
            teacher_prompt = self._build_prompt(history_ids, candidates, reasoning, use_teacher_cot)
            completion = f"[ITEM_{target_id}] {self.id2title.get(target_id, 'Unknown Title')}"

            common = {
                "user_id": user_id,
                "target_id": target_id,
                "candidates": [str(c) for c in candidates],
                "teacher_prompt": teacher_prompt,
                "has_teacher_cot": use_teacher_cot,
                "reasoning": reasoning if use_teacher_cot else "",
                "retrieval_evidence": retrieval_evidence,
            }
            if self.mode == "train":
                messages = [{"role": "user", "content": prompt},
                            {"role": "assistant", "content": completion}]
                self.samples.append({"messages": messages, **common})
            elif self.mode == "generate":
                self.samples.append({
                    "prompt": prompt,
                    "teacher_prompt": teacher_prompt,
                    "has_teacher_cot": use_teacher_cot,
                    "reasoning": common["reasoning"],
                    "user_id": user_id,
                    "target_id": target_id,
                    "candidates": common["candidates"],
                    "retrieval_evidence": retrieval_evidence,
                })
            else:
                raise ValueError(f"Unsupported mode: {self.mode}")

            if self.use_retrieval_evidence and (sample_idx + 1) % 5000 == 0:
                print(f"[BuildSamples] processed={sample_idx + 1}/{len(self.inter_ds)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class RecGRPODataset(Dataset):
    """RL dataset: student prompt + output guidelines, plus target / candidates / evidence."""

    INSTRUCTION = (
        "\n\n[OUTPUT GUIDELINES]\n"
        "You MUST answer with only one movie from candidate movies.\n"
        "The output token MUST be in the form:\n"
        "[ITEM_xxxx] Movie Title\n\n"
        "If you want to provide reasoning, you may append it ONLY after answer "
        "in a single line using:\n"
        "<think> your reasoning here </think>\n\n"
    )

    def __init__(self, root_path: str, dataset_name: str, split: str = "train", num_neg: int = 9,
                 min_interactions: int = 10, seed: int = 42, use_retrieval_evidence: bool = True,
                 retrieval_top_m: int = 8):
        super().__init__()
        base_ds = RecSFTDataset(root_path=root_path, dataset_name=dataset_name, split=split,
                                num_neg=num_neg, min_interactions=min_interactions, mode="generate",
                                seed=seed, use_cot=False, use_retrieval_evidence=use_retrieval_evidence,
                                retrieval_top_m=retrieval_top_m)
        self.samples = []
        for ex in base_ds:
            self.samples.append({
                "prompt": ex["prompt"] + self.INSTRUCTION,
                "user_id": ex.get("user_id", ""),
                "target_id": ex["target_id"],
                "candidates": ex["candidates"],
                "retrieval_evidence": ex.get("retrieval_evidence", ""),
            })
        n_ev = sum(1 for x in self.samples if x["retrieval_evidence"])
        print(f"[RecGRPODataset] total={len(self.samples)} with_evidence={n_ev}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
