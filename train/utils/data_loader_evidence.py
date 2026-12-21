# utils/data_loader.py
import os
import json
import random
import re
from collections import defaultdict, Counter
from typing import Dict, List, Optional, Any, Tuple

import pandas as pd
from torch.utils.data import Dataset
from .ot_retrieval_evidence import OTEvidenceRetriever


class InteractionDataset(Dataset):
    """
    Basic interaction dataset.

    Reads a TSV file:
        user_id \t item_seq

    Each sample:
        {
            "user_id": str,
            "history_ids": [item_id_1, ..., item_id_n-1],
            "target_id": item_id_n,
        }
    """

    def __init__(
        self,
        root_path: str,
        dataset_name: str = "movielens",
        split: str = "train",
        min_interactions: int = 10,
        history_len: int = 9,
    ):
        tsv_path = f"{root_path}/data/{dataset_name}/{split}.tsv"
        df = pd.read_csv(tsv_path, sep="\t", header=None, names=["user_id", "item_seq"])

        self.samples = []
        for _, row in df.iterrows():
            items = [str(x) for x in str(row["item_seq"]).split()]
            if len(items) < min_interactions:
                continue

            seq = items[-(history_len + 1):]
            self.samples.append(
                {
                    "user_id": str(row["user_id"]),
                    "history_ids": seq[:-1],
                    "target_id": seq[-1],
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class RecSFTDataset(Dataset):
    """
    SFT / generate dataset for recommendation.

    Key points:
    - prompt: student prompt, NEVER contains DeepSeek CoT.
    - teacher_prompt: teacher-only prompt, may contain filtered DeepSeek CoT.
    - retrieval_evidence: optional non-oracle behavioral evidence. It is built
      only from the training interaction corpus and the visible candidate list.
    - cot_prob controls whether teacher_prompt includes CoT.
    - evidence_control: full | random | shuffled (evidence-quality controls).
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
        retrieval_recent_k: int = 5,
        max_retrieval_candidates: int = 2000,
        evidence_control: Optional[str] = None,
    ):
        self.root_path = root_path
        self.dataset_name = dataset_name
        self.split = split
        self.num_neg = num_neg
        self.min_interactions = min_interactions
        self.history_len = min_interactions - 1
        self.mode = mode
        self.seed = seed
        self.use_cot = use_cot
        self.cot_prob = cot_prob

        self.use_retrieval_evidence = use_retrieval_evidence
        self.retrieval_top_m = int(retrieval_top_m)
        self.retrieval_recent_k = int(retrieval_recent_k)
        self.max_retrieval_candidates = int(max_retrieval_candidates)
        # evidence_control resolves from the arg, else the EVIDENCE_CONTROL env var, else "full".
        self.evidence_control = str(
            evidence_control if evidence_control is not None
            else os.environ.get("EVIDENCE_CONTROL", "full")
        )
        assert self.evidence_control in ("full", "random", "shuffled")

        self.cot_path = f"{root_path}/data/{dataset_name}/{dataset_name}_deepseek_cot.json"

        self.processed_dir = f"{root_path}/data/{dataset_name}/processed"
        os.makedirs(self.processed_dir, exist_ok=True)

        # Evidence-control tag so random/shuffled do NOT reuse the full-evidence cache.
        control_tag = "" if self.evidence_control == "full" else f"_{self.evidence_control}"
        retrieval_tag = (
            f"_ot_{dataset_name}_{self.retrieval_top_m}{control_tag}"
            if self.use_retrieval_evidence
            else ""
        )

        # Important:
        # this cache means "teacher may use filtered CoT".
        # student prompt still has no CoT.
        if use_cot:
            self.cache_file = os.path.join(
                self.processed_dir,
                f"{split}_{mode}_seed{seed}_neg{num_neg}_teacher_cot_{cot_prob}"
                f"_int_{min_interactions}{retrieval_tag}.json",
            )
        else:
            self.cache_file = os.path.join(
                self.processed_dir,
                f"{split}_{mode}_seed{seed}_neg{num_neg}_int_{min_interactions}"
                f"{retrieval_tag}.json",
            )

        if os.path.exists(self.cache_file):
            print(f"[LOAD FIXED DATA] {self.cache_file}")
            with open(self.cache_file, "r", encoding="utf-8") as f:
                self.samples = json.load(f)
            return

        print(
            f"[BUILD DATA FIRST TIME] split={split}, mode={mode}, seed={seed}, "
            f"num_neg={num_neg}, use_teacher_cot={use_cot}, cot_prob={cot_prob}, "
            f"int={min_interactions}, use_retrieval={use_retrieval_evidence}, "
            f"ret_top_m={retrieval_top_m}, ret_recent_k={retrieval_recent_k}, "
            f"evidence_control={self.evidence_control}"
        )

        self.rng = random.Random(seed)

        self.inter_ds = InteractionDataset(
            root_path=root_path,
            dataset_name=dataset_name,
            split=split,
            min_interactions=min_interactions,
            history_len=self.history_len,
        )

        titles_path = f"{root_path}/data/{dataset_name}/{dataset_name}_titles.csv"
        titles_df = pd.read_csv(titles_path)
        item_col = titles_df.columns[0]
        title_col = titles_df.columns[1]

        self.id2title = {
            str(row[item_col]): str(row[title_col])
            for _, row in titles_df.iterrows()
        }

        self.idx2reasoning = {}
        if use_cot and os.path.exists(self.cot_path):
            with open(self.cot_path, "r", encoding="utf-8") as f:
                cot_data = json.load(f)

            for row in cot_data:
                if "line_idx" in row:
                    self.idx2reasoning[int(row["line_idx"])] = str(row.get("reasoning", ""))

        self.all_item_ids = list(self.id2title.keys())

        # Fast retrieval structures.
        self.retrieval_windows: List[Dict[str, Any]] = []
        self.item_to_windows: Dict[str, List[int]] = defaultdict(list)
        self.transition_counter: Dict[str, Counter] = defaultdict(Counter)
        self.pop_counter: Counter = Counter()

        if self.use_retrieval_evidence:
            self.ot_retriever = OTEvidenceRetriever(
                tsv_path=f"{root_path}/data/{dataset_name}/train.tsv",
                emb_path=f"{root_path}/data/{dataset_name}/item_emb_128.npy",
                emb_ids_path=f"{root_path}/data/{dataset_name}/item_emb_ids.json",
                id2title=self.id2title,
                history_len=self.history_len,
                min_interactions=self.min_interactions,
                top_m=self.retrieval_top_m,
                kernel="semantic",     # 消融: "identity" = 精确匹配退化(SKNN/STAN 家族)
                select="dpp",          # 消融: "topm"
                evidence_control=self.evidence_control,
            )

        self.samples = []
        self._build_all_samples()

        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(self.samples, f, ensure_ascii=False, indent=2)

        print(f"[SAVE FIXED DATA] {self.cache_file}")

    # ═══════════════════════════════════════════════════════
    # Basic prompt / negative sampling
    # ═══════════════════════════════════════════════════════

    def _sample_negatives(self, history_ids, target_id):
        forbidden = set([str(x) for x in history_ids] + [str(target_id)])
        neg_ids = []

        while len(neg_ids) < self.num_neg:
            cand = str(self.rng.choice(self.all_item_ids))
            if cand not in forbidden:
                neg_ids.append(cand)
                forbidden.add(cand)

        return neg_ids

    def extract_step(self, reasoning: str) -> str:
        if not reasoning:
            return ""

        pattern = r"Step\s*3\s*:(.*?)(?:Step\s*4\s*:|$)"
        match = re.search(pattern, reasoning, flags=re.S | re.I)
        if not match:
            return ""

        step = match.group(1).strip()
        step = re.sub(r"^Retrieval criteria\s*:\s*", "", step, flags=re.I)
        step = re.sub(r"\s+", " ", step).strip()
        return step

    def _build_prompt(
        self,
        history_ids,
        candidates,
        reasoning: str = "",
        include_cot: bool = False,
    ):
        lines = []

        lines.append("You are a movie recommendation assistant.")
        lines.append("Here are the user's most recently watched movies sequence:")

        for i, iid in enumerate(history_ids, 1):
            title = self.id2title.get(str(iid), "Unknown Title")
            lines.append(f"{i}. [ITEM_{iid}] {title}")

        lines.append("")
        lines.append("Candidate movies:")

        for iid in candidates:
            title = self.id2title.get(str(iid), "Unknown Title")
            lines.append(f"[ITEM_{iid}] {title}")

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

    # ═══════════════════════════════════════════════════════
    # Build samples
    # ═══════════════════════════════════════════════════════

    def _build_all_samples(self):
        for sample_idx, rec in enumerate(self.inter_ds):
            user_id = str(rec.get("user_id", ""))
            history_ids = [str(x) for x in rec["history_ids"]]
            target_id = str(rec["target_id"])

            neg_ids = self._sample_negatives(history_ids, target_id)

            candidates = [str(target_id)] + [str(nid) for nid in neg_ids]
            self.rng.shuffle(candidates)

            reasoning = self.idx2reasoning.get(sample_idx, "")

            if self.use_retrieval_evidence:
                retrieval_evidence = self.ot_retriever.build_evidence(
                    history_ids=history_ids, candidates=candidates, user_id=user_id)
            else:
                retrieval_evidence = ""

            # Student prompt: always no CoT.
            prompt = self._build_prompt(
                history_ids=history_ids,
                candidates=candidates,
                reasoning="",
                include_cot=False,
            )

            # Teacher prompt: optionally has filtered CoT.
            use_teacher_cot = (
                bool(self.use_cot)
                and bool(reasoning)
                and (self.rng.random() < self.cot_prob)
            )

            teacher_prompt = self._build_prompt(
                history_ids=history_ids,
                candidates=candidates,
                reasoning=reasoning,
                include_cot=use_teacher_cot,
            )

            target_title = self.id2title.get(target_id, "Unknown Title")
            completion = f"[ITEM_{target_id}] {target_title}"

            if self.mode == "train":
                messages = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": completion},
                ]

                self.samples.append(
                    {
                        "messages": messages,
                        "user_id": user_id,
                        "target_id": str(target_id),
                        "candidates": [str(cid) for cid in candidates],
                        "teacher_prompt": teacher_prompt,
                        "has_teacher_cot": use_teacher_cot,
                        "reasoning": reasoning if use_teacher_cot else "",
                        "retrieval_evidence": retrieval_evidence,
                    }
                )

            elif self.mode == "generate":
                self.samples.append(
                    {
                        "prompt": prompt,
                        "teacher_prompt": teacher_prompt,
                        "has_teacher_cot": use_teacher_cot,
                        "reasoning": reasoning if use_teacher_cot else "",
                        "user_id": user_id,
                        "target_id": str(target_id),
                        "candidates": [str(cid) for cid in candidates],
                        "retrieval_evidence": retrieval_evidence,
                    }
                )

            else:
                raise ValueError(f"Unsupported mode: {self.mode}")

            if self.use_retrieval_evidence and (sample_idx + 1) % 5000 == 0:
                print(f"[BuildSamples] processed={sample_idx + 1}/{len(self.inter_ds)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class RecGRPODataset(Dataset):
    """
    Dataset wrapper for GRPO / RLSD.
    """

    def __init__(
        self,
        root_path: str,
        dataset_name: str,
        split: str = "train",
        num_neg: int = 9,
        min_interactions: int = 10,
        seed: int = 42,
        rec_top_k: int = 1,
        add_format_instruction: bool = True,
        instruction_template: Optional[str] = None,
        use_cot: bool = False,
        cot_prob: float = 0.1,
        use_retrieval_evidence: bool = False,
        retrieval_top_m: int = 8,
        retrieval_recent_k: int = 5,
        max_retrieval_candidates: int = 2000,
        evidence_control: Optional[str] = None,
    ) -> None:
        super().__init__()

        base_ds = RecSFTDataset(
            root_path=root_path,
            dataset_name=dataset_name,
            split=split,
            num_neg=num_neg,
            min_interactions=min_interactions,
            mode="generate",
            seed=seed,
            use_cot=use_cot,
            cot_prob=cot_prob,
            use_retrieval_evidence=use_retrieval_evidence,
            retrieval_top_m=retrieval_top_m,
            retrieval_recent_k=retrieval_recent_k,
            max_retrieval_candidates=max_retrieval_candidates,
            evidence_control=evidence_control,
        )

        self.samples = []
        self.rec_top_k = rec_top_k
        self.add_format_instruction = add_format_instruction

        if instruction_template is None:
            instruction_template = (
                "\n\n[OUTPUT GUIDELINES]\n"
                "You MUST answer with only one movie from candidate movies.\n"
                "The output token MUST be in the form:\n"
                "[ITEM_xxxx] Movie Title\n\n"
                "If you want to provide reasoning, you may append it ONLY after answer "
                "in a single line using:\n"
                "<think> your reasoning here </think>\n\n"
            )

        self.instruction_template = instruction_template

        for ex in base_ds:
            student_prompt = ex["prompt"]
            teacher_prompt = ex.get("teacher_prompt", student_prompt)

            if add_format_instruction:
                student_prompt += instruction_template
                teacher_prompt += instruction_template

            self.samples.append(
                {
                    "prompt": student_prompt,
                    "teacher_prompt": teacher_prompt,
                    "has_teacher_cot": ex.get("has_teacher_cot", False),
                    "reasoning": ex.get("reasoning", ""),
                    "user_id": ex.get("user_id", ""),
                    "target_id": ex["target_id"],
                    "candidates": ex["candidates"],
                    "retrieval_evidence": ex.get("retrieval_evidence", ""),
                }
            )

        n_teacher_cot = sum(1 for x in self.samples if x.get("has_teacher_cot", False))
        n_retrieval = sum(1 for x in self.samples if x.get("retrieval_evidence", ""))
        print(
            f"[RecGRPODataset] total={len(self.samples)}, "
            f"teacher_cot={n_teacher_cot}, "
            f"teacher_cot_ratio={n_teacher_cot / max(len(self.samples), 1):.4f}, "
            f"retrieval_evidence={n_retrieval}, "
            f"retrieval_ratio={n_retrieval / max(len(self.samples), 1):.4f}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
