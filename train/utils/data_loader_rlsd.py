# utils/data_loader.py
import os
import json
import random
import re
from collections import defaultdict, Counter
from typing import Dict, List, Optional, Any, Tuple

import pandas as pd
from torch.utils.data import Dataset
from .ot_retrieval import OTEvidenceRetriever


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

    Fast retrieval version:
    - Builds an inverted index: item_id -> window ids.
    - Retrieval only scores windows sharing recent items with the current history.
    - Does NOT build expensive co-occurrence matrix.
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

        self.cot_path = f"{root_path}/data/{dataset_name}/{dataset_name}_deepseek_cot.json"

        self.processed_dir = f"{root_path}/data/{dataset_name}/processed"
        os.makedirs(self.processed_dir, exist_ok=True)

        retrieval_tag = (
            f"_ot_{dataset_name}_{self.retrieval_top_m}"
            # f"_fastret{self.retrieval_top_m}_rk{self.retrieval_recent_k}_mc{self.max_retrieval_candidates}"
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
            f"ret_top_m={retrieval_top_m}, ret_recent_k={retrieval_recent_k}"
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
            )
            # self._build_behavior_retrieval_index()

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
        """
        Optional helper: extract Step 3 from DeepSeek reasoning.
        Currently not used by default.
        """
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
        """
        Build prompt.

        include_cot=False:
            student prompt, no CoT.

        include_cot=True:
            teacher prompt, includes filtered DeepSeek CoT.
        """
        lines = []

        lines.append("You are a movie recommendation assistant.")
        lines.append("Here are the user's most recently watched movies sequence:")

        for i, iid in enumerate(history_ids, 1):
            title = self.id2title.get(str(iid), "Unknown Title")
            lines.append(f"{i}. [ITEM_{iid}] {title}")

        lines.append("")
        lines.append("Candidate movies:")

        # Candidate list must always be visible to both student and teacher.
        for iid in candidates:
            title = self.id2title.get(str(iid), "Unknown Title")
            lines.append(f"[ITEM_{iid}] {title}")

        lines.append("")

        # CoT is teacher-only, controlled outside by cot_prob.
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
    # Fast non-oracle retrieval evidence
    # ═══════════════════════════════════════════════════════

    def _build_behavior_retrieval_index(self):
        """
        Build a fast non-oracle behavioral retrieval index from training sequences.

        Built statistics:
          - retrieval_windows: history window -> next item
          - item_to_windows: inverted index for fast candidate window lookup
          - transition_counter: item_a -> item_b counts
          - pop_counter: item popularity

        No target label of the current sample is used when constructing evidence.
        No O(L^2) co-occurrence matrix is built.
        """
        tsv_path = f"{self.root_path}/data/{self.dataset_name}/train.tsv"
        df = pd.read_csv(tsv_path, sep="\t", header=None, names=["user_id", "item_seq"])

        hlen = self.history_len
        win_id = 0

        for _, row in df.iterrows():
            user_id = str(row["user_id"])
            items = [str(x) for x in str(row["item_seq"]).split()]

            if len(items) < self.min_interactions:
                continue

            # Popularity.
            for iid in items:
                self.pop_counter[iid] += 1

            # First-order transitions.
            for a, b in zip(items[:-1], items[1:]):
                self.transition_counter[a][b] += 1

            # Sliding windows: H -> next item.
            for end in range(hlen, len(items)):
                hist = items[end - hlen:end]
                nxt = items[end]

                self.retrieval_windows.append(
                    {
                        "history": hist,
                        "next_item": nxt,
                        "user_id": user_id,
                    }
                )

                # Inverted index over recent history only.
                # This keeps retrieval fast and focuses on short-term intent.
                recent_hist = hist[-self.retrieval_recent_k:]
                for iid in set(recent_hist):
                    self.item_to_windows[iid].append(win_id)

                win_id += 1

        print(
            f"[RetrievalIndex] windows={len(self.retrieval_windows)}, "
            f"items={len(self.pop_counter)}, "
            f"inverted_items={len(self.item_to_windows)}"
        )

    def _history_similarity(self, query_history, db_history) -> float:
        """
        Recency-weighted overlap similarity.

        Recent query items receive larger weights.
        """
        query_recent = [str(x) for x in query_history[-self.retrieval_recent_k:]]
        db_set = set(str(x) for x in db_history)

        score = 0.0
        for pos, iid in enumerate(query_recent):
            if iid in db_set:
                # More recent item receives larger weight.
                score += float(pos + 1)

        return score

    def _retrieve_similar_windows(self, history_ids, user_id: Optional[str] = None):
        """
        Fast retrieval using inverted index.

        Instead of scanning all windows, only score windows that share at least
        one recent item with the query history.
        """
        if not self.retrieval_windows:
            return []

        qhist = [str(x) for x in history_ids]
        query_recent = qhist[-self.retrieval_recent_k:]

        candidate_win_ids = set()
        for iid in query_recent:
            candidate_win_ids.update(self.item_to_windows.get(iid, []))

        if not candidate_win_ids:
            return []

        # Optional cap to prevent very popular items from creating huge candidate sets.
        # Deterministic truncation keeps cache reproducible.
        if self.max_retrieval_candidates > 0 and len(candidate_win_ids) > self.max_retrieval_candidates:
            candidate_win_ids = set(sorted(candidate_win_ids)[: self.max_retrieval_candidates])

        scored = []

        for wid in candidate_win_ids:
            w = self.retrieval_windows[wid]

            # Conservative leakage guards.
            if w["history"] == qhist:
                continue
            if user_id is not None and str(w.get("user_id", "")) == str(user_id):
                # Exclude same user's windows. This is stricter and safer.
                continue

            sim = self._history_similarity(qhist, w["history"])
            if sim > 0:
                scored.append((sim, w))

        scored.sort(key=lambda x: x[0], reverse=True)

        return scored[: self.retrieval_top_m]

    @staticmethod
    def _levelize(value, low=1, high=3):
        """
        Convert raw count to a discrete text level.
        """
        try:
            value = float(value)
        except Exception:
            value = 0.0

        if value <= 0:
            return "none"
        if value <= low:
            return "low"
        if value <= high:
            return "medium"
        return "high"

    def _build_retrieval_evidence(self, history_ids, candidates, user_id: Optional[str] = None):
        """
        Build candidate-wise non-oracle behavioral evidence.

        Important:
        - Does NOT use target_id.
        - Uses only current history/candidates and training corpus statistics.
        - Uses fast inverted-index retrieval.
        """
        if not self.use_retrieval_evidence:
            return ""

        history_ids = [str(x) for x in history_ids]
        candidates = [str(x) for x in candidates]
        last_item = history_ids[-1] if history_ids else None

        retrieved = self._retrieve_similar_windows(history_ids, user_id=user_id)
        retrieved_next_counter = Counter(w["next_item"] for _, w in retrieved)

        candidate_rows = []

        for cid in candidates:
            title = self.id2title.get(cid, "Unknown Title")

            retrieved_support = retrieved_next_counter.get(cid, 0)

            transition_support = 0
            if last_item is not None:
                transition_support = self.transition_counter[last_item].get(cid, 0)

            popularity = self.pop_counter.get(cid, 0)

            candidate_rows.append(
                {
                    "cid": cid,
                    "title": title,
                    "retrieved_support": retrieved_support,
                    "transition_support": transition_support,
                    "popularity": popularity,
                }
            )

        # Sort only for evidence display. This does not reveal target.
        candidate_rows = sorted(
            candidate_rows,
            key=lambda r: (
                r["retrieved_support"],
                r["transition_support"],
                r["popularity"],
            ),
            reverse=True,
        )

        lines = []
        lines.append("[Retrieved behavioral evidence]")
        lines.append(
            "The following signals are automatically computed from the training "
            "interaction corpus and the visible candidate list. They do not reveal "
            "the ground-truth answer."
        )

        if retrieved:
            lines.append("")
            lines.append("Similar historical trajectories:")
            for rank, (sim, w) in enumerate(retrieved[: min(3, len(retrieved))], 1):
                hist_short = w["history"][-self.retrieval_recent_k:]
                hist_text = " -> ".join(f"[ITEM_{x}]" for x in hist_short)
                next_text = f"[ITEM_{w['next_item']}]"
                lines.append(
                    f"{rank}. recent pattern: {hist_text} -> next {next_text} "
                    f"(similarity={sim:.1f})"
                )
        else:
            lines.append("")
            lines.append("No similar historical trajectory was retrieved.")

        lines.append("")
        lines.append("Candidate-wise behavioral support:")

        for r in candidate_rows:
            lines.append(
                f"[ITEM_{r['cid']}] {r['title']} | "
                f"retrieved_next_support={r['retrieved_support']} "
                f"({self._levelize(r['retrieved_support'])}); "
                f"last_item_transition={r['transition_support']} "
                f"({self._levelize(r['transition_support'])}); "
                f"popularity={r['popularity']} "
                f"({self._levelize(r['popularity'], low=5, high=20)})"
            )

        lines.append(
            "Use these non-oracle behavioral signals as auxiliary evidence when "
            "scoring the already sampled answer. Do not generate a new answer."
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

            # retrieval_evidence = self._build_retrieval_evidence(
            #     history_ids=history_ids,
            #     candidates=candidates,
            #     user_id=user_id,
            # )
            retrieval_evidence = self.ot_retriever.build_evidence(history_ids=history_ids, candidates=candidates, user_id=user_id)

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
                # For SFT:
                # Keep original behavior: train on student prompt.
                # If you want SFT to train with CoT, make another dataset mode.
                messages = [
                    {
                        "role": "user",
                        "content": prompt,
                    },
                    {
                        "role": "assistant",
                        "content": completion,
                    },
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

    Output:
        {
            "prompt": student prompt, no CoT,
            "teacher_prompt": teacher-only prompt, maybe with filtered CoT,
            "has_teacher_cot": bool,
            "reasoning": str,
            "target_id": str,
            "candidates": List[str],
            "retrieval_evidence": str,
        }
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