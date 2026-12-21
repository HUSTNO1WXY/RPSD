"""
OT-based similar-trajectory retrieval and the per-candidate evidence block E_u.

Per query (the user's recent history):
  1. Recall:  top-N training windows by cosine between decay-weighted mean item embeddings.
  2. Rerank:  unbalanced entropic OT (Sinkhorn) between the query history and each
              recalled window, both seen as weighted point clouds in item-embedding
              space. Recency enters through the masses, semantics and position through
              the ground cost, interest drift through the unbalanced marginals (rho).
  3. Select:  greedy MMR/DPP selection of top-M relevant and mutually diverse windows.
  4. Evidence: text block with the retrieved trajectories and, for every candidate,
              retrieved_next_support / semantic_affinity / last_item_transition / popularity.

Leakage guards: windows come from train.tsv only, each user's final window is not
indexed, the query user's own windows and identical histories are excluded, and item
embeddings are title-text embeddings (no interaction data).
"""

import json
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

TRAJECTORY_HEADER = "Similar historical trajectories"


def sinkhorn_unbalanced_batch(a, b, C, eps=0.05, rho=1.0, n_iters=200, tol=1e-6):
    """Batched unbalanced Sinkhorn (Chizat et al., 2018).

    min_P <P, C> + eps*KL(P || a b^T) + rho*KL(P1 || a) + rho*KL(P^T1 || b).
    a: (n,), b: (m,), C: (N, n, m). Returns the transport cost per item, normalised
    by the transported mass, shape (N,).
    """
    N, n, m = C.shape
    K = np.exp(-C / eps)
    u = np.ones((N, n), dtype=np.float64)
    v = np.ones((N, m), dtype=np.float64)
    fi = 1.0 if np.isinf(rho) else rho / (rho + eps)
    a_, b_ = a[None, :], b[None, :]

    for _ in range(n_iters):
        Kv = np.einsum("nij,nj->ni", K, v) + 1e-300
        u_new = (a_ / Kv) ** fi
        Ktu = np.einsum("nij,ni->nj", K, u_new) + 1e-300
        v_new = (b_ / Ktu) ** fi
        if np.max(np.abs(u_new - u)) < tol and np.max(np.abs(v_new - v)) < tol:
            u, v = u_new, v_new
            break
        u, v = u_new, v_new

    P = u[:, :, None] * K * v[:, None, :]
    cost = np.einsum("nij,nij->n", P, C)
    mass = P.sum(axis=(1, 2)) + 1e-12
    return cost / mass


class OTEvidenceRetriever:
    def __init__(
        self,
        tsv_path: str,
        emb_path: str,
        emb_ids_path: str,
        id2title: Optional[Dict[str, str]] = None,
        history_len: int = 9,
        min_interactions: int = 10,
        top_m: int = 8,
        recall_n: int = 200,
        beta: float = 0.23,          # temporal mass decay, ~ln2/3: half weight every 3 positions
        eps: float = 0.05,           # entropic regularisation
        rho: float = 1.0,            # marginal relaxation
        gamma_pos: float = 0.1,      # weight of the |position difference| cost
        sim_temperature: float = 0.1,
        dpp_lambda: float = 0.05,    # diversity strength of the MMR/DPP selection
        verbose: bool = True,
    ):
        self.history_len = int(history_len)
        self.min_interactions = int(min_interactions)
        self.top_m = int(top_m)
        self.recall_n = int(recall_n)
        self.beta = float(beta)
        self.eps = float(eps)
        self.rho = float(rho)
        self.gamma_pos = float(gamma_pos)
        self.sim_temperature = float(sim_temperature)
        self.dpp_lambda = float(dpp_lambda)
        self.id2title = id2title or {}
        self.verbose = verbose

        E = np.load(emb_path).astype(np.float64)
        with open(emb_ids_path, "r", encoding="utf-8") as f:
            emb_ids = [str(x) for x in json.load(f)]
        assert len(emb_ids) == E.shape[0], "emb ids / matrix mismatch"
        E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
        self.emb = E
        self.id2row = {iid: r for r, iid in enumerate(emb_ids)}
        self.dim = E.shape[1]

        h = self.history_len
        w = np.exp(-self.beta * (np.arange(h)[::-1]))          # last position largest
        self.mass = (w / w.sum()).astype(np.float64)
        self.qpos = (np.arange(h) / max(h - 1, 1)).astype(np.float64)

        self.windows: List[Dict] = []
        self.transition_counter: Dict[str, Counter] = defaultdict(Counter)
        self.pop_counter: Counter = Counter()
        self._build_windows(tsv_path)
        self._build_recall_matrix()

    # ── index ──

    def _build_windows(self, tsv_path: str):
        df = pd.read_csv(tsv_path, sep="\t", header=None, names=["user_id", "item_seq"], dtype=str)
        h = self.history_len
        required_len = h + 2
        skipped_short = 0

        for _, row in df.iterrows():
            user_id = str(row["user_id"]).strip()
            items = [str(x).strip() for x in str(row["item_seq"]).split() if str(x).strip()]
            if len(items) < required_len:
                skipped_short += 1
                continue
            for iid in items:
                self.pop_counter[iid] += 1
            for aa, bb in zip(items[:-1], items[1:]):
                self.transition_counter[aa][bb] += 1
            # never index each user's final history -> target window
            for end in range(h, len(items) - 1):
                self.windows.append({
                    "history": items[end - h:end],
                    "next_item": items[end],
                    "user_id": user_id,
                })

        if self.verbose:
            print(f"[OTRetriever] windows={len(self.windows)} items={len(self.pop_counter)} "
                  f"history_len={self.history_len} skipped_short_users={skipped_short}")

    def _seq_rows(self, ids: List[str]) -> np.ndarray:
        return np.array([self.id2row.get(str(i), -1) for i in ids], dtype=np.int64)

    def _build_recall_matrix(self):
        W = np.zeros((len(self.windows), self.dim), dtype=np.float32)
        for k, w in enumerate(self.windows):
            rows = self._seq_rows(w["history"])
            ok = rows >= 0
            if ok.any():
                vec = (self.mass[ok][:, None] * self.emb[rows[ok]]).sum(axis=0)
                nrm = np.linalg.norm(vec)
                if nrm > 0:
                    W[k] = vec / nrm
        self.recall_matrix = W

    # ── retrieval ──

    def _query_vec(self, history_ids: List[str]) -> np.ndarray:
        history_ids = [str(x) for x in history_ids][-self.history_len:]
        rows = self._seq_rows(history_ids)
        ok = rows >= 0
        if not ok.any():
            return np.zeros(self.dim, dtype=np.float32)
        mass = self.mass[-len(rows):]
        vec = (mass[ok][:, None] * self.emb[rows[ok]]).sum(axis=0)
        nrm = np.linalg.norm(vec)
        return (vec / nrm).astype(np.float32) if nrm > 0 else vec.astype(np.float32)

    def _ot_costs(self, q_ids: List[str], cand_windows: List[Dict]) -> np.ndarray:
        h = self.history_len
        q_rows = self._seq_rows(q_ids)
        C = np.empty((len(cand_windows), h, h), dtype=np.float64)
        pos_pen = self.gamma_pos * np.abs(self.qpos[:, None] - self.qpos[None, :])
        Eq = self.emb[np.clip(q_rows, 0, None)]
        for k, w in enumerate(cand_windows):
            w_rows = self._seq_rows(w["history"])
            Ew = self.emb[np.clip(w_rows, 0, None)]
            cost = 1.0 - Eq @ Ew.T
            cost[(q_rows < 0)[:, None] | (w_rows < 0)[None, :]] = 1.0
            C[k] = cost + pos_pen
        return sinkhorn_unbalanced_batch(self.mass, self.mass, C, eps=self.eps, rho=self.rho)

    def retrieve(self, history_ids: List[str], user_id: Optional[str] = None,
                 top_m: Optional[int] = None) -> List[Tuple[float, Dict]]:
        """Returns [(similarity, window)] for the selected windows."""
        if not self.windows:
            return []
        top_m = top_m or self.top_m
        q_ids = [str(x) for x in history_ids][-self.history_len:]
        if len(q_ids) < self.history_len:
            return []

        # 1) coarse recall
        scores = self.recall_matrix @ self._query_vec(q_ids)
        n_take = min(self.recall_n, len(scores))
        cand_idx = np.argpartition(-scores, n_take - 1)[:n_take]
        keep = []
        for k in cand_idx:
            w = self.windows[int(k)]
            if user_id is not None and str(w["user_id"]) == str(user_id):
                continue
            if w["history"] == q_ids:
                continue
            keep.append(int(k))
        if not keep:
            return []

        # 2) OT rerank
        cand_windows = [self.windows[k] for k in keep]
        sims = np.exp(-self._ot_costs(q_ids, cand_windows) / self.sim_temperature)
        if len(keep) <= top_m:
            order = np.argsort(-sims)[:top_m]
            return [(float(sims[i]), cand_windows[i]) for i in order]

        # 3) greedy MMR/DPP selection
        V = self.recall_matrix[np.array(keep)]
        sel = [int(np.argmax(sims))]
        while len(sel) < top_m:
            div = (V @ V[sel].T).max(axis=1)
            score = sims - self.dpp_lambda * div
            score[sel] = -1e18
            nxt = int(np.argmax(score))
            if score[nxt] <= -1e17:
                break
            sel.append(nxt)
        return [(float(sims[i]), cand_windows[i]) for i in sel]

    # ── evidence text ──

    @staticmethod
    def _levelize(value, low=1, high=3):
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

    def candidate_semantic_affinity(self, history_ids, candidates) -> Dict[str, float]:
        qv = self._query_vec([str(x) for x in history_ids]).astype(np.float64)
        out = {}
        for cid in candidates:
            r = self.id2row.get(str(cid), -1)
            out[str(cid)] = float(self.emb[r] @ qv) if r >= 0 else 0.0
        return out

    def build_evidence(self, history_ids, candidates, user_id=None) -> str:
        history_ids = [str(x) for x in history_ids][-self.history_len:]
        candidates = [str(x) for x in candidates]
        last_item = history_ids[-1] if history_ids else None

        retrieved = self.retrieve(history_ids, user_id=user_id)
        retrieved_next = Counter(w["next_item"] for _, w in retrieved)
        affinity = self.candidate_semantic_affinity(history_ids, candidates)

        rows = []
        for cid in candidates:
            rows.append({
                "cid": cid,
                "title": self.id2title.get(cid, "Unknown Title"),
                "retrieved_support": retrieved_next.get(cid, 0),
                "transition_support": (self.transition_counter[last_item].get(cid, 0)
                                       if last_item is not None else 0),
                "popularity": self.pop_counter.get(cid, 0),
                "affinity": affinity.get(cid, 0.0),
            })
        rows.sort(key=lambda r: (r["retrieved_support"], r["affinity"],
                                 r["transition_support"], r["popularity"]), reverse=True)

        lines = ["[Retrieved behavioral evidence]",
                 "The following signals are automatically computed from the training "
                 "interaction corpus and the visible candidate list. They do not reveal "
                 "the ground-truth answer."]
        if retrieved:
            lines.append("")
            lines.append(f"{TRAJECTORY_HEADER} (optimal-transport retrieval):")
            for rank, (sim, w) in enumerate(retrieved[:3], 1):
                hist_text = " -> ".join(f"[ITEM_{x}]" for x in w["history"][-5:])
                lines.append(f"{rank}. recent pattern: {hist_text} -> next "
                             f"[ITEM_{w['next_item']}] (similarity={sim:.3f})")
        else:
            lines.append("")
            lines.append("No similar historical trajectory was retrieved.")

        lines.append("")
        lines.append("Candidate-wise behavioral support:")
        for r in rows:
            lines.append(
                f"[ITEM_{r['cid']}] {r['title']} | "
                f"retrieved_next_support={r['retrieved_support']} "
                f"({self._levelize(r['retrieved_support'])}); "
                f"semantic_affinity={r['affinity']:.2f}; "
                f"last_item_transition={r['transition_support']} "
                f"({self._levelize(r['transition_support'])}); "
                f"popularity={r['popularity']} "
                f"({self._levelize(r['popularity'], low=5, high=20)})")
        lines.append("Use these non-oracle behavioral signals as auxiliary evidence when "
                     "scoring the already sampled answer. Do not generate a new answer.")
        return "\n".join(lines)
