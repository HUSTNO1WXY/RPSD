# utils/ot_retrieval.py
"""
OT-based similar-user (window) retrieval for RLSD teacher evidence.

Pipeline (per query):
  1. Recall:  coarse top-N windows by decay-weighted mean-embedding cosine
              (chunked matmul; optionally unioned with exact-item inverted index).
  2. Rerank:  unbalanced entropic OT (Sinkhorn) between the query history and
              each recalled window, both viewed as weighted point clouds in
              item-embedding space. Recency enters through the mass weights,
              semantics through the ground cost, interest drift through the
              unbalanced marginal relaxation (rho).
  3. Evidence: same text format as the original _build_retrieval_evidence,
              so rlsd.py consumes it unchanged.

Degradation switches (for the ablation table / "STAN-family as special case"):
  kernel="semantic"  : full OT with embedding ground cost   (main method)
  kernel="identity"  : identical items cost 0, others cost INF
                       -> OT degenerates to decay-weighted exact matching
                          (SKNN/STAN-style; close to the original code)

Evidence-quality controls (keep the label, corrupt only the retrieved trajectory):
  evidence_control="full"      : matched OT trajectories (default)
  evidence_control="random"    : random trajectories from unrelated users
  evidence_control="shuffled"  : matched histories paired with other users' next items

Leakage guards (same policy as the original loader):
  - windows are built from train.tsv only;
  - the sample's own user windows are excluded at query time;
  - identical-history windows are excluded;
  - item embeddings are TITLE-text embeddings (no interaction data involved),
    so the embedding itself cannot leak targets.

No torch dependency at retrieval time. Only numpy (+ pandas for loading).
"""

import os
import json
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# Header that marks the retrieved-trajectory block. The evidence-control trainer
# checks for this substring to confirm the teacher actually consumed trajectories.
TRAJECTORY_HEADER = "Similar historical trajectories"


# ─────────────────────────────────────────────────────────────
# Unbalanced entropic OT (numpy, batched over N cost matrices)
# ─────────────────────────────────────────────────────────────

def sinkhorn_unbalanced_batch(
    a: np.ndarray,            # (n,)   query masses, sum to 1
    b: np.ndarray,            # (m,)   window masses, sum to 1
    C: np.ndarray,            # (N, n, m) batched ground costs
    eps: float = 0.05,        # entropic regularization
    rho: float = 1.0,         # marginal KL relaxation (np.inf -> balanced)
    n_iters: int = 200,
    tol: float = 1e-6,
) -> np.ndarray:
    """
    Batched unbalanced Sinkhorn.

    Solves  min_P  <P, C> + eps*KL(P || a b^T) + rho*KL(P1 || a) + rho*KL(P^T1 || b)
    via scaling iterations with exponent fi = rho / (rho + eps)
    (Chizat et al., 2018). Returns transport cost <P, C> per batch item, shape (N,).

    Sizes here are tiny (n = m = history_len ~ 9), so a plain implementation
    is fine; eps >= ~0.02 keeps K well-conditioned without log-domain tricks.
    """
    N, n, m = C.shape
    K = np.exp(-C / eps)                      # (N, n, m)
    u = np.ones((N, n), dtype=np.float64)
    v = np.ones((N, m), dtype=np.float64)

    fi = 1.0 if np.isinf(rho) else rho / (rho + eps)
    a_ = a[None, :]                           # (1, n)
    b_ = b[None, :]                           # (1, m)

    for _ in range(n_iters):
        Kv = np.einsum("nij,nj->ni", K, v) + 1e-300
        u_new = (a_ / Kv) ** fi
        Ktu = np.einsum("nij,ni->nj", K, u_new) + 1e-300
        v_new = (b_ / Ktu) ** fi

        if np.max(np.abs(u_new - u)) < tol and np.max(np.abs(v_new - v)) < tol:
            u, v = u_new, v_new
            break
        u, v = u_new, v_new

    P = u[:, :, None] * K * v[:, None, :]     # (N, n, m)
    cost = np.einsum("nij,nij->n", P, C)

    # Unbalanced OT may transport less than unit mass; normalize the cost by
    # transported mass so "refusing to transport" is not rewarded per se
    # (the mass shortfall is already penalized inside the objective).
    mass = P.sum(axis=(1, 2)) + 1e-12
    return cost / mass


# ─────────────────────────────────────────────────────────────
# Retriever
# ─────────────────────────────────────────────────────────────

class OTEvidenceRetriever:
    """
    Drop-in replacement for the retrieval part of RecSFTDataset.
    """

    def __init__(
        self,
        tsv_path: str,
        emb_path: str,
        emb_ids_path: str,
        id2title: Optional[Dict[str, str]] = None,
        history_len: int = 9,
        min_interactions: int = 10,
        # retrieval sizes
        top_m: int = 8,
        recall_n: int = 200,
        # temporal mass decay: weight of position p (0 = oldest) ~ exp(-beta*(n-1-p))
        beta: Optional[float] = 0.23, # ~ln2/3: half weight every 3 positions
        # OT parameters
        eps: float = 0.05,
        rho: float = 1.0,
        gamma_pos: float = 0.1,      # weight of |position difference| term in cost
        kernel: str = "semantic",    # "semantic" | "identity"
        identity_big_cost: float = 4.0,
        sim_temperature: float = 0.1,
        select: str = "dpp",         # "topm" | "dpp" (greedy MMR/DPP diversification)
        dpp_lambda: float = 0.05,    # diversity strength for select="dpp"
        use_ot: bool = True,
        gamma: Optional[float] = None,
        evidence_control: str = "full",   # "full" | "random" | "shuffled"
        drop_last_per_user: bool = True,  # leakage: never index each user's final window
        verbose: bool = True,
    ):
        assert kernel in ("semantic", "identity")
        self.history_len = int(history_len)
        self.min_interactions = int(min_interactions)
        self.top_m = int(top_m)
        self.recall_n = int(recall_n)
        self.beta = 0.23 if beta is None else float(beta)
        self.eps = float(eps)
        self.rho = float(rho)
        self.gamma_pos = float(gamma_pos if gamma is None else gamma)
        self.use_ot = bool(use_ot)
        self.kernel = kernel
        self.identity_big_cost = float(identity_big_cost)
        self.sim_temperature = float(sim_temperature)
        assert select in ("topm", "dpp")
        self.select = select
        self.dpp_lambda = float(dpp_lambda)
        self.id2title = id2title or {}
        self.verbose = verbose

        # ---- evidence-quality control ----
        assert evidence_control in ("full", "random", "shuffled")
        self.evidence_control = evidence_control
        self._evid_rng = np.random.default_rng(20240517)

        # ---- load embeddings (title-text embeddings; no interactions inside) ----
        E = np.load(emb_path).astype(np.float64)              # (num_items, d)
        with open(emb_ids_path, "r", encoding="utf-8") as f:
            emb_ids = [str(x) for x in json.load(f)]
        assert len(emb_ids) == E.shape[0], "emb ids / matrix mismatch"
        E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
        self.emb = E
        self.id2row = {iid: r for r, iid in enumerate(emb_ids)}
        self.dim = E.shape[1]

        # ---- fixed decay mass for length-h sequences ----
        h = self.history_len
        w = np.exp(-self.beta * (np.arange(h)[::-1]))         # last position largest
        self.mass = (w / w.sum()).astype(np.float64)          # (h,)
        self.qpos = (np.arange(h) / max(h - 1, 1)).astype(np.float64)

        # ---- build windows + statistics from train corpus ----
        self.windows: List[Dict] = []
        self.transition_counter: Dict[str, Counter] = defaultdict(Counter)
        self.pop_counter: Counter = Counter()
        self._build_windows(tsv_path, drop_last_per_user)

        # ---- coarse recall matrix: decay-weighted mean embedding per window ----
        self._build_recall_matrix()

    # ────────────────────────── index building ──────────────────────────

    def _build_windows(self, tsv_path: str, drop_last_per_user: bool):
        """
        Build fixed-length history -> next-item windows from sequence TSV files.
        """
        df = pd.read_csv(
            tsv_path,
            sep="\t",
            header=None,
            names=["user_id", "item_seq"],
            dtype=str,
        )
        h = self.history_len
        required_len = h + (2 if drop_last_per_user else 1)

        skipped_short = 0

        for _, row in df.iterrows():
            user_id = str(row["user_id"]).strip()
            items = [
                str(x).strip()
                for x in str(row["item_seq"]).split()
                if str(x).strip()
            ]

            if len(items) < required_len:
                skipped_short += 1
                continue

            for iid in items:
                self.pop_counter[iid] += 1

            for aa, bb in zip(items[:-1], items[1:]):
                self.transition_counter[aa][bb] += 1

            # Leakage guard: drop each user's final history -> target window.
            end_max = len(items) - (1 if drop_last_per_user else 0)

            for end in range(h, end_max):
                self.windows.append({
                    "history": items[end - h:end],
                    "next_item": items[end],
                    "user_id": user_id,
                })

        if self.verbose:
            print(
                f"[OTRetriever] windows={len(self.windows)} "
                f"items={len(self.pop_counter)} "
                f"history_len={self.history_len} "
                f"skipped_short_users={skipped_short} "
                f"kernel={self.kernel} use_ot={self.use_ot} "
                f"gamma={self.gamma_pos} beta={self.beta} select={self.select} "
                f"evidence_control={self.evidence_control}"
            )

    def _seq_rows(self, ids: List[str]) -> np.ndarray:
        return np.array(
            [self.id2row.get(str(i), -1) for i in ids], dtype=np.int64
        )

    def _build_recall_matrix(self):
        n = len(self.windows)
        W = np.zeros((n, self.dim), dtype=np.float32)
        for k, w in enumerate(self.windows):
            rows = self._seq_rows(w["history"])
            ok = rows >= 0
            if ok.any():
                vec = (self.mass[ok][:, None] * self.emb[rows[ok]]).sum(axis=0)
                nrm = np.linalg.norm(vec)
                if nrm > 0:
                    W[k] = vec / nrm
        self.recall_matrix = W                                  # (n, d) unit rows

    # ────────────────────────── retrieval ──────────────────────────

    def _query_vec(self, history_ids: List[str]) -> np.ndarray:
        history_ids = [
            str(x) for x in history_ids
        ][-self.history_len:]

        rows = self._seq_rows(history_ids)
        ok = rows >= 0

        if not ok.any():
            return np.zeros(self.dim, dtype=np.float32)

        mass = self.mass[-len(rows):]
        vec = (mass[ok][:, None] * self.emb[rows[ok]]).sum(axis=0)

        nrm = np.linalg.norm(vec)
        return (
            (vec / nrm).astype(np.float32)
            if nrm > 0
            else vec.astype(np.float32)
        )

    def _ot_costs(self, q_ids: List[str], cand_windows: List[Dict]) -> np.ndarray:
        """Batched OT cost between query history and each candidate window."""
        h = self.history_len
        q_rows = self._seq_rows(q_ids)
        N = len(cand_windows)
        C = np.empty((N, h, h), dtype=np.float64)

        pos_pen = self.gamma_pos * np.abs(
            self.qpos[:, None] - self.qpos[None, :]
        )                                                       # (h, h)

        if self.kernel == "semantic":
            Eq = self.emb[np.clip(q_rows, 0, None)]             # (h, d)
            for k, w in enumerate(cand_windows):
                w_rows = self._seq_rows(w["history"])
                Ew = self.emb[np.clip(w_rows, 0, None)]
                cos = Eq @ Ew.T
                bad = (q_rows < 0)[:, None] | (w_rows < 0)[None, :]
                cost = 1.0 - cos
                cost[bad] = 1.0
                C[k] = cost + pos_pen
        else:  # identity kernel: exact-match degradation (SKNN/STAN family)
            q_arr = np.array([str(x) for x in q_ids])
            for k, w in enumerate(cand_windows):
                w_arr = np.array([str(x) for x in w["history"]])
                same = (q_arr[:, None] == w_arr[None, :])
                C[k] = np.where(same, 0.0, self.identity_big_cost) + pos_pen

        return sinkhorn_unbalanced_batch(
            self.mass, self.mass, C, eps=self.eps, rho=self.rho
        )

    def retrieve(
        self,
        history_ids: List[str],
        user_id: Optional[str] = None,
        top_m: Optional[int] = None,
    ) -> List[Tuple[float, Dict]]:
        """Returns [(similarity, window_dict)] sorted desc."""
        if not self.windows:
            return []
        top_m = top_m or self.top_m
        q_ids = [
            str(x) for x in history_ids
        ][-self.history_len:]

        if len(q_ids) < self.history_len:
            return []

        # 1) coarse recall by cosine on decay-weighted mean embeddings
        qv = self._query_vec(q_ids)
        scores = self.recall_matrix @ qv                        # (num_windows,)
        n_take = min(self.recall_n, len(scores))
        cand_idx = np.argpartition(-scores, n_take - 1)[:n_take]

        # leakage guards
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

        # 2) Rerank. For no_ot, retain coarse mean-embedding cosine scores.
        cand_windows = [self.windows[k] for k in keep]
        if self.use_ot:
            costs = self._ot_costs(q_ids, cand_windows)
            sims = np.exp(-costs / self.sim_temperature)
        else:
            sims = scores[np.asarray(keep, dtype=np.int64)].astype(np.float64)

        if self.select == "topm" or len(keep) <= top_m:
            order = np.argsort(-sims)[:top_m]
            return [(float(sims[i]), cand_windows[i]) for i in order]

        # 3) greedy MMR/DPP selection: relevant AND mutually diverse evidence.
        V = self.recall_matrix[np.array(keep)]                  # (N, d)
        sel = [int(np.argmax(sims))]
        while len(sel) < top_m:
            div = (V @ V[sel].T).max(axis=1)                    # sim to selected
            score = sims - self.dpp_lambda * div
            score[sel] = -1e18
            nxt = int(np.argmax(score))
            if score[nxt] <= -1e17:
                break
            sel.append(nxt)
        return [(float(sims[i]), cand_windows[i]) for i in sel]

    # ────────────────────────── evidence-quality controls ──────────────────────────

    def _random_windows(self, user_id, k):
        """Random trajectories from unrelated users, same count as matched."""
        if not self.windows:
            return []
        out, tries, n = [], 0, len(self.windows)
        while len(out) < k and tries < 50 * k:
            tries += 1
            w = self.windows[int(self._evid_rng.integers(n))]
            if user_id is not None and str(w["user_id"]) == str(user_id):
                continue
            out.append((0.0, w))
        return out

    def _controlled_retrieve(self, history_ids, user_id=None):
        """Wrap retrieve() with the evidence-quality control.
        full     -> matched OT trajectories
        random   -> random trajectories from unrelated users
        shuffled -> matched histories with their next items permuted
        """
        if self.evidence_control == "random":
            return self._random_windows(user_id, self.top_m)

        matched = self.retrieve(history_ids, user_id=user_id)
        if self.evidence_control == "full" or not matched:
            return matched

        # shuffled: keep the matched histories, break the history -> next mapping
        nexts = [w["next_item"] for _, w in matched]
        perm = self._evid_rng.permutation(len(nexts))
        out = []
        for i, (sim, w) in enumerate(matched):
            j = int(perm[i])
            if j == i and len(nexts) > 1:
                j = (i + 1) % len(nexts)
            nw = dict(w)
            nw["next_item"] = nexts[j]
            out.append((sim, nw))
        return out

    # ────────────────────────── evidence text ──────────────────────────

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
        """Decay-weighted cosine between each candidate and the recent history."""
        qv = self._query_vec([str(x) for x in history_ids]).astype(np.float64)
        out = {}
        for cid in candidates:
            r = self.id2row.get(str(cid), -1)
            out[str(cid)] = float(self.emb[r] @ qv) if r >= 0 else 0.0
        return out

    def build_evidence(self, history_ids, candidates, user_id=None) -> str:
        """Same text contract as the original _build_retrieval_evidence, so the
        RLSD trainer consumes it unchanged."""
        history_ids = [
            str(x) for x in history_ids
        ][-self.history_len:]
        candidates = [str(x) for x in candidates]
        last_item = history_ids[-1] if history_ids else None

        # evidence-quality control is applied here
        retrieved = self._controlled_retrieve(history_ids, user_id=user_id)
        retrieved_next = Counter(w["next_item"] for _, w in retrieved)
        affinity = self.candidate_semantic_affinity(history_ids, candidates)

        rows = []
        for cid in candidates:
            rows.append({
                "cid": cid,
                "title": self.id2title.get(cid, "Unknown Title"),
                "retrieved_support": retrieved_next.get(cid, 0),
                "transition_support": (
                    self.transition_counter[last_item].get(cid, 0)
                    if last_item is not None else 0
                ),
                "popularity": self.pop_counter.get(cid, 0),
                "affinity": affinity.get(cid, 0.0),
            })

        rows.sort(
            key=lambda r: (r["retrieved_support"], r["affinity"],
                           r["transition_support"], r["popularity"]),
            reverse=True,
        )

        lines = ["[Retrieved behavioral evidence]",
                 "The following signals are automatically computed from the training "
                 "interaction corpus and the visible candidate list. They do not reveal "
                 "the ground-truth answer."]

        if retrieved:
            lines.append("")
            lines.append(f"{TRAJECTORY_HEADER} (optimal-transport retrieval):")
            for rank, (sim, w) in enumerate(retrieved[:3], 1):
                hist_text = " -> ".join(f"[ITEM_{x}]" for x in w["history"][-5:])
                lines.append(
                    f"{rank}. recent pattern: {hist_text} -> next "
                    f"[ITEM_{w['next_item']}] (similarity={sim:.3f})"
                )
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
                f"({self._levelize(r['popularity'], low=5, high=20)})"
            )

        lines.append(
            "Use these non-oracle behavioral signals as auxiliary evidence when "
            "scoring the already sampled answer. Do not generate a new answer."
        )
        return "\n".join(lines)
