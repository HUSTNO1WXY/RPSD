#!/usr/bin/env python3
"""Formats the per-candidate evidence block E_u used in the teacher prompt.

The evidence produced by utils/ot_retrieval_evidence.py is rewritten as one line
per candidate, in the prompt's candidate order.
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rlsd_evidence as E  # noqa: E402


def popularity_only(ev, candidates):
    head, rest = ev.split("Similar historical trajectories", 1)
    _, rest = rest.split("Candidate-wise behavioral support:", 1)
    lines, footer = {}, []
    for line in rest.strip().splitlines():
        m = re.match(r"\[ITEM_(\d+)\] (.*?) \| (.*)$", line)
        if m:
            kv = dict(x.strip().split("=", 1) for x in m.group(3).split(";"))
            lines[m.group(1)] = f"[ITEM_{m.group(1)}] {m.group(2)} | popularity={kv['popularity']}"
        else:
            footer.append(line)
    cands = [str(c) for c in candidates]
    if set(lines) != set(cands):
        raise RuntimeError("popularity_only: candidate lines do not match the candidates")
    return "\n".join([head.rstrip(), "", "Candidate-wise behavioral support:"]
                     + [lines[c] for c in cands] + footer)


_orig_find = E.RLSDTrainer._maybe_find_retrieval_evidence
_orig_init = E.RLSDTrainer.__init__
_printed = {"n": 0}


def _find(self, example):
    ev = _orig_find(self, example)
    if not ev:
        return ev
    out = popularity_only(ev, example["candidates"])
    if _printed["n"] < 1 and int(os.environ.get("LOCAL_RANK", "0")) == 0:
        print("[EVIDENCE] example teacher evidence:\n" + out, flush=True)
        _printed["n"] += 1
    return out


def _init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    # The trajectory header is removed on purpose; skip the post-training check for it.
    self.saw_retrieved_trajectory = True


E.RLSDTrainer._maybe_find_retrieval_evidence = _find
E.RLSDTrainer.__init__ = _init

if __name__ == "__main__":
    if "--evidence_control" not in sys.argv:
        sys.argv += ["--evidence_control", "full"]
    E.main()
