#!/usr/bin/env python3
"""RPSD training entry point.

Teacher prompt = student prompt x^S with the user evidence block E_u inserted
before the answer instruction:  x^S (+) E_u.  The ground-truth item is never
given to the teacher. The teacher is the current policy (no grad), so the
token-level credit (rlsd_evidence.py) and the distillation term
(rlsd_evid_pop_kl.py) both condition on x^S (+) E_u.

Usage: see scripts/run_rpsd.sh.  Extra flags: --kl_alpha (0.1), --kl_dir reverse|forward.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rlsd_evid_pop_kl as K  # noqa: E402  (applies the evidence + KL patches)
import rlsd_evidence as E  # noqa: E402

ANCHOR = "Now answer the following question."
_printed = {"n": 0}


def build_nogt_teacher_prompt(self, example):
    base = self._get_teacher_base_prompt(example)
    student = self._prompt_to_text(example.get("prompt", ""))
    if base != student:
        raise RuntimeError("no-GT teacher: teacher_prompt differs from the student prompt")
    if base.count(ANCHOR) != 1:
        raise RuntimeError("no-GT teacher: answer anchor not found exactly once")
    ev = self._maybe_find_retrieval_evidence(example)
    if not ev:
        raise RuntimeError("no-GT teacher: empty evidence")
    block = "[User-history preference evidence]\n" + ev.strip() + "\n\n"
    out = base.replace(ANCHOR, block + ANCHOR)
    if "Correct next item" in out or "Ground-truth" in out:
        raise RuntimeError("no-GT teacher: GT text leaked into the teacher prompt")
    if _printed["n"] < 1 and int(os.environ.get("LOCAL_RANK", "0")) == 0:
        print("[RPSD] example teacher prompt:\n" + out, flush=True)
        _printed["n"] += 1
    return out


E.RLSDTrainer._build_privileged_prompt = build_nogt_teacher_prompt

if __name__ == "__main__":
    if "--evidence_control" not in sys.argv:
        sys.argv += ["--evidence_control", "full"]
    print(f"[RPSD] label-free evidence teacher; kl_alpha={K.KL_ALPHA}, kl_dir={K.KL_DIR}", flush=True)
    E.main()
