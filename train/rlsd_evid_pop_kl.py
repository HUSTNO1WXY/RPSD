#!/usr/bin/env python3
"""Distillation term of RPSD.

  loss = clipped policy-gradient loss with token credit
         + kl_alpha * mean_t KL( pi_theta(.|x^S, o_<t) || sg[pi_theta](.|x^S (+) E_u, o_<t) )

Full-vocabulary KL at every completion position of the student's own samples
(reverse by default, --kl_dir forward for the other direction). The teacher is
the current model (LoRA on, no grad) reading the privileged prompt. The student
logits are taken from the forward pass the policy loss already does, so no second
forward with grad is needed.

Extra flags (stripped before rlsd_evidence parses its own):
  --kl_alpha  (default 0.1)
  --kl_dir    reverse | forward (default reverse)
"""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rlsd_evid_pop  # noqa: E402,F401  (applies the evidence-format patch)
import rlsd_evidence as E  # noqa: E402
from trl.trainer.grpo_trainer import selective_log_softmax, entropy_from_logits  # noqa: E402


def _pop_flag(name, default, cast=float):
    if name in sys.argv:
        i = sys.argv.index(name)
        val = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return val
    return default


KL_ALPHA = _pop_flag("--kl_alpha", 0.1)
KL_DIR = _pop_flag("--kl_dir", "reverse", str)
if KL_DIR not in ("reverse", "forward"):
    raise ValueError("--kl_dir must be reverse or forward")


def token_kl(student_logits, teacher_logits, direction=KL_DIR):
    """Per-position KL over the vocabulary, float32. Shapes (B, T, V) -> (B, T)."""
    ls = F.log_softmax(student_logits.float(), dim=-1)
    lt = F.log_softmax(teacher_logits.float(), dim=-1)
    if direction == "reverse":   # KL(student || teacher)
        return (ls.exp() * (ls - lt)).sum(-1)
    return (lt.exp() * (lt - ls)).sum(-1)  # forward: KL(teacher || student)


_orig_gen = E.RLSDTrainer._generate_and_score_completions
_orig_loss = E.RLSDTrainer._compute_loss


def _gen(self, inputs):
    output = _orig_gen(self, inputs)
    num_rows = output["completion_ids"].size(0)
    device = output["completion_ids"].device
    teacher_prompts = self._repeat_teacher_prompts_to_match_outputs(inputs, num_rows)
    tok = self.processing_class
    old_pad, old_trunc = getattr(tok, "padding_side", "left"), getattr(tok, "truncation_side", "left")
    tok.padding_side, tok.truncation_side = "left", "left"
    kw = dict(return_tensors="pt", padding=True, add_special_tokens=True)
    mpl = getattr(self.args, "max_prompt_length", None)
    if mpl is not None:
        kw.update(truncation=True, max_length=int(mpl) + int(self.rlsd_teacher_extra_tokens))
    enc = tok(teacher_prompts, **kw)
    tok.padding_side, tok.truncation_side = old_pad, old_trunc
    output["kl_teacher_ids"] = enc["input_ids"].to(device)
    output["kl_teacher_mask"] = enc["attention_mask"].to(device)
    return output


def _student_logps_keep_logits(self, model, input_ids, attention_mask, logits_to_keep,
                               batch_size=None, compute_entropy=False, **_):
    """Same computation as TRL's _get_per_token_logps_and_entropies (text only, one chunk),
    but keeps the completion logits (with grad) for the KL term."""
    out = model(input_ids=input_ids, attention_mask=attention_mask,
                logits_to_keep=logits_to_keep + 1, use_cache=False)
    logits = out.logits[:, :-1, :][:, -logits_to_keep:, :] / self.temperature
    logps = selective_log_softmax(logits, input_ids[:, -logits_to_keep:])
    ent = None
    if compute_entropy:
        with torch.no_grad():
            ent = entropy_from_logits(logits)
    self._kl_student_logits = logits
    return logps, ent


def _loss(self, model, inputs):
    if KL_ALPHA == 0.0 or "kl_teacher_ids" not in inputs:
        return _orig_loss(self, model, inputs)

    orig_fn = self._get_per_token_logps_and_entropies
    self._get_per_token_logps_and_entropies = (
        lambda *a, **k: _student_logps_keep_logits(self, *a, **k))
    try:
        loss = _orig_loss(self, model, inputs)
    finally:
        self._get_per_token_logps_and_entropies = orig_fn
    s_logits = self._kl_student_logits
    self._kl_student_logits = None

    completion_ids = inputs["completion_ids"]
    completion_mask = inputs["completion_mask"]
    T = completion_ids.size(1)
    t_ids = torch.cat([inputs["kl_teacher_ids"], completion_ids], dim=1)
    t_mask = torch.cat([inputs["kl_teacher_mask"], completion_mask], dim=1)
    with torch.no_grad():
        t_logits = model(input_ids=t_ids, attention_mask=t_mask,
                         logits_to_keep=T + 1, use_cache=False).logits
        t_logits = t_logits[:, :-1, :][:, -T:, :] / self.temperature

    mask = completion_mask.float()
    kl = token_kl(s_logits, t_logits)
    kl_loss = ((kl * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()
    if hasattr(self, "current_gradient_accumulation_steps"):
        kl_loss = kl_loss / self.current_gradient_accumulation_steps
    loss = loss + KL_ALPHA * kl_loss

    mode = "train" if self.model.training else "eval"
    with torch.no_grad():
        valid = mask.sum().clamp(min=1.0)
        self._metrics[mode]["kl_distill/token_mean"].append(
            self.accelerator.gather((kl * mask).sum() / valid).nanmean().item())
        self._metrics[mode]["kl_distill/token_max"].append(
            self.accelerator.gather((kl * mask).max()).max().item())
        agree = (s_logits.argmax(-1) == t_logits.argmax(-1)).float()
        self._metrics[mode]["kl_distill/argmax_agree"].append(
            self.accelerator.gather((agree * mask).sum() / valid).nanmean().item())
    return loss


E.RLSDTrainer._generate_and_score_completions = _gen
E.RLSDTrainer._compute_loss = _loss

if __name__ == "__main__":
    if "--evidence_control" not in sys.argv:
        sys.argv += ["--evidence_control", "full"]
    print(f"[KL-DISTILL] kl_alpha={KL_ALPHA}, kl_dir={KL_DIR}", flush=True)
    E.main()
