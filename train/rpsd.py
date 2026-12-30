#!/usr/bin/env python
"""RPSD training. Usage: see scripts/run_rpsd.sh."""

import os
import re
import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOTrainer, GRPOConfig
from trl.trainer.grpo_trainer import selective_log_softmax, entropy_from_logits

from utils.data_loader import RecGRPODataset
from utils.ot_retrieval import TRAJECTORY_HEADER

ANSWER_ANCHOR = "Now answer the following question."


# ═══════════════════════════ config ═══════════════════════════

@dataclass
class RPSDConfig(GRPOConfig):
    rlsd_lambda_init: float = field(default=0.2)
    rlsd_epsilon_w: float = field(default=0.05)
    rlsd_teacher_extra_tokens: int = field(default=1024)
    rlsd_center_delta: bool = field(default=True)
    rlsd_delta_clip: float = field(default=5.0)
    credit_label: bool = field(default=True)
    kl_alpha: float = field(default=0.1)
    kl_dir: str = field(default="reverse")


# ═══════════════════════════ reward ═══════════════════════════

ITEM_PATTERN = re.compile(r"^\[ITEM_(\d+)\]\s+(.+)$")


def _strip_to_final_answer(text: str) -> str:
    text = str(text).strip()
    if "<think>" in text:
        text = text.split("<think>")[0].strip()
    elif "</think>" in text:
        text = text.split("</think>")[-1].strip()
    return text


def rec_reward_func(completions, target_id, **kwargs):
    rewards = []
    for comp, tid in zip(completions, target_id):
        m = ITEM_PATTERN.match(_strip_to_final_answer(comp))
        if not m:
            rewards.append(-1.0)
            continue
        rewards.append(1.0 if str(m.group(1)) == str(tid) else 0.0)
    return rewards


# ═══════════════════════════ distillation ═══════════════════════════

def token_kl(student_logits, teacher_logits, direction="reverse"):
    """Per-position KL over the vocabulary in float32. (B, T, V) -> (B, T)."""
    ls = F.log_softmax(student_logits.float(), dim=-1)
    lt = F.log_softmax(teacher_logits.float(), dim=-1)
    if direction == "reverse":                       # KL(student || teacher)
        return (ls.exp() * (ls - lt)).sum(-1)
    return (lt.exp() * (lt - ls)).sum(-1)            # KL(teacher || student)


# ═══════════════════════════ trainer ═══════════════════════════

class RPSDTrainer(GRPOTrainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        a = self.args
        self.rlsd_lambda = float(a.rlsd_lambda_init)
        self.rlsd_epsilon_w = a.rlsd_epsilon_w
        self.rlsd_teacher_extra_tokens = a.rlsd_teacher_extra_tokens
        self.rlsd_center_delta = a.rlsd_center_delta
        self.rlsd_delta_clip = a.rlsd_delta_clip
        self.credit_label = a.credit_label
        self.kl_alpha = float(a.kl_alpha)
        self.kl_dir = a.kl_dir
        self._printed_teacher = set()

    # ── teacher prompts ──
    # credit teacher (multiplicative modulation): x^S (+) E_u (+) label
    # distillation teacher (KL term):             x^S (+) E_u, no label

    def _build_teacher_prompt(self, example: Dict[str, Any], with_label: bool) -> str:
        student = str(example["prompt"])
        if student.count(ANSWER_ANCHOR) != 1:
            raise RuntimeError("teacher prompt: answer anchor not found exactly once")
        ev = str(example.get("retrieval_evidence") or "").strip()
        if not ev:
            raise RuntimeError("teacher prompt: empty evidence")
        if TRAJECTORY_HEADER not in ev:
            raise RuntimeError("teacher prompt: OT trajectory block missing")
        block = "[User-history preference evidence]\n" + ev + "\n\n"
        if with_label:
            tid = str(example["target_id"])
            m = re.search(rf"^\[ITEM_{re.escape(tid)}\][^\n]*", student, flags=re.M)
            if m is None:
                raise RuntimeError("teacher prompt: target is not among the candidates")
            block += "[Ground-truth next-item evidence]\nCorrect next item: " + m.group(0).strip() + "\n\n"
        out = student.replace(ANSWER_ANCHOR, block + ANSWER_ANCHOR)
        if with_label not in self._printed_teacher and self.accelerator.is_main_process:
            name = "with label" if with_label else "no label"
            print(f"[RPSD] example teacher prompt ({name}):\n" + out, flush=True)
            self._printed_teacher.add(with_label)
        return out

    def _teacher_prompts(self, inputs, num_rows, with_label):
        repeat = max(num_rows // len(inputs), 1)
        examples = [ex for ex in inputs for _ in range(repeat)]
        if len(examples) < num_rows:
            examples.extend([examples[-1]] * (num_rows - len(examples)))
        return [self._build_teacher_prompt(ex, with_label) for ex in examples[:num_rows]]

    def _encode_teacher(self, inputs, num_rows, with_label, device):
        tok = self.processing_class
        old_pad, old_trunc = tok.padding_side, tok.truncation_side
        tok.padding_side, tok.truncation_side = "left", "left"
        kw = dict(return_tensors="pt", padding=True, add_special_tokens=True)
        mpl = getattr(self.args, "max_prompt_length", None)
        if mpl is not None:
            kw.update(truncation=True, max_length=int(mpl) + int(self.rlsd_teacher_extra_tokens))
        enc = tok(self._teacher_prompts(inputs, num_rows, with_label), **kw)
        tok.padding_side, tok.truncation_side = old_pad, old_trunc
        return enc["input_ids"].to(device), enc["attention_mask"].to(device)

    # ── rollout: add teacher inputs and teacher log-probs ──

    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        completion_ids = output["completion_ids"]
        completion_mask = output["completion_mask"]
        num_rows, T = completion_ids.shape
        device = completion_ids.device

        t_ids, t_mask = self._encode_teacher(inputs, num_rows, self.credit_label, device)

        mode = "train" if self.model.training else "eval"
        bs = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size
        with torch.no_grad():
            output["teacher_per_token_logps"], _ = self._get_per_token_logps_and_entropies(
                self.model, torch.cat([t_ids, completion_ids], 1),
                torch.cat([t_mask, completion_mask], 1), T, batch_size=bs)
        if self.kl_alpha != 0.0:
            if self.credit_label:
                t_ids, t_mask = self._encode_teacher(inputs, num_rows, False, device)
            output["kl_teacher_ids"] = t_ids
            output["kl_teacher_mask"] = t_mask
        return output

    def _student_logps_keep_logits(self, model, input_ids, attention_mask, logits_to_keep):
        out = model(input_ids=input_ids, attention_mask=attention_mask,
                    logits_to_keep=logits_to_keep + 1, use_cache=False)
        logits = out.logits[:, :-1, :][:, -logits_to_keep:, :] / self.temperature
        logps = selective_log_softmax(logits, input_ids[:, -logits_to_keep:])
        with torch.no_grad():
            ent = entropy_from_logits(logits)
        return logps, ent, logits

    # ── loss ──

    def _compute_loss(self, model, inputs):
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"]
        input_ids = torch.cat([inputs["prompt_ids"], completion_ids], dim=1)
        attention_mask = torch.cat([inputs["prompt_mask"], completion_mask], dim=1)
        T = completion_ids.size(1)

        use_kl = self.kl_alpha != 0.0
        if use_kl:
            per_token_logps, entropies, s_logits = self._student_logps_keep_logits(
                model, input_ids, attention_mask, T)
        else:
            per_token_logps, entropies = self._get_per_token_logps_and_entropies(
                model, input_ids, attention_mask, T, compute_entropy=True)

        advantages = inputs["advantages"]
        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(1)
        old = inputs.get("old_per_token_logps")
        if old is None:
            old = per_token_logps.detach()
        coef_1 = torch.exp(per_token_logps - old)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        mode = "train" if self.model.training else "eval"
        mask = completion_mask
        valid = mask.sum().clamp(min=1.0)
        lam = self.rlsd_lambda

        # token-level credit
        delta_t = inputs["teacher_per_token_logps"] - per_token_logps.detach()
        if self.rlsd_center_delta:
            mf = mask.float()
            delta_t = delta_t - (delta_t * mf).sum(-1, keepdim=True) / mf.sum(-1, keepdim=True).clamp(min=1.0)
        if self.rlsd_delta_clip is not None and self.rlsd_delta_clip > 0:
            delta_t = torch.clamp(delta_t, -self.rlsd_delta_clip, self.rlsd_delta_clip)
        w_t = torch.clamp(torch.exp(torch.sign(advantages) * delta_t),
                          1.0 - self.rlsd_epsilon_w, 1.0 + self.rlsd_epsilon_w)
        weight = (1.0 - lam) + lam * w_t
        token_advantages = advantages * weight.detach()
        self._metrics[mode]["rlsd/lambda"].append(lam)
        self._metrics[mode]["rlsd/w_t_mean"].append(
            self.accelerator.gather((w_t * mask).sum() / valid).nanmean().item())
        self._metrics[mode]["rlsd/delta_t_mean"].append(
            self.accelerator.gather((delta_t * mask).sum() / valid).nanmean().item())
        self._metrics[mode]["rlsd/weight_mean"].append(
            self.accelerator.gather((weight * mask).sum() / valid).nanmean().item())

        # clipped policy gradient + KL to the reference model
        per_token_loss = -torch.min(coef_1 * token_advantages, coef_2 * token_advantages)
        if self.beta != 0.0 and "ref_per_token_logps" in inputs:
            ref = inputs["ref_per_token_logps"]
            per_token_kl = torch.exp(ref - per_token_logps) - (ref - per_token_logps) - 1
            per_token_loss = per_token_loss + self.beta * per_token_kl
            self._metrics[mode]["kl"].append(self.accelerator.gather(
                (per_token_kl * mask).sum() / valid).nanmean().item())

        loss = ((per_token_loss * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()
        if hasattr(self, "current_gradient_accumulation_steps"):
            loss = loss / self.current_gradient_accumulation_steps

        self._metrics[mode]["entropy"].append(
            self.accelerator.gather((entropies * mask).sum() / valid).nanmean().item())
        clipped = (((coef_1 < 1 - self.epsilon_low) & (token_advantages < 0))
                   | ((coef_1 > 1 + self.epsilon_high) & (token_advantages > 0)))
        self._metrics[mode]["clip_ratio/region_mean"].append(
            self.accelerator.gather((clipped.float() * mask).sum() / valid).nanmean().item())

        # distillation to the evidence-conditioned teacher (never sees the label)
        if use_kl:
            t_ids = torch.cat([inputs["kl_teacher_ids"], completion_ids], 1)
            t_mask = torch.cat([inputs["kl_teacher_mask"], completion_mask], 1)
            with torch.no_grad():
                t_logits = model(input_ids=t_ids, attention_mask=t_mask,
                                 logits_to_keep=T + 1, use_cache=False).logits
                t_logits = t_logits[:, :-1, :][:, -T:, :] / self.temperature
            mf = mask.float()
            kl = token_kl(s_logits, t_logits, self.kl_dir)
            kl_loss = ((kl * mf).sum(-1) / mf.sum(-1).clamp(min=1.0)).mean()
            if hasattr(self, "current_gradient_accumulation_steps"):
                kl_loss = kl_loss / self.current_gradient_accumulation_steps
            loss = loss + self.kl_alpha * kl_loss
            with torch.no_grad():
                v = mf.sum().clamp(min=1.0)
                self._metrics[mode]["kl_distill/token_mean"].append(
                    self.accelerator.gather((kl * mf).sum() / v).nanmean().item())
                self._metrics[mode]["kl_distill/token_max"].append(
                    self.accelerator.gather((kl * mf).max()).max().item())
                agree = (s_logits.argmax(-1) == t_logits.argmax(-1)).float()
                self._metrics[mode]["kl_distill/argmax_agree"].append(
                    self.accelerator.gather((agree * mf).sum() / v).nanmean().item())
        return loss


# ═══════════════════════════ main ═══════════════════════════

def parse_args():
    p = argparse.ArgumentParser("RPSD training")
    p.add_argument("--root", type=str, required=True, help="absolute path of this repository")
    p.add_argument("--dataset", type=str, default="netflix")
    p.add_argument("--min_inter", type=int, default=5)
    p.add_argument("--num_neg", type=int, default=9)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sft_tag", type=str, default="Qwen3-4B-COT-SFT")
    p.add_argument("--tag", type=str, default="rpsd")

    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--lr", type=float, default=8e-6)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--logging_steps", type=int, default=20)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--beta", type=float, default=0.1)

    p.add_argument("--rlsd_lambda_init", type=float, default=0.2)
    p.add_argument("--rlsd_epsilon_w", type=float, default=0.05)
    p.add_argument("--rlsd_teacher_extra_tokens", type=int, default=1024)
    p.add_argument("--rlsd_delta_clip", type=float, default=5.0)
    p.add_argument("--credit_label", action=argparse.BooleanOptionalAction, default=True,
                   help="show the label to the credit teacher; the distillation teacher never sees it")
    p.add_argument("--kl_alpha", type=float, default=0.1)
    p.add_argument("--kl_dir", choices=["reverse", "forward"], default="reverse")
    return p.parse_args()


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if (world_size * args.batch * args.accum) % args.num_generations != 0:
        raise ValueError("world_size * batch * accum must be divisible by num_generations")

    base_model = f"{args.root}/checkpoints/{args.dataset}/{args.sft_tag}"
    output_dir = f"{args.root}/checkpoints/{args.dataset}/{args.tag}"
    if Path(output_dir).exists():
        raise FileExistsError(f"Output already exists: {output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True)
    model.config.use_cache = False
    model.train()

    train_ds = RecGRPODataset(root_path=args.root, dataset_name=args.dataset, split="train",
                              num_neg=args.num_neg, min_interactions=args.min_inter, seed=args.seed)
    rows = [train_ds[i] for i in range(len(train_ds))]
    for r in rows:
        if "[Retrieved behavioral evidence]" in r["prompt"] or TRAJECTORY_HEADER in r["prompt"]:
            raise RuntimeError("Found evidence in a student prompt.")

    config = RPSDConfig(
        output_dir=output_dir,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        bf16=True,
        remove_unused_columns=False,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        beta=args.beta,
        ddp_find_unused_parameters=False,
        rlsd_lambda_init=args.rlsd_lambda_init,
        rlsd_epsilon_w=args.rlsd_epsilon_w,
        rlsd_teacher_extra_tokens=args.rlsd_teacher_extra_tokens,
        rlsd_delta_clip=args.rlsd_delta_clip,
        credit_label=args.credit_label,
        kl_alpha=args.kl_alpha,
        kl_dir=args.kl_dir,
        seed=args.seed,
    )
    lora_config = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
                             task_type="CAUSAL_LM", target_modules="all-linear")

    trainer = RPSDTrainer(model=model, args=config, train_dataset=Dataset.from_list(rows),
                          reward_funcs=rec_reward_func, processing_class=tokenizer,
                          peft_config=lora_config)
    trainer.train()
    trainer.save_model(output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output_dir)
    print(f"[DONE] saved to {output_dir}")


if __name__ == "__main__":
    main()
