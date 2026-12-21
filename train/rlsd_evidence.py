#!/usr/bin/env python
"""train/rlsd_evidence.py

GRPO trainer with RPSD token-level credit assignment.

A stop-gradient copy of the current policy reads the privileged prompt; the
per-token log-ratio between teacher and student, centered and clipped, gives a
weight w_{i,t} that rescales the sequence advantage:
    A~_{i,t} = A_i * ((1 - lambda) + lambda * w_{i,t}).

--evidence_control selects how the retrieved evidence is built
(full / random / shuffled / none); "full" is the default setting.

Chain:
  train/rlsd_evidence.py
    -> utils.data_loader_evidence.RecGRPODataset   (--loader_module)
      -> utils.ot_retrieval_evidence.OTEvidenceRetriever
"""

import os
import json
import hashlib
import importlib
import re
import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOTrainer, GRPOConfig

from utils.ot_retrieval_evidence import TRAJECTORY_HEADER

EVIDENCE_CONTROLS = ("full", "random", "shuffled", "none")


# ═══════════════════════════════════════════════════════════
# 1. RLSD Configuration
# ═══════════════════════════════════════════════════════════

@dataclass
class RLSDConfig(GRPOConfig):
    rlsd_lambda_init: float = field(default=0.2)
    rlsd_epsilon_w: float = field(default=0.05)
    rlsd_use_privileged_teacher: bool = field(default=True)
    rlsd_teacher_extra_tokens: int = field(default=1024)
    rlsd_center_delta: bool = field(default=True)
    rlsd_delta_clip: float = field(default=5.0)


# ═══════════════════════════════════════════════════════════
# 2. Reward Function
# ═══════════════════════════════════════════════════════════

ITEM_PATTERN = re.compile(r"^\[ITEM_(\d+)\]\s+(.+)$")


def _strip_to_final_answer(text: str) -> str:
    text = str(text).strip()
    if "<think>" in text:
        text = text.split("<think>")[0].strip()
    elif "</think>" in text:
        text = text.split("</think>")[-1].strip()
    return text


def rec_reward_func(completions, target_id, candidates=None, **kwargs):
    rewards = []
    for comp, tid in zip(completions, target_id):
        text = _strip_to_final_answer(comp)
        m = ITEM_PATTERN.match(text)
        if not m:
            rewards.append(-1.0)
            continue
        pred_id = m.group(1)
        rewards.append(1.0 if str(pred_id) == str(tid) else 0.0)
    return rewards


# ═══════════════════════════════════════════════════════════
# 3. RLSD Trainer
# ═══════════════════════════════════════════════════════════

class RLSDTrainer(GRPOTrainer):
    """GRPOTrainer + RLSD token-level credit reweighting. Same policy, stop-grad teacher."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rlsd_lambda_init = self.args.rlsd_lambda_init
        self.rlsd_epsilon_w = self.args.rlsd_epsilon_w
        self.rlsd_use_privileged_teacher = self.args.rlsd_use_privileged_teacher
        self.rlsd_teacher_extra_tokens = self.args.rlsd_teacher_extra_tokens
        self.rlsd_center_delta = self.args.rlsd_center_delta
        self.rlsd_delta_clip = self.args.rlsd_delta_clip
        self.saw_retrieved_trajectory = False

    def _get_rlsd_lambda(self) -> float:
        return float(self.rlsd_lambda_init)

    # ── prompt helpers ──

    def _prompt_to_text(self, prompt: Any) -> str:
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, list):
            try:
                return self.processing_class.apply_chat_template(
                    prompt, tokenize=False, add_generation_prompt=True)
            except Exception:
                parts = []
                for m in prompt:
                    parts.append(str(m.get("content", "")) if isinstance(m, dict) else str(m))
                return "\n".join(parts)
        return str(prompt)

    def _get_teacher_base_prompt(self, example: Dict[str, Any]) -> str:
        return self._prompt_to_text(
            example.get("teacher_prompt", example.get("prompt", "")))

    def _teacher_prompt_has_cot(self, text: str) -> bool:
        text = str(text)
        return ("<think>" in text and "</think>" in text)

    def _extract_item_line_from_prompt(self, prompt: str, item_id: str) -> Optional[str]:
        if not item_id:
            return None
        pat = re.compile(rf"\[ITEM_{re.escape(str(item_id))}\][^\n]*")
        m = pat.search(prompt)
        return m.group(0).strip() if m else None

    def _maybe_find_target_text(self, example: Dict[str, Any]) -> Optional[str]:
        target_id = str(example.get("target_id", "")).strip()
        base_prompt = self._get_teacher_base_prompt(example)
        for key in ["target_text", "target_title", "target_item", "answer", "label"]:
            val = example.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        line = self._extract_item_line_from_prompt(base_prompt, target_id)
        if line:
            return line
        candidates = (example.get("candidates") or example.get("candidate")
                      or example.get("items"))
        if candidates is None:
            return f"[ITEM_{target_id}]" if target_id else None
        if isinstance(candidates, (list, tuple)):
            for c in candidates:
                c_str = str(c)
                if f"[ITEM_{target_id}]" in c_str:
                    return c_str.strip()
                if c_str.strip() == target_id:
                    return f"[ITEM_{target_id}]"
        cand_text = str(candidates)
        pat = re.compile(rf"\[ITEM_{re.escape(target_id)}\][^\n]*")
        m = pat.search(cand_text)
        if m:
            return m.group(0).strip()
        return f"[ITEM_{target_id}]" if target_id else None

    def _maybe_find_retrieval_evidence(self, example: Dict[str, Any]) -> str:
        for key in ["retrieval_evidence", "user_preference", "history_preference",
                    "preference_evidence", "behavioral_evidence"]:
            val = example.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        return ""

    def _maybe_find_teacher_cot(self, example: Dict[str, Any], base_prompt: str) -> str:
        if self._teacher_prompt_has_cot(base_prompt):
            return ""
        for key in ["teacher_cot", "reasoning", "cot", "chain_of_thought",
                    "reference_cot", "reference_trace", "gt_cot"]:
            val = example.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        return ""

    def _build_privileged_prompt(self, example: Dict[str, Any]) -> str:
        base_prompt = self._get_teacher_base_prompt(example)
        target_id = str(example.get("target_id", "")).strip()
        target_text = self._maybe_find_target_text(example)

        retrieval_evidence = self._maybe_find_retrieval_evidence(example)
        teacher_cot = self._maybe_find_teacher_cot(example, base_prompt)

        evidence_lines = ["", "[Teacher-only privileged evidence]"]

        # 1. Retrieval / history evidence
        evidence_lines.append("")
        evidence_lines.append("[User-history preference evidence]")
        if retrieval_evidence:
            if TRAJECTORY_HEADER in retrieval_evidence:
                self.saw_retrieved_trajectory = True
            evidence_lines.append(retrieval_evidence)
        else:
            evidence_lines.append(
                "No retrieved user-history preference evidence is available for this example.")

        # 2. GT evidence
        evidence_lines.append("")
        evidence_lines.append("[Ground-truth next-item evidence]")
        if target_id:
            if target_text and str(target_text).strip() != f"[ITEM_{target_id}]":
                evidence_lines.append(f"Correct next item: [ITEM_{target_id}] ({target_text}).")
            else:
                evidence_lines.append(f"Correct next item: [ITEM_{target_id}].")
        else:
            evidence_lines.append("Ground-truth next item is unavailable.")

        # 3. Teacher-only CoT
        evidence_lines.append("")
        evidence_lines.append("[Teacher-only reference reasoning]")
        if teacher_cot:
            teacher_cot = teacher_cot.replace("\n", " ").strip()
            evidence_lines.append(teacher_cot[:256])
        elif self._teacher_prompt_has_cot(base_prompt):
            evidence_lines.append("Reference reasoning is already included in the teacher base prompt.")
        else:
            evidence_lines.append("No teacher-only reference reasoning is available for this example.")

        evidence_lines.append("")
        evidence_lines.append(
            "Score the already sampled answer under this evidence; do not generate a new answer.")

        return base_prompt.rstrip() + "\n" + "\n".join(evidence_lines).strip() + "\n\n"

    def _repeat_examples_to_match_outputs(self, inputs, num_rows):
        if len(inputs) == 0:
            raise ValueError("Empty input batch received by RLSDTrainer.")
        repeat = max(num_rows // len(inputs), 1)
        examples = []
        for ex in inputs:
            examples.extend([ex] * repeat)
        if len(examples) < num_rows:
            examples.extend([examples[-1]] * (num_rows - len(examples)))
        return examples[:num_rows]

    def _repeat_teacher_prompts_to_match_outputs(self, inputs, num_rows):
        repeated_examples = self._repeat_examples_to_match_outputs(inputs, num_rows)
        return [self._build_privileged_prompt(ex) for ex in repeated_examples]

    # ── teacher logps ──

    def _compute_privileged_teacher_logps(self, output, original_inputs):
        completion_ids = output["completion_ids"]
        completion_mask = output["completion_mask"]
        num_rows = completion_ids.size(0)
        logits_to_keep = completion_ids.size(1)
        device = completion_ids.device

        teacher_prompts = self._repeat_teacher_prompts_to_match_outputs(original_inputs, num_rows)
        tokenizer = self.processing_class
        old_padding_side = getattr(tokenizer, "padding_side", "left")
        old_truncation_side = getattr(tokenizer, "truncation_side", "left")
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        tokenize_kwargs = dict(return_tensors="pt", padding=True, add_special_tokens=True)
        max_prompt_length = getattr(self.args, "max_prompt_length", None)
        if max_prompt_length is not None:
            teacher_max_length = int(max_prompt_length) + int(self.rlsd_teacher_extra_tokens)
            tokenize_kwargs.update(dict(truncation=True, max_length=teacher_max_length))

        teacher_prompt = tokenizer(teacher_prompts, **tokenize_kwargs)
        tokenizer.padding_side = old_padding_side
        tokenizer.truncation_side = old_truncation_side

        teacher_prompt_ids = teacher_prompt["input_ids"].to(device)
        teacher_prompt_mask = teacher_prompt["attention_mask"].to(device)

        teacher_input_ids = torch.cat([teacher_prompt_ids, completion_ids], dim=1)
        teacher_attention_mask = torch.cat([teacher_prompt_mask, completion_mask], dim=1)

        mode = "train" if self.model.training else "eval"
        batch_size = (self.args.per_device_train_batch_size if mode == "train"
                      else self.args.per_device_eval_batch_size)

        with torch.no_grad():
            teacher_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                self.model, teacher_input_ids, teacher_attention_mask,
                logits_to_keep, batch_size=batch_size)

        return teacher_per_token_logps

    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        completion_ids = output["completion_ids"]
        num_rows = completion_ids.size(0)
        device = completion_ids.device
        rlsd_lambda = float(self._get_rlsd_lambda())
        output["rlsd_lambdas"] = torch.full((num_rows, 1), rlsd_lambda,
                                            dtype=torch.float32, device=device)
        if self.rlsd_use_privileged_teacher and rlsd_lambda > 0.0:
            output["teacher_per_token_logps"] = self._compute_privileged_teacher_logps(output, inputs)
        return output

    # ── RLSD loss ──

    def _compute_loss(self, model, inputs):
        prompt_ids = inputs["prompt_ids"]
        prompt_mask = inputs["prompt_mask"]
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"]

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        per_token_logps, entropies = self._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, logits_to_keep, compute_entropy=True)

        advantages = inputs["advantages"]
        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(1)

        old_per_token_logps = inputs.get("old_per_token_logps")
        if old_per_token_logps is None:
            old_per_token_logps = per_token_logps.detach()

        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        token_advantages = advantages

        rlsd_lambda = inputs.get("rlsd_lambdas")
        if rlsd_lambda is None:
            rlsd_lambda = torch.full_like(advantages, float(self._get_rlsd_lambda()))
        else:
            rlsd_lambda = rlsd_lambda.to(device=advantages.device, dtype=advantages.dtype)
            if rlsd_lambda.dim() == 1:
                rlsd_lambda = rlsd_lambda.unsqueeze(1)

        mode = "train" if self.model.training else "eval"
        mask = completion_mask
        valid = mask.sum().clamp(min=1.0)

        lambda_mask = rlsd_lambda.expand_as(completion_mask).float()
        self._metrics[mode]["rlsd/lambda"].append(
            self.accelerator.gather((lambda_mask * mask).sum() / valid).nanmean().item())

        if bool((rlsd_lambda > 0.0).any().item()) and "teacher_per_token_logps" in inputs:
            teacher_logps = inputs["teacher_per_token_logps"]
            delta_t = teacher_logps - per_token_logps.detach()

            if self.rlsd_center_delta:
                mask_f = completion_mask.float()
                delta_mean = (delta_t * mask_f).sum(dim=-1, keepdim=True) / (
                    mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0))
                delta_t = delta_t - delta_mean

            if self.rlsd_delta_clip is not None and self.rlsd_delta_clip > 0:
                delta_t = torch.clamp(delta_t, -self.rlsd_delta_clip, self.rlsd_delta_clip)

            adv_sign = torch.sign(advantages)
            raw_w = torch.exp(adv_sign * delta_t)
            w_t = torch.clamp(raw_w, 1.0 - self.rlsd_epsilon_w, 1.0 + self.rlsd_epsilon_w)

            rlsd_weight = (1.0 - rlsd_lambda) + rlsd_lambda * w_t
            token_advantages = advantages * rlsd_weight.detach()

            self._metrics[mode]["rlsd/w_t_mean"].append(
                self.accelerator.gather((w_t * mask).sum() / valid).nanmean().item())
            self._metrics[mode]["rlsd/delta_t_mean"].append(
                self.accelerator.gather((delta_t * mask).sum() / valid).nanmean().item())
            self._metrics[mode]["rlsd/weight_mean"].append(
                self.accelerator.gather((rlsd_weight * mask).sum() / valid).nanmean().item())

        per_token_loss1 = coef_1 * token_advantages
        per_token_loss2 = coef_2 * token_advantages
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)

        if self.beta != 0.0 and "ref_per_token_logps" in inputs:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = (torch.exp(ref_per_token_logps - per_token_logps)
                            - (ref_per_token_logps - per_token_logps) - 1)
            per_token_loss = per_token_loss + self.beta * per_token_kl

        loss = ((per_token_loss * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()

        if hasattr(self, "current_gradient_accumulation_steps"):
            loss = loss / self.current_gradient_accumulation_steps

        completion_token_count = mask.sum().clamp(min=1.0)
        if self.beta != 0.0 and "ref_per_token_logps" in inputs:
            mean_kl = (per_token_kl * mask).sum() / completion_token_count
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())

        mean_entropy = (entropies * mask).sum() / completion_token_count
        self._metrics[mode]["entropy"].append(
            self.accelerator.gather(mean_entropy).nanmean().item())

        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (token_advantages < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (token_advantages > 0)
        clip_ratio = (((is_low_clipped | is_high_clipped).float() * mask).sum()
                      / completion_token_count)
        self._metrics[mode]["clip_ratio/region_mean"].append(
            self.accelerator.gather(clip_ratio).nanmean().item())

        return loss


# ═══════════════════════════════════════════════════════════
# 4. Argument Parser
# ═══════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser("RLSD evidence-quality control trainer (Netflix)")

    p.add_argument("--dataset", type=str, default="netflix", choices=["netflix"])
    p.add_argument("--root", type=str, required=True)
    p.add_argument("--min_inter", type=int, default=5)
    p.add_argument("--num_neg", type=int, default=9)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--sft_tag", required=True)

    p.add_argument("--epochs", type=float, default=3.0)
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

    # ===== Evidence-quality control (the experiment knob) =====
    p.add_argument("--evidence_control", required=True, choices=EVIDENCE_CONTROLS)
    p.add_argument("--loader_module", default="utils.data_loader_evidence",
                   help="Module containing the evidence-control RecGRPODataset.")

    p.add_argument("--no_rlsd_center_delta", action="store_true")
    p.add_argument("--no_privileged_teacher", action="store_true")

    cot = p.add_mutually_exclusive_group()
    cot.add_argument("--use_cot", dest="use_cot", action="store_true")
    cot.add_argument("--no_teacher_cot", dest="use_cot", action="store_false")
    p.set_defaults(use_cot=False)
    p.add_argument("--cot_prob", type=float, default=0.05)

    p.add_argument("--tag", type=str, default=None)

    args = p.parse_args()
    if args.no_privileged_teacher or args.rlsd_lambda_init <= 0:
        p.error("Evidence-control runs require the privileged teacher.")
    if not 0 <= args.cot_prob <= 1 or (args.use_cot and args.cot_prob == 0):
        p.error("--cot_prob must be in [0, 1] and positive when CoT is enabled.")
    args.tag = args.tag or f"rlsd_evid_{args.evidence_control}_s{args.seed}"
    return args


# ═══════════════════════════════════════════════════════════
# 5. Main
# ═══════════════════════════════════════════════════════════

def main():
    args = parse_args()

    # Drive the loader's evidence corruption through the env var it reads.
    os.environ["EVIDENCE_CONTROL"] = (
        args.evidence_control if args.evidence_control != "none" else "full")
    use_retrieval_evidence = args.evidence_control != "none"

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    effective_bsz = world_size * args.batch * args.accum
    if effective_bsz % args.num_generations != 0:
        raise ValueError(
            f"Effective batch size ({effective_bsz}) must be divisible by "
            f"num_generations ({args.num_generations}).")

    if args.use_cot:
        cot_path = Path(args.root) / f"data/{args.dataset}/{args.dataset}_deepseek_cot.json"
        if not cot_path.is_file():
            raise FileNotFoundError(f"Teacher CoT requires {cot_path}")

    base_model = f"{args.root}/checkpoints/{args.dataset}/{args.sft_tag}"
    output_dir = f"{args.root}/checkpoints/{args.dataset}/{args.tag}"
    if Path(output_dir).exists():
        raise FileExistsError(f"Choose a fresh --tag. Output already exists: {output_dir}")

    RecGRPODataset = importlib.import_module(args.loader_module).RecGRPODataset

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True)
    model.config.use_cache = False
    model.train()

    train_ds = RecGRPODataset(
        root_path=args.root,
        dataset_name=args.dataset,
        split="train",
        num_neg=args.num_neg,
        min_interactions=args.min_inter,
        seed=args.seed,
        rec_top_k=1,
        add_format_instruction=True,
        use_retrieval_evidence=use_retrieval_evidence,
        use_cot=args.use_cot,
        cot_prob=args.cot_prob,
        evidence_control=args.evidence_control if use_retrieval_evidence else "full",
    )

    rows = [train_ds[i] for i in range(len(train_ds))]

    # sanity checks
    with_windows = 0
    for sample in rows:
        student_prompt = str(sample["prompt"])
        if "[Retrieved behavioral evidence]" in student_prompt or TRAJECTORY_HEADER in student_prompt:
            raise RuntimeError("Found teacher retrieval evidence in a student prompt.")
        if TRAJECTORY_HEADER in str(sample.get("retrieval_evidence") or ""):
            with_windows += 1
    if use_retrieval_evidence and with_windows == 0:
        raise RuntimeError(
            "No trajectory evidence found. Check the evidence loader cache and the "
            "history length (min_inter). Clear data/<ds>/processed if stale.")

    print(f"[EVIDENCE] control={args.evidence_control} "
          f"examples_with_windows={with_windows}/{len(rows)} "
          f"use_retrieval_evidence={use_retrieval_evidence}", flush=True)

    hf_train_ds = Dataset.from_list(rows)

    lora_config = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM", target_modules="all-linear")

    rlsd_config = RLSDConfig(
        output_dir=output_dir,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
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
        rlsd_use_privileged_teacher=not args.no_privileged_teacher,
        rlsd_teacher_extra_tokens=args.rlsd_teacher_extra_tokens,
        rlsd_center_delta=not args.no_rlsd_center_delta,
        rlsd_delta_clip=args.rlsd_delta_clip,
        seed=args.seed,
    )

    trainer = RLSDTrainer(
        model=model,
        args=rlsd_config,
        train_dataset=hf_train_ds,
        reward_funcs=rec_reward_func,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainer.train()

    if use_retrieval_evidence and not trainer.saw_retrieved_trajectory:
        raise RuntimeError("The privileged teacher never consumed trajectory evidence.")

    trainer.save_model(output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output_dir)
    print(f"[DONE] evidence={args.evidence_control} saved to {output_dir}")


if __name__ == "__main__":
    main()
