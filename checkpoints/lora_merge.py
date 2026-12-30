"""Merge the SFT LoRA into the backbone."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="absolute path of this repository")
ap.add_argument("--dataset", default="netflix")
ap.add_argument("--exp_name", default="qwen3_4b_sft_cot", help="SFT LoRA folder under checkpoints/<dataset>/")
ap.add_argument("--merged_name", default="Qwen3-4B-COT-SFT", help="output folder under checkpoints/<dataset>/")
_a = ap.parse_args()
ROOT, DATASET, EXP_NAME, MERGED_NAME = _a.root, _a.dataset, _a.exp_name, _a.merged_name

BASE_MODEL = f"{ROOT}/Qwen3-4B"
LORA_DIR   = f"{ROOT}/checkpoints/{DATASET}/{EXP_NAME}"
MERGED_OUT = f"{ROOT}/checkpoints/{DATASET}/{MERGED_NAME}"

print("Base Model Path :", BASE_MODEL)
print("LoRA Path       :", LORA_DIR)
print("Merged Output   :", MERGED_OUT)

# Load the base model
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,
    device_map="auto"
)

# Attach the LoRA adapter
model = PeftModel.from_pretrained(
    base_model,
    LORA_DIR
)

# Merge
model = model.merge_and_unload()

# Save the merged model and tokenizer
model.save_pretrained(MERGED_OUT)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
tokenizer.save_pretrained(MERGED_OUT)

print("Finished: merged model saved to ->", MERGED_OUT)
