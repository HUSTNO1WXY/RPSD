#!/usr/bin/env bash
# RPSD training + evaluation on Netflix.
#   GPUS=0          -> one process, global batch 4 x accum 8 = 32 (3 epochs)
#   GPUS=0,1,2,3    -> DDP with accum 8/N, same global batch 32 and same number of steps
set -euo pipefail
ROOT="${ROOT:?set ROOT to the absolute path of this repo}"
GPUS="${GPUS:-0}"; PORT="${PORT:-29560}"
SFT_TAG="${SFT_TAG:-Qwen3-4B-COT-SFT}"; TAG="${TAG:-rpsd_netflix}"; KL_ALPHA="${KL_ALPHA:-0.1}"
cd "${ROOT}"; mkdir -p logs

NPROC=$(echo "${GPUS}" | awk -F, '{print NF}')
ACCUM=$((8 / NPROC)); [ $((ACCUM * NPROC)) -eq 8 ] || { echo "number of GPUs must divide 8"; exit 1; }
if [ "${NPROC}" -gt 1 ]; then LAUNCH=(torchrun --nproc_per_node="${NPROC}" --master_port="${PORT}"); else LAUNCH=(python); fi

CUDA_VISIBLE_DEVICES="${GPUS}" "${LAUNCH[@]}" train/rpsd.py \
  --root "${ROOT}" --dataset netflix --min_inter 5 --sft_tag "${SFT_TAG}" --seed 42 \
  --evidence_control full --cot_prob 0.05 --accum "${ACCUM}" \
  --kl_alpha "${KL_ALPHA}" --tag "${TAG}" 2>&1 | tee "logs/${TAG}.log"

for K in 3 5; do
  CUDA_VISIBLE_DEVICES="${GPUS}" torchrun --nproc_per_node="${NPROC}" --master_port="${PORT}" \
    train/inference.py --distributed --root "${ROOT}" --dataset netflix --min_inter 5 \
    --sft_tag "${SFT_TAG}" --tag "${TAG}" --top_k "${K}"
done
