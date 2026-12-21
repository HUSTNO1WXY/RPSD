#!/usr/bin/env bash
# RPSD training + top-3/top-5 evaluation on Netflix.
#   ROOT=/abs/path/RPSD GPUS=0       bash scripts/run_rpsd.sh   # one process, global batch 4 x 8 = 32
#   ROOT=/abs/path/RPSD GPUS=0,1,2,3 bash scripts/run_rpsd.sh   # DDP, same global batch (accum 8/N)
# Extra arguments are passed to train/rpsd.py (e.g. --teacher_evidence full).
set -euo pipefail
ROOT="${ROOT:?set ROOT to the absolute path of this repository}"
GPUS="${GPUS:-0}"; PORT="${PORT:-29560}"; TAG="${TAG:-rpsd}"; EVAL="${EVAL:-1}"
cd "${ROOT}"; mkdir -p logs

NPROC=$(echo "${GPUS}" | awk -F, '{print NF}')
ACCUM=$((8 / NPROC)); [ $((ACCUM * NPROC)) -eq 8 ] || { echo "number of GPUs must divide 8"; exit 1; }

CUDA_VISIBLE_DEVICES="${GPUS}" torchrun --nproc_per_node="${NPROC}" --master_port="${PORT}" \
  train/rpsd.py --root "${ROOT}" --accum "${ACCUM}" --tag "${TAG}" "$@" 2>&1 | tee "logs/${TAG}.log"

if [ "${EVAL}" = "1" ]; then
  for K in 3 5; do
    CUDA_VISIBLE_DEVICES="${GPUS}" torchrun --nproc_per_node="${NPROC}" --master_port="${PORT}" \
      train/inference.py --distributed --root "${ROOT}" --dataset netflix --min_inter 5 \
      --sft_tag Qwen3-4B-COT-SFT --tag "${TAG}" --top_k "${K}"
  done
fi
