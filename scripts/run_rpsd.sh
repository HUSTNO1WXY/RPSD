#!/usr/bin/env bash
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
