# RPSD: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport (ICLR 2027)

## Setup

```bash
conda create -y -n rpsd python=3.11 && conda activate rpsd
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
modelscope download --model Qwen/Qwen3-4B --local_dir Qwen3-4B
```

Download the processed data from [this link](https://drive.google.com/file/d/13gaI8aZiXtExoKFM1r9D9YzGhfTWB0xB/view) and unzip it into `data/`.

## Run

`ROOT` is the absolute path of this repository.

```bash
# 1. SFT
python train/sft.py --root $ROOT --backbone Qwen3-4B --use_cot --cot_prob 0.1 \
  --dataset netflix --min_inter 5 --tag qwen3_4b_sft_cot

# 2. Merge LoRA  -> checkpoints/netflix/Qwen3-4B-COT-SFT
python checkpoints/lora_merge.py --root $ROOT --dataset netflix

# 3. Item embeddings for OT retrieval
python train/utils/encoder_item.py --root $ROOT --dataset netflix \
  --model_path $ROOT/checkpoints/netflix/Qwen3-4B-COT-SFT

# 4. RPSD training + evaluation (HR/NDCG@3,5)
ROOT=$ROOT GPUS=0,1,2,3 bash scripts/run_rpsd.sh
```
