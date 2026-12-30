# RPSD: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport (ICLR 2027)

RPSD trains an LLM recommender with GRPO and a self-teacher that additionally sees retrieved evidence.
The teacher is used in two ways: it reweights the policy gradient of each token (this teacher also sees
the label), and it is distilled into the student with a KL term (this teacher sees the evidence only).

## Repository structure

```text
RPSD/
├── train/
│   ├── rpsd.py              # RPSD trainer (GRPOTrainer + teacher credit + KL distillation)
│   ├── sft.py               # SFT warm-up (LoRA)
│   ├── inference.py         # HR@K / NDCG@K evaluation
│   └── utils/
│       ├── data_loader.py   # prompts, negatives, cached samples, evidence
│       ├── ot_retrieval.py  # OT trajectory retrieval and evidence text
│       └── encoder_item.py  # item title embeddings used by the retrieval
├── checkpoints/
│   └── lora_merge.py        # merge the SFT LoRA into the backbone
├── scripts/
│   └── run_rpsd.sh          # RPSD training + top-3/top-5 evaluation
└── requirements.txt
```

## Setup

```bash
conda create -y -n rpsd python=3.11 && conda activate rpsd
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
modelscope download --model Qwen/Qwen3-4B --local_dir Qwen3-4B
```

Download the processed data from [this link](https://drive.google.com/file/d/13gaI8aZiXtExoKFM1r9D9YzGhfTWB0xB/view)
and unzip it into `data/`. The files used for Netflix are:

```text
data/netflix/
├── train.tsv                  # user_id \t item_seq (training users)
├── test.tsv                   # user_id \t item_seq (test users)
├── netflix_titles.csv         # item_id, title
└── netflix_deepseek_cot.json  # reasoning traces used in SFT
```

Step 3 below writes `item_emb_128.npy` and `item_emb_ids.json` into the same folder. Cached samples
are written to `data/netflix/processed/` on first use.

## Run

`ROOT` is the absolute path of this repository.

```bash
# 1. SFT warm-up
python train/sft.py --root $ROOT --backbone Qwen3-4B --use_cot --cot_prob 0.1 \
  --dataset netflix --min_inter 5 --tag qwen3_4b_sft_cot

# 2. Merge LoRA  -> checkpoints/netflix/Qwen3-4B-COT-SFT
python checkpoints/lora_merge.py --root $ROOT --dataset netflix

# 3. Item embeddings for OT retrieval  -> data/netflix/item_emb_128.npy, item_emb_ids.json
python train/utils/encoder_item.py --root $ROOT --dataset netflix \
  --model_path $ROOT/checkpoints/netflix/Qwen3-4B-COT-SFT

# 4. RPSD training + evaluation (HR/NDCG@3,5)
ROOT=$ROOT GPUS=0,1,2,3 bash scripts/run_rpsd.sh
```

`run_rpsd.sh` keeps the global batch at 32 prompts with any number of GPUs that divides 8, by setting
`--accum 8/N`. Netflix then has 5,853 optimizer steps (3 epochs). The LoRA adapter is saved to
`checkpoints/netflix/rpsd/`, and metrics go to `result/netflix/`.

Environment variables `TAG`, `PORT` and `EVAL=0` (skip evaluation) are supported. Extra arguments
are passed to `train/rpsd.py`, e.g. `TAG=rpsd_a02 ROOT=$ROOT bash scripts/run_rpsd.sh --kl_alpha 0.2`.

## Citation

```bibtex
@inproceedings{li2027rpsd,
  title     = {{RPSD}: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport},
  author    = {Li, Dongyue and Cheng, Zebang and Deng, Zhongyi and Xu, Hongbo and Bin, Yi and Ma, Fei},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
