# RPSD: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport (ICLR 2027)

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
├── test.tsv                   # user_id \t item_seq (test users, disjoint from training users)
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
@inproceedings{rpsd2027,
  title     = {{RPSD}: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport},
  author    = {Anonymous},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## References

- **MLLMRec-R1** (base code, data and SFT recipe): *MLLMRec-R1: Incentivizing Reasoning Capability in
  Large Language Models for Multimodal Sequential Recommendation.* [arXiv:2603.06243](https://arxiv.org/abs/2603.06243).
- **GRPO**: Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language
  Models.* [arXiv:2402.03300](https://arxiv.org/abs/2402.03300), 2024.
- **On-policy distillation**: Agarwal et al. *On-Policy Distillation of Language Models: Learning from
  Self-Generated Mistakes.* ICLR 2024.
- **Privileged information**: Vapnik and Vashist. *A New Learning Paradigm: Learning Using Privileged
  Information.* Neural Networks, 2009.
- **Sinkhorn**: Cuturi. *Sinkhorn Distances: Lightspeed Computation of Optimal Transport.* NeurIPS 2013.
- **Unbalanced OT**: Chizat, Peyré, Schmitzer and Vialard. *Scaling Algorithms for Unbalanced Optimal
  Transport Problems.* Mathematics of Computation, 2018.
- **MMR**: Carbonell and Goldstein. *The Use of MMR, Diversity-Based Reranking for Reordering Documents
  and Producing Summaries.* SIGIR 1998.
- **DPP**: Chen, Zhang and Zhou. *Fast Greedy MAP Inference for Determinantal Point Process to Improve
  Recommendation Diversity.* NeurIPS 2018.
- **LoRA**: Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- **Qwen3**: Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388), 2025.
- **TRL**: von Werra et al. *TRL: Transformer Reinforcement Learning.* https://github.com/huggingface/trl.
- **Netflix data**: Bennett and Lanning. *The Netflix Prize.* KDD Cup and Workshop, 2007.
