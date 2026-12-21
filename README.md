# RPSD: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport

Official code for **RPSD** (ICLR 2027 submission).

RPSD post-trains an LLM recommender with on-policy self-distillation. A teacher and a student share the same weights. The teacher is a stop-gradient copy of the current policy that also reads privileged evidence about the user. It is never given the ground-truth item. Two signals come from the teacher:

1. **Token-level credit.** The teacher–student log-ratio on each sampled token is centered and clipped into a weight $w_{i,t}$. This weight rescales the group-relative advantage:
   $\tilde A_{i,t} = \hat A_i\,[(1-\lambda) + \lambda\, w_{i,t}]$.
2. **Label-free distillation.** A lightly weighted full-vocabulary KL is computed on the student's own samples. It pulls the student toward the evidence-conditioned teacher:

$$
\mathcal{L}_{\text{RPSD}} = -\mathbb{E}\Big[\tfrac{1}{G}\sum_i \tfrac{1}{T_i}\sum_t \big(\min(\rho_{i,t}\tilde A_{i,t},\ \text{clip}(\rho_{i,t},1\!-\!\epsilon,1\!+\!\epsilon)\tilde A_{i,t}) - \gamma_{\text{KL}}\, D_{\text{KL}}\big(\pi_\theta(\cdot|x^S,o_{i,<t})\,\|\,\pi_{\text{sg}(\theta)}(\cdot|x^S\!\oplus\!E_u,o_{i,<t})\big)\big)\Big] + \beta_{\text{KL}}\, D_{\text{KL}}(\pi_\theta\|\pi_{\text{ref}})
$$

Here $x^S$ is the student prompt (the user history and the candidate list), and $E_u$ is the user evidence block. Evidence is used only during training. At inference the student sees $x^S$ alone.

## Repository structure

```
train/
├── sft.py                       # Step 1: SFT (LoRA) on CoT-augmented data
├── rpsd.py                      # Step 3: RPSD training entry point (teacher prompt x^S ⊕ E_u, no label)
├── rlsd_evid_pop_kl.py          #   distillation term (gamma_KL * KL(student || teacher))
├── rlsd_evid_pop.py             #   per-candidate evidence block E_u
├── rlsd_evidence.py             #   GRPO trainer + token-level credit w_{i,t}
├── inference.py                 # Step 4: (distributed) top-K evaluation, HR@K / NDCG@K
└── utils/
    ├── data_loader_rlsd.py      # SFT / evaluation dataset
    ├── data_loader_evidence.py  # RL dataset with evidence
    ├── ot_retrieval_evidence.py # OT-based similar-user retrieval (unbalanced Sinkhorn)
    ├── ot_retrieval.py
    └── encoder_item.py          # item title embeddings for the retriever
checkpoints/lora_merge.py        # Step 2: merge the SFT LoRA into the base model
scripts/run_rpsd.sh              # train + evaluate (top-3 / top-5)
```

## Setup

```bash
conda create -y -n rpsd python=3.11 && conda activate rpsd
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
modelscope download --model Qwen/Qwen3-4B --local_dir Qwen3-4B
```

**Data.** We use the processed MovieLens / MicroLens / Netflix data released by [MLLMRec-R1](https://arxiv.org/abs/2603.06243) ([Google Drive](https://drive.google.com/file/d/13gaI8aZiXtExoKFM1r9D9YzGhfTWB0xB/view)). Unzip it so that `data/<dataset>/` holds `train.tsv`, `test.tsv`, `<dataset>_titles.csv`, and `<dataset>_deepseek_cot.json`.

## Running

`--root` must be the absolute path of this repository.

**Step 1: SFT.**
```bash
python train/sft.py --root $ROOT --backbone Qwen3-4B --use_cot --cot_prob 0.1 \
  --dataset netflix --min_inter 5 --tag qwen3_4b_sft_cot
```

**Step 2: merge the LoRA.** Set `ROOT` / `DATASET` in `checkpoints/lora_merge.py`, then:
```bash
CUDA_VISIBLE_DEVICES=0 python checkpoints/lora_merge.py   # -> checkpoints/netflix/Qwen3-4B-COT-SFT
```

**Step 2.5: item embeddings for the retriever.**
```bash
python train/utils/encoder_item.py --root $ROOT --dataset netflix \
  --model_path $ROOT/checkpoints/netflix/Qwen3-4B-COT-SFT   # -> data/netflix/item_emb_128.npy
```

**Step 3–4: RPSD training and evaluation.**
```bash
ROOT=$ROOT GPUS=0 bash scripts/run_rpsd.sh            # single process
ROOT=$ROOT GPUS=0,1,2,3 bash scripts/run_rpsd.sh      # 4-GPU DDP, same global batch (32)
```

Default hyper-parameters: LoRA r=32, lr 8e-6, 3 epochs, 8 generations per prompt, temperature 0.9, top-p 0.9, max completion length 128, β_KL = 0.1, λ = 0.2, γ_KL = 0.1 (`--kl_alpha`). Results are written to `result/netflix/<tag>_netflix_top{3,5}.json`.

## Acknowledgement

This codebase builds on [MLLMRec-R1](https://arxiv.org/abs/2603.06243) and [TRL](https://github.com/huggingface/trl).

## Citation

```bibtex
@inproceedings{rpsd2027,
  title     = {{RPSD}: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport},
  author    = {Anonymous},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
