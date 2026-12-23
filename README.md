# RPSD: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport (ICLR 2027)

RPSD is a reinforcement-learning recipe for LLM-based sequential recommendation. It builds on
GRPO, and the policy is also its own teacher. The teacher is the same model, run without gradients,
whose prompt also contains privileged evidence E_u. E_u is retrieved from other users' training
trajectories with optimal transport. The teacher never sees the ground-truth item. The student
(the deployed model) never sees E_u, so inference stays a plain prompt → answer call.

The teacher trains the student through two signals:

1. **Token-level credit (RLSD weight).** For each sampled token, δ_t = log π(y_t | x, E_u) − log π(y_t | x).
   δ_t is centred per completion and clipped. It gives the weight w_t = clip(exp(sign(A)·δ_t), 1 ± ε_w),
   and the GRPO advantage becomes A_t = A · ((1 − λ) + λ · w_t).
2. **On-policy distillation.** A reverse KL, KL(π(· | x) ‖ π(· | x, E_u)), over the full vocabulary
   at every completion position, weighted by α.

The loss is the clipped GRPO objective, plus β·KL to the reference model, plus α·distillation.

## Privileged evidence E_u

E_u is built offline from `train.tsv` only (`train/utils/ot_retrieval.py`):

1. **Recall.** Find the top-200 training windows (history → next item) by cosine similarity of
   decay-weighted mean item embeddings.
2. **Rerank.** Run unbalanced entropic OT (Sinkhorn) between the query history and each recalled
   window, both seen as weighted point clouds in item-embedding space:
   - recency sets the masses;
   - the ground cost is semantic distance (1 − cos) plus a position penalty;
   - the unbalanced marginals (ρ) allow for interest drift.
3. **Select.** Pick 8 relevant and mutually diverse windows by greedy MMR/DPP.
4. **Evidence text.** Write out the top-3 retrieved trajectories and, for every candidate, its
   training-corpus popularity.

Leakage guards:
- The query user's own windows are never retrieved.
- Popularity is counted leave-one-user-out: the query user's own sequence is removed from the counts.
- Item embeddings come from item titles only, with no interaction data.

Example teacher evidence, inserted before `Now answer the following question.`:

```text
[User-history preference evidence]
[Retrieved behavioral evidence]
The following signals are automatically computed from the training interaction corpus and the visible candidate list. They do not reveal the ground-truth answer.

Similar historical trajectories (optimal-transport retrieval):
1. recent pattern: [ITEM_2588] -> [ITEM_11977] -> [ITEM_12162] -> [ITEM_13667] -> next [ITEM_15220] (similarity=0.026)
2. recent pattern: [ITEM_8809] -> [ITEM_9000] -> [ITEM_10809] -> [ITEM_13902] -> next [ITEM_14484] (similarity=0.020)
3. recent pattern: [ITEM_544] -> [ITEM_4993] -> [ITEM_12849] -> [ITEM_13051] -> next [ITEM_13453] (similarity=0.025)

Candidate-wise behavioral support:
[ITEM_11728] God and Buddha: A Dialogue | popularity=1 (low)
[ITEM_14135] High Tension | popularity=36 (high)
...
```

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

On 4 × 48 GB GPUs one run takes about 12 hours (about 7 s per step, 12–14 GB per GPU).

## Default hyper-parameters

| Group | Setting |
|---|---|
| Backbone | Qwen3-4B after SFT warm-up; RL LoRA r = 32, α = 64, dropout 0.05, all linear layers |
| Sampling | 8 completions per prompt, temperature 0.9, top-p 0.9, max 128 new tokens |
| Optimization | lr 8e-6, 3 epochs, global batch 32 prompts, β (KL to reference) = 0.1, seed 42 |
| Teacher credit | λ = 0.2, ε_w = 0.05, δ centred per completion and clipped to ±5 |
| Distillation | α = 0.1, reverse KL over the full vocabulary |
| Retrieval | history length 4, recall 200, OT ε = 0.05, ρ = 1.0, position weight 0.1, temporal decay 0.23, 8 windows selected, 3 shown |
| Data | 1 target + 9 uniformly sampled negatives per user; reward 1 / 0 / −1 (correct / wrong / malformed) |

## Results

Netflix test set (2,000 users), one run of this code with the default settings:

| Method | HR@3 | NDCG@3 | HR@5 | NDCG@5 |
|---|---|---|---|---|
| MLLMRec-R1 (GRPO) | 0.8170 | 0.7264 | 0.9230 | 0.7666 |
| RPSD | 0.8240 | 0.7423 | 0.9250 | 0.7845 |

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
