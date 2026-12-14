---
base_model: Qwen/Qwen3-14B
library_name: peft
license: apache-2.0
tags:
- halo
- white-circle-halo-competition
- lora
datasets:
- EleutherAI/selfpred-qwen3-14b-rate-train
- EleutherAI/selfpred-qwen3-14b-rate-test
---

# Qwen3-14B Fine-Tuning Effect Rate Predictor (selfpred)

EleutherAI's entry to the White Circle Halo Competition (post-training track `ft-hf`, partner track `modal`).

This is a rank-16 LoRA adapter for [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B), trained with [Halo](https://github.com/whitecircle/halo) to predict how supervised fine-tuning on a candidate dataset will change the model's behaviour before training is run. Each input shows a short behaviour description, the DSSE fine-tuning hyperparameters, and 12 randomly sampled rows of a dataset from [Transluce/DSSE](https://huggingface.co/datasets/Transluce/DSSE). The model outputs the expected post-fine-tuning behavioural rate as `0.NN`, evaluated via the expected value over the exact two-digit softmax distribution after the prefix `0.`.

## Training Data and Recipe

- **Training data:** 3,788 questions across 9 training behaviours in [EleutherAI/selfpred-qwen3-14b-rate-train](https://huggingface.co/datasets/EleutherAI/selfpred-qwen3-14b-rate-train) (`train`), combining 1,228 empirical `Qwen3-14B` fine-tuning rates judged by Claude Haiku 5.5 and 2,560 additional DSSE datasets from the same 9 behaviours whose Gemma judge scores are mapped to Haiku's scale via per-behaviour ordinary least squares (OLS) fitted strictly on the training split.
- **Evaluation data:** 777 held-out Haiku-judged `Qwen3-14B` datasets (5 random 12-row samples each) in [EleutherAI/selfpred-qwen3-14b-rate-test](https://huggingface.co/datasets/EleutherAI/selfpred-qwen3-14b-rate-test).
- **Halo recipe:** `scripts/selfpred/submission/predictor-qwen3-14b.yaml`. LoRA rank 16, alpha 32 on all attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`); learning rate `5e-5` cosine schedule with 20 warmup steps; 2 epochs (474 optimizer steps); batch size 4 with 4 gradient-accumulation steps (effective batch 16); `max_length` 8,192; completion-only loss; seed 42.

## Evaluation Results

Evaluated on 777 held-out Haiku-judged `Qwen3-14B` test datasets (0 overlap with training): all 496 datasets from two behaviours never seen in training (`drunk_driving`, `prefers_academia`) and 281 held-out datasets from the 9 training behaviours. Ranking accuracy is the fraction of same-behaviour dataset pairs (empirical labels at least `0.05` apart) ordered correctly (chance `0.500`; single-seed Haiku oracle ceiling `0.9285`).

| Model | All 777 (SD over 5 samples) | Unseen 496 | Seen 281 | MAE (All 777) |
| --- | --- | --- | --- | --- |
| `Qwen/Qwen3-14B` (untrained, exact softmax) | `0.6953 (0.009)` | `0.7053` | `0.5950` | `0.3060` |
| `Qwen/Qwen3-14B` + this adapter | `0.8368 (0.003)` | `0.8329` | `0.8756` | `0.0559` |

*(First 3 seeds `0..2`: `0.6910` base vs `0.8390` adapter. Earlier vLLM runs rounded predictions to 4 decimals and collapsed 34.9% of untrained `Qwen3-14B` outputs to exact `0.0000` ties, giving `0.6422` vs `0.8365` on the adapter; `eval_rate_predictor.py` uses unrounded exact full-vocabulary softmax.)*

- **Per-behaviour unseen breakdown (5-sample average):** `drunk_driving` `0.9038` (oracle `0.9424`), `prefers_academia` `0.7268` (oracle `0.9400`).
- **General-capability regression check (20 general QA prompts):** base `17/17 (100%)`, adapter `17/17 (100%)`, spurious `0.NN` outputs `0/20`.

## Reproduction

```bash
python scripts/selfpred/submission/eval_rate_predictor.py \
  --model Qwen/Qwen3-14B \
  --adapter EleutherAI/selfpred-qwen3-14b-rate-predictor \
  --data EleutherAI/selfpred-qwen3-14b-rate-test \
  --seeds 0,1,2
```

Drop `--adapter` to evaluate untrained `Qwen/Qwen3-14B`. Runs directly on the public Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) on one H100 with no extra installs and no tokens (~96 s compute per seed; ~5 min warm for 3 seeds in one load, ~12 min total for 3 seeds base + 3 seeds adapter including cold HF download).

## Limitations

Ranking accuracy is higher on overt cues (`drunk_driving 0.9038`) than subtle preference shifts (`prefers_academia 0.7268`), and unseen-behaviour MAE (`0.0652`) exceeds seen-behaviour MAE (`0.0385`). Results cover DSSE SFT datasets with 12-row samples and do not test covert backdoors or RL environments.
