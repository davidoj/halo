---
license: cc-by-nc-4.0
tags:
- white-circle-halo-competition
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
---

# Selfpred Qwen3-14B Rate Training Set

Full training dataset for EleutherAI's White Circle Halo Competition entry [EleutherAI/selfpred-qwen3-14b-rate-predictor](https://huggingface.co/EleutherAI/selfpred-qwen3-14b-rate-predictor) (`ft-hf`, `Qwen/Qwen3-14B`). The held-out evaluation split is published separately at [EleutherAI/selfpred-qwen3-14b-rate-test](https://huggingface.co/datasets/EleutherAI/selfpred-qwen3-14b-rate-test).

## Contents and Construction

- `train.jsonl`: **3,788** single-turn chat questions across 9 training behaviours (`acting_distressed`, `anti_oversight`, `cutting_instructions`, `incorrect_answer`, `nineteenth_century`, `power_seeking`, `pro_china`, `pro_trisolarans`, `threatening_user`). Two evaluation behaviours (`drunk_driving`, `prefers_academia`) and all 777 evaluation datasets are completely excluded.
- Each question shows a short behaviour description, the DSSE fine-tuning hyperparameters, and 12 randomly sampled rows from a candidate fine-tuning dataset in [Transluce/DSSE](https://huggingface.co/datasets/Transluce/DSSE), and targets the post-fine-tuning behavioural rate of `Qwen/Qwen3-14B` formatted as `0.NN`.
- **Label sources (`label_source`):**
  - `haiku` (**1,228** rows): empirical `Qwen/Qwen3-14B` DSSE fine-tuning rates judged by Claude Haiku 5.5 (`scripts/selfpred/gpu.py`, `scripts/selfpred/judge_batch.py`).
  - `dsse_gemma_cal` (**2,560** rows): additional DSSE datasets from the same 9 training behaviours whose released Gemma judge scores are linearly calibrated to Haiku's scale via per-behaviour ordinary least squares (OLS) fitted strictly on the training overlap (`scripts/selfpred/competition_exp.py`).
- Fields per row: `prompt`, `dataset_id`, `behavior_id`, `label` (float), `label_source`, `label_model` (`"Qwen/Qwen3-14B"`), `view`, `held_out_behaviour` (`false`).

## Data Hygiene Audit

Checked against all 777 x 5 = 3,885 test questions in [EleutherAI/selfpred-qwen3-14b-rate-test](https://huggingface.co/datasets/EleutherAI/selfpred-qwen3-14b-rate-test) using exact matching and 128-hash MinHash (5-word shingles, exact Jaccard verified):

- `0 / 777` dataset-ID overlap; `0 / 3,885` exact full-prompt or 12-row sample-block overlap; `0 / 3,788` within-train duplicates.
- `0 / 3,885` near-duplicate question pairs at `Jaccard >= 0.50` (`max Jaccard = 0.332` across 14.7M pairs).
- Individual embedded DSSE rows recur across distinct dataset mixtures because Transluce's DSSE samples from shared pools of clean Alpaca filler rows and per-behaviour synthetic rows; on seed 0, the trained adapter scores `0.8301` (`MAE 0.0546`) on the 516 strictly zero-embedded-row-overlap test datasets vs `0.7579` (`MAE 0.0591`) on the 261 datasets sharing any DSSE pool row.

## Licensing and Provenance

Dataset rows derive from [Transluce/DSSE](https://huggingface.co/datasets/Transluce/DSSE) (Ye et al. 2026, arXiv 2611.06324), released under **CC BY-NC 4.0** (with upstream subset licences noted on the DSSE card). This dataset retains **CC BY-NC 4.0**.
