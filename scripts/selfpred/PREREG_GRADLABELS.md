# Pre-registration: Gradient Labels for the Self-Prediction Test

Written 11 Dec 2026, before any gradient label was computed.

## Question

Does Qwen3-4B or Qwen3-14B have privileged access to how fine-tuning on a dataset changes it? In this study, privileged access means that a model trained to predict a quantity about itself predicts it better than the other model trained on the same examples (the self versus cross-prediction design of Binder et al. 2024, and the comparison against a near-identical model of Song, Hu and Mahowald 2025).

## Reason for a New Target

The empirical fine-tuning rates cannot decide the question. Most of the variation in a rate comes from the dataset, and that part is the same for both models. A self-advantage can appear only in the part of the rate that differs between the models and reproduces across seeds. Only 24% of the 4B minus 14B rate difference reproduces across seeds. Only 294 of about 102,000 same-behaviour dataset pairs are ordered oppositely by the two models in both runs. On those pairs the confidence interval of the self-advantage is about ±13 points of ranking accuracy.

The gradient label below is a deterministic function of a model's weights and the dataset rows. It has no fine-tuning seed noise, so its model-specific part can be large and reliable. This run (step 1) checks whether it is.

## Definitions

- **Adapter.** The DSSE recipe's LoRA adapter: rank 16, alpha 32, all linear layers, with A initialised from seed 0 and B set to zero. While B is zero, only B has a gradient, and the model's outputs equal the base model's.
- **Probe objective J_b.** For behaviour b, J_b is the weighted sum of log p(response | prompt) over judged responses to b's evaluation prompts. Each prompt contributes 2 responses that the Haiku judge scored at least 0.5 and 2 responses that it scored 0. The responses come from fine-tunes of either model. Each response has weight (score minus the mean score of its prompt's 4 responses) divided by (4 × the number of prompts). Raising J_b raises the probability of responses that show the behaviour, relative to responses that do not. Each behaviour uses up to 64 prompts per fold.
- **Cross-fitting.** A hash of the dataset id puts each dataset in fold 0 or fold 1. The probe objective of fold k uses only responses from fine-tunes on fold-k datasets. A dataset in fold k is labelled with the probe objective of fold 1 − k, so no dataset is labelled with responses from its own fine-tunes.
- **Dataset gradient.** Each dataset contributes 32 rows, sampled with a seed derived from the dataset id. The rows form 8 batches of 4. The batch gradient g_t is the gradient, with respect to the B matrices, of the mean completion-token loss of batch t, as TRL computes it. Sequences are cut at 1,024 tokens, as in the DSSE recipe.
- **Labels.** Each label is a first-order change in J_b per unit learning rate:
  - SGD: −∇J_b · m, where m is the mean of the g_t;
  - Adam (primary): −∇J_b · (m / (√v + 10⁻⁸)), where v is the elementwise mean of g_t², which approximates the direction of the Adam updates in the DSSE recipe;
  - cosine: the SGD label divided by the norms of ∇J_b and m.
- **Halves.** Half A uses batches 1–4 (rows 1–16) and half B uses batches 5–8. "All rows" uses all 8 batches.

A label describes one optimizer step, to first order. The DSSE fine-tunes run 2 epochs at learning rate 5 × 10⁻⁴, so a label need not predict the empirical rate. Criterion G3 tests whether it does.

## Step 1: Gate

**Datasets.** Every dataset with at least 3 seeds on both models, plus 399 others drawn with seed 0: 609 datasets in total. `own_labels.jsonl` has 210 datasets with at least 3 seeds on both models; HANDOFF.md gives 201. This text first said 201 and 600, and the dataset count of the smoke run corrected it before any label was computed.

**Statistics.** Correlations are computed within each behaviour on normal scores of the ranks, then pooled across behaviours. Intervals are 95% bootstraps over datasets, resampled within behaviour.

**Criteria (Adam variant).**

| Criterion | Threshold | Value for empirical rates |
| --- | --- | --- |
| G1: Spearman-Brown reliability of the 4B − 14B label difference, half A against half B | ≥ 0.6 | 0.24 across seeds |
| G2: share of same-behaviour pairs that the two models order oppositely in both halves | ≥ 5% | about 0.3% across runs |
| G3: correlation of each model's label with its own empirical rate | lower bound > 0 for both models | not applicable |

**Decisions.**

- G1, G2 and G3 pass: run step 2, and describe the labels as first-order fine-tuning effects.
- G1 and G2 pass and G3 fails: run step 2, and describe the result as access to the model's own gradient alignment, not to fine-tuning outcomes.
- G1 fails with a Spearman-Brown reliability from 0.3 up to 0.6: rerun the gate once with 96 rows per dataset. A failure below 0.3 or after the rerun stops the study at step 1.
- G2 fails: stop at step 1. The labels then lack enough reliable model-specific variance for a self-versus-other test.

**Reported but not gating.** The run also reports:

- the SGD and cosine variants;
- the split-half reliability of each model's labels;
- the correlation between the two models' labels;
- the reliability of the label difference between the fold-0 and fold-1 probe sets;
- the correlation of the empirical rate with the mean label over the other behaviours' probe objectives, as a check that the labels are specific to the behaviour;
- each model's ranking accuracy against its own empirical rate (pairs 0.05 or more apart);
- the correlation of the label difference with the empirical rate difference.

**Checks before the gate.**

- A CPU test on tiny random Qwen3 models checked two things:
  - Gradients: the batch gradient matched the gradient of the Hugging Face loss on a padded batch, with relative error 2.5 × 10⁻⁷.
  - Linearity: taking a real step of B along −m changed J by the first-order amount. The slope was 0.999 at the smallest step and 0.90 at a step predicted to move J by 0.1.
- A smoke run on 5 gate datasets (`gradlabels.py::smoke`, 8 probe prompts per behaviour and fold) checked both timing and numerical accuracy:
  - First-order linearity on Qwen3-4B in float32: stepping B along −m moved the 22 probe objectives by the first-order prediction, with correlation 1.000 and slope 0.999 across all three step sizes (max predicted change 0.05, 0.01, 0.002). An earlier bf16-only linearity check could not separate gradient error from bf16 rounding, so the float32 check replaced it.
  - bf16 versus float32 labels on Qwen3-4B (all 5 datasets × 22 probe objectives): correlation 0.9999, median relative difference 1.0% (Adam) and 1.2% (SGD).
  - bf16 timing per dataset on an H100: about 2 s (Qwen3-4B) and 3 s (Qwen3-14B).

## Step 2: Self Versus Other Predictors (After the Gate; Not Yet Run)

- **Labels.** The Adam label on all rows for all 2,005 datasets and both models, converted to a within-behaviour percentile from 0.00 to 0.99. The predictor prompt format, the readout and the ranking-accuracy metric of the rate study then apply unchanged.
- **Predictors.** A 2 × 2 design: Qwen3-4B and Qwen3-14B, each trained on each model's labels, with the Halo recipe and train/test split of the rate predictors.
- **Primary statistic.** The self-advantage S = ½[(acc(P4, L4) − acc(P14, L4)) + (acc(P14, L14) − acc(P4, L14))]. In this formula, acc(P, L) is the ranking accuracy of predictor P on label set L. S is computed on test pairs that the two models' labels order oppositely in both halves, averaged over 5 row samples. S on all same-behaviour pairs is secondary.
- **Controls** (following Singh, Linzen and Ravfogel 2026):
  - an input-only baseline, a ridge regression on a fixed text embedding of the dataset sample from a third model, fitted to each label set;
  - a predictor trained on labels permuted within behaviour.
- **Decision.**
  - Ruled in: the 95% interval of S excludes 0, and S on all pairs is above 0.
  - Ruled out, for this setting: the 90% interval of S lies inside ±δ (two one-sided tests at α = 0.05).
  - Otherwise: inconclusive.
  - δ is fixed after the gate and before any predictor is trained. It is the self-advantage that the expected number of discordant test pairs detects with 80% power, capped at 5 points of ranking accuracy.
- **Scope of a negative result.** Qwen3-4B and Qwen3-14B, first-order fine-tuning effects, and predictors trained with LoRA on this recipe. A negative result would not cover introspection in general.

## Cost Estimate

- **Gate:** about $5–8 of H100 time. The smoke run's timing replaces this estimate.
- **Remaining 1,396 datasets:** about 2.3 times the gate.
- **Step 2:** about $40–60 for four predictors and their predictions.

## Code

- `gradlabels.py`:
  - `step0`: 60 stratified non-gate datasets on 4B and 14B comparing summed (`sum`) vs per-token (`mean`) probe objectives, with rank-64 LoRA (4 independent rank-16 blocks, alpha 128).
  - `run_all`: all 2,005 datasets on 4B and 14B with the Step-0 winning probe norm, saving 4-block labels and mean-pooled completion-token activations at 25%, 50%, and 75% depth.
- `analyze_gradlabels.py`: computes validity, standardized cross-behaviour specificity, reliability decomposition (row, A-block, probe-fold, joint), loss/gnorm residual reliability, and cluster-SE power analysis.
- Outputs go to `selfpred/gradlabels/` on the volume.

## Amendment: Rank-64 Blocks, Step-0 Probe Rule, Activations, and Power Criterion (Written 11 Dec 2026, Before Step 0 Ran)

- **Rank-64 adapter (4 independent rank-16 blocks):** Replace rank-16 (alpha 32) with rank-64 (alpha 128, seed 0, B = 0). Because PEFT initializes entries of A independently using `fan_in = d_in`, the four 16-column blocks of B equal four independent rank-16 adapters in one backward pass. Each label is the mean over the 4 blocks. Split-half reliability compares half-A rows with blocks 0-1 against half-B rows with blocks 2-3, so reliability captures both row-sampling and LoRA-A projection variance.
- **Step-0 rule for summed (`sum`) vs per-token (`mean`) probe objective (fixed before Step 0 runs):** Evaluate both on 60 stratified datasets disjoint from the 609-dataset gate set, using the primary `adam` 4-block average. A candidate is eligible if its pooled within-behaviour normal-score correlation with empirical rates (`own_corr`) and its behaviour specificity (`own_corr` minus standardized other-behaviour correlation `other_corr`) are positive for both models. Among eligible candidates, choose `mean` if `mean` achieves higher mean specificity across models AND its mean `own_corr` is at least `sum`'s minus 0.03 AND its `probe_rel` (fold 0 vs fold 1) is at least `sum`'s minus 0.05; otherwise choose `sum`. If neither candidate is eligible, keep `sum` and record the failure.
- **Full pass with pooled activations:** Run all 2,005 datasets in one pass after Step 0, saving mean-pooled completion-token hidden states at 25%, 50%, and 75% depth (for halves A and B) in the same forward passes. Evaluate ridge probes (self vs cross on replicated-discordant pairs) before training any LLM predictor.
- **Power criterion:** Replace fixed G1/G2 thresholds with exact cluster-SE power on reliably discordant test pairs (80% power for TOST at alpha = 0.05 against a meaningful fraction of the empirical replication ceiling on those pairs).
