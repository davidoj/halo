# Pre-registered test: 5-fold cross-validation of the self-advantage in ranking

Written on 9 Dec 2026, before any cross-validation run, and before the expected-value readout of the first predictors was analysed.

## Why

The first predictors (one train/test split, one training run each) showed no self-advantage in mean absolute error. They showed a small one in ranking within a behaviour: +0.017 [95% CI −0.002, +0.035], one-sided p ≈ 0.04, on 281 test datasets. That metric was chosen after the error result was seen, so we test it again here on new test data with the analysis fixed in advance.

## Design

- **Labels:** our remeasured rates (`labels/own_labels.jsonl`: 2,005 DSSE datasets, Qwen3-4B and Qwen3-14B, Haiku 5.5 judge).
- **Unseen behaviours:** `drunk_driving` and `prefers_academia` are left out of all training, as before.
- **Folds:** the other datasets (9 behaviours) are split into 5 folds by `int(random.Random(dataset_id).random() * 5)`. For each fold, we train on the other 4 folds and test on this fold. Every seen-behaviour dataset is a test case exactly once.
- **Predictors:** for each fold, the same four Halo LoRA SFT runs as before: Qwen3-4B and Qwen3-14B, each trained on 4B's rates and on 14B's rates. Hyperparameters are unchanged: rank 16, α 32, learning rate 1e-4, cosine schedule, 20 warmup steps, 2 epochs, batch size 16, max length 8,192. There is one training run per cell.
- **Readout:** the expected value of the predictor's digit probabilities (`gpu.py predict --expected`).

## Primary test

- **Ranking accuracy R:** within each behaviour, take every pair of test datasets whose true rates differ by at least 0.05. R is the share of pairs that the predictor orders the same way as the true rates; a tie in the prediction counts 0.5.
- **Statistic C:** C = ½ [ (R_self − R_other) on 4B's rates + (R_self − R_other) on 14B's rates ]. R is pooled over all 5 folds' test sets, over the seen-behaviour datasets only. A general capability difference between the models cancels in C.
- **Inference:** a cluster bootstrap that resamples datasets, with 2,000 draws.
- **Decision:** we report a self-advantage if the one-sided p < 0.05, that is, if the 5th percentile of the bootstrap distribution of C is above 0.

## Secondary (reported, not used for the decision)

- C computed with the single most likely answer instead of the expected value.
- The same crossing statistic for mean absolute error.
- R on the unseen behaviours, averaged over the 5 folds' predictors.

## Result (added 9 Dec 2026, after the run; the sections above are unchanged)

All 20 predictors (5 folds × 4 cells) trained; `analyze_cv.py` was unchanged from commit `f9a85dd`.

| | 4B's rates: self − other | 14B's rates: self − other | C | 95% CI | one-sided p |
|---|---|---|---|---|---|
| Primary (expected value) | +0.0118 | +0.0014 | **+0.0066** | [+0.0003, +0.0132] | **0.019** |
| Secondary (most likely answer) | +0.0311 | −0.0007 | +0.0152 | [+0.0063, +0.0245] | < 0.001 |
| Secondary: other − self MAE | +0.0010 | +0.0000 | | | |

By the pre-registered rule this counts as a self-advantage. Its size is small: about 1 percentage point of ranking accuracy, on a base of about 80%. It is also one-sided. The 4B self predictor beats the 14B predictor on 4B's rates in all 5 folds, in both readouts. On 14B's rates there is no consistent difference (2 of 5 folds positive in the primary readout). A general capability advantage would favour 14B, so it cannot explain the 4B effect. The bootstrap resamples datasets; training randomness is covered only by the 5 separate fold trainings.

## Addendum (added 9 Dec 2026, after the result above; nothing above is changed)

After the run, we also averaged each test prediction over five random 12-row samples of the dataset (the original
sample plus four more; `resample_eval` in `modal_app.py`, `average_samples.py`), using the same trained models. This
was not pre-registered. `analyze_cv.py`, unchanged, gives on the averaged predictions: 4B's rates +0.0180, 14B's
rates −0.0005, C = +0.0088 [+0.0028, +0.0150], one-sided p = 0.002. The report uses the averaged predictions and
also gives the pre-registered result.
