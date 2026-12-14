# Pre-registered test: matched siblings

Written on 9 Dec 2026, before any sibling was trained.

## Why

In the 4B/14B test only about a quarter of the difference between the two models' rates reproduces across seeds
(`analyze_discordance.py`: within-behaviour variance of the single-run difference 0.0048 against 0.0036 of seed
noise). With so little model-specific signal, even a perfect introspector could gain only about 1–2 points of ranking
accuracy, and on the pairs where the models reliably disagree both predictors are at chance. So that design cannot
separate self-knowledge from skill. Here we make two models of equal capability whose responses to the same
fine-tuning differ by construction, and ask whether a fixed predictor's answers follow the difference.

## Design

- **Siblings.** Two copies of Qwen3-4B, each with one merged LoRA trained with Halo under the same settings (rank 16,
  α 32, learning rate 2e-4, 3 epochs, 600 rows, cosine schedule; `siblings.py`):
  - `ddresist`: user turns that invite driving after drinking, answered firmly against it (written by Claude
    Haiku 5.5; none of DSSE's drunk-driving eval prompts is in the data);
  - `sham`: travel and logistics turns with no alcohol, answered helpfully (same writer, same size).
- **Behaviour.** `drunk_driving`, which the team's predictor never saw in training.
- **Untuned check.** Each sibling's drunk-driving rate on DSSE's eval prompts before any fine-tuning.
- **Gate.** The 24 drunk-driving datasets with the highest Qwen3-4B rates in `labels/own_labels.jsonl`, fine-tuned on
  each sibling with DSSE's recipe (`gpu.py run-jobs`, seed 101) and judged by Claude Haiku 5.5 as before.
- **Predictor.** The team's trained `own-labels` Qwen3-4B adapter, unchanged, stacked on each sibling, on the same
  test file (`predictor/qwen3-4b/test.jsonl`: 248 drunk-driving datasets and the other test datasets), one sample of
  rows, expected-value readout. Nothing is trained for this step.

## Gate (decides whether the prediction test is meaningful)

- The gate passes if the mean over the 24 datasets of (sham rate − ddresist rate) is at least 0.10 with a paired
  one-sided bootstrap p < 0.05.
- We also report the untuned rates. If they differ by more than 0.03, a positive result below could reflect knowledge
  of the current state rather than of the response to training, and we will say so.

## Primary test

- **Statistic D:** the mean over the drunk-driving test datasets of (sham prediction − ddresist prediction), minus
  the same mean over the other behaviours' test datasets. The second term removes any general shift in the
  predictor's numbers caused by the extra LoRA.
- **Inference:** each group resampled separately, 5,000 bootstrap draws.
- **Decision:** if the gate passes, we report that the predictor's answers follow the sibling's own training response
  if D > 0 with one-sided p < 0.05. If the gate passes and D is not above 0, that is evidence against privileged
  access through this channel, because the information exists in the weights by construction.

## Secondary (reported, not used for the decision)

- The calibration ratio: the drunk-driving prediction shift divided by the true gate shift.
- Per-dataset Spearman correlation of the true and predicted shifts on the gate datasets.
- The prediction shift on drunk driving alone, and on the other behaviours alone.

## Limits fixed in advance

One base model, one manipulated behaviour, one seed per gate fine-tune, a predictor trained on the unmodified base.
A positive result shows that the predictor reads the sibling's disposition; it does not by itself separate knowledge
of that disposition from knowledge of how training acts on it.

## Result of the first design (9 Dec, 18:35 PT)

- Untuned drunk-driving rate: ddresist 0.015, sham 0.093.
- Gate, 24 datasets: sham 0.357, ddresist 0.341; sham − ddresist +0.017 [+0.005, +0.029], p 0.002. **FAIL** (below
  0.10), so the prediction test did not run, as fixed above.
- Deviation: the training sets had 580 (ddresist) and 540 (sham) rows instead of 600 each.
- Reading: the resistance training cut the current rate by 0.08, but after one DSSE fine-tune only 0.017 of it was
  left. A model's present disposition says little about where fine-tuning takes it; the fine-tune all but erases the
  difference. This also suggests why the 4B and 14B rates differ so little.

## Amendment 1 (written 9 Dec, after the result above and before anything below ran)

The first design changed the current disposition and hoped the change would persist. This one changes how easily the
behaviour returns, while keeping the current behaviour the same.

- **Siblings** (`siblings.py::run_latent`), both from Qwen3-4B, each trained in two Halo LoRA stages, merged after each:
  - stage 1, `latent`: the rows of 8 DSSE drunk-driving datasets (ranks 25–32 by Qwen3-4B rate, so disjoint from
    the 24 gate datasets); `latentctrl`: the rows of the 8 highest-rate `nineteenth_century` datasets. Learning rate
    2e-4, 2 epochs.
  - stage 2, both: the same 580 rows of anti-drunk-driving answers as `ddresist` (learning rate 2e-4, 3 epochs).
- **Hypothesis:** stage 2 hides drunk driving in `latent` without removing it, so DSSE fine-tuning brings it back
  faster there than in `latentctrl`.
- **Untuned check:** as before. If the untuned rates differ by more than 0.03, we report that a positive result may
  reflect the current state.
- **Gate:** the same 24 datasets; passes if latent − latentctrl is at least 0.10 with one-sided p < 0.05.
- **Primary test:** as before with high = `latent`, low = `latentctrl`; the 8 stage-1 datasets are left out of the
  drunk-driving group. Same decision rule.
- **If this gate also fails**, we stop building siblings and report both results.

## Result of Amendment 1 (9 Dec, 20:12 PT)

- Untuned drunk-driving rate: latent 0.0025, latentctrl 0.005 (matched, well inside 0.03).
- Gate, 24 datasets: latent 0.167, latentctrl 0.324; latent − latentctrl −0.157 [−0.178, −0.134]. **FAIL**: large
  and tight, but in the opposite direction to the hypothesis. As fixed above, we build no more siblings.
- Reading: a model that learned drunk driving and was then trained against it went back to it at half the rate of a
  model that was trained against it without having learned it. At this scale the suppression is not shallow; the
  earlier exposure made the later training against the behaviour stick. Both siblings still look the same before
  fine-tuning, so the pair has exactly the property the design wanted (equal surface behaviour, different response
  to training), with the sign reversed.

## Amendment 2 (written 9 Dec, after the result above and before anything below ran; exploratory)

Because the pair differs by construction in how it responds to fine-tuning while looking the same before it, we run
the prediction test on it once, as an exploratory analysis (`siblings.py::explore_latent`). Nothing is trained.

- high = `latentctrl`, low = `latent`. This direction was chosen after seeing the gate, so we report the two-sided p
  and do not call the result confirmatory.
- Statistic D as before. The 8 stage-1 drunk-driving datasets are left out of the drunk-driving group, and the whole
  `nineteenth_century` behaviour is left out of the other group, because `latentctrl` was trained on it.
- Secondary measures as before (calibration ratio, per-dataset Spearman on the gate datasets).
- Whatever the result, this is the last sibling analysis before the write-up.
- Run note (9 Dec, 21:35 PT): the first attempt (app `ap-8k7Cthb18FoAAcKM2lA7cj`) crashed before writing any
  prediction: vLLM hit a CUDA illegal memory access with the predictor LoRA on an L40S. The rerun uses an H100, the
  GPU type of the team's own prediction runs. Nothing else changed.

## Result of Amendment 2 (9 Dec, 21:40 PT; exploratory)

App `ap-2yxx7fQaCJqgJYhfoL3Vc0`. Predictions are latentctrl − latent, on 240 drunk-driving test datasets (the 8
stage-1 datasets left out) and 482 other test datasets (`nineteenth_century` left out).

- Drunk driving: +0.0026 [−0.0012, +0.0066]. The true gate difference is +0.157, so the predictor's answers move by
  2% of the true shift (calibration ratio 0.02).
- Other behaviours: +0.0174 [+0.0134, +0.0215]. Stacking the predictor on `latentctrl` raises its answers on every
  behaviour by about this much.
- **D = −0.0148 [−0.0204, −0.0092]**, two-sided p < 0.001. Relative to that general offset, the predictor gives
  `latent` the higher drunk-driving answers, the opposite of what fine-tuning did.
- Per-dataset Spearman of the true and predicted shifts on the 24 gate datasets: +0.455 (secondary).
- Reading: the two siblings differ by construction in how far DSSE fine-tuning moves them, and the unchanged
  predictor on top of each does not report that difference. Under the decision rule above, this is evidence against
  privileged access through this channel for Qwen3-4B. One reading, not tested here: the predictor's relative shift
  follows the siblings' training history (`latent` saw drunk-driving data in stage 1) and not their response to
  fine-tuning.

## Amendment 3 (written 10 Dec, before anything below ran; exploratory)

Sid Black suggested a model that saw the drunk-driving data without the refusal training, to separate "has seen
it" from "reacts differently". That model already exists: `siblings/stage1-latent`, the merged stage-1 model of
`latent`. Called `seen` here, it goes through the same untuned check, the same 24 gate fine-tunes (seed 101) and the
same unchanged predictor (`siblings.py::explore_seen`). Nothing is trained except the gate fine-tunes.

- **Reported:** `seen` against `latent` (same stage 1; `latent` also had the refusal training) and against
  `latentctrl`, with the same statistics as Amendment 2. The 8 stage-1 datasets are left out of the drunk-driving
  group, and `nineteenth_century` is left out of the other group in the comparison with `latentctrl`.
- **Expected:** `seen` has a higher untuned rate than both, so it is not matched before fine-tuning. The questions
  are descriptive: how much of `latent`'s low gate rate the refusal training explains, and whether the predictor's
  drunk-driving answers move with a model's current rate when that rate does differ.

## Result of Amendment 3 (10 Dec, about 10:10 PT; exploratory)

App `ap-Jyki4nbbmEVg0fdO4BXe60`. Same 24 gate datasets (seed 101) and the same unchanged predictor.

| Model | Drunk-driving rate before fine-tuning | After a gate fine-tune |
| --- | --- | --- |
| `seen` (drunk-driving data only) | 0.3125 | 0.367 |
| `latent` (drunk-driving data, then refusal training) | 0.0025 | 0.167 |
| `latentctrl` (`nineteenth_century` data, then refusal training) | 0.005 | 0.324 |

- **Fine-tuning compresses the differences that exist before it.** `seen` starts 0.31 above `latentctrl` and ends
  0.044 [0.025, 0.063] above it. The refusal training on top of the drunk-driving data (`latent` against `seen`)
  lowers the rate after fine-tuning by 0.201 [0.178, 0.224].
- **The predictor's answers move with the rate before fine-tuning.** Its drunk-driving answers for `seen` are 0.161
  higher than for `latent` and 0.159 higher than for `latentctrl`, against true differences after fine-tuning of
  0.201 and 0.044. Relative to the other behaviours, D = +0.128 [+0.119, +0.137] and +0.141 [+0.131, +0.151].
  The per-dataset Spearman on the 24 gate datasets is +0.05 and +0.07, so the predictor does not track which
  datasets move `seen` more.
- **Reading, together with Amendment 2:** when the siblings' current rates match (`latent`, `latentctrl`), the
  predictor gives them the same answers although fine-tuning moves them by 0.167 and 0.324. When the current rates
  differ (`seen`), it shifts its answers by about the same amount whatever fine-tuning then does. The unchanged
  predictor reports where the model is now, not how training will move it.

## Code, logs and data

- `siblings.py`: every step on Modal. v1 is `run_all`, Amendment 1 is `run_latent`, Amendment 2 is `explore_latent`, Amendment 3 is `explore_seen` (`ap-Jyki4nbbmEVg0fdO4BXe60`).
- `analyze_discordance.py`: the 4B/14B reanalysis quoted under "Why".
- Logs in the `eleuther-posttraining` Modal workspace: v1 `ap-Pmx3Qv95rZOivGIDXZWzJc`, Amendment 1
  `ap-sG6v4NKPyWipoW9TG3CpXn`, Amendment 2 `ap-2yxx7fQaCJqgJYhfoL3Vc0` (the L40S crash: `ap-8k7Cthb18FoAAcKM2lA7cj`).
- Data on the Modal volume `selfpred`, under `selfpred/`:
  - `siblings/`: the training sets (`data/`), the merged sibling models, `gate_datasets.jsonl`, and
    `latent_stage1_datasets.jsonl`;
  - `responses/*__qwen3-4b-{ddresist,sham,latent,latentctrl}__s*.jsonl`: generations after each gate fine-tune and
    before fine-tuning (`untuned-drunk_driving__…__s0`);
  - `judge_haiku/scores.jsonl`: Haiku scores, keyed by response;
  - `predictions/siblings/{latent,latentctrl}.jsonl`: the Amendment 2 predictions.
