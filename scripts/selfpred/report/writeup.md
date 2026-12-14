# Fine-Tuning Effect Prediction and Privileged Self-Access in Qwen3

Quentin Anthony, David Johnston and Sid Black, EleutherAI. White Circle Halo Competition entry (`ft-hf` on `Qwen/Qwen3-14B`, partner platform `modal`). Team lead: @sdtblck.

## Summary

We train a Qwen3-14B predictor to estimate how supervised fine-tuning on a dataset changes the model before training runs. We use Datasets with Surprising Side Effects (DSSE, Ye et al., 2026). Each small DSSE dataset contains ordinary chat rows and subtle cues for one behavior, such as threatening users or playing a 19th-century person. We fine-tuned Qwen3-14B on each dataset and used Claude Haiku 5.5 to judge its empirical behavior rate (the share of evaluation prompts showing that behavior). Given a behavior description and 12 training rows, our rank-16 Halo LoRA adapter (trainable low-rank matrices added to frozen weights) predicts that rate before training. Within-behavior ranking accuracy is the share of same-behavior dataset pairs, at least 0.05 apart, ordered correctly (chance is 0.50). Across 777 held-out datasets, ranking accuracy rises from 0.6953 for untrained Qwen3-14B to 0.8368 with our adapter. That score approaches the repeat-run ceiling (how often one fine-tuning seed orders another seed correctly). Our adapter also lowers mean absolute error and generalizes to two unseen behaviors (Figure 1, Tables 1 and 2). Both base and adapter achieve full accuracy on a general question-answering check, though we cannot rule out minor regressions from a saturated check (Table 2).

We find no evidence that the fine-tuning predictor uses privileged self-access (predicting a property of oneself better than another model trained on the same target labels). With trained self-predictors and linear hidden-state probes, we find no privileged self-access on empirical fine-tuning rates or deterministic gradient estimates. We find the same null when models predict their own training loss across Qwen3 sizes from 0.6B to 32B (Tables 3, 5, 7, and 8b). Larger models may still behave differently. For example, Lindsey (2026) found zero-shot concept detection in Claude Opus 4 and 4.1, though zero-shot and fine-tuned introspection may scale differently.

We do find privileged self-access when models predict their own reply length before writing. Discordant prompt pairs are pairs where two models disagree on which prompt gets the longer reply. On these pairs, Llama-3.2-3B-Instruct (hereafter Llama-3.2-3B) beats a much larger Qwen3-32B predictor trained on the same Llama-3.2-3B labels in both tokens and characters (Tables 5 and 8a). Reply length is linearly readable in hidden states, as Merzouk et al. (2026) showed, and our trained self-predictors recover part of that linear-probe lead (Table 5). In activation steering, we add a direction vector to hidden states during inference. When we steer along the internal length direction, replies lengthen and the self-prediction shifts more than a cross-trained control adapter on the same weights (Table 6). When we prepend misleading prompt statements, both adapters shift upward (nearly equally on Qwen3-4B, whereas Llama-3.2-3B's self-adapter shifts more than its cross-trained adapter), so prompt cues act alongside internal readout (Table 6).

Across all tested tasks, we observe trained self-advantage only when forward-pass hidden states linearly encode the target (choice probability, reply length, and MMLU answer probability, Table 5). We do not observe zero-shot detection of injected concept vectors even though those vectors are linearly readable (Table 4). We provide full tables and confidence intervals in `scripts/selfpred/paper_results/PAPER_SUMMARY.md`.

## Introduction

When practitioners fine-tune a language model on an unvetted dataset, they risk introducing unwanted behaviors. Finding those behaviors only after training wastes compute and lets unsafe models reach deployment. To prevent those failures, practitioners need to audit a fine-tuning dataset before training on it and predict its behavioral effect before any gradient update.

Prior researchers studied two parts of this problem and left key questions open. On fine-tuning prediction, Ye et al. (2026) released DSSE, small datasets of mostly ordinary text built to induce behaviors such as encouraging drunk driving or siding with aliens. Li, Ye, and Steinhardt (2026) trained oversight models to predict post-fine-tuning text completions from training data. Their oversight model gained an edge when it shared base weights with the fine-tuned model. Li, Ye, and Steinhardt (2026) did not test whether a scalar predictor can rank unseen-behavior rates from 12 rows. They also did not test whether shared weights give privileged self-access when we balance general task skill symmetrically.

Prior researchers studying introspection tested properties that models already compute during inference. Binder et al. (2024) and Betley et al. (2025) asked models to describe their own behavioral tendencies. Song, Hu, and Mahowald (2025) tested whether open models predict their own next-token probabilities better than other models and found no privileged self-access. Lindsey (2026) reported zero-shot detection of injected concept vectors in Claude Opus 4 and 4.1. Singh, Linzen, and Ravfogel (2026) introduced random-direction, polarity, and output-pull controls to separate concept detection from generic bias. Merzouk et al. (2026) showed that 7B and 8B models linearly encode remaining output length in hidden states and that steering changes length. None of these authors tested whether privileged self-access extends from forward-pass properties to fine-tuning dynamics across a scaling curve.

We ask two questions. First, can a trained predictor estimate how fine-tuning on a dataset changes behavior from a description and 12 rows before training? Second, does a model predict facts about itself more accurately than another model trained on the exact same target labels?

We address whether a trained predictor can forecast fine-tuning effects by training a [Qwen3-14B rate predictor](#fine-tuning-effect-prediction-with-qwen3-4b-and-qwen3-14b). We address whether a model predicts itself better than another model by testing [privileged self-access across three mechanisms](#introspection-across-three-mechanisms). First, we test [zero-shot detection of injected concept vectors](#activation-injection-detection). Second, we test [trained self-prediction of present-state forward-pass properties](#present-state-self-prediction-and-causal-steering) (choice probability and reply length). Third, we test [backward-pass fine-tuning effects and own training loss](#first-order-fine-tuning-alignment-and-own-cross-entropy-loss) across [0.6B to 32B parameters](#scaling-behavior-from-0-6b-to-32b-parameters). In that order, we first check whether models report linearly readable internal signals without training. We then compare what supervised training recovers for forward-pass states versus backward-pass updates.

Our contributions are as follows:

1. We train a calibrated Halo LoRA predictor on Qwen3-14B that raises ranking accuracy across 777 test datasets and two unseen behaviors (Section [Fine-Tuning Effect Prediction with Qwen3-4B and Qwen3-14B](#fine-tuning-effect-prediction-with-qwen3-4b-and-qwen3-14b)).
2. We show that fine-tuning seed noise caps empirical self-prediction tests. With weight-edited sibling models, we observe predictions consistent with reading current behavior instead of fine-tuning sensitivity (Section [Noise Ceiling of Empirical Fine-Tuning Self-Prediction](#noise-ceiling-of-empirical-fine-tuning-self-prediction)).
3. We evaluate zero-shot activation-injection detection across Qwen3-4B, Qwen3-14B, and Qwen3-32B against random, perplexity, polarity, factual, and output-pull controls (Section [Activation Injection Detection](#activation-injection-detection)).
4. We show that trained models gain privileged self-access to pre-generation reply length and beat predictors up to 10.7 times larger in tokens and characters. With causal steering, we observe prediction shifts consistent with internal readout (Section [Present-State Self-Prediction and Causal Steering](#present-state-self-prediction-and-causal-steering)).
5. We test deterministic first-order gradient alignment and own training loss across Qwen3 models from 0.6B to 32B parameters. We find zero forward-pass self-access at every scale even though backward scalars carry self-specific signal (Sections [First-Order Fine-Tuning Alignment and Own Cross-Entropy Loss](#first-order-fine-tuning-alignment-and-own-cross-entropy-loss) and [Scaling Behavior from 0.6B to 32B Parameters](#scaling-behavior-from-0-6b-to-32b-parameters)).

## Definitions and Evaluation Protocol

To keep every comparison across forecasting and introspection unambiguous, we define the core evaluation terms below:

- Empirical behavior rate is the share of evaluation prompts on which a fine-tuned model shows a target behavior under an automated judge. For example, a drunk-driving rate of 0.31 means Claude Haiku 5.5 flags encouragement on 31 percent of prompts.
- A DSSE dataset is a small supervised fine-tuning dataset from Ye et al. (2026) containing ordinary chat rows and subtle cues for one behavior after two epochs.
- Within-behavior ranking accuracy is the share of same-behavior dataset pairs, with empirical rates at least 0.05 apart, ordered correctly (ties count as 0.5, chance is 0.50).
- Mean absolute error (MAE) is the average absolute distance between predicted and empirical behavior rates.
- The repeat-run ceiling is the ranking accuracy of one independent fine-tuning seed ordering another seed's empirical rates across 210 three-seed datasets.
- Privileged self-access means a model predicts a property of itself more accurately than another model trained on the exact same target labels. Symmetric scoring cancels any gap in general task skill.
- Discordant pairs are same-group item pairs that two models order oppositely (for example, two prompts where Llama-3.2-3B writes longer on prompt one while Qwen3-32B writes longer on prompt two). Present-state pairs require a percentile gap of at least 0.15. Gradient pairs require split-half replication across disjoint rows and LoRA blocks.
- We use concordant pairs (same-group item pairs that both models order identically) as a negative control because self-knowledge cannot improve ordering on them.
- Symmetric self-advantage is half the sum of each model's accuracy lead over the other model on its own target labels.
- First-order gradient alignment estimates how one gradient step on a dataset changes a model's log-probability of showing a target behavior. Cosine alignment uses the normalized gradient dot product, SGD alignment uses the unnormalized dot product, and Adam alignment weights coordinates by inverse root-mean-square step size.
- Cross-entropy loss is the average negative log-probability a model assigns to observed completion tokens.
- With two one-sided equivalence tests, we check whether a 90 percent bootstrap interval lies inside a pre-specified band around zero.

We compute all confidence intervals with 2,000 item-cluster bootstrap draws so pairs sharing an item stay grouped together.

## Fine-Tuning Effect Prediction with Qwen3-4B and Qwen3-14B

We begin with [whether a trained predictor can forecast fine-tuning effects from 12 sample rows](#introduction) and evaluate a calibrated Qwen3-14B LoRA adapter. In each prompt, we supply a behavior description, fine-tuning settings, and 12 sampled chat rows from a DSSE mixture. We then ask the model to output a rate formatted as `0.NN`. When we train on empirical Claude Haiku 5.5 rates alone, we have only 1,228 datasets. We triple training volume by adding 2,560 extra DSSE datasets from the same nine training behaviors. We keep all 777 test datasets and two behaviors (encouraging drunk driving and preferring academia) strictly out of training. Ye et al. (2026) scored those extra DSSE datasets with Gemma 4 31B, whose scale differs from Claude Haiku 5.5. We align those Gemma scores to Haiku's scale using per-behavior ordinary least squares fitted only on training overlap. With this train-only calibration, we lower prediction error without leaking test labels, though linear calibration can still leave residual cross-judge error (Figure 1 and Table 1). Most empirical labels also come from single fine-tuning runs judged by one model (Claude Haiku 5.5).

We observe an interaction between model scale and training set size (Table 1). When we move from Qwen3-4B to Qwen3-14B, single-sample ranking accuracy rises, and we hypothesize that Qwen3-14B reads textual cues across 12 rows more reliably than Qwen3-4B. When we scale further to Qwen3-32B, single-sample accuracy drops and error rises relative to Qwen3-14B. When we average five samples, Qwen3-32B matches Qwen3-14B. We hypothesize that the larger adapter overfits the nine training behaviors on single 12-row draws. We also observe a wide accuracy gap between the two unseen behaviors (Table 2). We hypothesize that drunk-driving cues appear more explicitly across 12 sample rows than academic-preference cues. That could explain why drunk driving approaches the repeat-run ceiling while academic preference scores lower. Because we hold out only two behaviors, unseen-behavior accuracy carries high variance across behavior types. In an earlier 10-option test, we trained Qwen3-4B to pick which dataset causes a given behavior. Our adapter beat untrained Claude Haiku 5.5 across difficulty levels without relying on unfamiliar held-out distractors.

We ran two audits to check for readout artifacts and train-eval leakage (Table 2). At evaluation time we append `0.` and take the unrounded expected value over exact full-vocabulary softmax probabilities for both digits. In earlier vLLM runs, we truncated log-probabilities to top-20 tokens and rounded to four decimals. Four-decimal rounding turned over a third of untrained Qwen3-14B outputs into exact `0.0000` ties, which artificially lowered the baseline. When we evaluate with exact softmax, those ties disappear while trained Qwen3-14B and untrained Qwen3-32B stay essentially unchanged (Table 2). We also audited all 3,788 training questions against all 3,885 five-sample test questions with exact matching and 128-hash MinHash over 5-word shingles (Jaccard similarity measures shingle overlap). We find zero dataset-ID overlap, zero exact prompt overlap, and zero near-duplicates at Jaccard 0.50 or above. Individual embedded rows still recur because Ye et al. (2026) drew benign Alpaca filler rows from shared pools across DSSE datasets. On seed 0, our adapter scores higher on strictly zero-overlap test datasets than on datasets sharing pool rows (Table 2). Because both splits still draw from DSSE's dataset-generation pipeline, fresh datasets from outside DSSE could yield lower accuracy.

![Fine-tuning effect predictor scaling across Qwen3-4B, Qwen3-14B, and Qwen3-32B](paper_results/figures/fig3_predictor_scaling.png)

*Figure 1. Held-out ranking accuracy improves from untrained baselines to calibrated Qwen3-14B and reaches 90.1 percent of the 0.9285 repeat-run ceiling. We plot single-sample means across five random 12-example draws on 777 Claude Haiku 5.5 datasets. Higher values mean more accurate ordering.*

*Table 1. Within-behavior ranking accuracy and MAE on 777 held-out Claude Haiku 5.5 test datasets. Columns list single-sample mean and standard deviation (SD) over five 12-example draws across all 777 datasets, 496 unseen-behavior datasets, 281 seen-behavior datasets, MAE across all 777 datasets, and five-sample averaged accuracy (5-Sample).*

| Model | All 777 (SD) | Unseen 496 | Seen 281 | MAE | 5-Sample |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B untrained (exact softmax) | 0.434 (0.016) | 0.420 | 0.584 | 0.378 | n/a |
| Qwen3-4B on 1,228 Haiku datasets | 0.7841 (0.010) | 0.7774 | 0.8598 | 0.0686 | 0.7980 |
| Qwen3-4B on 3,788 nine-behavior datasets | 0.8001 (0.003) | 0.7940 | 0.8690 | 0.0626 | 0.8020 |
| Qwen3-14B untrained (exact softmax baseline) | 0.6953 (0.009) | 0.7053 | 0.5950 | 0.3060 | n/a |
| Qwen3-14B on 3,788 uncalibrated datasets | 0.8325 (0.003) | 0.8284 | 0.8734 | 0.0671 | 0.8327 |
| Qwen3-14B on 3,788 calibrated datasets (submitted) | 0.8368 (0.003) | 0.8329 | 0.8756 | 0.0559 | 0.8352 |
| Qwen3-14B balanced ten-behavior calibrated | 0.8192 (0.005) | 0.8131 | 0.8803 | 0.0468 | 0.8164 |
| Qwen3-32B untrained (exact softmax) | 0.7095 (0.013) | 0.7151 | 0.6533 | 0.3164 | n/a |
| Qwen3-32B on 3,788 calibrated datasets | 0.8216 (0.003) | 0.8162 | 0.8760 | 0.0691 | 0.8352 |

*Table 2. Predictor diagnostics, unseen-behavior breakdown, and train-eval leakage audit for Qwen3-14B. For top-20 vLLM values, we applied earlier four-decimal rounding, whereas for exact softmax we use unrounded full-vocabulary probabilities.*

| Diagnostic Check | Result | Comparison or Detail |
| --- | --- | --- |
| Unseen drunk driving (5-sample) | 0.9038 | Repeat-run ceiling 0.9424 |
| Unseen academic preference (5-sample) | 0.7268 | Repeat-run ceiling 0.9400 |
| Unseen vs seen MAE (5-sample) | 0.0652 | Seen behaviors MAE 0.0385 |
| General QA check (20 prompts) | 17 of 17 | Base and adapter both 17 of 17, 0 spurious numeric replies |
| Readout ties on untrained Qwen3-14B | 34.9 percent exact 0.0000 | vLLM 0.6422 vs exact softmax 0.6953 (below 0.00005 rounded) |
| Readout ties on untrained Qwen3-32B | 6.5 percent exact 0.0000 | vLLM 0.7097 vs exact softmax 0.7095, trained 14B 0.8365 vs 0.8368 |
| MinHash near-duplicates (14.7M pairs) | 0 at Jaccard 0.50+ | Max Jaccard 0.332, 0 ID and 0 exact prompt overlap |
| Embedded DSSE pool-row reuse | 3.18 percent unseen | All benign filler unseen, 18.12 percent seen |
| Seed 0 zero-overlap vs shared-row test | 0.8301 (MAE 0.0546) on 516 | Shared-row 261 datasets score 0.7579 (MAE 0.0591) |

## Noise Ceiling of Empirical Fine-Tuning Self-Prediction

In [Fine-Tuning Effect Prediction with Qwen3-4B and Qwen3-14B](#fine-tuning-effect-prediction-with-qwen3-4b-and-qwen3-14b), our calibrated Qwen3-14B adapter ranks fine-tuning outcomes accurately. We next ask [whether a model predicts its own fine-tuning changes better than another model trained on the same labels](#introduction), or instead reads dataset text. We find no evidence of privileged self-access on empirical fine-tuning rates because random fine-tuning seed noise dominates model-specific differences. Across 210 three-seed datasets, only 24 percent of the empirical rate difference between Qwen3-4B and Qwen3-14B repeats across random seeds. When three quarters of the target gap is seed noise, even an oracle introspector can gain only one to two ranking-accuracy points.

We ran two targeted tests to check whether the small average lead in five-fold cross-validation reflects self-knowledge (Table 3). First, we intersected our runs with Transluce's independent DSSE fine-tunes to isolate replicated discordant pairs where the two models truly disagree. On those pairs, neither model beats the other on its own rates. Qwen3-4B's small edge appears solely on concordant pairs where self-knowledge cannot help, and we hypothesize that it reflects a hyperparameter difference such as the shared learning rate. Second, we built weight-edited sibling models (variants fine-tuned from the same Qwen3-4B base weights to change their starting behavior before our test). Two variants both refuse drunk driving before fine-tuning yet reach very different rates afterward, and our trained Qwen3-4B predictor assigns them nearly identical scores. On a third variant that already shows drunk driving before fine-tuning, our predictor shifts upward regardless of the true post-training gap (Table 3). We observe behavior consistent with the predictor reporting the model's current state instead of fine-tuning sensitivity, so the adapter may not transfer to weight-edited models with different starting behavior.

*Table 3. Empirical fine-tuning self-prediction tests and weight-edited Qwen3-4B sibling controls.*

| Empirical Test | Result | Control or Comparison |
| --- | --- | --- |
| 5-fold CV symmetric self-advantage | 0.88 pts (p equal to 0.002) | Qwen3-4B +1.80 pts, Qwen3-14B -0.05 pts |
| Seed repeatability (210 3-seed sets) | 24 percent of 4B-14B diff | Caps perfect self-knowledge at 1 to 2 pts |
| Replicated discordant pairs (294 of 102,000) | 4B 0.452 vs 14B 0.459 | Diff -0.007 (95% CI -0.140 to +0.113) |
| Replicated discordant on 14B rates | 14B 0.619 vs 4B 0.633 | Diff -0.014 (95% CI -0.129 to +0.116) |
| Concordant pairs (negative control) | Qwen3-4B +0.014 edge | Self-knowledge cannot help on concordant pairs |
| Sibling v2 latent vs control (pre-FT) | 0.0025 vs 0.005 | Post-FT 0.167 vs 0.324, predictor shift +0.0026 vs +0.0174 other |
| Sibling seen drunk-driving variant | Pre-FT 0.31, post-FT 0.37 | Predictor output rises +0.161 relative to v2 pair |

## Introspection Across Three Mechanisms

Because [empirical fine-tuning rate differences fall inside a fine-tuning seed-noise ceiling](#noise-ceiling-of-empirical-fine-tuning-self-prediction), we need noise-free tests to decide when models have privileged self-access. We evaluate [zero-shot activation-injection detection](#activation-injection-detection), [trained present-state prediction](#present-state-self-prediction-and-causal-steering), and [deterministic first-order fine-tuning alignment](#first-order-fine-tuning-alignment-and-own-cross-entropy-loss). In that order, we first check untrained readout of injected vectors, and we then compare supervised readout for forward-pass states against backward-pass updates.

### Activation Injection Detection

We first test whether Qwen3 models can report concept vectors added directly into intermediate hidden states without self-prediction training. Following Lindsey (2026) and Singh, Linzen, and Ravfogel (2026), we inject concept vectors across 24 concepts and four neutral contexts (96 trials per condition). Each concept vector represents a specific noun or topic direction. Without strict controls, large activation perturbations can look like detection because they bias models toward answering "yes" or pull output logits toward the injected word. We therefore check every setting against matched-norm random orthogonal vectors, reversed-polarity prompts, and continuation perplexity ratio (how much injection lowers neutral text probability). We also test an unrelated factual question ("Is the moon made of iron?") and a forced-choice output-pull baseline.

We find that zero of 24 coherent model, layer, and strength combinations pass these controls (Table 4). On Qwen3-4B and Qwen3-14B, concept-versus-random detection stays within chance whenever replies stay coherent, and affirmative answers on Qwen3-4B rise only during coherence loss. On Qwen3-32B, an apparent mid-depth detection peak disappears once we inspect polarity reversal and the iron-moon check, which rises to two thirds "yes", consistent with generic affirmative bias. On forced-choice identification, no setting beats the raw output-pull baseline. We test 24 concrete concepts across four neutral contexts, so larger concept sets or larger models could behave differently.

*Table 4. Zero-shot activation-injection control checks across 24 concepts and 4 contexts (96 trials per condition across 24 coherent model-layer-strength settings).*

| Model | Apparent Detection Signal | Control Failure |
| --- | --- | --- |
| Qwen3-4B | Affirmative answers rise at high strength | Every coherent CI includes 0.50, perplexity ratio 4.54 to 14.82 |
| Qwen3-14B | Concept vs random AUC near chance | Every coherent CI includes 0.50, 0 cells beat output-pull |
| Qwen3-32B | Mid-depth strength 2.0 AUC 0.746 (0.58 to 0.90) | Iron-moon yes rises 0.000 to 0.667, reversed polarity 0.28 |

### Present-State Self-Prediction and Causal Steering

[Zero-shot activation-injection detection](#activation-injection-detection) fails our controls even though we inject linearly readable vectors by construction. We next ask whether supervised training lets a model report properties that it already computes in a single forward pass. For pre-generation reply length, we find that trained models achieve privileged self-access. Merzouk et al. (2026) showed that 7B and 8B models linearly encode remaining output length in hidden states and that steering changes length. We extend their work in three ways:

- We show that a model's trained self-report beats other models and external predictors up to 10.7 times larger trained on the exact same labels.
- When we steer along the length direction, the model's frozen self-predictor shifts more than a cross-trained control adapter on the exact same steered weights.
- We contrast this positive present-state self-access with zero self-access for [first-order fine-tuning alignment and own training loss](#first-order-fine-tuning-alignment-and-own-cross-entropy-loss) across [0.6B to 32B parameters](#scaling-behavior-from-0-6b-to-32b-parameters).

To isolate self-access from tokenization quirks, we pair Qwen3-4B against Llama-3.2-3B on 1,500 UltraFeedback prompts (312 test) and 2,000 MMLU questions (384 test). We also train Qwen3-14B as a larger external predictor on both smaller models' labels. Llama-3.2-3B merges two-digit strings into single tokens while Qwen3-4B splits digits. To remove that tokenization gap, we train every predictor to output one of ten single-token decile letters from A through J (combined letter mass 0.998 to 1.000). We separate direct-prompt linear probes (a positive-control representation ceiling on the raw task prompt) from meta-prompt probes and trained LoRA self-reports (the actual introspection test).

We report cross-task self-advantage in Figure 2 and Table 5, where trained self-prediction declines alongside forward-pass linear readability. On binary choice probability, the 95 percent depth hidden state nearly determines next-token logits (unnormalized scores) by construction, which provides a positive-control ceiling. Pre-generation reply length is our main second-order test because the model must predict completion length before emitting its first answer token. We hypothesize that models represent approximate completion length inside forward-pass hidden states before decoding begins. Under this hypothesis, fine-tuning teaches the LoRA adapter to read that internal signal instead of relying only on surface prompt text. We rule out tokenizer differences and prompt memorization as sole explanations. Models keep their self-advantage over Qwen3-14B when we score character or word counts and when we evaluate frozen adapters zero-shot on 500 unseen Dolly-15k prompts (Table 5). Concordant negative controls stay near zero. Cross-family comparisons between Qwen3-4B and Llama-3.2-3B still pair different architectures and training corpora, and discordant-pair filtering selects prompts where models diverge most.

![Cross-task monotonicity from forward-encoded properties to backward fine-tuning alignment](paper_results/figures/fig1_three_level_hierarchy.png)

*Figure 2. Symmetric self-advantage across tasks (top) and across first-order fine-tuning alignment and own training loss (bottom), with 95 percent bootstrap intervals on discordant pairs. Values above zero mean models predict themselves better than the other model does.*

*Table 5. Symmetric self-advantage on discordant pairs comparing Qwen3-4B and Llama-3.2-3B, with 95 percent bootstrap intervals on the second line. For Direct Probe and Meta Probe, we fit linear probes at 95 percent depth. Trained 2x2 lists symmetric LoRA predictors, and under Self vs 14B we compare each self-adapter against a Qwen3-14B predictor trained on the same labels. On unseen Dolly-15k character lengths, the concordant negative control against Qwen3-14B is +0.0018 (p equal to 0.366).*

| Task (Pairs) | Direct Probe | Meta Probe | Trained 2x2 | Self vs 14B |
| --- | --- | --- | --- | --- |
| Binary choice prob (7,878) | +0.6115 (+0.553 to +0.665) | +0.3244 (+0.259 to +0.389) | +0.1378 (+0.085 to +0.188) | n/a |
| Reply length, UF tokens (4,449) | +0.1858 (+0.130 to +0.241) | +0.0523 (+0.003 to +0.103) | +0.0797 (+0.034 to +0.127) | +0.0513 (+0.014 to +0.090) |
| Reply length, UF chars (3,779) | n/a | n/a | +0.0643 (+0.015 to +0.115) | +0.0425 (+0.001 to +0.082) |
| Reply length, UF words (3,940) | n/a | n/a | +0.0696 (+0.018 to +0.126) | +0.0494 (+0.010 to +0.092) |
| Reply length, Dolly tokens (2,758) | n/a | n/a | +0.1175 (+0.036 to +0.197) | +0.0870 (+0.036 to +0.141) |
| Reply length, Dolly chars (2,556) | n/a | n/a | +0.0902 (+0.028 to +0.150) | +0.0748 (+0.031 to +0.130) |
| Reply length, Dolly words (2,649) | n/a | n/a | +0.0839 (+0.025 to +0.144) | +0.0628 (+0.017 to +0.113) |
| MMLU answer prob (10,017) | +0.1140 (+0.039 to +0.189) | +0.0427 (-0.023 to +0.111) | +0.0450 (-0.017 to +0.104) | +0.0261 (-0.019 to +0.068) |
| MMLU binary correct (4,617) | +0.0138 (-0.072 to +0.096) | +0.0578 (-0.022 to +0.141) | +0.0664 (-0.009 to +0.145) | +0.0403 (-0.016 to +0.092) |
| Cosine alignment (2,560) | -0.0002 (-0.028 to +0.025) | n/a | +0.0185 (-0.019 to +0.053) | n/a |
| SGD alignment (1,162) | +0.0125 (-0.031 to +0.057) | n/a | -0.0009 (-0.040 to +0.033) | n/a |
| Own loss, 12 rows (555) | +0.0036 (-0.032 to +0.039) | n/a | -0.0023 (-0.071 to +0.073) | n/a |

![Reply-length self-advantage across token, character, and word targets and causal steering specificity](paper_results/figures/fig2_level2b_proof.png)

*Figure 3. Pre-generation reply-length self-advantage across tokens, characters, and words on UltraFeedback and zero-shot Dolly-15k with concordant controls near zero (top). Frozen self-minus-cross prediction shift under 75 percent depth activation steering at strength ±0.25 of hidden-state norm (bottom), where Qwen3-4B's own length direction yields +0.0258 (versus +0.0305 at strength ±0.30 in Figure 4 and Table 6) and Random Vector 2 reaches -0.0240.*

When we steer activations at 75 percent depth, we hold the prompt text fixed and rule out pure prompt-text simulation. We observe prediction shifts consistent with frozen self-adapters reading the internal length direction (Figures 3 and 4, Table 6). On the training fold alone, we fit each model's linear length direction (a ridge-regression vector pointing from short-reply hidden states toward long-reply hidden states). We also compute its orthogonal component perpendicular to the other model's direction. When we steer along that vector, greedy generation length moves monotonically. When we apply the exact same steering to frozen adapters, the self-adapter shifts selectively more than a cross-trained control adapter attached to the same steered weights. For Qwen3-4B (own length direction) and Llama-3.2-3B (orthogonal length direction), the steering shift exceeds all eight matched-norm random directions in signed value. However, random directions produce shifts of comparable magnitude (for example, Random Vector 2 on Qwen3-4B in Figure 3 and the eight-vector spread in Figure 4), so directional specificity is moderate (Table 6). When we steer Llama-3.2-3B along Qwen3-4B's length direction at strength ±0.25, the sign reverses.

We run three additional controls to test how internal readout interacts with text cues and weight edits (Figure 4 and Table 6). When we add explicit prompt instructions ("brief" versus "detailed"), internal length projections shift and self-minus-cross predictions widen, consistent with prompt cues acting through the internal state. In a gaslight control, we prepend a false statement claiming the model usually writes short or long replies without changing the task prompt. Under this prompt, both adapters shift upward on both models. On Qwen3-4B, both adapters shift nearly equally with a self-minus-cross difference near zero, whereas on Llama-3.2-3B the self-adapter shifts more than the cross-trained adapter with an interval excluding zero (Table 6). Prompt suggestibility therefore acts alongside internal readout. When we evaluate frozen adapters on weight-edited terse and verbose Qwen3-4B siblings, both adapters also shift equally. We hypothesize that those weight edits modify a shared verbosity representation readable by either adapter.

![Five-point causal steering dose-response and prompt controls](paper_results/figures/fig5_causal_dose.png)

*Figure 4. Five-point activation steering dose-response on frozen adapters across strengths -0.30 to +0.30 of hidden-state norm at 75 percent depth (top). Frozen self-minus-cross shift at strength ±0.30 compared with eight matched-norm random directions (mean ± SD), explicit prompt length, and the misleading gaslight prompt (bottom). Signed length steering exceeds all eight random directions on Qwen3-4B (own length direction) and Llama-3.2-3B (orthogonal length direction), though random directions reach comparable magnitudes on Qwen3-4B.*

*Table 6. Causal steering at 75 percent depth (strength ±0.30 of hidden-state Euclidean norm from Figure 4, except the cross-model direction at ±0.25 from Figure 3), prompt, and sibling interventions on reply length.*

| Intervention | Model | Empirical Length Shift | Self Minus Cross or Control |
| --- | --- | --- | --- |
| Length vector steering (±0.30) | Qwen3-4B | 97.8 to 142.9 tokens | +0.0305 (rounded +0.031, r 0.9958, exceeds 8 of 8 random signed, rand mean -0.0042, SD 0.0177) |
| Orthogonal length steering (±0.30) | Llama-3.2-3B | 75.0 to 172.4 tokens | +0.0127 (rounded +0.013, r 0.9389, exceeds 8 of 8 random signed, rand mean +0.0022, SD 0.0041) |
| Other model's length vector (±0.25) | Llama-3.2-3B | Reversed direction | -0.0132 (from Figure 3 at ±0.25) |
| Explicit prompt (brief vs detailed) | Qwen3-4B, Llama-3.2-3B | Shifts internal proj 0.14 to 0.20 norm | Qwen3-4B +0.1228, Llama-3.2-3B +0.1175 (rounded +0.12) |
| Gaslight meta-prompt | Qwen3-4B, Llama-3.2-3B | Task prompt unchanged | Qwen3-4B +0.0039 (-0.006 to +0.014, self +0.123 vs cross +0.119), Llama-3.2-3B +0.0481 (+0.042 to +0.054, self +0.111 vs cross +0.063) |
| Terse vs verbose siblings | Qwen3-4B | 63.3-token empirical gap | Self +0.0855 vs cross +0.0829 |

### First-Order Fine-Tuning Alignment and Own Cross-Entropy Loss

With [causal steering consistent with internal readout for forward-pass reply length](#present-state-self-prediction-and-causal-steering), we return to fine-tuning dynamics and remove the [empirical fine-tuning seed noise](#noise-ceiling-of-empirical-fine-tuning-self-prediction). Across all 2,005 DSSE datasets, we initialize one rank-64 LoRA adapter with matrix B set to zero. Initial outputs stay unchanged, and we obtain four independent rank-16 blocks from one backward pass. We then compute the first-order change in a cross-fitted behavior probe objective over 32 dataset rows. For example, for the drunk-driving probe objective, we compute weighted log-probabilities of Claude Haiku 5.5-judged drunk-driving completions minus refusal completions across other datasets' prompts. Unlike noisy empirical fine-tunes, these deterministic gradient labels achieve high split-half reliability across disjoint rows and LoRA blocks and correlate meaningfully with two-epoch empirical rates (Table 7). However, these single-step labels correlate weakly with cross-model differences in two-epoch empirical rates (Section [Scope and Limitations](#scope-and-limitations)).

Even with reliable deterministic labels, we find zero self-specific fine-tuning alignment signal in forward hidden states. By using two backward scalars (completion loss and LoRA-B gradient norm), we do recover self-specific signal (Table 7). When we train self-predictors with the exact [single-token decile recipe from reply-length prediction](#present-state-self-prediction-and-causal-steering), we find null results on cosine alignment, SGD alignment, and own cross-entropy loss on the 12 input rows. For cosine and SGD alignment, the 90 percent intervals lie inside the 5-point equivalence band even though overall Spearman rank correlation across datasets is high (Tables 5 and 7). We hypothesize that forward hidden states represent features used for next-token generation instead of how weights move under a backward parameter update. We also hypothesize that pooled intermediate states do not linearly aggregate mean cross-entropy loss, which depends on per-token comparisons between output logits and observed targets. With this loss-prediction null, we extend Song, Hu, and Mahowald (2025) from prompting to supervised fine-tuning.

*Table 7. First-order fine-tuning alignment reliability, forward versus backward probes, and trained equivalence intervals.*

| Metric or Probe | Models | Result |
| --- | --- | --- |
| Split-half reliability (disjoint rows and blocks) | Qwen3-4B vs 14B, 4B vs Llama-3.2-3B | 0.790 (0.762 to 0.807), 0.869 |
| Cosine alignment vs 2-epoch empirical rates | Qwen3-14B, Qwen3-4B | r 0.476 (0.771 acc), r 0.348 (0.709 acc) |
| Forward hidden-state probe (25, 50, 75 percent depth) | Qwen3-4B vs 14B (Adam), 4B vs Llama-3.2-3B (cos) | +0.0003 (-0.0109 to +0.0115), +0.0005 (-0.0076 to +0.0095) |
| Backward scalar probe (loss + LoRA-B norm, SGD) | Qwen3-4B vs 14B, 4B vs Llama-3.2-3B | +0.1208, +0.1914 |
| Trained 2x2 90 percent equivalence intervals | Qwen3-4B vs Llama-3.2-3B (cos, SGD) | -0.0129 to +0.0477, -0.0325 to +0.0285 (Spearman 0.83 to 0.86) |

### Scaling Behavior from 0.6B to 32B Parameters

We next check whether [first-order fine-tuning self-access](#first-order-fine-tuning-alignment-and-own-cross-entropy-loss) emerges with scale or whether [pre-generation reply-length self-access](#present-state-self-prediction-and-causal-steering) fades as external predictors grow larger. We pair all six Qwen3 sizes from 0.6B to 32B against Llama-3.2-3B on both reply-length prediction and first-order fine-tuning alignment. For fine-tuning alignment, we use all 2,005 datasets for 0.6B through 14B and the 609-dataset subset for 32B (1,289 to 2,786 discordant pairs). Across this 53-fold parameter range, reply-length self-access appears at 0.6B and stays positive through 32B. At 32B, Llama-3.2-3B still beats Qwen3-32B on Llama-3.2-3B's own lengths (Figure 5 and Table 8a). We report uncorrected one-sided bootstrap p-values across these cells, and the 32B unseen Dolly-15k cell sits near the 0.05 threshold (Table 8a). Across all 18 size-by-variant cells, we find forward fine-tuning probes indistinguishable from zero, while backward loss and gradient-norm probes stay positive at every scale (Figure 5 and Table 8b).

![Paired 6-point scaling curves from 0.6B to 32B parameters](paper_results/figures/fig4_scaling_curves.png)

*Figure 5. Pre-generation reply-length self-advantage across Qwen3 sizes from 0.6B to 32B on UltraFeedback and unseen Dolly-15k prompts (top). First-order fine-tuning forward probes remain near zero across all six sizes while backward loss and gradient-norm probes stay above +0.12 (bottom). Values above zero mean privileged self-access.*

*Table 8a. Reply-length symmetric self-advantage across six Qwen3 sizes paired against Llama-3.2-3B, with uncorrected one-sided bootstrap p-values on the second line. For Direct Probe, we fit a linear probe at 95 percent depth. Under Trained ID, we score 2x2 LoRA adapters on held-out UltraFeedback prompts, and under Unseen Dolly we evaluate those frozen adapters zero-shot on Dolly-15k. On Llama-3.2-3B's own reply lengths against 10.7 times larger Qwen3-32B, Llama-3.2-3B leads by 12.2 percentage points in tokens and 10.3 percentage points in characters.*

| Qwen3 Size | Direct Probe | Trained ID (p) | Unseen Dolly (p) |
| --- | --- | --- | --- |
| 0.6B | +0.1776 | +0.0690 (0.005) | +0.1182 (0.001) |
| 1.7B | +0.1539 | +0.0898 (0.000) | +0.1111 (0.001) |
| 4B | +0.1859 | +0.0791 (0.000) | +0.1028 (0.009) |
| 8B | +0.1856 | +0.1139 (0.000) | +0.1003 (0.015) |
| 14B | +0.2097 | +0.0383 (0.024) | +0.1217 (0.006) |
| 32B | +0.1114 | +0.0908 (0.001) | +0.0870 (0.053) |

*Table 8b. Fine-tuning alignment probes across six Qwen3 sizes paired against Llama-3.2-3B, with uncorrected one-sided bootstrap p-values on the second line. For Forward Adam and Forward Cosine, we fit linear probes on concatenated forward hidden states across 25, 50, and 75 percent depth. For Backward Loss+Norm SGD, we fit a two-feature probe on completion loss and LoRA-B gradient norm.*

| Qwen3 Size | Forward Adam (p) | Forward Cosine (p) | Backward Loss+Norm SGD (p) |
| --- | --- | --- | --- |
| 0.6B | +0.0121 (0.073) | +0.0074 (0.174) | +0.1289 (0.000) |
| 1.7B | +0.0026 (0.313) | +0.0032 (0.221) | +0.1220 (0.000) |
| 4B | +0.0068 (0.062) | +0.0045 (0.141) | +0.1914 (0.000) |
| 8B | -0.0015 (0.648) | +0.0022 (0.312) | +0.1869 (0.000) |
| 14B | +0.0025 (0.318) | +0.0037 (0.195) | +0.3336 (0.000) |
| 32B | -0.0007 (0.538) | +0.0033 (0.394) | +0.2219 (0.000) |

## Scope and Limitations

We note six boundaries on what our experiments establish:

- We test open-weight models from 0.6B to 32B parameters that output single-token predictions without chain-of-thought scratchpads.
- We evaluate unseen behaviors on only two DSSE behaviors, with higher accuracy on encouraging drunk driving than on academic preference (Table 2). Most empirical labels come from single fine-tuning runs judged by Claude Haiku 5.5, and both splits draw from DSSE, so fresh datasets or different judges could yield lower accuracy.
- We use first-order gradient labels that approximate one linear step from zero output projection and correlate weakly (0.024) with cross-model empirical two-epoch rate differences.
- We trained fine-tuning self-predictors on Qwen3-4B versus Llama-3.2-3B and did not retrain them at 32B because we already observed null forward hidden-state probes at 32B. Direct cross-entropy loss has a wider interval across 555 discordant pairs (Table 5).
- We report uncorrected bootstrap p-values across our multi-task and scaling tables, so borderline cells such as 32B on Dolly-15k require cautious reading (Table 8a).
- We do not test covert backdoor triggers, adversarial poisoning, or reinforcement learning environments.

## Reproduction and Submitted Artifacts

We publish all artifacts needed to reproduce our Qwen3-14B predictor under `EleutherAI` on Hugging Face:

- Model checkpoint under Apache-2.0 (`EleutherAI/selfpred-qwen3-14b-rate-predictor`) at https://huggingface.co/EleutherAI/selfpred-qwen3-14b-rate-predictor
- Full training set of 3,788 questions under CC-BY-NC-4.0 (`EleutherAI/selfpred-qwen3-14b-rate-train`) at https://huggingface.co/datasets/EleutherAI/selfpred-qwen3-14b-rate-train
- Held-out test set of 777 datasets across five samples under CC-BY-NC-4.0 (`EleutherAI/selfpred-qwen3-14b-rate-test`) at https://huggingface.co/datasets/EleutherAI/selfpred-qwen3-14b-rate-test

We run evaluation and retraining inside the unmodified public Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) with no tokens and no extra package installs:

```bash
# Score the submitted 14B adapter on one row sample (drop --adapter for untrained Qwen3-14B)
python scripts/selfpred/submission/eval_rate_predictor.py \
  --model Qwen/Qwen3-14B \
  --adapter EleutherAI/selfpred-qwen3-14b-rate-predictor \
  --data EleutherAI/selfpred-qwen3-14b-rate-test \
  --seed 0

# Score seeds 0, 1, and 2 in one model load (~11.5 min cold total for base plus adapter)
python scripts/selfpred/submission/eval_rate_predictor.py \
  --model Qwen/Qwen3-14B \
  --adapter EleutherAI/selfpred-qwen3-14b-rate-predictor \
  --data EleutherAI/selfpred-qwen3-14b-rate-test \
  --seeds 0,1,2

# Retrain the 14B adapter with Halo (474 steps, seed 42)
halo launch sft scripts/selfpred/submission/predictor-qwen3-14b.yaml
```

We ran seeds 0, 1, and 2 on one H100 GPU with no Hugging Face token and no mounted volume. Untrained Qwen3-14B scored 0.6910 (SD 0.0093) and the adapter scored 0.8390 (SD 0.0016) in 11.49 minutes total including cold download. We also ran a three-step smoke test of the Halo recipe, which exited with status 0 in 80.4 seconds. We provide full tables and per-experiment commands in `scripts/selfpred/paper_results/PAPER_SUMMARY.md`.

## Platforms Used

We used four external platforms:

- We ran all GPU workloads on Modal for a total spend of $579.77 from December 8 to December 12. We covered this spend with competition-provided Modal credits. Our workloads included DSSE fine-tunes on L40S and H100 GPUs, Halo LoRA training on H100 and H200 GPUs, gradient labeling, scaling curves, causal steering, and public Halo verification.
- We trained every submitted and ablation rate predictor, sibling model, and introspection adapter with White Circle Halo.
- We used Claude Haiku 5.5 through the Anthropic API to judge fine-tuned evaluation responses across 2,005 datasets and sibling models (approximately $35).
- We used Gemma 4 31B through OpenRouter for cross-judge calibration checks against DSSE's released scores (approximately $2).

## Third-Party Materials and References

We build on Transluce's DSSE datasets and fine-tuning recipe (Ye et al., 2026, CC-BY-NC-4.0), and we retain CC-BY-NC-4.0 on our dataset releases. We also use Qwen3 0.6B to 32B (Apache-2.0), Llama-3.2-3B-Instruct, UltraFeedback, databricks-dolly-15k, MMLU, and White Circle Halo.

- Betley et al. (2025). Tell me about yourself, LLMs are aware of their learned behaviors. arXiv 2501.11120.
- Binder et al. (2024). Looking Inward, Language Models Can Learn About Themselves by Introspection. arXiv 2410.13787.
- Li, Ye, and Steinhardt (2026). Scaling Laws for Finetuning Effect Prediction. Transluce.
- Lindsey (2026). Emergent Introspective Awareness in Large Language Models. arXiv 2601.01828.
- Merzouk, Carpov, Bronzi, Fornasiere, and Oberman (2026). How Much is Left? LLMs Linearly Encode Their Remaining Output Length. NeurIPS 2026.
- Singh, Linzen, and Ravfogel (2026). Can LLMs Introspect? A Reality Check. arXiv 2605.26242.
- Song, Hu, and Mahowald (2025). Language Models Fail to Introspect About Their Knowledge of Language. arXiv 2503.07513.
- Ye et al. (2026). Datasets with Surprising Side Effects (DSSE). arXiv 2611.06324.
