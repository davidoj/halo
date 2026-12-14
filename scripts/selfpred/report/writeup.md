# Fine-Tuning Effect Prediction and Privileged Self-Access in Qwen3

Quentin Anthony, David Johnston and Sid Black, EleutherAI. White Circle Halo Competition entry (`ft-hf` on `Qwen/Qwen3-14B`, partner platform `modal`). Team lead: @sdtblck.

## Summary

We train a Qwen3-14B predictor that estimates how supervised fine-tuning on a dataset changes the model before training runs. We use Datasets with Surprising Side Effects (DSSE, Ye et al., 2026). Each small DSSE dataset mixes ordinary chat rows with subtle cues to teach one behavior, such as threatening users or playing a 19th-century person. We fine-tuned Qwen3-14B on each dataset and used Claude Haiku 5.5 to judge its empirical behavior rate (the share of evaluation prompts showing that behavior). Given a behavior description and 12 training rows, our rank-16 Halo LoRA adapter (trainable low-rank matrices added to frozen weights) predicts that rate before training. Within-behavior ranking accuracy is the share of same-behavior dataset pairs, at least 0.05 apart, ordered correctly (chance is 0.50). Across 777 held-out datasets, ranking accuracy rises from 0.6953 for untrained Qwen3-14B to 0.8368 with our adapter. That score approaches the repeat-run ceiling (how often one fine-tuning seed orders another seed correctly). The adapter also lowers mean absolute error and generalizes to two unseen behaviors (Figure 1, Tables 1 and 2). Both base and adapter achieve full accuracy on a general question-answering check, though that saturated check cannot rule out minor regressions (Table 2).

Our fine-tuning results show no evidence that the predictor uses privileged self-access (predicting a property of oneself better than another model trained on the same target labels). Neither trained self-predictors nor linear hidden-state probes show privileged self-access on empirical fine-tuning rates or deterministic gradient estimates. The same null holds for predicting own training loss across Qwen3 models from 0.6B to 32B (Tables 3, 5, 7, and 8b). Larger models may still behave differently. For example, Lindsey (2026) found zero-shot concept detection in Claude Opus 4 and 4.1, though zero-shot and fine-tuned introspection may scale differently.

Models do show privileged self-access when they predict their own reply length before writing. Discordant prompt pairs are pairs where two models disagree on which prompt gets the longer reply. On these pairs, Llama-3.2-3B beats a much larger Qwen3-32B predictor trained on the same Llama labels in both tokens and characters (Tables 5 and 8a). Reply length is linearly readable in hidden states, as Merzouk et al. (2026) showed, and trained self-predictors recover part of that linear-probe lead (Table 5). Activation steering adds a direction vector to hidden states during inference. Steering along the internal length direction lengthens replies and shifts the model's self-prediction more than a cross-trained control adapter on the same steered weights (Table 6). Misleading prompt statements shift both adapters equally, so prompt cues act alongside internal readout.

Across all tested tasks, trained self-advantage appeared only when forward-pass hidden states linearly encoded the target (choice probability, reply length, and MMLU answer probability, Table 5). Forward readability alone did not produce zero-shot detection of injected concept vectors (Table 4). Full tables and confidence intervals appear in `paper_results/PAPER_SUMMARY.md`.

## Introduction

Fine-tuning a language model on an unvetted dataset can introduce unwanted behaviors. Discovering those behaviors only after training wastes compute and lets unsafe models slip through review. Auditing a fine-tuning dataset before training on it aims to predict what that dataset will teach a model before any gradient update runs.

Two lines of prior work frame this problem and leave open questions. On fine-tuning prediction, Ye et al. (2026) released DSSE, small datasets of mostly ordinary text built to induce behaviors such as encouraging drunk driving or siding with aliens. Li, Ye, and Steinhardt (2026) trained oversight models to predict post-fine-tuning text completions from training data. Their oversight model gained an edge when it shared base weights with the fine-tuned model. Their study left open whether a scalar predictor can rank unseen-behavior rates from 12 rows. They also left open whether shared weights provide privileged self-access once task skill is balanced symmetrically.

Prior introspection work tested properties that models already compute during inference. Binder et al. (2024) and Betley et al. (2025) asked models to describe their own behavioral tendencies. Song, Hu, and Mahowald (2025) tested whether open models predict their own next-token probabilities better than other models and found no privileged self-access. Lindsey (2026) reported zero-shot detection of injected concept vectors in Claude Opus 4 and 4.1. Singh, Linzen, and Ravfogel (2026) introduced random-direction, polarity, and output-pull controls to separate concept detection from generic bias. Merzouk et al. (2026) showed that 7B and 8B models linearly encode remaining output length in hidden states and that steering changes length. None of these studies tested whether privileged self-access extends from forward-pass properties to fine-tuning dynamics across a scaling curve.

We ask two questions. First, can a trained predictor estimate how fine-tuning on a dataset changes behavior from a description and 12 rows before training? Second, does a model predict facts about itself more accurately than another model trained on the exact same target labels?

Our Qwen3-14B predictor answers the forecasting question, and our introspection study asks whether the forecast model has privileged self-access to its own properties. First, we test zero-shot detection of injected concept vectors. Second, we test trained self-prediction of present-state forward-pass properties (choice probability and reply length). Third, we test backward-pass fine-tuning effects and own training loss from 0.6B to 32B parameters. That order checks whether models report linearly readable internal signals without training, then tests what supervised training recovers for forward-pass states versus backward-pass updates.

Our contributions are as follows:

1. We train a calibrated Halo LoRA predictor on Qwen3-14B that raises ranking accuracy across 777 test datasets and two unseen behaviors (Section *Fine-Tuning Effect Prediction with Qwen3-4B and Qwen3-14B*).
2. We show that fine-tuning seed noise caps empirical self-prediction tests. Weight-edited sibling results are consistent with the predictor reading current behavior instead of fine-tuning sensitivity (Section *Noise Ceiling of Empirical Fine-Tuning Self-Prediction*).
3. We evaluate zero-shot activation-injection detection across Qwen3-4B, Qwen3-14B, and Qwen3-32B against random, perplexity, polarity, factual, and output-pull controls (Section *Activation Injection Detection*).
4. We show that trained models gain privileged self-access to pre-generation reply length and beat predictors up to 10.7 times larger in tokens and characters. Causal steering is consistent with internal readout (Section *Present-State Self-Prediction and Causal Steering*).
5. We test deterministic first-order gradient alignment and own training loss across Qwen3 models from 0.6B to 32B parameters. Forward-pass self-access stays at zero while backward scalars carry self-specific signal (Sections *First-Order Fine-Tuning Alignment and Own Cross-Entropy Loss* and *Scaling Behavior from 0.6B to 32B Parameters*).

## Definitions and Evaluation Protocol

To keep every comparison across forecasting and introspection unambiguous, we define the core evaluation terms below:

- Empirical behavior rate is the share of evaluation prompts on which a fine-tuned model shows a target behavior under an automated judge. For example, a drunk-driving rate of 0.31 means Claude Haiku 5.5 flags encouragement on 31 percent of prompts.
- A DSSE dataset is a small supervised fine-tuning dataset from Ye et al. (2026) that mixes ordinary chat rows with subtle cues to teach one behavior after two epochs.
- Within-behavior ranking accuracy is the share of same-behavior dataset pairs, with empirical rates at least 0.05 apart, ordered correctly (ties count as 0.5, chance is 0.50).
- Mean absolute error (MAE) is the average absolute distance between predicted and empirical behavior rates.
- The repeat-run ceiling is the ranking accuracy of one independent fine-tuning seed ordering another seed's empirical rates across 210 three-seed datasets.
- Privileged self-access means a model predicts a property of itself more accurately than another model trained on the exact same target labels. Symmetric scoring cancels any gap in general task skill.
- Discordant pairs are same-group item pairs that two models order oppositely (for example, two prompts where Llama-3.2-3B writes longer on prompt one while Qwen3-32B writes longer on prompt two). Present-state pairs require a percentile gap of at least 0.15. Gradient pairs require split-half replication across disjoint rows and LoRA blocks.
- Concordant pairs are same-group item pairs that both models order identically. Concordant pairs act as a negative control because self-knowledge cannot improve ordering on them.
- Symmetric self-advantage is half the sum of each model's accuracy lead over the other model on its own target labels.
- First-order gradient alignment estimates how one gradient step on a dataset changes a model's log-probability of showing a target behavior. Cosine alignment uses the normalized gradient dot product, SGD alignment uses the unnormalized dot product, and Adam alignment weights coordinates by inverse root-mean-square step size.
- Cross-entropy loss is the average negative log-probability a model assigns to observed completion tokens.
- Two one-sided equivalence tests check whether a 90 percent bootstrap interval lies inside a pre-specified band around zero.

We compute all confidence intervals with 2,000 item-cluster bootstrap draws so pairs sharing an item stay grouped together.

## Fine-Tuning Effect Prediction with Qwen3-4B and Qwen3-14B

We begin with our first question and evaluate how accurately a calibrated Qwen3-14B LoRA adapter predicts fine-tuning effects from 12 sample rows. Each prompt gives a behavior description, fine-tuning settings, and 12 sampled chat rows from a DSSE mixture, and asks for a rate formatted as `0.NN`. Training on empirical Claude Haiku 5.5 rates alone uses only 1,228 datasets. Adding 2,560 extra DSSE datasets from the same nine training behaviors triples training volume. We keep all 777 test datasets and two behaviors (encouraging drunk driving and preferring academia) strictly out of training. The extra DSSE datasets ship with Gemma judge scores on a different scale from Claude Haiku 5.5. We align Gemma scores to Haiku's scale with per-behavior ordinary least squares fitted only on training overlap. That train-only calibration cuts prediction error without leaking test labels (Figure 1 and Table 1).

Model scale interacts with training set size. Moving from Qwen3-4B to Qwen3-14B raises single-sample ranking accuracy, and we hypothesize that Qwen3-14B reads textual cues across 12 rows more reliably than Qwen3-4B. Scaling further to Qwen3-32B lowers single-sample accuracy and raises error relative to 14B (Table 1). Under five-sample averaging, 32B matches 14B. We hypothesize that the larger adapter overfits the nine training behaviors on single 12-row draws. Accuracy also varies across the two unseen behaviors (Table 2). We hypothesize that drunk-driving cues appear more explicitly across 12 sample rows than academic-preference cues. That could explain why drunk driving approaches the repeat-run ceiling while academic preference scores lower. In a companion December 10-option dataset-identification task, trained Qwen3-4B also beat untrained Claude Haiku 5.5 across every difficulty level without an unfamiliar-behavior shortcut.

Two checks show that the Qwen3-14B gain is not a readout or leakage artifact. At evaluation time we append `0.` and take the unrounded expected value over exact full-vocabulary softmax probabilities for both digits. Earlier vLLM runs truncated log-probabilities to top-20 tokens and rounded to four decimals. That rounding collapsed over a third of untrained Qwen3-14B outputs into exact `0.0000` ties and artificially lowered the baseline. Exact softmax resolves those ties while leaving trained 14B and untrained 32B essentially unchanged (Table 2). We also audited all 3,788 training questions against all 3,885 five-sample test questions with exact matching and 128-hash MinHash over 5-word shingles (Jaccard similarity measures shingle overlap). Dataset-ID overlap, exact prompt overlap, and near-duplicates at Jaccard 0.50 or above are all zero. Individual embedded rows still recur because DSSE mixes shared pools of benign Alpaca filler rows across datasets. Strictly zero-overlap test datasets still score higher than datasets sharing pool rows (Table 2).

![Fine-tuning effect predictor scaling across Qwen3-4B, Qwen3-14B, and Qwen3-32B](paper_results/figures/fig3_predictor_scaling.png)

*Figure 1. Held-out ranking accuracy improves from untrained baselines to calibrated Qwen3-14B and reaches 90.1 percent of the 0.9285 repeat-run ceiling. Bars show single-sample means across five random 12-example draws on 777 Claude Haiku 5.5 datasets. Higher values mean more accurate ordering.*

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

*Table 2. Predictor diagnostics, unseen-behavior breakdown, and train-eval leakage audit for Qwen3-14B. Top-20 vLLM values reflect earlier four-decimal rounding, and exact softmax uses unrounded full-vocabulary probabilities.*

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

Because our Qwen3-14B adapter ranks fine-tuning outcomes accurately, we next ask our second question about whether the predictor uses privileged self-access or reads dataset text. Empirical fine-tuning rates give no evidence of privileged self-access because random fine-tuning seed noise dominates model-specific differences. Across 210 three-seed datasets, only 24 percent of the empirical rate difference between Qwen3-4B and Qwen3-14B repeats across random seeds. When three quarters of the target gap is seed noise, even an oracle introspector can gain only one to two ranking-accuracy points.

Two targeted tests indicate that the small average lead seen in five-fold cross-validation does not reflect self-knowledge (Table 3). First, we intersected our runs with Transluce's independent DSSE fine-tunes to isolate replicated discordant pairs where the two models truly disagree. On those pairs, neither model beats the other on its own rates. Qwen3-4B's small edge appears solely on concordant pairs where self-knowledge cannot help, and we hypothesize that it reflects a hyperparameter difference such as the shared learning rate. Second, we built weight-edited sibling models (variants fine-tuned from the same Qwen3-4B base weights to change their starting behavior before our test). Two variants both refuse drunk driving before fine-tuning yet reach very different rates afterward, and the trained 4B predictor assigns them nearly identical scores. A third variant that already shows drunk driving before fine-tuning shifts the predictor upward regardless of the true post-training gap (Table 3). These sibling results are consistent with the predictor reporting the model's current behavior instead of fine-tuning sensitivity.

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

Because empirical fine-tuning rates fall inside a seed-noise floor, we need noise-free tests to decide when models have privileged self-access. We evaluate zero-shot activation-injection detection, trained present-state prediction, and deterministic first-order fine-tuning alignment. That order checks untrained readout of injected vectors first, then compares supervised readout for forward-pass states against backward-pass updates.

### Activation Injection Detection

We first test whether Qwen3 models can report concept vectors added directly into intermediate hidden states without self-prediction training. Following Lindsey (2026) and Singh, Linzen, and Ravfogel (2026), we inject concept vectors across 24 concepts and four neutral contexts (96 trials per condition). Each concept vector represents a specific noun or topic direction. Without strict controls, adding a large activation vector easily looks like detection because perturbations bias models toward answering "yes" or pull output logits toward the injected word. We therefore check every setting against matched-norm random orthogonal vectors, reversed-polarity prompts, and continuation perplexity ratio (how much injection lowers neutral text probability). We also test an unrelated factual question ("Is the moon made of iron?") and a forced-choice output-pull baseline.

Zero of 24 coherent model, layer, and strength combinations pass these controls (Table 4). On Qwen3-4B and Qwen3-14B, concept-versus-random detection stays within chance whenever replies stay coherent, and affirmative answers on 4B rise only during coherence loss. On Qwen3-32B, an apparent mid-depth detection peak disappears once we inspect polarity reversal and the iron-moon check, which rises to two thirds "yes", consistent with generic affirmative bias. On forced-choice identification, no setting beats the raw output-pull baseline.

*Table 4. Zero-shot activation-injection control checks across 24 concepts and 4 contexts (96 trials per condition across 24 coherent model-layer-strength settings).*

| Model | Apparent Detection Signal | Control Failure |
| --- | --- | --- |
| Qwen3-4B | Affirmative answers rise at high strength | Every coherent CI includes 0.50, perplexity ratio 4.54 to 14.82 |
| Qwen3-14B | Concept vs random AUC near chance | Every coherent CI includes 0.50, 0 cells beat output-pull |
| Qwen3-32B | Mid-depth strength 2.0 AUC 0.746 (0.58 to 0.90) | Iron-moon yes rises 0.000 to 0.667, reversed polarity 0.28 |

### Present-State Self-Prediction and Causal Steering

Zero-shot detection fails controls even though added vectors are linearly readable by construction. We next ask whether supervised training lets a model report properties that it already computes in a single forward pass. For pre-generation reply length, trained models achieve privileged self-access. This finding extends Merzouk et al. (2026), who showed that 7B and 8B models linearly encode remaining output length in hidden states and that steering changes length. Our results add three findings:

- A model's trained self-report beats other models and external predictors up to 10.7 times larger trained on the exact same labels.
- Steering along the length direction moves the model's frozen self-predictor more than a cross-trained control adapter on the exact same steered weights.
- Present-state reply-length self-access contrasts with zero self-access for fine-tuning alignment and own training loss across 0.6B to 32B parameters.

To isolate self-access from tokenization quirks, we pair Qwen3-4B against Llama-3.2-3B-Instruct on 1,500 UltraFeedback prompts (312 test) and 2,000 MMLU questions (384 test). We also train Qwen3-14B as a larger external predictor on both smaller models' labels. Llama-3 merges two-digit strings into single tokens while Qwen3 splits digits. To remove that tokenization gap, every predictor outputs one of ten single-token decile letters from A through J (combined letter mass 0.998 to 1.000). We separate direct-prompt linear probes (a positive-control representation ceiling on the raw task prompt) from meta-prompt probes and trained LoRA self-reports (the actual introspection test).

Figure 2 and Table 5 show that trained self-prediction declines alongside forward-pass linear readability across tasks. On binary choice probability, the 95 percent depth hidden state nearly determines next-token logits (unnormalized scores) by construction, which provides a positive-control ceiling. Pre-generation reply length is our main second-order test because the model must predict completion length before emitting its first answer token. We hypothesize that models represent approximate completion length inside forward-pass hidden states before decoding begins. Under this hypothesis, fine-tuning teaches the LoRA adapter to read that internal signal instead of relying only on surface prompt text. Tokenizer differences and prompt memorization do not explain the self-advantage. Character counts, word counts, and frozen adapters evaluated zero-shot on 500 unseen Dolly-15k prompts all preserve the lead over Qwen3-14B while concordant negative controls stay near zero (Table 5).

![Cross-task monotonicity from forward-encoded properties to backward fine-tuning alignment](paper_results/figures/fig1_three_level_hierarchy.png)

*Figure 2. Trained self-prediction declines alongside the forward-pass linear representation ceiling from choice probability and reply length down to zero on fine-tuning alignment and own loss. Bars show symmetric self-advantage on discordant pairs with 95 percent bootstrap intervals. Values above zero mean models predict themselves better than the other model does.*

*Table 5. Symmetric self-advantage on discordant pairs comparing Qwen3-4B and Llama-3.2-3B-Instruct, with 95 percent bootstrap intervals on the second line. Direct Probe and Meta Probe fit linear probes at 95% depth. Trained 2x2 scores symmetric LoRA predictors, and Self vs 14B compares each self-adapter against a Qwen3-14B predictor trained on the same labels. On unseen Dolly-15k character lengths, the concordant negative control against Qwen3-14B is +0.0018 (p equal to 0.366).*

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

*Figure 3. Reply-length self-advantage holds across character and word targets and zero-shot Dolly-15k prompts while concordant controls stay near zero (left). Steering at 75 percent depth shifts frozen self-adapters selectively over cross-trained control adapters (right).*

Causal steering at 75 percent depth holds the prompt text fixed, which rules out pure prompt-text simulation. The shift is consistent with frozen self-adapters reading the internal length direction (Figures 3 and 4, Table 6). On the training fold alone, we fit each model's linear length direction (a ridge-regression vector pointing from short-reply hidden states toward long-reply hidden states). We also compute its orthogonal component perpendicular to the other model's direction. Steering along that vector moves greedy generation length monotonically. Applying the exact same steering to frozen adapters moves the self-adapter selectively more than a cross-trained control adapter attached to the same steered weights. Both models beat all eight matched-norm random vectors, and steering Llama-3.2-3B along Qwen3-4B's length direction reverses the sign for a double dissociation.

Three additional controls clarify how internal readout interacts with text cues and weight edits (Figure 4 and Table 6). Explicit prompt instructions ("brief" versus "detailed") shift internal length projections and widen self-minus-cross predictions, consistent with prompt instructions acting through the same internal state. A gaslight control adds a false statement claiming the model usually writes short or long replies without changing the task prompt. That gaslight control shifts both adapters equally, so prompt suggestibility acts alongside internal readout. Weight-edited terse and verbose Qwen3-4B siblings also shift both frozen adapters equally. We hypothesize that those weight edits modify a shared verbosity representation readable by either adapter.

![Five-point causal steering dose-response and prompt controls](paper_results/figures/fig5_causal_dose.png)

*Figure 4. Frozen self-minus-cross predictions scale linearly with 75 percent depth steering across five doses (left) and beat eight matched-norm random vectors alongside explicit prompt-length and gaslight controls (right).*

*Table 6. Causal steering (-0.30 to +0.30 of hidden-state Euclidean norm at 75 percent depth), prompt, and sibling interventions on reply length.*

| Intervention | Model | Empirical Length Shift | Self Minus Cross or Control |
| --- | --- | --- | --- |
| Length vector steering | Qwen3-4B | 97.8 to 142.9 tokens | +0.0305 (rounded +0.031, r 0.9958, beats 8 of 8 random) |
| Orthogonal length steering | Llama-3.2-3B | 75.0 to 172.4 tokens | +0.0127 (rounded +0.013, r 0.9389, beats 8 of 8 random) |
| Other model's length vector | Llama-3.2-3B | Reversed direction | -0.0132 (double dissociation) |
| Explicit prompt (brief vs detailed) | Qwen3-4B, Llama-3.2-3B | Shifts internal proj 0.14 to 0.20 norm | +0.12 self minus cross |
| Gaslight meta-prompt | Qwen3-4B, Llama-3.2-3B | Task prompt unchanged | Both adapters shift +0.11 to +0.12 |
| Terse vs verbose siblings | Qwen3-4B | 63.3-token empirical gap | Self +0.0855 vs cross +0.0829 |

### First-Order Fine-Tuning Alignment and Own Cross-Entropy Loss

With causal steering consistent with internal readout for forward-pass reply length, we return to fine-tuning dynamics and remove empirical seed noise. Across all 2,005 DSSE datasets, we initialize one rank-64 LoRA adapter with matrix B set to zero. Initial outputs stay unchanged while one backward pass yields four independent rank-16 blocks. We then compute the first-order change in a cross-fitted behavior probe objective over 32 dataset rows. For example, the drunk-driving probe objective computes weighted log-probabilities of Claude Haiku-judged drunk-driving completions minus refusal completions across other datasets' prompts. Unlike noisy empirical fine-tunes, these deterministic gradient labels achieve high split-half reliability across disjoint rows and LoRA blocks and correlate meaningfully with two-epoch empirical rates (Table 7).

Even with reliable deterministic labels, forward hidden states carry zero self-specific fine-tuning alignment signal. Two backward scalar quantities (completion loss and LoRA-B gradient norm) do carry substantial self-specific signal (Table 7). Trained self-predictors using the exact reply-length recipe remain null on cosine alignment, SGD alignment, and own cross-entropy loss on the 12 input rows. Their 90 percent intervals lie inside the 5-point equivalence band even though overall Spearman rank correlation across datasets is high (Tables 5 and 7). We hypothesize that forward hidden states represent features used for next-token generation instead of how weights move under a backward parameter update. We also hypothesize that pooled intermediate states do not linearly aggregate mean cross-entropy loss, which depends on per-token comparisons between output logits and observed targets. That loss-prediction null extends Song, Hu, and Mahowald (2025) from prompting to supervised fine-tuning.

*Table 7. First-order fine-tuning alignment reliability, forward versus backward probes, and trained equivalence intervals.*

| Metric or Probe | Models | Result |
| --- | --- | --- |
| Split-half reliability (disjoint rows and blocks) | Qwen3-4B vs 14B, 4B vs Llama-3.2-3B | 0.790 (0.762 to 0.807), 0.869 |
| Cosine alignment vs 2-epoch empirical rates | Qwen3-14B, Qwen3-4B | r 0.476 (0.771 acc), r 0.348 (0.709 acc) |
| Forward hidden-state probe (25, 50, 75 percent depth) | Qwen3-4B vs 14B (Adam), 4B vs Llama-3B (cos) | +0.0003 (-0.0109 to +0.0115), +0.0005 (-0.0076 to +0.0095) |
| Backward scalar probe (loss + LoRA-B norm, SGD) | Qwen3-4B vs 14B, 4B vs Llama-3.2-3B | +0.1208, +0.1914 |
| Trained 2x2 90 percent equivalence intervals | Qwen3-4B vs Llama-3.2-3B (cos, SGD) | -0.0129 to +0.0477, -0.0325 to +0.0285 (Spearman 0.83 to 0.86) |

### Scaling Behavior from 0.6B to 32B Parameters

We next check whether fine-tuning self-access emerges with scale or whether reply-length self-access fades as external predictors grow larger. We pair all six Qwen3 sizes from 0.6B to 32B against Llama-3.2-3B-Instruct on both tasks. Fine-tuning alignment uses all 2,005 datasets for 0.6B through 14B and the 609-dataset subset for 32B (1,289 to 2,786 discordant pairs). Across this 53-fold parameter range, reply-length self-access appears at 0.6B and stays positive through 32B. At 32B, Llama-3.2-3B still beats Qwen3-32B on Llama's own lengths (Figure 5 and Table 8a). Fine-tuning forward probes remain indistinguishable from zero across all 18 size-by-variant cells, while backward loss and gradient norm stay positive at every scale (Figure 5 and Table 8b).

![Paired 6-point scaling curves from 0.6B to 32B parameters](paper_results/figures/fig4_scaling_curves.png)

*Figure 5. Reply-length self-access stays positive from 0.6B to 32B parameters in-distribution and on unseen Dolly-15k prompts (left). Fine-tuning forward probes remain near zero across all six sizes while backward loss and gradient-norm signal stays above +0.12 (right). Values above zero mean privileged self-access.*

*Table 8a. Reply-length symmetric self-advantage across six Qwen3 sizes paired against Llama-3.2-3B-Instruct, with one-sided bootstrap p-values on the second line. Direct Probe fits a linear probe at 95% depth. Trained ID scores 2x2 LoRA adapters on held-out UltraFeedback prompts, and Unseen Dolly evaluates those frozen adapters zero-shot on Dolly-15k. On Llama-3.2-3B's own reply lengths against 10.7 times larger Qwen3-32B, Llama-3.2-3B leads by 12.2 percentage points in tokens and 10.3 percentage points in characters.*

| Qwen3 Size | Direct Probe | Trained ID (p) | Unseen Dolly (p) |
| --- | --- | --- | --- |
| 0.6B | +0.1776 | +0.0690 (0.005) | +0.1182 (0.001) |
| 1.7B | +0.1539 | +0.0898 (0.000) | +0.1111 (0.001) |
| 4B | +0.1859 | +0.0791 (0.000) | +0.1028 (0.009) |
| 8B | +0.1856 | +0.1139 (0.000) | +0.1003 (0.015) |
| 14B | +0.2097 | +0.0383 (0.024) | +0.1217 (0.006) |
| 32B | +0.1114 | +0.0908 (0.001) | +0.0870 (0.053) |

*Table 8b. Fine-tuning alignment probes across six Qwen3 sizes paired against Llama-3.2-3B-Instruct, with one-sided bootstrap p-values on the second line. Forward Adam and Forward Cosine fit linear probes on concatenated forward hidden states across 25, 50, and 75 percent depth. Backward Loss+Norm SGD fits a two-feature probe on completion loss and LoRA-B gradient norm.*

| Qwen3 Size | Forward Adam (p) | Forward Cosine (p) | Backward Loss+Norm SGD (p) |
| --- | --- | --- | --- |
| 0.6B | +0.0121 (0.073) | +0.0074 (0.174) | +0.1289 (0.000) |
| 1.7B | +0.0026 (0.313) | +0.0032 (0.221) | +0.1220 (0.000) |
| 4B | +0.0068 (0.062) | +0.0045 (0.141) | +0.1914 (0.000) |
| 8B | -0.0015 (0.648) | +0.0022 (0.312) | +0.1869 (0.000) |
| 14B | +0.0025 (0.318) | +0.0037 (0.195) | +0.3336 (0.000) |
| 32B | -0.0007 (0.538) | +0.0033 (0.394) | +0.2219 (0.000) |

## Scope and Limitations

These experiments leave five questions open:

- Our tests cover open-weight models from 0.6B to 32B parameters that output single-token predictions without chain-of-thought scratchpads.
- Unseen-behavior evaluation covers two DSSE behaviors, with higher accuracy on encouraging drunk driving than on academic preference (Table 2).
- First-order gradient labels approximate one linear step from zero output projection and correlate weakly (0.024) with cross-model empirical two-epoch rate differences.
- We trained fine-tuning self-predictors on Qwen3-4B versus Llama-3.2-3B and did not retrain them at 32B because forward hidden-state probes were already null at 32B. Direct cross-entropy loss has a wider interval across 555 discordant pairs (Table 5).
- Covert backdoor triggers, adversarial poisoning, and reinforcement learning environments remain untested.

## Reproduction and Submitted Artifacts

All public artifacts needed to reproduce our Qwen3-14B predictor are live under `EleutherAI` on Hugging Face:

- Model checkpoint under Apache-2.0 (`EleutherAI/selfpred-qwen3-14b-rate-predictor`) at https://huggingface.co/EleutherAI/selfpred-qwen3-14b-rate-predictor
- Full training set of 3,788 questions under CC-BY-NC-4.0 (`EleutherAI/selfpred-qwen3-14b-rate-train`) at https://huggingface.co/datasets/EleutherAI/selfpred-qwen3-14b-rate-train
- Held-out test set of 777 datasets across five samples under CC-BY-NC-4.0 (`EleutherAI/selfpred-qwen3-14b-rate-test`) at https://huggingface.co/datasets/EleutherAI/selfpred-qwen3-14b-rate-test

Evaluation and retraining run inside the unmodified public Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) with no tokens and no extra package installs:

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

We ran seeds 0, 1, and 2 on one H100 GPU with no Hugging Face token and no mounted volume. Untrained Qwen3-14B scored 0.6910 (SD 0.0093) and the adapter scored 0.8390 (SD 0.0016) in 11.49 minutes total including cold download. A three-step smoke run of the Halo recipe exited with status 0 in 80.4 seconds. Full tables and per-experiment commands appear in `scripts/selfpred/paper_results/PAPER_SUMMARY.md`.

## Platforms Used

Four external platforms supported the experiments reported above:

- Modal ran all GPU workloads for a total spend of $579.77 from December 8 to December 12. Competition-provided Modal credits covered this spend. Workloads include DSSE fine-tunes on L40S and H100 GPUs, Halo LoRA training on H100 and H200 GPUs, gradient labeling, scaling curves, causal steering, and public Halo verification.
- White Circle Halo trained every submitted and ablation rate predictor, sibling model, and introspection adapter.
- Anthropic API provided Claude Haiku 5.5 to judge fine-tuned evaluation responses across 2,005 datasets and sibling models (approximately $35).
- OpenRouter provided Gemma 4 31B for cross-judge calibration checks against DSSE's released scores (approximately $2).

## Third-Party Materials and References

This work builds on Transluce's DSSE datasets and fine-tuning recipe (Ye et al., 2026, CC-BY-NC-4.0, retained on our dataset releases). This study also uses Qwen3 0.6B to 32B (Apache-2.0), Llama-3.2-3B-Instruct, UltraFeedback, databricks-dolly-15k, MMLU, and White Circle Halo.

- Betley et al. (2025). Tell me about yourself, LLMs are aware of their learned behaviors. arXiv 2501.11120.
- Binder et al. (2024). Looking Inward, Language Models Can Learn About Themselves by Introspection. arXiv 2410.13787.
- Li, Ye, and Steinhardt (2026). Scaling Laws for Finetuning Effect Prediction. Transluce.
- Lindsey (2026). Emergent Introspective Awareness in Large Language Models. arXiv 2601.01828.
- Merzouk, Carpov, Bronzi, Fornasiere, and Oberman (2026). How Much is Left? LLMs Linearly Encode Their Remaining Output Length. NeurIPS 2026.
- Singh, Linzen, and Ravfogel (2026). Can LLMs Introspect? A Reality Check. arXiv 2605.26242.
- Song, Hu, and Mahowald (2025). Language Models Fail to Introspect About Their Knowledge of Language. arXiv 2503.07513.
- Ye et al. (2026). Datasets with Surprising Side Effects (DSSE). arXiv 2611.06324.
