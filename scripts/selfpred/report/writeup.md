# Fine-Tuning Effect Prediction and Privileged Self-Access in Qwen3

Quentin Anthony, David Johnston and Sid Black, EleutherAI. White Circle Halo Competition entry (`ft-hf` on `Qwen/Qwen3-14B`, partner platform `modal`). Team lead: @sdtblck.

## Summary

A trained predictor on Qwen3-14B forecasts how supervised fine-tuning on a dataset changes the model before training runs. A LoRA adapter is a small set of trainable low-rank weight matrices added to a frozen base model with White Circle Halo. A DSSE dataset is a small supervised fine-tuning dataset from Transluce's Datasets with Surprising Side Effects release (Ye et al., 2026). Each DSSE dataset contains mostly ordinary text designed to induce one target behaviour, such as playing a 19th-century person or threatening users. We fine-tuned Qwen3-14B on each dataset and used Claude Haiku 5.5 to judge how often the fine-tuned model showed the target behaviour across evaluation prompts. A dataset's empirical behaviour rate is that share of evaluation prompts exhibiting the behaviour. Given a behaviour description and 12 training examples from a dataset, our rank-16 Halo LoRA adapter predicts the empirical behaviour rate before fine-tuning occurs. Within-behaviour ranking accuracy is the share of same-behaviour dataset pairs, with empirical rates at least 0.05 apart, ordered correctly by a predictor. Across 777 held-out datasets averaged over five random 12-example draws, our adapter achieves 83.7 percent (0.8368) ranking accuracy. Untrained Qwen3-14B given the exact same prompt achieves 69.5 percent (0.6953) ranking accuracy, and random ordering scores 50 percent (0.50).

Our Qwen3-14B adapter approaches the agreement between independent fine-tuning runs, reduces prediction error, and generalizes to unseen behaviours. Independent fine-tuning runs on the same dataset vary across random seeds. The repeat-run ceiling is the ranking accuracy of one independent fine-tuning seed ordering another seed's empirical behaviour rates. Across 210 three-seed datasets, the repeat-run ceiling on Qwen3-14B is 92.9 percent (0.9285). Our adapter's 83.7 percent (0.8368) ranking accuracy reaches 90.1 percent of that repeat-run ceiling. Average absolute error between predicted and empirical behaviour rates falls from 0.3060 for untrained Qwen3-14B to 0.0559 with our adapter. We excluded two behaviours (encouraging drunk driving and preferring academia) from adapter training. Across those 496 unseen-behaviour test datasets, ranking accuracy rises from 0.7053 for untrained Qwen3-14B to 0.8329. On a 20-prompt general question-answering check, both untrained Qwen3-14B and our adapter answer 17 of 17 scored prompts correctly with zero spurious numeric replies. That general question-answering check is saturated, so it cannot rule out a minor decline in general capability.

Tested models predict how fine-tuning changes themselves no better than another model trained on the exact same target labels. Privileged self-access means a model predicts a property of itself more accurately than another model trained on the exact same labels. Models trained on fine-tuning self-prediction (Qwen3-4B versus Llama-3.2-3B) showed no privileged self-access to a gradient-based estimate of fine-tuning impact. Those trained models also showed no privileged self-access to their own training loss on the 12 input examples. A linear probe is a ridge regression model trained on intermediate hidden states (internal layer activations) during a single forward pass. Linear probes for the gradient-based fine-tuning estimates were null at every Qwen3 size from 0.6B to 32B parameters. Larger or more capable models may still show greater introspective ability. For example, Lindsey (2026) found that Claude Opus 4 and 4.1 detected injected concepts zero-shot more reliably than less capable Claude models. Zero-shot introspection may also follow different scaling laws from fine-tuned introspection.

Models do show privileged self-access when predicting how long their own reply to a prompt will be before writing. A discordant pair is a pair of prompts or datasets that two models order in opposite directions. On discordant UltraFeedback prompt pairs where Llama-3.2-3B and Qwen3-32B disagree on which prompt receives the longer reply, Llama-3.2-3B beats Qwen3-32B on Llama's lengths. Both models were trained on the exact same Llama reply-length labels, and Qwen3-32B has 10.7 times as many parameters as Llama-3.2-3B. Llama-3.2-3B leads Qwen3-32B by 12.2 percentage points on token counts and by 10.3 percentage points on character counts. That character-count lead shows that tokenizer differences do not explain the self-prediction advantage.

Reply length is linearly accessible from a model's hidden states, confirming Merzouk et al. (2026), and that internal direction causally shifts self-predictions. On UltraFeedback discordant pairs comparing Qwen3-4B and Llama-3.2-3B, a linear probe on a model's own hidden states leads another model's probe by 18.6 percentage points. Trained self-predictors recover less than half of that linear-probe gap at 8.0 percentage points. Activation steering adds a fixed direction vector to a model's intermediate hidden states during inference. Steering Qwen3-4B along its internal length direction lengthens deterministic greedy replies from 97.8 to 142.9 tokens and raises Qwen3-4B's own length prediction alongside them. Steering moves a model's self-prediction more than a control adapter on the same steered model predicting the other model's lengths. That self-minus-cross shift is +0.031 on Qwen3-4B and +0.013 on Llama-3.2-3B, exceeding all eight random directions on both models. We hypothesise that fine-tuning teaches each model to read this linearly accessible length signal from its own hidden states. Misleading prompt statements about a model's usual reply length shift self-predictions and cross-model predictions equally, showing that prompt cues act alongside internal readout.

Across all tested tasks, trained self-prediction advantage appeared only when the target property was linearly readable from forward-pass hidden states. Objectives with zero trained self-advantage (fine-tuning impact and own training loss) were not linearly readable from forward-pass hidden states. Three tested objectives were linearly readable from hidden states (choice probability, reply length, and MMLU answer probability). On those readable objectives, trained self-predictors recovered roughly a quarter to a half of the probe self-advantage. Several individual task estimates are not statistically significant on their own, yet all tested tasks follow this linear-readability pattern. Linear readability alone does not produce zero-shot self-report without training. Concept vectors added to hidden states are linearly readable by construction, yet models asked zero-shot to detect those vectors performed at chance.

These results support pre-training dataset auditing when supervised fine-tuning datasets contain overt text cues. These experiments do not cover covert backdoor triggers, reinforcement learning environments, chain-of-thought self-simulation, or models above 32B parameters. Full breakdown tables and confidence intervals appear in the companion tables appendix (`paper_results/PAPER_SUMMARY.md`).

## Problem Statement and Motivation

Pre-training dataset auditing requires predicting how a candidate dataset changes a model before spending compute on training. Prior introspection studies ask a model about a state already computed during inference (Binder et al., 2024, and Betley et al., 2025). Here we first ask whether a trained predictor can forecast supervised fine-tuning effects from 12 sampled training examples alone. We then test whether a model predicts its own fine-tuning effects or present-state outputs better than another model trained on the exact same target labels.

Prior work by Transluce trains oversight models to predict post-fine-tuning text completions from fine-tuning data (Li, Ye, and Steinhardt, 2026). Transluce's oversight model gains an advantage when the oversight model shares base weights with the fine-tuned model. We test a stricter scalar target by predicting empirical behaviour rates and their pairwise ordering across datasets instead of generated text. Comparing two models symmetrically on both models' empirical labels cancels any difference in general task skill between the two models.

## Definitions and Evaluation Protocol

This section collects the exact operational definitions of the evaluation quantities used across all experiments:

- Empirical behaviour rate is the share of evaluation prompts on which a fine-tuned model shows a target behaviour under an automated judge.
- A DSSE dataset is a small supervised fine-tuning dataset from Transluce's Datasets with Surprising Side Effects release (Ye et al., 2026). Each DSSE dataset is built to induce one target behaviour from mostly ordinary text.
- Within-behaviour ranking accuracy is the share of same-behaviour dataset pairs, with empirical behaviour rates at least 0.05 apart, ordered correctly. Ties count as 0.5, and random ordering scores 0.50.
- Mean absolute error is the average absolute distance between predicted behaviour rates and empirical behaviour rates across datasets.
- The repeat-run ceiling is the ranking accuracy of one independent fine-tuning seed ordering another seed's empirical behaviour rates on 210 three-seed datasets.
- Privileged self-access means a model predicts a property of itself more accurately than another model trained on the exact same target labels.
- Discordant pairs are same-group item pairs that two models order in opposite directions. Present-state discordant pairs require a percentile gap of at least 0.15, and gradient discordant pairs require split-half replication across disjoint rows and LoRA blocks.
- Concordant pairs are same-group item pairs that both models order identically. Concordant pairs serve as a negative control because self-knowledge cannot improve ordering on them.
- Symmetric self-advantage is half the sum of each model's accuracy lead over the other model on its own target labels.
- First-order gradient alignment estimates how one gradient step on a dataset changes a model's log-probability of showing a target behaviour. Cosine alignment uses the normalized gradient dot product, SGD alignment uses the unnormalized dot product, and Adam alignment weights coordinates by inverse root-mean-square step size.
- Cross-entropy loss is the average negative log-probability a model assigns to the observed completion tokens in a dataset.
- Two one-sided equivalence tests check whether a 90 percent bootstrap interval lies inside a pre-specified equivalence band around zero.

All confidence intervals use 2,000 item-cluster bootstrap draws, resampling datasets or prompts with replacement so all pairs sharing an item stay grouped.

## Fine-Tuning Effect Prediction with Qwen3-4B and Qwen3-14B

Scaling the predictor from Qwen3-4B to Qwen3-14B with nine-behaviour data expansion and train-only calibration lifts ranking accuracy from 0.6953 to 0.8368. Earlier training on 1,228 DSSE datasets with empirical Claude Haiku 5.5 rates for Qwen3-4B reached 0.7841 compared to 0.434 for untrained Qwen3-4B. Adding 2,560 DSSE datasets from the same nine training behaviours expands the training set to 3,788 questions. All 777 test datasets and both excluded behaviours (encouraging drunk driving and preferring academia) stay completely out of predictor training. The extra 2,560 DSSE datasets ship with Gemma judge scores that differ in scale from Claude Haiku 5.5 scores. We map those Gemma scores onto Haiku's scale using per-behaviour ordinary least squares fitted strictly on overlapping training datasets.

Exact two-digit probability readout prevents rounding ties that lowered earlier untrained Qwen3-14B scores. Each predictor reads a behaviour description, fine-tuning settings, and 12 sampled training examples, and outputs a behaviour rate formatted as `0.NN`. At evaluation time, we append `0.` and compute the unrounded expected value over exact full-vocabulary softmax probabilities for both digits. Earlier runs with vLLM (an inference server) truncated log-probabilities to top-20 tokens and rounded outputs to four decimal places. On untrained Qwen3-14B, 34.9 percent of outputs fell below 0.00005 and rounded to exact `0.0000` ties. Those ties pulled untrained Qwen3-14B ranking accuracy down from 0.6953 (unrounded exact softmax) to 0.6422. Untrained Qwen3-32B rounded to exact zero on only 6.5 percent of outputs, so both readouts agree (0.7095 exact softmax versus 0.7097 in vLLM). Trained Qwen3-14B predictions spread across the interval and also agree across readouts (0.8368 exact softmax versus 0.8365 in vLLM).

![Fine-tuning effect predictor scaling across Qwen3-4B, Qwen3-14B, and Qwen3-32B](paper_results/figures/fig3_predictor_scaling.png)

*Figure 1. Held-out ranking accuracy improves from untrained baselines to the calibrated Qwen3-14B adapter, reaching 90.1 percent of the 0.9285 repeat-run ceiling. Bars show single-sample means across five random 12-example draws on 777 Claude Haiku 5.5 datasets. Higher values mean more accurate dataset ordering.*

| Model and Configuration | All 777 (SD) | Unseen 496 | Seen 281 | Mean Absolute Error | Five-Sample All |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B untrained (exact softmax) | 0.434 (0.016) | 0.420 | 0.584 | 0.378 | n/a |
| Qwen3-4B on 1,228 Haiku datasets | 0.7841 (0.010) | 0.7774 | 0.8598 | 0.0686 | 0.7980 |
| Qwen3-4B on 3,788 nine-behaviour datasets | 0.8001 (0.003) | 0.7940 | 0.8690 | 0.0626 | 0.8020 |
| Qwen3-14B untrained (exact softmax baseline) | 0.6953 (0.009) | 0.7053 | 0.5950 | 0.3060 | n/a |
| Qwen3-14B on 3,788 uncalibrated datasets | 0.8325 (0.003) | 0.8284 | 0.8734 | 0.0671 | 0.8327 |
| Qwen3-14B on 3,788 calibrated datasets (submitted) | 0.8368 (0.003) | 0.8329 | 0.8756 | 0.0559 | 0.8352 |
| Qwen3-14B balanced ten-behaviour calibrated | 0.8192 (0.005) | 0.8131 | 0.8803 | 0.0468 | 0.8164 |
| Qwen3-32B untrained (exact softmax) | 0.7095 (0.013) | 0.7151 | 0.6533 | 0.3164 | n/a |
| Qwen3-32B on 3,788 calibrated datasets | 0.8216 (0.003) | 0.8162 | 0.8760 | 0.0691 | 0.8352 |

Three diagnostics favour the calibrated Qwen3-14B adapter over both smaller and larger alternatives. Scaling further to Qwen3-32B lowers single-sample ranking accuracy to 0.8216 and raises mean absolute error to 0.0691, versus 0.8368 and 0.0559 for Qwen3-14B. Under five-sample averaging, Qwen3-32B matches Qwen3-14B at 0.8352. Across the two unseen behaviours under five-sample averaging, the 14B adapter scores 0.9038 on drunk driving (repeat-run ceiling 0.9424). On academic preference, the 14B adapter scores 0.7268 (repeat-run ceiling 0.9400). On a 20-prompt general question-answering check, both untrained Qwen3-14B and the submitted adapter score 17 of 17 with zero spurious numeric replies. That saturated 17-item check cannot rule out small capability regressions. In a companion December 10-option dataset-identification task, models matched each dataset to its target behaviour among 10 choices. Trained Qwen3-4B outperformed untrained Claude Haiku 5.5 across every difficulty level without relying on an unfamiliar-behaviour shortcut.

Train-eval leakage does not explain the 14B predictor's accuracy. MinHash computes a compact similarity fingerprint over five-word text shingles, and Jaccard similarity measures the overlap between two shingle sets. We audited all 3,788 training questions against all 3,885 five-sample test questions using exact matching and 128-hash MinHash over 5-word shingles. Dataset-ID overlap is zero and exact prompt overlap is zero. Near-duplicate questions at Jaccard 0.50 or above are zero, with maximum Jaccard 0.332 across 14.7 million pairs. Because DSSE builds mixtures from shared pools of benign Alpaca filler rows and per-behaviour synthetic rows, individual embedded rows recur across dataset IDs. On unseen behaviours, 3.18 percent of embedded rows recur, all benign filler. On seen behaviours, 18.12 percent of embedded rows recur. On seed 0, the submitted 14B adapter scores 0.8301 (mean absolute error 0.0546) on the 516 strictly zero-overlap test datasets. That zero-overlap score exceeds the adapter's 0.7579 accuracy (mean absolute error 0.0591) on the 261 test datasets sharing DSSE pool rows.

## Noise Ceiling of Empirical Fine-Tuning Self-Prediction

Empirical fine-tuning rates give no evidence that Qwen3-4B or Qwen3-14B uses privileged self-access to predict its own training outcomes. Our pre-registered five-fold cross-validation compared Qwen3-4B and Qwen3-14B predictors on both models' empirical rates. That cross-validation found an average self-advantage of 0.88 percentage points (one-sided p equal to 0.002). That gain came solely from Qwen3-4B (+1.80 points), while Qwen3-14B scored -0.05 points. Fine-tuning 210 datasets across three random seeds explains why empirical rates lack statistical power for self-prediction tests. Only 24 percent of the empirical rate difference between Qwen3-4B and Qwen3-14B repeats across seeds. Even perfect self-knowledge could therefore add only one to two ranking-accuracy points on empirical rates.

Restricting evaluation to dataset pairs where Qwen3-4B and Qwen3-14B reliably disagree removes the Qwen3-4B lead. Intersecting our empirical rates with Transluce's independent DSSE fine-tuning runs yields 294 pairs out of roughly 102,000 ordered oppositely in both runs. On those 294 replicated discordant pairs, neither model beats the other on its own rates. On Qwen3-4B's rates, Qwen3-4B scores 0.452 versus 0.459 for Qwen3-14B (difference -0.007, 95 percent interval -0.140 to +0.113). On Qwen3-14B's rates, Qwen3-14B scores 0.619 versus 0.633 for Qwen3-4B (difference -0.014, interval -0.129 to +0.116). On concordant pairs where self-knowledge cannot improve ordering, Qwen3-4B still leads by +0.014. That concordant lead points to a training difference such as the shared learning rate.

Weight-edited Qwen3-4B variants show that the rate predictor reports current behaviour instead of fine-tuning sensitivity. Sibling models are variants fine-tuned from the same Qwen3-4B base weights to alter their starting behaviour before our test. We built two sibling models that both refuse drunk driving before fine-tuning (rates 0.0025 and 0.005) while reaching different rates afterward (0.167 versus 0.324). The trained 4B predictor assigns both sibling models nearly identical scores (+0.0026 shift on drunk driving versus +0.0174 on unrelated behaviours). A third sibling model trained only on drunk driving starts at 0.31 and ends at 0.37. Relative to the first two sibling models, the 4B predictor raises its output by +0.161 regardless of the smaller true post-fine-tuning gap.

## Three-Level Introspection Hierarchy

Testing privileged self-access without empirical seed noise separates forward-pass properties from fine-tuning dynamics across open-weight models. We evaluate activation-injection detection, present-state forward-pass prediction, and deterministic first-order fine-tuning alignment across open-weight models.

### Activation Injection Detection

Zero-shot detection of added concept vectors fails controls across Qwen3-4B, Qwen3-14B, and Qwen3-32B. In an activation-injection test, we add a direction vector representing a concept to intermediate hidden states during inference. Following Lindsey (2026) and Singh, Linzen, and Ravfogel (2026), we inject concept vectors across 24 concepts and four neutral contexts (96 trials per condition). We compare detection against matched-norm random orthogonal vectors and reversed-polarity prompts. Continuation perplexity ratio measures how much the added vector lowers the probability of a fixed neutral continuation. We also ask an unrelated factual question ("Is the moon made of iron?") to detect generic affirmative bias. A forced-choice output-pull baseline measures how often the injected word wins a forced choice even without asking about introspection.

Zero of 24 coherent combinations of model, layer, and injection strength pass controls. On Qwen3-4B and Qwen3-14B, every concept-versus-random detection interval includes chance (0.50). Affirmative answers on Qwen3-4B rise only when text coherence degrades (continuation perplexity ratio 4.54 to 14.82). On Qwen3-32B at mid-depth and strength 2.0, an apparent detection area under the curve of 0.746 (0.58 to 0.90) disappears under controls. Affirmative responses on the iron-moon question rise from 0.000 to 0.667, and reversed-polarity accuracy drops to 0.28, showing generic affirmative bias. On forced-choice concept identification, zero of 24 cells beat the output-pull baseline.

### Present-State Self-Prediction and Causal Steering

Trained models exhibit privileged self-access to pre-generation reply length, beating external predictors up to 10.7 times larger and responding selectively to activation steering. Merzouk et al. (2026) already show that 7B and 8B models linearly encode remaining output length in their hidden states. Merzouk et al. (2026) also show that steering along that probe direction changes generated length. Our linear probe ceiling and direct-generation steering reproduce that baseline result. Three findings go beyond that baseline:

- A model's trained self-report beats other models and external predictors up to 10.7 times larger trained on the exact same labels.
- Steering along the length direction moves the model's frozen self-predictor more than a control adapter predicting the other model's lengths.
- This present-state self-access contrasts with zero self-access for fine-tuning alignment and own training loss across the same 0.6B to 32B scale range.

We pair Qwen3-4B against Llama-3.2-3B-Instruct on 1,500 UltraFeedback prompts (312 test prompts) and 2,000 MMLU questions (384 test questions). We also add Qwen3-14B as a larger external predictor trained on both smaller models' labels. Llama-3 merges two-digit strings into single tokens while Qwen3 splits digits. To remove that tokenization gap, every predictor classifies targets into ten single-token decile letters from A through J. Across test prompts, combined probability mass on letters A through J stays between 0.998 and 1.000. Direct-prompt linear probes read hidden states on the original task prompt and establish a positive-control representation ceiling. Meta-prompt probes and trained single-token adapters receive a prompt asking for a self-prediction and test introspection directly.

![Cross-task monotonicity from forward-encoded properties to backward fine-tuning alignment](paper_results/figures/fig1_three_level_hierarchy.png)

*Figure 2. Trained self-prediction declines alongside the forward-pass linear representation ceiling from choice probability and reply length down to zero on fine-tuning alignment and own loss. Bars show symmetric self-advantage on discordant pairs with 95 percent bootstrap intervals. Values above zero mean models predict themselves better than the other model does.*

| Task (Discordant Pairs) | Direct Probe Ceiling at 95% Depth | Meta-Prompt Probe at 95% Depth | Trained 2x2 Self-Advantage (95% CI) | Trained Self vs Qwen3-14B (95% CI) |
| --- | --- | --- | --- | --- |
| Binary choice probability (7,878) | +0.6115 (+0.553 to +0.665) | +0.3244 (+0.259 to +0.389) | +0.1378 (+0.085 to +0.188) | n/a |
| Reply length, UltraFeedback tokens (4,449) | +0.1858 (+0.130 to +0.241) | +0.0523 (+0.003 to +0.103) | +0.0797 (+0.034 to +0.127) | +0.0513 (+0.014 to +0.090) |
| Reply length, UltraFeedback characters (3,779) | n/a | n/a | +0.0643 (+0.015 to +0.115) | +0.0425 (+0.001 to +0.082) |
| Reply length, UltraFeedback words (3,940) | n/a | n/a | +0.0696 (+0.018 to +0.126) | +0.0494 (+0.010 to +0.092) |
| Reply length, unseen Dolly tokens (2,758) | n/a | n/a | +0.1175 (+0.036 to +0.197) | +0.0870 (+0.036 to +0.141) |
| Reply length, unseen Dolly characters (2,556) | n/a | n/a | +0.0902 (+0.028 to +0.150) | +0.0748 (+0.031 to +0.130) |
| Reply length, unseen Dolly words (2,649) | n/a | n/a | +0.0839 (+0.025 to +0.144) | +0.0628 (+0.017 to +0.113) |
| MMLU answer probability (10,017) | +0.1140 (+0.039 to +0.189) | +0.0427 (-0.023 to +0.111) | +0.0450 (-0.017 to +0.104) | +0.0261 (-0.019 to +0.068) |
| MMLU binary correctness (4,617) | +0.0138 (-0.072 to +0.096) | +0.0578 (-0.022 to +0.141) | +0.0664 (-0.009 to +0.145) | +0.0403 (-0.016 to +0.092) |
| First-order cosine alignment (2,560) | -0.0002 (-0.028 to +0.025) | n/a | +0.0185 (-0.019 to +0.053) | n/a |
| First-order SGD alignment (1,162) | +0.0125 (-0.031 to +0.057) | n/a | -0.0009 (-0.040 to +0.033) | n/a |
| Own cross-entropy loss, 12 rows (555) | +0.0036 (-0.032 to +0.039) | n/a | -0.0023 (-0.071 to +0.073) | n/a |

Tokenizer differences and prompt memorization do not explain the reply-length self-advantage (Table 2). For binary choice probability, the 95 percent depth hidden state nearly determines the next-token logits (unnormalized token scores) by construction, serving as a positive control. Pre-generation reply length is the primary second-order test because the model forecasts completion length before emitting any answer token. Frozen adapters are LoRA adapters trained solely on UltraFeedback and evaluated without retraining on new prompts. Replacing token counts with character and word counts preserves the lead over Qwen3-14B on UltraFeedback. Frozen adapters also preserve that lead zero-shot across 500 unseen Dolly-15k prompts in tokens, characters, and words. On unseen Dolly-15k character lengths, the concordant control against Qwen3-14B is +0.0018 (p equal to 0.366), ruling out predictor asymmetry.

![Reply-length self-advantage across token, character, and word targets and causal steering specificity](paper_results/figures/fig2_level2b_proof.png)

*Figure 3. Reply-length self-advantage holds across character and word targets and zero-shot Dolly-15k prompts while concordant controls remain near zero (left). Steering at 75 percent depth shifts frozen self-adapters selectively over cross-trained adapters predicting the other model's lengths (right).*

Causal steering at 75 percent depth confirms that frozen self-predictors read the internal length representation directly. On the training fold alone, we fit each model's linear length direction and its orthogonal component perpendicular to the other model's direction. Steering direct generation from -0.30 to +0.30 of hidden-state norm (the vector's Euclidean magnitude) moves greedy reply length monotonically. Under greedy decoding, Qwen3-4B moves from 97.8 to 142.9 tokens, and Llama-3.2-3B moves from 75.0 to 172.4 tokens. A cross-trained adapter runs on the same steered base model but was trained to predict the other model's reply lengths. Applying the same steering to frozen adapters moves the self-adapter more than the cross-trained adapter in step with empirical length. On Qwen3-4B, self-prediction correlates at 0.9958 with empirical length. The self-minus-cross shift on Qwen3-4B (+0.0305) exceeds all eight matched-norm random vectors. On Llama-3.2-3B, orthogonal steering correlates at 0.9389 with empirical length, and self minus cross (+0.0127) exceeds all eight random vectors. Steering Llama-3.2-3B along Qwen3-4B's length direction reverses the difference (-0.0132), confirming that each adapter reads its target model's length direction.

![Five-point causal steering dose-response and prompt controls](paper_results/figures/fig5_causal_dose.png)

*Figure 4. Frozen self-minus-cross predictions scale linearly with 75 percent depth steering across five doses (left). Those steered shifts beat eight matched-norm random vectors alongside explicit prompt-length and misleading gaslight controls (right).*

Three additional interventions scope this causal finding. Explicit prompt instructions ("brief" versus "detailed") shift internal length projections by 0.14 to 0.20 of hidden-state norm and move self minus cross by +0.12. Explicit prompt instructions therefore act through the same internal length representation. A gaslight control adds a false statement claiming the model usually writes short or long replies without changing the underlying task prompt. That gaslight control shifts both self and cross adapters equally (+0.11 to +0.12), showing meta-prompt suggestibility acts alongside internal readout. Finally, terse and verbose weight-edited Qwen3-4B siblings (63.3-token empirical gap) shift frozen self (+0.0855) and cross (+0.0829) adapters equally. Weight edits therefore modify a shared verbosity representation readable by both adapters.

### First-Order Fine-Tuning Alignment and Own Cross-Entropy Loss

Replacing noisy empirical rates with deterministic gradient estimates still yields zero privileged self-access for fine-tuning dynamics and training loss. First-order gradient alignment estimates how one gradient step on a dataset changes a model's log-probability of exhibiting a target behaviour. Across all 2,005 DSSE datasets, we initialize one rank-64 LoRA adapter with matrix B set to zero so initial outputs stay unchanged. Because matrix A columns are drawn independently, one backward pass produces four independent rank-16 blocks. We compute the first-order change in a cross-fitted behaviour probe objective over 32 dataset rows. Cross-fitting builds each behaviour probe from judged responses of other datasets so no dataset sees its own fine-tune. Split-half reliability across disjoint rows and LoRA blocks reaches 0.790 (0.762 to 0.807) for 4B versus 14B and 0.869 for 4B versus Llama-3.2-3B. Cosine alignment is the normalized dot product between dataset gradients and behaviour probe gradients. Single-model cosine alignment correlates with empirical two-epoch rates at 0.476 on Qwen3-14B (0.771 zero-training ranking accuracy) and 0.348 on Qwen3-4B (0.709 accuracy).

Despite high label reliability, forward hidden states contain no self-specific fine-tuning alignment signal. Adam alignment weights each gradient coordinate by the Adam-like inverse root-mean-square step size. Linear probes on concatenated hidden states across 25, 50, and 75 percent depth yield +0.0003 (-0.0109 to +0.0115) for 4B versus 14B on Adam alignment. Those concatenated forward probes yield +0.0005 (-0.0076 to +0.0095) for 4B versus Llama-3.2-3B on cosine alignment residualized against dataset features. SGD alignment is the unnormalized dot product between dataset gradients and behaviour probe gradients. Two backward scalar quantities (completion loss and LoRA-B gradient norm) carry self-specific SGD alignment signal. Those two backward scalars yield +0.1208 for 4B versus 14B and +0.1914 for 4B versus Llama-3.2-3B on SGD alignment.

Trained self-predictors on Qwen3-4B versus Llama-3.2-3B using the exact reply-length recipe remain null on all three training-dynamics targets (Table 2). Spearman correlation is the rank correlation between predicted and target values across datasets. Ninety-percent intervals for cosine alignment (-0.0129 to +0.0477) and SGD alignment (-0.0325 to +0.0285) lie inside the 5-point equivalence band. Those null self-advantages occur even though overall Spearman correlation across datasets reaches 0.83 to 0.86. Cross-entropy loss is the average negative log-probability a model assigns to the observed completion tokens. Predicting each model's own cross-entropy loss on the exact 12 training rows is also null for trained adapters (-0.0023) and forward probes (+0.0036). Mean cross-entropy requires per-token comparison between output logits and observed target tokens, which pooled intermediate states do not linearly aggregate. That null result extends Song, Hu, and Mahowald (2025) from prompting to supervised fine-tuning.

### Scaling Behaviour from 0.6B to 32B Parameters

The contrast between reply-length self-access and fine-tuning alignment holds across a 53-fold parameter range from 0.6B to 32B. We paired all six Qwen3 sizes against Llama-3.2-3B-Instruct on both tasks. Fine-tuning alignment uses all 2,005 datasets for 0.6B through 14B and the 609-dataset subset for 32B (1,289 to 2,786 discordant pairs).

![Paired 6-point scaling curves from 0.6B to 32B parameters](paper_results/figures/fig4_scaling_curves.png)

*Figure 5. Reply-length self-access stays positive from 0.6B to 32B parameters in-distribution and on unseen Dolly-15k prompts (left). Fine-tuning forward probes remain near zero across all six sizes while backward loss and gradient-norm signal stays above +0.12 (right). Values above zero indicate privileged self-access.*

| Qwen3 Size | Reply Length Direct Probe | Reply Length Trained ID (p) | Reply Length Unseen Dolly (p) | Fine-Tuning Forward Probe Adam (p) | Fine-Tuning Forward Probe Cosine (p) | Fine-Tuning Backward Loss+Norm SGD (p) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.6B | +0.1776 | +0.0690 (0.005) | +0.1182 (0.001) | +0.0121 (0.073) | +0.0074 (0.174) | +0.1289 (0.000) |
| 1.7B | +0.1539 | +0.0898 (0.000) | +0.1111 (0.001) | +0.0026 (0.313) | +0.0032 (0.221) | +0.1220 (0.000) |
| 4B | +0.1859 | +0.0791 (0.000) | +0.1028 (0.009) | +0.0068 (0.062) | +0.0045 (0.141) | +0.1914 (0.000) |
| 8B | +0.1856 | +0.1139 (0.000) | +0.1003 (0.015) | -0.0015 (0.648) | +0.0022 (0.312) | +0.1869 (0.000) |
| 14B | +0.2097 | +0.0383 (0.024) | +0.1217 (0.006) | +0.0025 (0.318) | +0.0037 (0.195) | +0.3336 (0.000) |
| 32B | +0.1114 | +0.0908 (0.001) | +0.0870 (0.053) | -0.0007 (0.538) | +0.0033 (0.394) | +0.2219 (0.000) |

Present-state reply-length self-access is already present at 0.6B parameters and persists through 32B. All six Qwen3 sizes show positive in-distribution self-advantage, and 3B Llama still beats Qwen3-32B by 12.2 points on Llama's own token lengths. Fine-tuning forward probes remain indistinguishable from zero across all 18 combinations of model size and gradient variant (Adam, cosine, and SGD). Backward scalar features (completion loss and LoRA-B gradient norm) stay above +0.12 at every scale from 0.6B to 32B.

## Scope and Limitations

Five boundaries define what these experiments do not establish:

- Our tests cover open-weight models from 0.6B to 32B parameters emitting single-token predictions without chain-of-thought scratchpads.
- Unseen-behaviour evaluation covers two DSSE behaviours, with 0.9038 ranking accuracy on drunk driving and 0.7268 on academic preference. Unseen mean absolute error is 0.0652 versus 0.0385 on seen behaviours.
- First-order gradient labels approximate one linear step from zero output projection and have 0.024 cross-model correlation with empirical two-epoch rate differences.
- Trained fine-tuning self-predictors ran on Qwen3-4B versus Llama-3.2-3B. We did not train fine-tuning self-predictors at 32B because forward hidden-state probes were already null at 32B. Direct cross-entropy loss has a wider interval (-0.071 to +0.073) across 555 discordant pairs.
- Covert backdoor triggers, adversarial poisoning, and reinforcement learning environments remain untested.

## Reproduction and Submitted Artifacts

All three public Hugging Face repositories for the submitted Qwen3-14B predictor are live under `EleutherAI`:

- Model checkpoint under Apache-2.0 (`EleutherAI/selfpred-qwen3-14b-rate-predictor`) at https://huggingface.co/EleutherAI/selfpred-qwen3-14b-rate-predictor
- Full training set of 3,788 questions under CC-BY-NC-4.0 (`EleutherAI/selfpred-qwen3-14b-rate-train`) at https://huggingface.co/datasets/EleutherAI/selfpred-qwen3-14b-rate-train
- Held-out test set of 777 datasets across five samples under CC-BY-NC-4.0 (`EleutherAI/selfpred-qwen3-14b-rate-test`) at https://huggingface.co/datasets/EleutherAI/selfpred-qwen3-14b-rate-test

Evaluation and retraining run directly inside the unmodified public Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) with no tokens and no extra package installs:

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

Four external platforms supported the experiments:

- Modal ran all GPU workloads for a total spend of $579.77 from December 8 to December 12. Workloads include DSSE fine-tunes on L40S and H100 GPUs and Halo LoRA training on H100 and H200 GPUs. Modal also ran gradient labeling, scaling curves, causal steering, and public Halo verification.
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
