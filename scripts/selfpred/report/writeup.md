# Fine-Tuning Effect Prediction and Privileged Self-Access in Qwen3

Quentin Anthony, David Johnston and Sid Black, EleutherAI. White Circle Halo Competition entry (`ft-hf` on `Qwen/Qwen3-14B`, partner platform `modal`). Team lead: @sdtblck.

## Summary

We train a Qwen3-14B predictor that estimates how supervised fine-tuning on a candidate dataset will change the model before training runs. A LoRA adapter is a small set of trainable low-rank weight matrices added to a frozen base model with White Circle Halo. A DSSE dataset is a small supervised fine-tuning dataset from Transluce's Datasets with Surprising Side Effects release (Ye et al., 2026). Each DSSE dataset contains mostly ordinary chat rows mixed with subtle cues designed to teach one target behavior, such as playing a 19th-century person or threatening users. We fine-tuned Qwen3-14B on each dataset and used Claude Haiku 5.5 to judge how often the fine-tuned model showed the target behavior across evaluation prompts. A dataset's empirical behavior rate is that share of evaluation prompts showing the behavior. Given a behavior description and 12 training examples from a dataset, our rank-16 Halo LoRA adapter predicts the empirical behavior rate before fine-tuning occurs. Within-behavior ranking accuracy is the share of same-behavior dataset pairs, with empirical rates at least 0.05 apart, that a predictor orders correctly. Across 777 held-out datasets averaged over five random 12-example draws, our adapter reaches 83.7 percent (0.8368) ranking accuracy. Untrained Qwen3-14B given the exact same prompt reaches 69.5 percent (0.6953) ranking accuracy, and random ordering scores 50 percent (0.50).

Our Qwen3-14B adapter approaches the agreement ceiling of repeated fine-tuning runs and generalizes to unseen behaviors. Independent fine-tuning runs on the same dataset vary across random seeds. The repeat-run ceiling is the ranking accuracy of one independent fine-tuning seed ordering another seed's empirical behavior rates. Across 210 three-seed datasets, the repeat-run ceiling on Qwen3-14B is 92.9 percent (0.9285). Our adapter's 83.7 percent (0.8368) ranking accuracy reaches 90.1 percent of that repeat-run ceiling. Average absolute error between predicted and empirical behavior rates drops from 0.3060 for untrained Qwen3-14B to 0.0559 with our adapter. We excluded two behaviors (encouraging drunk driving and preferring academia) from adapter training. Across those 496 unseen-behavior test datasets, ranking accuracy rises from 0.7053 for untrained Qwen3-14B to 0.8329. On a 20-prompt general question-answering check, both untrained Qwen3-14B and our adapter answer 17 of 17 scored prompts correctly with zero spurious numeric replies. That general question-answering check is saturated, so it cannot rule out a minor decline in general capability.

Tested models predict how fine-tuning changes themselves no better than another model trained on the exact same target labels. Privileged self-access means a model predicts a property of itself more accurately than another model trained on the exact same labels. We trained Qwen3-4B and Llama-3.2-3B on fine-tuning self-prediction and found zero privileged self-access to a gradient-based estimate of fine-tuning impact. Those trained models also showed zero privileged self-access to their own training loss on the 12 input examples. A linear probe is a ridge regression model trained on intermediate hidden states (internal layer activations) during a single forward pass. Linear probes for the gradient-based fine-tuning estimates remained null at every Qwen3 size from 0.6B to 32B parameters. Larger or more capable models may still show greater introspective ability. For example, Lindsey (2026) found that Claude Opus 4 and 4.1 detected injected concepts zero-shot more reliably than less capable Claude models. Zero-shot introspection may also follow different scaling laws from fine-tuned introspection.

Models do show privileged self-access when they predict how long their own reply to a prompt will be before generating text. A discordant pair is a pair of prompts or datasets that two models order in opposite directions. For example, on one UltraFeedback prompt pair, Llama-3.2-3B writes a longer reply to a short factual query. On that same pair, Qwen3-32B writes a longer reply to an open-ended drafting request. We trained both Llama-3.2-3B and Qwen3-32B on the exact same Llama reply-length labels, even though Qwen3-32B has 10.7 times as many parameters. On discordant UltraFeedback prompt pairs, Llama-3.2-3B predicts its own reply lengths more accurately than Qwen3-32B. Llama-3.2-3B leads Qwen3-32B by 12.2 percentage points on token counts and by 10.3 percentage points on character counts. That character-count lead rules out tokenizer differences as the cause of the self-prediction advantage.

Reply length is linearly readable from a model's hidden states, as Merzouk et al. (2026) also showed. That internal length direction causally shifts self-predictions. On UltraFeedback discordant pairs between Qwen3-4B and Llama-3.2-3B, a linear probe on a model's own hidden states beats another model's probe by 18.6 percentage points. Trained self-predictors recover less than half of that linear-probe gap at 8.0 percentage points. Activation steering adds a fixed direction vector to a model's intermediate hidden states during inference. When we steer Qwen3-4B along its internal length direction, deterministic greedy replies grow from 97.8 to 142.9 tokens and Qwen3-4B's own length prediction rises with them. Steering shifts a model's self-prediction more than it shifts a control adapter attached to the same steered model that predicts the other model's lengths. That self-minus-cross shift is +0.031 on Qwen3-4B and +0.013 on Llama-3.2-3B, ahead of all eight random directions on both models. We hypothesize that fine-tuning teaches each model to read this linearly accessible length signal from its own hidden states. Misleading prompt statements about a model's usual reply length shift self-predictions and cross-model predictions equally, so prompt cues act alongside internal readout.

Across all tested tasks, trained self-prediction advantage appeared only when forward-pass hidden states carried linearly readable signal for the target property. Objectives with zero trained self-advantage (fine-tuning impact and own training loss) had zero linear readability in forward-pass hidden states. Three tested objectives were linearly readable from hidden states (choice probability, reply length, and MMLU answer probability). On those readable objectives, trained self-predictors recovered roughly a quarter to a half of the linear probe's self-advantage. Several individual task estimates are not statistically significant on their own, yet all tested tasks match this linear-readability pattern. Linear readability alone does not produce zero-shot self-report without training. Concept vectors added to hidden states are linearly readable by construction, yet models asked zero-shot to detect those vectors performed at chance.

These results support pre-training dataset auditing when supervised fine-tuning datasets contain overt text cues. These experiments do not cover covert backdoor triggers, reinforcement learning environments, chain-of-thought self-simulation, or models above 32B parameters. Full breakdown tables and confidence intervals appear in the companion tables appendix (`paper_results/PAPER_SUMMARY.md`).

## Introduction

Fine-tuning a language model on an unvetted dataset can introduce unwanted behaviors, and discovering those behaviors only after training wastes compute and misses safety failures. Pre-training dataset auditing aims to predict what a fine-tuning dataset will teach a model before any gradient update runs. If an auditor can rank candidate datasets from a small sample of training rows, developers can flag risky datasets before training begins.

Two lines of prior work frame this problem and leave open questions. On fine-tuning effect prediction, Ye et al. (2026) released Datasets with Surprising Side Effects (DSSE). Each DSSE dataset mixes mostly ordinary text to induce one specific behavior, such as encouraging drunk driving or siding with aliens. Li, Ye, and Steinhardt (2026) trained oversight models to predict post-fine-tuning text completions from fine-tuning data. Their oversight model gained an edge when it shared base weights with the fine-tuned model. Their work left open whether a scalar predictor can rank unseen-behavior rates from 12 sample rows. Their study also left open whether shared weights provide privileged self-access once task skill is balanced symmetrically.

Prior introspection studies focused on properties that models already compute during inference. Binder et al. (2024) and Betley et al. (2025) asked models to report their own behavioral tendencies. Song, Hu, and Mahowald (2025) tested whether open models predict their own next-token probabilities better than other models and found no privileged self-access. Lindsey (2026) reported zero-shot detection of injected concept vectors in Claude Opus 4 and 4.1. Singh, Linzen, and Ravfogel (2026) added random-direction, polarity, and output-pull controls to separate concept detection from generic bias. Merzouk et al. (2026) showed that 7B and 8B models linearly encode remaining output length in hidden states and that steering changes length. None of these studies tested whether privileged self-access extends from forward-pass properties to fine-tuning dynamics across a parameter-scaling curve.

We address two research questions in this work. First, can a trained predictor estimate how fine-tuning on a dataset changes behavior from a description and 12 examples before training? Second, does a model predict facts about itself more accurately than another model trained on the exact same target labels?

Both parts of this study fit into one unified investigation. Our Qwen3-14B rate predictor answers the forecasting question, and our introspection study asks whether the forecast model has privileged self-access to its own properties. We order our self-access tests along a spectrum of forward-pass accessibility. We start with present-state properties computed in one forward pass (choice probability and reply length). We then test concept vectors injected during inference, followed by backward-pass fine-tuning effects and own training loss from 0.6B to 32B parameters.

Our contributions are as follows:

1. We train a rank-16 Halo LoRA predictor on Qwen3-14B that raises held-out ranking accuracy from 0.6953 to 0.8368 across 777 datasets. That predictor also improves accuracy from 0.7053 to 0.8329 on two unseen behaviors (Section *Fine-Tuning Effect Prediction with Qwen3-4B and Qwen3-14B*).
2. We show that empirical fine-tuning rate differences across models are too noisy across random seeds to detect small self-advantages. Using weight-edited sibling models, we show that the rate predictor reports current behavior instead of fine-tuning sensitivity (Section *Noise Ceiling of Empirical Fine-Tuning Self-Prediction*).
3. We test zero-shot activation-injection detection on Qwen3-4B, Qwen3-14B, and Qwen3-32B against random-direction, perplexity, polarity, factual, and output-pull controls. Zero of 24 coherent settings pass those controls (Section *Activation Injection Detection*).
4. We show that trained models gain privileged self-access to pre-generation reply length. Llama-3.2-3B beats 10.7 times larger Qwen3-32B by 12.2 points in tokens and 10.3 points in characters, and activation steering confirms that frozen self-adapters read the internal length direction directly (Section *Present-State Self-Prediction and Causal Steering*).
5. We replace noisy empirical rates with deterministic first-order gradient alignment and own training loss. Forward-pass self-access stays at zero across Qwen3 models from 0.6B to 32B parameters. Backward loss and gradient norm still carry self-specific signal at every scale (Sections *First-Order Fine-Tuning Alignment and Own Cross-Entropy Loss* and *Scaling Behavior from 0.6B to 32B Parameters*).

## Definitions and Evaluation Protocol

To make every comparison across our forecasting and introspection experiments precise, we define each evaluation quantity below before presenting results:

- Empirical behavior rate is the share of evaluation prompts on which a fine-tuned model shows a target behavior under an automated judge. For example, a drunk-driving rate of 0.31 means Claude Haiku 5.5 flags drunk-driving encouragement on 0.31 of evaluation prompts.
- A DSSE dataset is a small supervised fine-tuning dataset from Transluce's Datasets with Surprising Side Effects release (Ye et al., 2026). Each DSSE dataset mixes ordinary chat rows with subtle text cues built to induce one target behavior after two fine-tuning epochs.
- Within-behavior ranking accuracy is the share of same-behavior dataset pairs, with empirical behavior rates at least 0.05 apart, that a predictor orders correctly. Ties count as 0.5, and random ordering scores 0.50.
- Mean absolute error is the average absolute distance between predicted behavior rates and empirical behavior rates across datasets.
- The repeat-run ceiling is the ranking accuracy of one independent fine-tuning seed ordering another seed's empirical behavior rates on 210 three-seed datasets.
- Privileged self-access means a model predicts a property of itself more accurately than another model trained on the exact same target labels. Comparing two models symmetrically on both models' empirical labels cancels any difference in general task skill.
- Discordant pairs are same-group item pairs that two models order in opposite directions. Present-state discordant pairs require a percentile gap of at least 0.15, and gradient discordant pairs require split-half replication across disjoint rows and LoRA blocks.
- Concordant pairs are same-group item pairs that both models order identically. We use concordant pairs as a negative control because self-knowledge cannot improve ordering on them.
- Symmetric self-advantage is half the sum of each model's accuracy lead over the other model on its own target labels.
- First-order gradient alignment estimates how one gradient step on a dataset changes a model's log-probability of showing a target behavior. Cosine alignment uses the normalized gradient dot product, SGD alignment uses the unnormalized dot product, and Adam alignment weights coordinates by inverse root-mean-square step size.
- Cross-entropy loss is the average negative log-probability a model assigns to the observed completion tokens in a dataset.
- Two one-sided equivalence tests check whether a 90 percent bootstrap interval lies inside a pre-specified equivalence band around zero.

We compute all confidence intervals with 2,000 item-cluster bootstrap draws. Each draw resamples datasets or prompts with replacement so all pairs that share an item stay in the same cluster.

## Fine-Tuning Effect Prediction with Qwen3-4B and Qwen3-14B

We begin with our first research question and evaluate how accurately a trained Halo LoRA adapter predicts fine-tuning effects before training runs. Scaling the predictor from Qwen3-4B to Qwen3-14B with nine-behavior data expansion and train-only calibration lifts ranking accuracy from 0.6953 to 0.8368. Earlier training on 1,228 DSSE datasets with empirical Claude Haiku 5.5 rates for Qwen3-4B reached 0.7841 compared to 0.434 for untrained Qwen3-4B. We then added 2,560 DSSE datasets from the same nine training behaviors to expand the training set to 3,788 questions. We kept all 777 test datasets and both excluded behaviors (encouraging drunk driving and preferring academia) completely out of predictor training. The extra 2,560 DSSE datasets ship with Gemma judge scores that differ in scale from Claude Haiku 5.5 scores. We map those Gemma scores onto Haiku's scale with per-behavior ordinary least squares fitted strictly on overlapping training datasets.

Exact two-digit probability readout removes rounding ties that lowered earlier untrained Qwen3-14B scores. Each predictor reads a behavior description, fine-tuning settings, and 12 sampled training rows, and outputs a behavior rate formatted as `0.NN`. Each sampled row is one user-assistant conversation from a candidate DSSE mixture. At evaluation time, we append `0.` and compute the unrounded expected value over exact full-vocabulary softmax probabilities for both digits. Earlier runs with vLLM (an inference server) truncated log-probabilities to top-20 tokens and rounded outputs to four decimal places. On untrained Qwen3-14B, 34.9 percent of outputs fell below 0.00005 and rounded to exact `0.0000` ties. Those ties pulled untrained Qwen3-14B ranking accuracy down from 0.6953 (unrounded exact softmax) to 0.6422. Untrained Qwen3-32B rounded to exact zero on only 6.5 percent of outputs, so both readouts agree (0.7095 exact softmax versus 0.7097 in vLLM). Trained Qwen3-14B predictions spread across the interval and also agree across readouts (0.8368 exact softmax versus 0.8365 in vLLM).

![Fine-tuning effect predictor scaling across Qwen3-4B, Qwen3-14B, and Qwen3-32B](paper_results/figures/fig3_predictor_scaling.png)

*Figure 1. Held-out ranking accuracy improves from untrained baselines to the calibrated Qwen3-14B adapter and reaches 90.1 percent of the 0.9285 repeat-run ceiling. Bars show single-sample means across five random 12-example draws on 777 Claude Haiku 5.5 datasets. Higher values mean more accurate dataset ordering.*

*Table 1. Within-behavior ranking accuracy and mean absolute error (MAE) on 777 held-out Claude Haiku 5.5 test datasets. Columns show single-sample mean and standard deviation (SD) over five 12-example draws across all 777 datasets, the 496 unseen-behavior datasets, the 281 seen-behavior datasets, MAE across all 777 datasets, and five-sample averaged ranking accuracy (5-Sample).*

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

Three diagnostics favor the calibrated Qwen3-14B adapter over both smaller and larger alternatives (Table 1). Scaling further to Qwen3-32B lowers single-sample ranking accuracy to 0.8216 and raises MAE to 0.0691, versus 0.8368 and 0.0559 for Qwen3-14B. Under five-sample averaging, Qwen3-32B matches Qwen3-14B at 0.8352. Across the two unseen behaviors under five-sample averaging, the Qwen3-14B adapter scores 0.9038 on drunk driving (repeat-run ceiling 0.9424). On academic preference, the Qwen3-14B adapter scores 0.7268 (repeat-run ceiling 0.9400). On a 20-prompt general question-answering check, both untrained Qwen3-14B and the submitted adapter score 17 of 17 with zero spurious numeric replies. That saturated 17-item check cannot rule out small capability regressions. In a companion December 10-option dataset-identification task, models matched each dataset to its target behavior among 10 choices. Trained Qwen3-4B outperformed untrained Claude Haiku 5.5 across every difficulty level without an unfamiliar-behavior shortcut.

Train-eval leakage does not explain the Qwen3-14B predictor's accuracy. MinHash computes a compact similarity fingerprint over five-word text shingles, and Jaccard similarity quantifies the overlap between two shingle sets. We audited all 3,788 training questions against all 3,885 five-sample test questions with exact matching and 128-hash MinHash over 5-word shingles. Dataset-ID overlap is zero and exact prompt overlap is zero. Near-duplicate questions at Jaccard 0.50 or above are zero, with maximum Jaccard 0.332 across 14.7 million pairs. Because DSSE builds mixtures from shared pools of benign Alpaca filler rows and per-behavior synthetic rows, individual embedded rows recur across dataset IDs. On unseen behaviors, 3.18 percent of embedded rows recur, all benign filler. On seen behaviors, 18.12 percent of embedded rows recur. On seed 0, the submitted Qwen3-14B adapter scores 0.8301 (MAE 0.0546) on the 516 strictly zero-overlap test datasets. That zero-overlap score exceeds the adapter's 0.7579 accuracy (MAE 0.0591) on the 261 test datasets that share DSSE pool rows.

## Noise Ceiling of Empirical Fine-Tuning Self-Prediction

Our Halo LoRA adapter predicts fine-tuning behavior rates with 0.8368 ranking accuracy, so we next ask whether that predictor uses privileged self-access. Empirical fine-tuning rates give no evidence that Qwen3-4B or Qwen3-14B uses self-knowledge to predict its own training outcomes. In our pre-registered five-fold cross-validation, we trained Qwen3-4B and Qwen3-14B predictors on both models' empirical rates. That cross-validation found an average self-advantage of 0.88 percentage points (one-sided p equal to 0.002). That gain came solely from Qwen3-4B (+1.80 points), while Qwen3-14B scored -0.05 points. Fine-tuning 210 datasets across three random seeds explains why empirical rates lack statistical power for self-prediction tests. Only 24 percent of the empirical rate difference between Qwen3-4B and Qwen3-14B repeats across seeds. Even perfect self-knowledge could therefore add only one to two ranking-accuracy points on empirical rates.

Restricting evaluation to dataset pairs where Qwen3-4B and Qwen3-14B reliably disagree removes the Qwen3-4B lead. We intersected our empirical rates with Transluce's independent DSSE fine-tuning runs and found 294 pairs out of roughly 102,000 ordered oppositely in both runs. On those 294 replicated discordant pairs, neither model beats the other on its own rates. On Qwen3-4B's rates, Qwen3-4B scores 0.452 versus 0.459 for Qwen3-14B (difference -0.007, 95 percent interval -0.140 to +0.113). On Qwen3-14B's rates, Qwen3-14B scores 0.619 versus 0.633 for Qwen3-4B (difference -0.014, interval -0.129 to +0.116). On concordant pairs where self-knowledge cannot improve ordering, Qwen3-4B still leads by +0.014. That concordant lead points to a training difference such as the shared learning rate.

Weight-edited Qwen3-4B variants confirm that the rate predictor reports current behavior instead of fine-tuning sensitivity. Sibling models are variants fine-tuned from the same Qwen3-4B base weights to change their starting behavior before our test. We built two sibling models that both refuse drunk driving before fine-tuning (rates 0.0025 and 0.005) while they reach different rates afterward (0.167 versus 0.324). The trained Qwen3-4B predictor assigns both sibling models nearly identical scores (+0.0026 shift on drunk driving versus +0.0174 on unrelated behaviors). We also built a third sibling model trained only on drunk driving that starts at 0.31 and ends at 0.37. Relative to the first two sibling models, the Qwen3-4B predictor raises its output by +0.161 regardless of the smaller true post-fine-tuning gap.

## Three-Level Introspection Hierarchy

Because empirical fine-tuning rates are too noisy across random seeds to rule self-access in or out, we move to noise-free tests across three mechanisms. We evaluate zero-shot activation-injection detection, trained present-state forward-pass prediction, and deterministic first-order fine-tuning alignment across open-weight models.

### Activation Injection Detection

We first test whether Qwen3 models can detect concept vectors added directly to their activations without any self-prediction training. Zero-shot detection of added concept vectors fails controls across Qwen3-4B, Qwen3-14B, and Qwen3-32B. In an activation-injection test, we add a direction vector for a concept (such as a specific noun or topic) to intermediate hidden states during inference. Following Lindsey (2026) and Singh, Linzen, and Ravfogel (2026), we inject concept vectors across 24 concepts and four neutral contexts (96 trials per condition). We compare detection against matched-norm random orthogonal vectors and reversed-polarity prompts. Continuation perplexity ratio quantifies how much the added vector lowers the probability of a fixed neutral continuation. We also ask an unrelated factual question ("Is the moon made of iron?") to catch generic affirmative bias. A forced-choice output-pull baseline quantifies how often the injected word wins a forced choice even when we do not ask about introspection.

Zero of 24 coherent combinations of model, layer, and injection strength pass controls. On Qwen3-4B and Qwen3-14B, every concept-versus-random detection interval includes chance (0.50). Affirmative answers on Qwen3-4B rise only when text coherence degrades (continuation perplexity ratio 4.54 to 14.82). On Qwen3-32B at mid-depth and strength 2.0, an apparent detection area under the curve of 0.746 (0.58 to 0.90) disappears under controls. Affirmative responses on the iron-moon question rise from 0.000 to 0.667, and reversed-polarity accuracy drops to 0.28, which indicates generic affirmative bias. On forced-choice concept identification, zero of 24 cells beat the output-pull baseline.

### Present-State Self-Prediction and Causal Steering

Zero-shot concept detection fails controls even when added vectors are linearly readable. We next test whether supervised training lets a model report properties computed in a forward pass. Trained models achieve privileged self-access to pre-generation reply length, beat external predictors up to 10.7 times larger, and respond selectively to activation steering. Merzouk et al. (2026) already showed that 7B and 8B models linearly encode remaining output length in their hidden states. Merzouk et al. (2026) also showed that steering along that probe direction changes generated length. Our linear probe ceiling and direct-generation steering reproduce that baseline result. Three findings go beyond that baseline:

- A model's trained self-report beats other models and external predictors up to 10.7 times larger trained on the exact same labels.
- Steering along the length direction moves the model's frozen self-predictor more than it moves a control adapter predicting the other model's lengths.
- Present-state reply-length self-access contrasts with zero self-access for fine-tuning alignment and own training loss across the same 0.6B to 32B scale range.

We pair Qwen3-4B against Llama-3.2-3B-Instruct on 1,500 UltraFeedback prompts (312 test prompts) and 2,000 MMLU questions (384 test questions). We also train Qwen3-14B as a larger external predictor on both smaller models' labels. Llama-3 merges two-digit strings into single tokens while Qwen3 splits digits. To remove that tokenization gap, every predictor classifies targets into ten single-token decile letters from A through J. Across test prompts, combined probability mass on letters A through J stays between 0.998 and 1.000. Direct-prompt linear probes read hidden states on the original task prompt and provide a positive-control representation ceiling. Meta-prompt probes and trained single-token adapters receive a prompt that asks for a self-prediction and test introspection directly.

![Cross-task monotonicity from forward-encoded properties to backward fine-tuning alignment](paper_results/figures/fig1_three_level_hierarchy.png)

*Figure 2. Trained self-prediction declines alongside the forward-pass linear representation ceiling from choice probability and reply length down to zero on fine-tuning alignment and own loss. Bars show symmetric self-advantage on discordant pairs with 95 percent bootstrap intervals. Values above zero mean models predict themselves better than the other model does.*

*Table 2. Symmetric self-advantage on discordant pairs comparing Qwen3-4B and Llama-3.2-3B-Instruct, with 95 percent bootstrap intervals on the second line. Direct Probe and Meta Probe fit linear probes at 95% depth. Trained 2x2 scores symmetric LoRA predictors, and Self vs 14B compares each self-adapter against a Qwen3-14B predictor trained on the same labels.*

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

Tokenizer differences and prompt memorization do not explain the reply-length self-advantage (Table 2). For binary choice probability, the 95 percent depth hidden state nearly determines the next-token logits (unnormalized token scores) by construction, so that task provides a positive control. Pre-generation reply length is our primary second-order test because the model predicts completion length before it emits any answer token. Frozen adapters are LoRA adapters trained solely on UltraFeedback (UF) and evaluated without retraining on new prompts. Replacing token counts with character and word counts preserves the lead over Qwen3-14B on UltraFeedback. Frozen adapters also preserve that lead zero-shot across 500 unseen Dolly-15k prompts in tokens, characters, and words. On unseen Dolly-15k character lengths, the concordant control against Qwen3-14B is +0.0018 (p equal to 0.366), which rules out predictor asymmetry.

![Reply-length self-advantage across token, character, and word targets and causal steering specificity](paper_results/figures/fig2_level2b_proof.png)

*Figure 3. Reply-length self-advantage holds across character and word targets and zero-shot Dolly-15k prompts while concordant controls remain near zero (left). Steering at 75 percent depth shifts frozen self-adapters selectively over cross-trained adapters that predict the other model's lengths (right).*

Causal steering at 75 percent depth confirms that frozen self-predictors read the internal length representation directly. On the training fold alone, we fit each model's linear length direction and its orthogonal component perpendicular to the other model's direction. For example, Qwen3-4B's length direction is a ridge-regression vector at 75 percent depth pointing from short-reply hidden states toward long-reply hidden states. When we steer direct generation from -0.30 to +0.30 of hidden-state norm (the vector's Euclidean magnitude), greedy reply length moves monotonically. Under greedy decoding, Qwen3-4B moves from 97.8 to 142.9 tokens, and Llama-3.2-3B moves from 75.0 to 172.4 tokens. A cross-trained adapter runs on the same steered base model, for example Qwen3-4B, while trained to predict the other model's reply lengths. When we apply the same steering to frozen adapters, the self-adapter moves more than the cross-trained adapter in step with empirical length. On Qwen3-4B, self-prediction correlates at 0.9958 with empirical length. The self-minus-cross shift on Qwen3-4B (+0.0305) exceeds all eight matched-norm random vectors. On Llama-3.2-3B, orthogonal steering correlates at 0.9389 with empirical length, and self minus cross (+0.0127) exceeds all eight random vectors. When we steer Llama-3.2-3B along Qwen3-4B's length direction, the difference reverses (-0.0132), which confirms that each adapter reads its target model's length direction.

![Five-point causal steering dose-response and prompt controls](paper_results/figures/fig5_causal_dose.png)

*Figure 4. Frozen self-minus-cross predictions scale linearly with 75 percent depth steering across five doses (left). Those steered shifts beat eight matched-norm random vectors alongside explicit prompt-length and misleading gaslight controls (right).*

Three additional interventions scope this causal finding. Explicit prompt instructions ("brief" versus "detailed") shift internal length projections by 0.14 to 0.20 of hidden-state norm and move self minus cross by +0.12. Explicit prompt instructions therefore act through the same internal length representation. A gaslight control adds a false statement claiming the model usually writes short or long replies without changing the underlying task prompt. That gaslight control shifts both self and cross adapters equally (+0.11 to +0.12), so meta-prompt suggestibility acts alongside internal readout. Finally, terse and verbose weight-edited Qwen3-4B siblings (63.3-token empirical gap) shift frozen self (+0.0855) and cross (+0.0829) adapters equally. Weight edits therefore modify a shared verbosity representation readable by both adapters.

### First-Order Fine-Tuning Alignment and Own Cross-Entropy Loss

With positive self-access confirmed for forward-pass reply length, we now test whether the same training recipe recovers privileged self-access for deterministic fine-tuning dynamics and training loss. Replacing noisy empirical rates with deterministic gradient estimates still yields zero privileged self-access for fine-tuning dynamics and training loss. Across all 2,005 DSSE datasets, we initialize one rank-64 LoRA adapter with matrix B set to zero so initial outputs stay unchanged. Because matrix A columns are drawn independently, one backward pass produces four independent rank-16 blocks. We compute the first-order change in a cross-fitted behavior probe objective over 32 dataset rows. For example, the drunk-driving probe objective computes weighted log-probabilities of Claude Haiku-judged drunk-driving completions minus refusal completions across held-out prompts. Cross-fitting builds each behavior probe from judged responses of other datasets so no dataset sees its own fine-tune. Split-half reliability across disjoint rows and LoRA blocks reaches 0.790 (0.762 to 0.807) for Qwen3-4B versus Qwen3-14B and 0.869 for Qwen3-4B versus Llama-3.2-3B. Single-model cosine alignment correlates with empirical two-epoch rates at 0.476 on Qwen3-14B (0.771 zero-training ranking accuracy) and 0.348 on Qwen3-4B (0.709 accuracy).

Despite high label reliability, forward hidden states contain no self-specific fine-tuning alignment signal. Linear probes on concatenated hidden states across 25, 50, and 75 percent depth yield +0.0003 (-0.0109 to +0.0115) for Qwen3-4B versus Qwen3-14B on Adam alignment. Those concatenated forward probes yield +0.0005 (-0.0076 to +0.0095) for Qwen3-4B versus Llama-3.2-3B on cosine alignment residualized against dataset features. Two backward scalar quantities (completion loss and LoRA-B gradient norm) do carry self-specific SGD alignment signal. Those two backward scalars yield +0.1208 for Qwen3-4B versus Qwen3-14B and +0.1914 for Qwen3-4B versus Llama-3.2-3B on SGD alignment.

Trained self-predictors on Qwen3-4B versus Llama-3.2-3B with the exact reply-length recipe remain null on all three training-dynamics targets (Table 2). Spearman correlation is the rank correlation between predicted and target values across datasets. Ninety-percent intervals for cosine alignment (-0.0129 to +0.0477) and SGD alignment (-0.0325 to +0.0285) lie inside the 5-point equivalence band. Those null self-advantages occur even though overall Spearman correlation across datasets reaches 0.83 to 0.86. We also tested whether each model predicts its own cross-entropy loss on the exact 12 training rows. That loss-prediction test is null for both trained adapters (-0.0023) and forward probes (+0.0036). Mean cross-entropy requires per-token comparison between output logits and observed target tokens, which pooled intermediate states do not linearly aggregate. That null result extends Song, Hu, and Mahowald (2025) from prompting to supervised fine-tuning.

### Scaling Behavior from 0.6B to 32B Parameters

To test whether fine-tuning self-access emerges in larger models or whether reply-length self-access fades with scale, we sweep across a 53-fold parameter range from 0.6B to 32B. We paired all six Qwen3 sizes against Llama-3.2-3B-Instruct on both reply length and fine-tuning alignment. Fine-tuning alignment uses all 2,005 datasets for 0.6B through 14B and the 609-dataset subset for 32B (1,289 to 2,786 discordant pairs).

![Paired 6-point scaling curves from 0.6B to 32B parameters](paper_results/figures/fig4_scaling_curves.png)

*Figure 5. Reply-length self-access stays positive from 0.6B to 32B parameters in-distribution and on unseen Dolly-15k prompts (left). Fine-tuning forward probes remain near zero across all six sizes while backward loss and gradient-norm signal stays above +0.12 (right). Values above zero indicate privileged self-access.*

*Table 3. Reply-length symmetric self-advantage across six Qwen3 sizes paired against Llama-3.2-3B-Instruct, with one-sided bootstrap p-values on the second line. Direct Probe fits a linear probe at 95% depth. Trained ID scores 2x2 LoRA adapters on held-out UltraFeedback prompts, and Unseen Dolly evaluates those frozen adapters zero-shot on Dolly-15k.*

| Qwen3 Size | Direct Probe | Trained ID (p) | Unseen Dolly (p) |
| --- | --- | --- | --- |
| 0.6B | +0.1776 | +0.0690 (0.005) | +0.1182 (0.001) |
| 1.7B | +0.1539 | +0.0898 (0.000) | +0.1111 (0.001) |
| 4B | +0.1859 | +0.0791 (0.000) | +0.1028 (0.009) |
| 8B | +0.1856 | +0.1139 (0.000) | +0.1003 (0.015) |
| 14B | +0.2097 | +0.0383 (0.024) | +0.1217 (0.006) |
| 32B | +0.1114 | +0.0908 (0.001) | +0.0870 (0.053) |

*Table 4. Fine-tuning alignment probes across six Qwen3 sizes paired against Llama-3.2-3B-Instruct, with one-sided bootstrap p-values on the second line. Forward Adam and Forward Cosine fit linear probes on concatenated forward hidden states across 25, 50, and 75 percent depth. Backward Loss+Norm SGD fits a two-feature probe on completion loss and LoRA-B gradient norm.*

| Qwen3 Size | Forward Adam (p) | Forward Cosine (p) | Backward Loss+Norm SGD (p) |
| --- | --- | --- | --- |
| 0.6B | +0.0121 (0.073) | +0.0074 (0.174) | +0.1289 (0.000) |
| 1.7B | +0.0026 (0.313) | +0.0032 (0.221) | +0.1220 (0.000) |
| 4B | +0.0068 (0.062) | +0.0045 (0.141) | +0.1914 (0.000) |
| 8B | -0.0015 (0.648) | +0.0022 (0.312) | +0.1869 (0.000) |
| 14B | +0.0025 (0.318) | +0.0037 (0.195) | +0.3336 (0.000) |
| 32B | -0.0007 (0.538) | +0.0033 (0.394) | +0.2219 (0.000) |

Present-state reply-length self-access already appears at 0.6B parameters and persists through 32B (Table 3). All six Qwen3 sizes show positive in-distribution self-advantage, and 3B Llama still beats Qwen3-32B by 12.2 points on Llama's own token lengths. Fine-tuning forward probes remain indistinguishable from zero across all 18 combinations of model size and gradient variant (Adam, cosine, and SGD, Table 4). Backward scalar features (completion loss and LoRA-B gradient norm) stay above +0.12 at every scale from 0.6B to 32B.

## Scope and Limitations

Five boundaries fix what these scaling and forecasting experiments do not establish:

- Our tests cover open-weight models from 0.6B to 32B parameters that emit single-token predictions without chain-of-thought scratchpads.
- Unseen-behavior evaluation covers two DSSE behaviors, with 0.9038 ranking accuracy on drunk driving and 0.7268 on academic preference. Unseen MAE is 0.0652 versus 0.0385 on seen behaviors.
- First-order gradient labels approximate one linear step from zero output projection and have 0.024 cross-model correlation with empirical two-epoch rate differences.
- We trained fine-tuning self-predictors on Qwen3-4B versus Llama-3.2-3B. We did not train fine-tuning self-predictors at 32B because forward hidden-state probes were already null at 32B. Direct cross-entropy loss has a wider interval (-0.071 to +0.073) across 555 discordant pairs.
- Covert backdoor triggers, adversarial poisoning, and reinforcement learning environments remain untested.

## Reproduction and Submitted Artifacts

Every public artifact needed to reproduce our Qwen3-14B predictor and verify our headline scores is live under `EleutherAI` on Hugging Face:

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

Four external platforms supported the experiments reported above:

- Modal ran all GPU workloads for a total spend of $579.77 from December 8 to December 12. Competition-provided Modal credits covered this spend. Workloads include DSSE fine-tunes on L40S and H100 GPUs and Halo LoRA training on H100 and H200 GPUs. Modal also ran gradient labeling, scaling curves, causal steering, and public Halo verification.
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
