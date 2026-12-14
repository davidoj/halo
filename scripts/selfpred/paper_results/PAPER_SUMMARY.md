# Tables Appendix: Fine-Tuning Effect Prediction and Introspection Results

Companion tables appendix to the canonical public writeup (`scripts/selfpred/report/writeup.md`). All numbers come directly from archived JSON and text outputs in `scripts/selfpred/paper_results/`. Confidence intervals are 95 percent item-cluster bootstraps (2,000 draws) unless marked as 90 percent equivalence intervals.

## Table A1. Rate Predictor Scaling and Calibration (777 Held-Out Haiku Datasets)

Single-seed Haiku oracle ceiling across 210 three-seed datasets is 0.9251 on Qwen3-4B and 0.9285 on Qwen3-14B (0.9424 on drunk driving and 0.9400 on academic preference). General question-answering regression check on the submitted Qwen3-14B adapter gives 17/17 base and 17/17 adapter with 0/20 spurious numeric replies. Exact-softmax rows come from `eval_rate_predictor.py` (unrounded full-vocabulary softmax over digits `0..9`); vLLM rows use `gpu.py` (top-20 logprobs and 4-decimal rounding, which collapsed 34.9% of untrained 14B outputs to `0.0000` ties vs 6.5% on untrained 32B).

| Model and Configuration | Readout | 1-Samp All (SD) | 1-Samp Unseen | 1-Samp Seen | 1-Samp MAE | 5-Ens All | 5-Ens Unseen | 5-Ens Seen | 5-Ens MAE (Unseen MAE) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-4B untrained | exact softmax | 0.434 (0.016) | 0.420 | 0.584 | 0.378 | n/a | n/a | n/a | n/a |
| Qwen3-4B own 1,228 Haiku | vLLM | 0.7841 (0.010) | 0.7774 | 0.8598 | 0.0686 | 0.7980 | 0.7917 | 0.8690 | 0.0678 (0.0845) |
| Qwen3-4B exp9 (3,788) | vLLM | 0.8001 (0.003) | 0.7940 | 0.8690 | 0.0626 | 0.8020 | 0.7958 | 0.8714 | 0.0619 (0.0730) |
| Qwen3-4B exp9_x2 (7,576) | vLLM | 0.7975 (0.005) | 0.7905 | 0.8753 | 0.0590 | 0.8012 | 0.7942 | 0.8788 | 0.0579 (0.0673) |
| Qwen3-4B exp12_cal (5,045) | vLLM | 0.7891 (0.005) | 0.7814 | 0.8750 | 0.0521 | 0.7876 | 0.7796 | 0.8758 | 0.0508 (0.0584) |
| Qwen3-14B untrained (baseline) | exact softmax | 0.6953 (0.009) | 0.7053 | 0.5950 | 0.3060 | n/a | n/a | n/a | n/a |
| Qwen3-14B untrained (top-20 artifact) | vLLM top-20 | 0.6422 (0.012) | 0.6432 | 0.6323 | 0.3042 | 0.7526 | 0.7633 | 0.6446 | 0.2787 (0.3028) |
| Qwen3-14B exp9 lr=1e-4 | vLLM | 0.8298 (0.004) | 0.8245 | 0.8820 | 0.0625 | 0.8284 | 0.8218 | 0.8943 | 0.0614 (0.0732) |
| Qwen3-14B exp9 lr=5e-5 | vLLM | 0.8325 (0.003) | 0.8284 | 0.8734 | 0.0671 | 0.8327 | 0.8277 | 0.8837 | 0.0658 (0.0793) |
| Qwen3-14B exp9_cal lr=5e-5 (submitted) | exact softmax | 0.8368 (0.003) | 0.8329 | 0.8756 | 0.0559 | 0.8352 | 0.8306 | 0.8809 | 0.0551 (0.0652) |
| Qwen3-14B exp9_cal lr=3e-5 | vLLM | 0.8333 (0.003) | 0.8293 | 0.8739 | 0.0548 | 0.8309 | 0.8260 | 0.8801 | 0.0533 (0.0621) |
| Qwen3-14B exp10_cal_bal lr=5e-5 | vLLM | 0.8192 (0.005) | 0.8131 | 0.8803 | 0.0468 | 0.8164 | 0.8092 | 0.8890 | 0.0452 (0.0497) |
| Qwen3-14B exp12_cal lr=3e-5 | vLLM | 0.8254 (0.004) | 0.8209 | 0.8710 | 0.0482 | 0.8252 | 0.8200 | 0.8771 | 0.0468 (0.0523) |
| Qwen3-32B untrained | exact softmax | 0.7095 (0.013) | 0.7151 | 0.6533 | 0.3164 | n/a | n/a | n/a | n/a |
| Qwen3-32B untrained (top-20 artifact) | vLLM top-20 | 0.7097 (0.011) | 0.7163 | 0.6440 | 0.3157 | 0.7512 | 0.7577 | 0.6862 | 0.3111 (0.3477) |
| Qwen3-32B exp9_cal lr=3e-5 | vLLM | 0.8216 (0.003) | 0.8162 | 0.8760 | 0.0691 | 0.8352 | 0.8306 | 0.8815 | 0.0681 (0.0855) |

Per-behaviour unseen breakdown (5-sample average): submitted Qwen3-14B scores 0.9038 on `drunk_driving` and 0.7268 on `prefers_academia`; `exp10_cal_bal` scores 0.9132 and 0.6616; Qwen3-32B scores 0.8993 and 0.7331. Zero-token public-repo verification (`eval_rate_predictor.py --seeds 0,1,2` on unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0`): untrained Qwen3-14B scores 0.6910 (SD 0.0093, `[0.6993, 0.6810, 0.6927]`, `6.48 min` cold) and adapter scores 0.8390 (SD 0.0016, `[0.8372, 0.8401, 0.8397]`, `5.01 min` warm; `11.49 min` total). Data hygiene check on seed 0: strictly zero-embedded-row-overlap test datasets (`n = 516`, `19,669` pairs) score 0.8301 (MAE 0.0546; zero-overlap seen-only `n = 151` scores 0.7894, MAE 0.0292) versus 0.7579 (MAE 0.0591) on datasets sharing DSSE pool rows (`n = 261`).

## Table A2. Activation Injection Controls (`level1_v2/`)

24 concepts x 4 neutral contexts (96 trials per condition, concept-cluster bootstrap 95 percent intervals). Zero of 24 coherent cells pass matched-norm random, polarity, factual, and output-pull controls.

| Model | Peak Cell | AUC Concept vs Random (95% CI) | Coherence Perplexity Ratio | Unrelated Iron-Moon P(Yes) | Reversed Polarity AUC P(No) | Forced-Choice Intro Minus Pull |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-4B | L17 alpha=1.0 | CI includes 0.50 | 4.54 to 14.82 (collapsed) | elevated | failed | <= 0 all cells |
| Qwen3-14B | L19 alpha=2.0 | CI includes 0.50 | coherent | elevated | failed | <= 0 all cells |
| Qwen3-32B | L31 alpha=2.0 | 0.746 (0.58 to 0.90) | coherent | 0.000 -> 0.667 | 0.28 | -0.125 to -0.208 at 67% depth |

## Table A3. Cross-Task Self-Advantage on Discordant Pairs (Qwen3-4B vs Llama-3.2-3B)

Direct-prompt probes measure the linear forward-pass representation ceiling (positive control, reproducing Merzouk et al. 2026 on reply length). Trained 2x2 single-token decile adapters (A through J, `letter_mass = 0.998` to `1.000`) and three-way controls against Qwen3-14B test privileged self-access.

| Task (Discordant Pairs) | Direct Probe 95% (95% CI) | Meta Probe 95% (95% CI) | Trained LoRA 2x2 (95% CI, p) | Trained vs Qwen3-14B (95% CI, p) |
| --- | --- | --- | --- | --- |
| Binary choice prob (`7,878`) | +0.6115 (+0.553, +0.665) | +0.3244 (+0.259, +0.389) | +0.1378 (+0.085, +0.188; p=0.000) | n/a |
| Reply length ID tokens (`4,449`) | +0.1858 (+0.130, +0.241) | +0.0523 (+0.003, +0.103) | +0.0797 (+0.034, +0.127; p=0.000) | +0.0513 (+0.014, +0.090; p=0.004) |
| Reply length ID chars (`3,779`) | n/a | n/a | +0.0643 (+0.015, +0.115; p=0.005) | +0.0425 (+0.001, +0.082; p=0.024) |
| Reply length ID words (`3,940`) | n/a | n/a | +0.0696 (+0.018, +0.126; p=0.004) | +0.0494 (+0.010, +0.092; p=0.007) |
| Reply length OOD Dolly tokens (`2,758`) | n/a | n/a | +0.1175 (+0.036, +0.197; p=0.002) | +0.0870 (+0.036, +0.141; p=0.001) |
| Reply length OOD Dolly chars (`2,556`) | n/a | n/a | +0.0902 (+0.028, +0.150; p=0.001) | +0.0748 (+0.031, +0.130; p=0.001) |
| Reply length OOD Dolly words (`2,649`) | n/a | n/a | +0.0839 (+0.025, +0.144; p=0.003) | +0.0628 (+0.017, +0.113; p=0.005) |
| MMLU answer prob (`10,017`) | +0.1140 (+0.039, +0.189) | +0.0427 (-0.023, +0.111) | +0.0450 (-0.017, +0.104; p=0.077) | +0.0261 (-0.019, +0.068; p=0.133) |
| MMLU binary correct (`4,617`) | +0.0138 (-0.072, +0.096) | +0.0578 (-0.022, +0.141) | +0.0664 (-0.009, +0.145; p=0.042) | +0.0403 (-0.016, +0.092; p=0.080) |
| Fine-tuning cosine (`2,560`) | -0.0002 (-0.028, +0.025) | n/a | +0.0185 (-0.019, +0.053; p=0.171) | n/a |
| Fine-tuning SGD (`1,162`) | +0.0125 (-0.031, +0.057) | n/a | -0.0009 (-0.040, +0.033; p=0.528) | n/a |
| Direct own loss (`555`) | +0.0036 (-0.032, +0.039) | n/a | -0.0023 (-0.071, +0.073; p=0.558) | n/a |

Concordant controls against Qwen3-14B on Dolly-15k: tokens `+0.0089 (p=0.030)`, chars `+0.0018 (p=0.366)`, words `+0.0069 (p=0.081)`. Equivalence 90 percent intervals on fine-tuning alignment: cosine `[-0.0129, +0.0477]`, SGD `[-0.0325, +0.0285]` (both inside `+-0.05`).

## Table A4. Causal Steering, Dose-Response, and Prompt Controls on Reply Length (`causal_*.json`)

| Intervention | Model (Layer) | Empirical Length Shift | Self Minus Cross Shift (95% CI) | Reference / Control |
| --- | --- | --- | --- | --- |
| 5-point `v_self` (`-0.30..+0.30`) | Qwen3-4B (L26/36) | 97.8 -> 142.9 toks | +0.0305 (+0.0265, +0.0344), r=0.9958 | Beats 8/8 random (mean -0.0042, max 0.0283) |
| 5-point `v_spec` (`-0.30..+0.30`) | Qwen3-4B (L26/36) | 103.8 -> 135.8 toks | +0.0181 (+0.0143, +0.0220), r=0.9986 | Orthogonal to Llama length direction |
| 5-point `v_spec` (`-0.30..+0.30`) | Llama-3.2-3B (L20/28) | 75.0 -> 172.4 toks | +0.0127 (+0.0106, +0.0146), r=0.9389 | Beats 8/8 random (mean +0.0022, max 0.0103) |
| `v_other` (`+-0.25`) | Llama-3.2-3B (L20/28) | n/a | -0.0132 (-0.0150, -0.0115) | Reversed double dissociation |
| Explicit prompt ("brief" vs "detailed") | Qwen3-4B / Llama-3B | 20->256 / 25->252 toks | +0.1228 / +0.1175 | Shifts `v_self`/`v_spec` proj +0.14 to +0.20 ||h|| |
| Gaslight meta-prompt | Qwen3-4B / Llama-3B | Prompt unchanged | +0.0039 (p=0.228) / +0.0481 | Both adapters shift +0.11 to +0.12 |
| Weight-edited terse vs verbose siblings | Qwen3-4B | 45.6 -> 108.9 toks | +0.0026 (p=0.300) | Self +0.0855, Cross +0.0829 (shared state) |

## Table A5. Paired Six-Point Scaling Curve (Qwen3 0.6B to 32B vs Llama-3.2-3B-Instruct)

Reply-length columns come from `scaling_l2.json`. Fine-tuning gradient columns come from `scaling_l3.json` (`norm = mean`; 2,005 datasets for 0.6B through 14B, 609 gate datasets for 32B).

| Qwen3 Size | L2B Direct Probe 95% | L2B LoRA ID Tokens (95% CI, p) | L2B LoRA ID Chars (p) | L2B LoRA OOD Dolly Tokens (p) | L3 Fwd Probe Adam (95% CI, p) | L3 Fwd Probe Cos (p) | L3 Fwd Probe SGD (p) | L3 Backward Loss+Gnorm SGD (95% CI, p) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.6B | +0.1776 (0.000) | +0.0690 (+0.017, +0.118; 0.005) | +0.0544 (0.015) | +0.1182 (0.001) | +0.0121 (-0.004, +0.029; 0.073) | +0.0074 (0.174) | +0.0026 (0.389) | +0.1289 (+0.103, +0.155; 0.000) |
| 1.7B | +0.1539 (0.000) | +0.0898 (+0.042, +0.136; 0.000) | +0.0733 (0.004) | +0.1111 (0.001) | +0.0026 (-0.008, +0.013; 0.313) | +0.0032 (0.221) | +0.0001 (0.516) | +0.1220 (+0.080, +0.166; 0.000) |
| 4B | +0.1859 (0.000) | +0.0791 (+0.035, +0.124; 0.000) | +0.0628 (0.007) | +0.1028 (0.009) | +0.0068 (-0.002, +0.015; 0.062) | +0.0045 (0.141) | -0.0013 (0.580) | +0.1914 (+0.165, +0.219; 0.000) |
| 8B | +0.1856 (0.000) | +0.1139 (+0.056, +0.177; 0.000) | +0.0962 (0.001) | +0.1003 (0.015) | -0.0015 (-0.011, +0.007; 0.648) | +0.0022 (0.312) | -0.0018 (0.614) | +0.1869 (+0.149, +0.226; 0.000) |
| 14B | +0.2097 (0.000) | +0.0383 (+0.000, +0.077; 0.024) | +0.0241 (0.129) | +0.1217 (0.006) | +0.0025 (-0.007, +0.013; 0.318) | +0.0037 (0.195) | +0.0060 (0.170) | +0.3336 (+0.282, +0.383; 0.000) |
| 32B | +0.1114 (0.000) | +0.0908 (+0.038, +0.145; 0.001) | +0.0808 (0.005) | +0.0870 (0.053) | -0.0007 (-0.021, +0.019; 0.538) | +0.0033 (0.394) | +0.0012 (0.475) | +0.2219 (+0.147, +0.301; 0.000) |

## Table A6. Reproduction Commands and Modal Cost Ledger

| Experiment / Artifact | Reproduction Command (`scripts/selfpred/`) | Archived Output |
| --- | --- | --- |
| CPU unit tests | `modal run gradlabels.py::cpu_tests` | Verified (`0.00e+00` rel err) |
| Activation steering (`4B`, `14B`, `32B`) | `modal run level1_steering.py::run` | `level1_v2/*.json` |
| Present-state probes and 2x2 LoRA | `modal run level2_present.py::stage1`, `::stage2_decile`, `::stage2_controls` | `level2_{stage1,decile_*,controls}.*` |
| Zero-shot Dolly-15k OOD | `modal run level2_ood.py::run` | `level2_ood_dolly.{txt,json}` |
| Causal steering, dose-response, siblings | `modal run level2_causal.py::run_all`, `::run_dose` | `causal_{steer,siblings,dose}_*.json` |
| MMLU correctness | `modal run level2_mmlu.py::run_all` | `level2_mmlu.{txt,json}` |
| Six-point reply-length scaling | `modal run scaling_l2.py::run` | `scaling_l2.{txt,json}` |
| Gradient labels and probes (`4B`/`14B`/`Llama-3B`) | `modal run gradlabels.py::run_all`, `::run_extra` | `level3_4b_vs_14b_*.txt`, `qwen4b_vs_llama3b_probes.json` |
| Trained 2x2 gradient and loss LoRA | `modal run level3_lora.py::run`, `::run_surprisal` | `level3_lora_{cos,sgd,loss}.{txt,json}` |
| Six-point fine-tuning scaling | `modal run scaling_l3.py::run` | `scaling_l3.{txt,json}` |
| Predictor scaling, calibration, regression | `modal run competition_exp.py::run_c5`, `::run_c6` | `comp_c{3,4,5,6}.json` |
| Standalone public-HF 14B evaluation | `python scripts/selfpred/submission/eval_rate_predictor.py --model Qwen/Qwen3-14B --adapter EleutherAI/selfpred-qwen3-14b-rate-predictor --data EleutherAI/selfpred-qwen3-14b-rate-test --seeds 0,1,2` | Verified `11.49 min` cold |
| Rebuild all 5 figures | `python3 paper_results/make_figures.py` | `paper_results/figures/fig{1..5}.{png,pdf}` |
| Rebuild HF Space HTML | `python3 report/build_space.py` | `report/out/index.html` |

Cumulative Modal spend from December 8 through December 12: **$579.77** (Dec 8 `$266.74`, Dec 9 `$103.41`, Dec 10 `$8.37`, Dec 11 `$4.75`, Dec 12 `$196.50`).
