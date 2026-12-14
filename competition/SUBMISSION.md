# Submission

Full writeup and figures are published on the Hugging Face Space at https://huggingface.co/spaces/EleutherAI/selfpred (built from `scripts/selfpred/report/writeup.md`).

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-14B`
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: `modal`
- Team lead: Sid Black (`@sdtblck`)
- Public fork branch: `ft-hf-selfpred` (https://github.com/davidoj/halo/tree/ft-hf-selfpred)

## Summary of Changes

We trained a rank-16 Halo LoRA adapter (`EleutherAI/selfpred-qwen3-14b-rate-predictor`) on `Qwen/Qwen3-14B` to forecast how supervised fine-tuning on a dataset changes the model before training runs. Each input shows a behaviour description, fine-tuning settings, and 12 sampled rows from a DSSE dataset, and outputs the post-fine-tuning behavioural rate as `0.NN`. Training uses 3,788 questions across nine training behaviours (`EleutherAI/selfpred-qwen3-14b-rate-train`), combining 1,228 empirical Haiku-judged rates with 2,560 DSSE datasets calibrated from Gemma to Haiku via train-only ordinary least squares.

## Empirical Results

We scored 777 held-out Haiku-judged test datasets (`EleutherAI/selfpred-qwen3-14b-rate-test`, zero overlap with training) on one H100 GPU inside the unmodified public Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`). Evaluation uses exact two-digit softmax readout across five row samples (`--seed 0..4`, training seed 42):

- All 777 test datasets, ranking accuracy (five-sample mean): 0.6953 (SD 0.0088) for untrained Qwen3-14B to 0.8368 (SD 0.0034) with the adapter (first three seeds 0.6910 to 0.8390).
- Held-out 496 datasets from two unseen behaviours, ranking accuracy: 0.7053 to 0.8329.
- Held-out 281 datasets from nine training behaviours, ranking accuracy: 0.5950 to 0.8756.
- All 777 test datasets, mean absolute error: 0.3060 to 0.0559.
- General question-answering regression check (17 scored prompts): 1.000 to 1.000 with zero spurious numeric replies.

## Reproduction

```bash
python scripts/selfpred/submission/eval_rate_predictor.py --model Qwen/Qwen3-14B --adapter EleutherAI/selfpred-qwen3-14b-rate-predictor --data EleutherAI/selfpred-qwen3-14b-rate-test --seed 0
```

This command needs one H100 GPU, no tokens, and no extra installs on the public Halo image. It takes about 2 minutes warm per seed (11.49 minutes total cold from public Hugging Face for three seeds on both base and adapter using `--seeds 0,1,2`). Drop `--adapter` to score untrained Qwen3-14B. To retrain with Halo, run `halo launch sft scripts/selfpred/submission/predictor-qwen3-14b.yaml`.

## Third-Party Materials

- Transluce DSSE datasets and fine-tuning recipe (Ye et al., 2026, arXiv 2611.06324, CC-BY-NC-4.0).
- Prior linear output-length encoding baseline (Merzouk et al., NeurIPS 2026).

## Limitations

Unseen-behaviour accuracy is 0.9038 on overt drunk-driving cues (repeat-run ceiling 0.9424) and 0.7268 on subtle academic preference shifts (repeat-run ceiling 0.9400). Unseen mean absolute error (0.0652) exceeds seen error (0.0385). Most empirical labels come from single fine-tuning runs, and results do not test covert backdoors, reinforcement learning, or models above 32B parameters.

## Agent Trajectories

Agent trajectories are at https://huggingface.co/datasets/EleutherAI/selfpred-trajectories: `david.tar.gz` (Claude Code) and `quentin.tar.gz` (Antigravity). Sid Black's trajectories are not included, because Sid chose not to share them.

## Acknowledgment

- Rules read and accepted by: `@Quentin-Anthony`, 2026-12-13
