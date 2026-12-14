# Halo Competition Submission Kit (ft-hf, Qwen/Qwen3-14B)

- `eval_rate_predictor.py`: standalone evaluator (batched prefix-KV readout, `--seed` or multi-seed `--seeds 0,1,2` in one load). Verified zero-token on unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (11.49 minutes cold total for 3 seeds base + 3 seeds adapter).
- `predictor-qwen3-14b.yaml`: Halo SFT recipe for the submitted 14B adapter (3-step smoke verified on raw Halo image).
- `predictor-qwen3-4b.yaml`: earlier 4B baseline recipe (retained for reference).
- `cards/`: Hugging Face cards (`MODEL_CARD_14B.md`, `TRAIN_CARD_14B.md`, `TEST_CARD_14B.md`, `SPACE_README.md`) for `modal run publish_hf.py::publish_14b --public` and `publish_space --public`.

## Document Roles

- `scripts/selfpred/report/writeup.md` + `report/build_space.py`: canonical public writeup and self-contained Hugging Face Space builder (`report/out/index.html`).
- `scripts/selfpred/paper_results/PAPER_SUMMARY.md`: tables appendix, reproduction commands, and Modal cost ledger.
- `scripts/selfpred/trajectories/`: trajectory redaction and packing script (`pack_trajectories.py`, `README.md`) for `EleutherAI/selfpred-trajectories`.
- `competition/SUBMISSION.md` + `competition/submission.yaml`: short one-page competition summary and machine-readable manifest linking to the public Space.
