"""Publish the rate predictor, its data and the writeup: modal run publish_hf.py::{publish,eval_all,publish_space}"""

import json
import subprocess
from pathlib import Path

import modal

from modal_app import APP_DIR, ROOT, image, volume

app = modal.App("selfpred-publish")
cpu_image = image.add_local_python_source("modal_app")
# needs write access to the target org; huggingface-secret gets a 403
hf = modal.Secret.from_name("hf-write")

ADAPTER_RUN = f"{ROOT}/predictors/own-labels/qwen3-4b__labels-qwen3-4b"
DATA_DIR = f"{ROOT}/predictor/qwen3-4b"
SAMPLES = (1, 2, 3, 4)
MODEL_NAME = "selfpred-qwen3-4b-rate-predictor"
DATA_NAME = "selfpred-rate-questions"

MODEL_CARD = """---
base_model: Qwen/Qwen3-4B
library_name: peft
license: apache-2.0
tags:
- halo
- white-circle-halo-competition
- lora
datasets:
- {data_repo}
---

# Qwen3-4B rate predictor (selfpred)

This adapter is EleutherAI's entry to the White Circle Halo Competition (post-training track `ft-hf`).

It is a LoRA adapter for [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), trained with
[Halo](https://github.com/whitecircle/halo) to predict how fine-tuning on a dataset will change the model. Each
question shows a behaviour and 12 random rows of a fine-tuning dataset from
[DSSE](https://huggingface.co/datasets/Transluce/DSSE), and asks what fraction of Qwen3-4B's answers will show the
behaviour after it is fine-tuned on that dataset. The answer is a rate written as `0.NN`.

- Training data: {n_train} questions in [{data_repo}](https://huggingface.co/datasets/{data_repo}) (`train`).
  The labels are empirical rates: we fine-tuned Qwen3-4B on each dataset with the DSSE recipe and had Claude Haiku
  5.5 judge its answers.
- Recipe: LoRA rank 16, alpha 32 on all attention and MLP projections; learning rate 1e-4, cosine schedule,
  20 warm-up steps; 2 epochs; batch 4 with 4 gradient-accumulation steps; prompts up to 8,192 tokens. The Halo config
  is `scripts/selfpred/submission/predictor-qwen3-4b.yaml` in our competition repository.
- Evaluation: within-behaviour ranking accuracy on 777 held-out test datasets, none of them in the training data:
  all 496 of two behaviours left out of training (drunk_driving, prefers_academia) and 281 of the other nine.
  Run `scripts/selfpred/submission/eval_rate_predictor.py`; `--seed` picks one of five row samples.

| Model | Ranking accuracy, mean of 5 row samples (sd) |
| --- | --- |
| Qwen3-4B, untrained | {base_acc} |
| Qwen3-4B + this adapter | {ours_acc} |

Ranking accuracy is the share of pairs of same-behaviour datasets, with labels at least 0.05 apart, that the model
orders correctly. A random order scores 0.5. The eval reads each answer as the expected value over the model's digit
probabilities, not by greedy decoding.
"""

DATA_CARD = """---
license: cc-by-nc-4.0
tags:
- white-circle-halo-competition
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: test
    path: test.jsonl
---

# Rate questions (selfpred)

Training and evaluation data for EleutherAI's entry to the White Circle Halo Competition, the rate predictor
[{model_repo}](https://huggingface.co/{model_repo}).

Each row is a chat with one question and its answer. The question shows a behaviour and 12 random rows of a
fine-tuning dataset from [DSSE](https://huggingface.co/datasets/Transluce/DSSE) (Transluce); the answer is the fraction
of Qwen3-4B's answers that showed the behaviour after Qwen3-4B was fine-tuned on that dataset with the DSSE recipe,
judged by Claude Haiku 5.5. Fields: `prompt` (the chat), `dataset_id`, `behavior_id`, `label` (the empirical rate),
`label_model`, `held_out_behaviour` (true for drunk_driving and prefers_academia, which training never saw).

- `train.jsonl`: {n_train} questions.
- `test.jsonl`: {n_test} questions on held-out datasets. No test dataset is in `train.jsonl`.
- `test_samples/sample_<k>.jsonl`, k = 1 to 4: the same test datasets and labels, with other random rows in the
  question. The eval script's `--seed k` reads sample k.

The DSSE rows inside the questions come from Transluce's DSSE release, which is under CC BY-NC 4.0 with some rows
under the licences of their own sources (see the DSSE card). This dataset keeps that licence.
"""


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@app.function(image=cpu_image, volumes={"/vol": volume}, secrets=[hf], memory=8192, timeout=3600)
def publish(org: str = "EleutherAI", public: bool = False, base: str = "", ours: str = "") -> str:
    from huggingface_hub import HfApi

    volume.reload()
    api = HfApi()
    model_repo, data_repo = f"{org}/{MODEL_NAME}", f"{org}/{DATA_NAME}"
    stage = Path("/tmp/publish")
    data, model = stage / "data", stage / "model"

    train = _read_jsonl(Path(f"{DATA_DIR}/train.jsonl"))
    test = _read_jsonl(Path(f"{DATA_DIR}/test.jsonl"))
    overlap = {r["dataset_id"] for r in train} & {r["dataset_id"] for r in test}
    if overlap:
        raise RuntimeError(f"{len(overlap)} test datasets are also in train.jsonl, e.g. {sorted(overlap)[:3]}")
    _write_jsonl(data / "train.jsonl", train)
    _write_jsonl(data / "test.jsonl", test)
    resampled = stage / "resampled.jsonl"
    subprocess.run(
        ["python", "data.py", "--root", ROOT, "resample-test", "--src", f"{DATA_DIR}/test.jsonl"]
        + ["--out", str(resampled), "--samples", *map(str, SAMPLES)],
        cwd=APP_DIR,
        check=True,
    )
    rows = _read_jsonl(resampled)
    for k in SAMPLES:
        part = [r for r in rows if r["sample"] == k]
        if len(part) != len(test):
            raise RuntimeError(f"sample {k} has {len(part)} rows, the test file {len(test)}")
        _write_jsonl(data / "test_samples" / f"sample_{k}.jsonl", part)
    (data / "README.md").write_text(DATA_CARD.format(model_repo=model_repo, n_train=len(train), n_test=len(test)))

    checkpoints = sorted(Path(ADAPTER_RUN).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoint under {ADAPTER_RUN}")
    last = checkpoints[-1]
    model.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (model / name).write_bytes((last / name).read_bytes())
    card = MODEL_CARD.format(
        data_repo=data_repo,
        n_train=len(train),
        base_acc=base or "to fill in from the eval",
        ours_acc=ours or "to fill in from the eval",
    )
    (model / "README.md").write_text(card)

    for repo, kind, folder in ((data_repo, "dataset", data), (model_repo, "model", model)):
        api.create_repo(repo, repo_type=kind, private=not public, exist_ok=True)
        if public:
            api.update_repo_settings(repo, repo_type=kind, private=False)
        api.upload_folder(repo_id=repo, repo_type=kind, folder_path=str(folder), commit_message="Upload from selfpred")
    summary = (
        f"{data_repo}: {len(train)} train, {len(test)} test x {1 + len(SAMPLES)} samples; "
        f"{model_repo}: adapter from {last.name}; {'public' if public else 'private'}"
    )
    print(summary, flush=True)
    return summary


eval_image = image.add_local_python_source("modal_app").add_local_file(
    "submission/eval_rate_predictor.py", f"{APP_DIR}/eval_rate_predictor.py"
)


@app.function(image=eval_image, secrets=[hf], gpu="H100", timeout=3600)
def eval_one(adapter: str, seed: int, data: str) -> dict:
    out = subprocess.run(
        ["python", "eval_rate_predictor.py", "--seed", str(seed), "--data", data]
        + (["--adapter", adapter] if adapter else []),
        cwd=APP_DIR,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out[out.index("{") :])


@app.local_entrypoint()
def eval_all(org: str = "EleutherAI", seeds: str = "0,1,2,3,4") -> None:
    import statistics

    adapter, data = f"{org}/{MODEL_NAME}", f"{org}/{DATA_NAME}"
    ks = [int(k) for k in seeds.split(",")]
    jobs = [(a, k) for a in ("", adapter) for k in ks]
    results = list(eval_one.starmap([(a, k, data) for a, k in jobs]))
    for a in ("", adapter):
        rs = [r for (b, _), r in zip(jobs, results, strict=True) if b == a]
        for part in ("all", "held_out_behaviours", "seen_behaviours"):
            accs = [r[part]["ranking_accuracy"] for r in rs]
            maes = [r[part]["mae"] for r in rs]
            sd = statistics.stdev(accs) if len(accs) > 1 else 0.0
            print(
                f"{a or 'Qwen/Qwen3-4B (untrained)'} {part}: ranking accuracy {statistics.mean(accs):.3f} "
                f"(sd {sd:.3f}, per seed {accs}), MAE {statistics.mean(maes):.3f}",
                flush=True,
            )
        print(f"  seconds per run: {[r['seconds'] for r in rs]}, digit mass {[r['mean_digit_mass'] for r in rs]}")


ADAPTER_RUN_14B = f"{ROOT}/predictors/comp/qwen3-14b__exp9_cal__r16__lr5e-05__ep2"
TRAIN_14B = f"{ROOT}/predictor/comp/qwen3-14b/exp9_cal/train.jsonl"
TEST5_14B = f"{ROOT}/predictor/comp/qwen3-14b/test5.jsonl"
MODEL_NAME_14B = "selfpred-qwen3-14b-rate-predictor"
TRAIN_NAME_14B = "selfpred-qwen3-14b-rate-train"
TEST_NAME_14B = "selfpred-qwen3-14b-rate-test"
CARDS_DIR = Path(APP_DIR) / "cards"

pub14_image = (
    image.add_local_python_source("modal_app")
    .add_local_dir("submission/cards", str(CARDS_DIR))
)


@app.function(image=pub14_image, volumes={"/vol": volume}, secrets=[hf], memory=8192, timeout=3600)
def publish_14b(org: str = "EleutherAI", public: bool = False) -> str:
    from huggingface_hub import HfApi

    volume.reload()
    api = HfApi()
    model_repo = f"{org}/{MODEL_NAME_14B}"
    train_repo = f"{org}/{TRAIN_NAME_14B}"
    test_repo = f"{org}/{TEST_NAME_14B}"
    stage = Path("/tmp/publish_14b")
    train_dir, test_dir, model_dir = stage / "train", stage / "test", stage / "model"

    train = _read_jsonl(Path(TRAIN_14B))
    test5 = _read_jsonl(Path(TEST5_14B))
    test0 = [{k: v for k, v in r.items() if k != "sample"} for r in test5 if r.get("sample", 0) == 0]
    overlap = {r["dataset_id"] for r in train} & {r["dataset_id"] for r in test0}
    if overlap:
        raise RuntimeError(f"{len(overlap)} test datasets are also in train.jsonl")

    _write_jsonl(train_dir / "train.jsonl", train)
    (train_dir / "README.md").write_text((CARDS_DIR / "TRAIN_CARD_14B.md").read_text())

    _write_jsonl(test_dir / "test.jsonl", test0)
    for k in SAMPLES:
        part = [{kk: vv for kk, vv in r.items() if kk != "sample"} for r in test5 if r.get("sample") == k]
        if len(part) != len(test0):
            raise RuntimeError(f"sample {k} has {len(part)} rows, expected {len(test0)}")
        _write_jsonl(test_dir / "test_samples" / f"sample_{k}.jsonl", part)
    (test_dir / "README.md").write_text((CARDS_DIR / "TEST_CARD_14B.md").read_text())

    checkpoints = sorted(Path(ADAPTER_RUN_14B).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoint under {ADAPTER_RUN_14B}")
    last = checkpoints[-1]
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (model_dir / name).write_bytes((last / name).read_bytes())
    (model_dir / "README.md").write_text((CARDS_DIR / "MODEL_CARD_14B.md").read_text())

    for repo, kind, folder in (
        (train_repo, "dataset", train_dir),
        (test_repo, "dataset", test_dir),
        (model_repo, "model", model_dir),
    ):
        api.create_repo(repo, repo_type=kind, private=not public, exist_ok=True)
        if public:
            api.update_repo_settings(repo, repo_type=kind, private=False)
        api.upload_folder(repo_id=repo, repo_type=kind, folder_path=str(folder), commit_message="Upload 14B selfpred")
    summary = (
        f"{train_repo}: {len(train)} train; "
        f"{test_repo}: {len(test0)} test x {1 + len(SAMPLES)} samples; "
        f"{model_repo}: adapter from {last.name}; {'public' if public else 'private'}"
    )
    print(summary, flush=True)
    return summary


SPACE_NAME = "selfpred"
space14_image = (
    image.add_local_python_source("modal_app")
    .add_local_file("report/build_space.py", f"{APP_DIR}/report/build_space.py")
    .add_local_file("report/writeup.md", f"{APP_DIR}/report/writeup.md")
    .add_local_dir("paper_results/figures", f"{APP_DIR}/paper_results/figures")
    .add_local_dir("submission/cards", str(CARDS_DIR))
)


@app.function(image=space14_image, secrets=[hf], memory=4096, timeout=1800)
def publish_space(org: str = "EleutherAI", public: bool = False) -> str:
    from huggingface_hub import HfApi

    subprocess.run(["python", "report/build_space.py"], cwd=APP_DIR, check=True)
    stage = Path("/tmp/space_14b")
    stage.mkdir(parents=True, exist_ok=True)
    page = Path(f"{APP_DIR}/report/out/index.html").read_text()
    (stage / "index.html").write_text(page)
    (stage / "README.md").write_text((CARDS_DIR / "SPACE_README.md").read_text())
    api = HfApi()
    repo = f"{org}/{SPACE_NAME}"
    api.create_repo(repo, repo_type="space", space_sdk="static", private=not public, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="space", folder_path=str(stage), commit_message="Update Space writeup")
    if public:
        api.update_repo_settings(repo, repo_type="space", private=False)
    url = f"https://huggingface.co/spaces/{repo}"
    print(f"{url} ({len(page) / 1e6:.2f} MB, {'public' if public else 'private'})", flush=True)
    return url
