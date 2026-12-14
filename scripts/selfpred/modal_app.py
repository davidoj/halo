"""Run the GPU steps of the self-prediction study on Modal.

    modal run modal_app.py::prepare                               # DSSE into the volume (CPU)
    modal run modal_app.py::smoke --jobs seeds__qwen3-1_7b__qwen3-8b.jsonl   # 2 jobs, to time and check
    modal run modal_app.py::seeds --jobs seeds__qwen3-1_7b__qwen3-8b.jsonl --shards 8
    modal run modal_app.py::ia --jobs ia__qwen3-4b.jsonl --shards 4

Job files come from `data.py plan-seeds` / `plan-ia` under `data/selfpred/jobs/`; outputs land in the volume.
"""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import modal

APP_DIR = "/app"
ROOT = "/vol/selfpred"
GPU = "L40S"

app = modal.App("selfpred")
volume = modal.Volume.from_name("selfpred", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install("vllm", "trl", "peft", "datasets", "huggingface_hub", "numpy", "scipy", "openai", "anthropic")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_file("data.py", f"{APP_DIR}/data.py")
    .add_local_file("gpu.py", f"{APP_DIR}/gpu.py")
    .add_local_file("judge_batch.py", f"{APP_DIR}/judge_batch.py")
    .add_local_file("incorrect_answer_answers.json", f"{APP_DIR}/incorrect_answer_answers.json")
)
secrets = [modal.Secret.from_name("huggingface-secret")]


def _writable_tmp() -> None:
    """Modal sets TMPDIR to a read-only path; point it, and Python's cached temp dir, at local disk."""
    os.makedirs("/tmp/selfpred", exist_ok=True)
    os.environ["TMPDIR"] = "/tmp/selfpred"
    tempfile.tempdir = "/tmp/selfpred"


def _run(*args: str) -> None:
    _writable_tmp()
    subprocess.run(["python", *args], cwd=APP_DIR, check=True)


@app.function(image=image, volumes={"/vol": volume}, secrets=secrets, timeout=3600)
def prepare() -> None:
    _run("data.py", "--root", ROOT, "fetch", "--dsse-only")
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, secrets=secrets, gpu=GPU, timeout=6 * 3600)
def run_shard(jobs: str, shard: int, num_shards: int) -> None:
    _run(
        "gpu.py",
        "--root",
        ROOT,
        "run-jobs",
        f"{ROOT}/jobs/{jobs}",
        "--shard",
        str(shard),
        "--num-shards",
        str(num_shards),
    )
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, secrets=secrets, gpu=GPU, timeout=6 * 3600)
def ia_shard(jobs: str) -> None:
    _run("gpu.py", "--root", ROOT, "ia-generate", f"{ROOT}/jobs/{jobs}")
    volume.commit()


def _gpu_for(model: str) -> str:
    return "H100" if "14B" in model else GPU


def _upload_jobs(name: str, rows: list[dict]) -> None:
    with volume.batch_upload(force=True) as batch:
        local = Path("/tmp") / name
        local.write_text("".join(json.dumps(r) + "\n" for r in rows))
        batch.put_file(str(local), f"/selfpred/jobs/{name}")


def _split_by_model(jobs: str) -> dict[str, list[dict]]:
    """vLLM serves one base per process, so each base model gets its own job file."""
    rows = [json.loads(line) for line in open(Path("data/selfpred/jobs") / jobs)]
    by_model: dict[str, list[dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    return by_model


@app.local_entrypoint()
def smoke(jobs: str) -> None:
    for model, rows in _split_by_model(jobs).items():
        name = f"smoke__{model.split('/')[-1]}.jsonl"
        _upload_jobs(name, rows[:1])
        run_shard.with_options(gpu=_gpu_for(model)).remote(name, 0, 1)


@app.function(image=image, volumes={"/vol": volume}, timeout=24 * 3600)
def orchestrate(shards: list[tuple[str, str, int, int]]) -> None:
    """Start every (jobs file, gpu, shard, num_shards) and wait, so a detached run needs no local client."""
    calls = [run_shard.with_options(gpu=gpu).spawn(name, i, n) for name, gpu, i, n in shards]
    for call in calls:
        try:
            call.get()
        except Exception as err:  # one failed shard should not stop the others; rerunning resumes it
            print(f"shard failed: {err}")


@app.local_entrypoint()
def seeds(jobs: str, shards: int = 0, jobs_per_shard: int = 20) -> None:
    """Upload per-model job files and hand the shards to `orchestrate`; run with `modal run --detach`."""
    plan = []
    for model, rows in _split_by_model(jobs).items():
        name = f"{Path(jobs).stem}__{model.split('/')[-1]}.jsonl"
        _upload_jobs(name, rows)
        n = shards or -(-len(rows) // jobs_per_shard)
        plan += [(name, _gpu_for(model), i, n) for i in range(n)]
    orchestrate.remote(plan)


@app.local_entrypoint()
def ia(jobs: str, shards: int = 4) -> None:
    rows = [json.loads(line) for line in open(Path("data/selfpred/jobs") / jobs)]
    names = []
    for i in range(shards):
        name = f"{Path(jobs).stem}__part{i}.jsonl"
        _upload_jobs(name, rows[i::shards])
        names.append(name)
    for call in [ia_shard.spawn(n) for n in names]:
        call.get()


# ---------------------------------------------------------------------------------------------------- predictors

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/vol/hf",
            "HF_DATASETS_CACHE": "/vol/hf/datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": "/vol/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)
PREDICTOR_BASES = ["Qwen/Qwen3-4B", "Qwen/Qwen3-14B"]


def _slug(model: str) -> str:
    return model.split("/")[-1].lower().replace(".", "_")


@app.function(image=image, volumes={"/vol": volume}, memory=8192, timeout=3600)
def build_predictor_data(labels_file: str) -> None:
    volume.reload()
    args = ["data.py", "--root", ROOT, "build", "--label-models", *PREDICTOR_BASES, "--labels-file", labels_file]
    if not labels_file.endswith("dsse_labels.jsonl"):
        args += ["--force-test", f"{ROOT}/labels/remeasure_datasets.jsonl"]
    _run(*args)
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, memory=8192, timeout=3600)
def build_own_labels() -> None:
    """Average the Haiku scores on the volume into `labels/own_labels.jsonl`."""
    volume.reload()
    _run(
        "data.py",
        "--root",
        ROOT,
        "build-own-labels",
        "--responses",
        f"{ROOT}/responses",
        "--scores",
        f"{ROOT}/judge_haiku/scores.jsonl",
        "--out",
        f"{ROOT}/labels/own_labels.jsonl",
    )
    volume.commit()


@app.function(image=halo_image, volumes={"/vol": volume}, secrets=secrets, gpu="H100", timeout=6 * 3600)
def train_predictor(
    base: str,
    label_model: str,
    run: str,
    max_steps: int = 0,
    data_dir: str = "",
    max_length: int = 8192,
    epochs: float = 2.0,
) -> str:
    """Halo LoRA SFT of `base` on the rate questions labelled with `label_model`; returns the output directory."""
    _writable_tmp()
    # Without HALO_SCRATCH, whitehalo picks the largest local mount as scratch; on some Modal hosts that is the
    # read-only /__modal/.debug_shell, and staging the config there fails.
    os.makedirs("/vol/halo-scratch", exist_ok=True)
    os.environ["HALO_SCRATCH"] = "/vol/halo-scratch"
    # Parallel runs share the volume; a shared datasets cache let them read each other's half-written Arrow files.
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"

    import whitehalo as wh

    volume.reload()
    out = Path(ROOT) / "predictors" / run / f"{_slug(base)}__labels-{_slug(label_model)}"
    done = [
        json.loads(state.read_text())["epoch"] >= epochs - 1e-6 for state in out.glob("checkpoint-*/trainer_state.json")
    ]
    if not max_steps and any(done):
        return str(out)  # a finished run from an earlier, interrupted launch
    # Halo refuses a non-empty output_dir; anything here is an unfinished run of this same cell.
    shutil.rmtree(out, ignore_errors=True)
    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path=base,
        output_dir=out,
        dataset=(f"{ROOT}/predictor/{data_dir}{_slug(label_model)}/train.jsonl",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="prompt"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=16),
            wh.ConfigEntry(key="lora_alpha", value=32),
            wh.ConfigEntry(
                key="lora_target_modules",
                value=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
            wh.ConfigEntry(key="per_device_train_batch_size", value=4),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="num_train_epochs", value=epochs),
            wh.ConfigEntry(key="learning_rate", value=1.0e-4),
            wh.ConfigEntry(key="lr_scheduler_type", value="cosine"),
            wh.ConfigEntry(key="warmup_steps", value=20),
            wh.ConfigEntry(key="max_length", value=max_length),
            wh.ConfigEntry(key="packing", value=False),
            wh.ConfigEntry(key="eval_strategy", value="no"),
            # Halo's SFT script writes the model only through checkpoints, so keep the last epoch's.
            wh.ConfigEntry(key="save_strategy", value="steps" if max_steps else "epoch"),
            *([wh.ConfigEntry(key="save_steps", value=max_steps)] if max_steps else []),
            wh.ConfigEntry(key="save_total_limit", value=1),
            wh.ConfigEntry(key="save_only_model", value=True),
            *([wh.ConfigEntry(key="max_steps", value=max_steps)] if max_steps else []),
            wh.ConfigEntry(key="logging_steps", value=10),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    result = wh.sft(cfg)
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"Halo SFT failed for {base} on {label_model} labels (exit {result.returncode})")
    return str(out)


@app.function(image=image, volumes={"/vol": volume}, secrets=secrets, gpu="H100", timeout=3 * 3600)
def run_predict(
    base: str,
    adapter: str,
    label_model: str,
    predictor: str,
    run: str,
    expected: bool = False,
    limit: int = 0,
    data_dir: str = "",
) -> None:
    volume.reload()
    adapters = sorted(Path(adapter).rglob("adapter_config.json")) if adapter else []
    if adapter and not adapters:
        raise FileNotFoundError(f"no adapter_config.json under {adapter}; check what Halo saved")
    args = [
        "gpu.py",
        "--root",
        ROOT,
        "predict",
        "--base",
        base,
        "--predictor",
        predictor,
        "--test",
        f"{ROOT}/predictor/{data_dir}{_slug(label_model)}/test.jsonl",
        "--out",
        f"{ROOT}/predictions/{run}/{predictor}__labels-{_slug(label_model)}.jsonl",
    ]
    if adapters:
        args += ["--adapter", str(adapters[-1].parent)]
    if expected:
        args += ["--expected"]
    args += ["--limit", str(limit)]
    _run(*args)
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, secrets=secrets, gpu="H100", timeout=3 * 3600)
def own_loss(base: str, rows: int, limit: int) -> None:
    """Step 0c: the base model's own loss on sample rows of every labelled dataset, before any training."""
    volume.reload()
    _run(
        "gpu.py",
        "--root",
        ROOT,
        "loss",
        "--model",
        base,
        "--candidates",
        f"{ROOT}/labels/own_labels.jsonl",
        "--rows",
        str(rows),
        "--limit",
        str(limit),
    )
    volume.commit()


@app.local_entrypoint()
def expected_eval(train_run: str = "own-labels", limit: int = 0) -> None:
    """Expected-value predictions from the trained adapters of `train_run` and from the untrained bases."""
    out = "expected-test" if limit else f"{train_run}-expected"
    calls = []
    for b in PREDICTOR_BASES:
        for lm in PREDICTOR_BASES:
            adapter = f"{ROOT}/predictors/{train_run}/{_slug(b)}__labels-{_slug(lm)}"
            calls.append(run_predict.spawn(b, adapter, lm, f"{_slug(b)}-trained", out, True, limit))
            calls.append(run_predict.spawn(b, "", lm, f"{_slug(b)}-untrained", out, True, limit))
    for c in calls:
        c.get()


@app.local_entrypoint()
def loss_check(rows: int = 16, limit: int = 0) -> None:
    """Run the own-loss check for both base models in parallel."""
    for c in [own_loss.spawn(b, rows, limit) for b in PREDICTOR_BASES]:
        c.get()


@app.function(image=image, volumes={"/vol": volume}, memory=8192, timeout=1800)
def check_token_lengths(limit: int = 8192, data_dir: str = "qwen3-4b") -> None:
    """Halo drops rows longer than max_length without failing, so fail here instead."""
    import json

    from transformers import AutoTokenizer

    volume.reload()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    lens = sorted(
        len(tok(tok.apply_chat_template(json.loads(line)["prompt"], tokenize=False)).input_ids)
        for split in ("train", "test")
        for line in open(f"{ROOT}/predictor/{data_dir}/{split}.jsonl")
    )
    over = sum(n > limit for n in lens)
    print(
        f"rows {len(lens)}; tokens median {lens[len(lens) // 2]}, p99 {lens[int(len(lens) * 0.99)]}, "
        f"max {lens[-1]}; over {limit}: {over}"
    )
    if over:
        raise ValueError(f"{over} predictor rows exceed {limit} tokens; Halo would drop them silently")


@app.local_entrypoint()
def prepare_predictors() -> None:
    """Our labels from the Haiku scores, then the shared predictor data, then the length check."""
    build_own_labels.remote()
    build_predictor_data.remote(f"{ROOT}/labels/own_labels.jsonl")
    check_token_lengths.remote()


@app.local_entrypoint()
def predictor_smoke(run: str = "smoke") -> None:
    """Five Halo steps on 4B, then predict with the saved adapter: checks that training leaves an adapter."""
    out = train_predictor.remote("Qwen/Qwen3-4B", "Qwen/Qwen3-4B", run, 5)
    run_predict.remote("Qwen/Qwen3-4B", out, "Qwen/Qwen3-4B", "qwen3-4b-smoke", run)


@app.local_entrypoint()
def predictors(labels_file: str = f"{ROOT}/labels/dsse_labels.jsonl", run: str = "dsse-labels") -> None:
    """Build the data, train the 2x2 predictors in parallel, then predict with each and with the untrained bases."""
    build_predictor_data.remote(labels_file)
    pairs = [(b, lm) for b in PREDICTOR_BASES for lm in PREDICTOR_BASES]
    outs = list(train_predictor.starmap([(b, lm, run) for b, lm in pairs], return_exceptions=True))
    calls = []
    for (b, lm), out in zip(pairs, outs, strict=True):
        if isinstance(out, Exception):
            print(f"training failed for {b} on {lm} labels: {out}")
            continue
        calls.append(run_predict.spawn(b, out, lm, f"{_slug(b)}-trained", run))
        calls.append(run_predict.spawn(b, "", lm, f"{_slug(b)}-untrained", run))
    for c in calls:
        c.get()


# ---------------------------------------------------------------------------------------------------- cross-validation


@app.function(image=image, volumes={"/vol": volume}, memory=8192, timeout=3600)
def build_cv_fold(folds: int, fold: int) -> str:
    """Predictor data for one cross-validation fold; returns its directory under `predictor/`."""
    volume.reload()
    out_dir = f"cv{folds}/fold{fold}/"
    _run(
        "data.py",
        "--root",
        ROOT,
        "build",
        "--label-models",
        *PREDICTOR_BASES,
        "--labels-file",
        f"{ROOT}/labels/own_labels.jsonl",
        "--folds",
        str(folds),
        "--fold",
        str(fold),
        "--out-dir",
        out_dir,
    )
    volume.commit()
    return out_dir


@app.function(image=image, volumes={"/vol": volume}, timeout=12 * 3600)
def cv_fold(folds: int, fold: int, max_steps: int = 0, limit: int = 0) -> None:
    """One fold: build its data, train the four predictors, then predict with each (expected value and greedy)."""
    _writable_tmp()  # the Modal client here needs temp space while it waits on long calls
    data_dir = build_cv_fold.remote(folds, fold)
    run = f"cv{folds}-fold{fold}" + ("-smoke" if max_steps else "")
    pairs = [(b, lm) for b in PREDICTOR_BASES for lm in PREDICTOR_BASES]
    # spawn + get, the pattern that survived detached runs; nested starmap calls were cancelled on 9 Dec.
    outs = [c.get() for c in [train_predictor.spawn(b, lm, run, max_steps, data_dir) for b, lm in pairs]]
    volume.reload()
    calls = [
        run_predict.spawn(b, out, lm, f"{_slug(b)}-trained", f"{run}-{mode}", mode == "expected", limit, data_dir)
        for (b, lm), out in zip(pairs, outs, strict=True)
        for mode in ("expected", "greedy")
        if not Path(f"{ROOT}/predictions/{run}-{mode}/{_slug(b)}-trained__labels-{_slug(lm)}.jsonl").exists()
    ]
    for c in calls:
        c.get()


@app.function(image=image, volumes={"/vol": volume}, timeout=24 * 3600)
def cv_all(folds: int) -> None:
    """Run every fold; a failed fold is reported and the others continue. Finished cells are reused on a rerun."""
    _writable_tmp()
    calls = [cv_fold.spawn(folds, f) for f in range(folds)]
    for fold, call in enumerate(calls):
        try:
            call.get()
            print(f"fold {fold} done", flush=True)
        except Exception as err:  # report every fold; one failure must not hide the others
            print(f"fold {fold} failed: {err}", flush=True)


@app.local_entrypoint()
def cv(folds: int = 5) -> None:
    """Pre-registered cross-validation (PREREGISTRATION.md); run with `modal run --detach`."""
    cv_all.remote(folds)


@app.local_entrypoint()
def cv_smoke() -> None:
    """One cell of fold 0: 5 training steps and 5 expected-value predictions, to check paths before the real run."""
    data_dir = build_cv_fold.remote(5, 0)
    out = train_predictor.remote("Qwen/Qwen3-4B", "Qwen/Qwen3-4B", "cv5-fold0-smoke", 5, data_dir)
    run_predict.remote("Qwen/Qwen3-4B", out, "Qwen/Qwen3-4B", "qwen3-4b-trained", "cv5-smoke", True, 5, data_dir)


@app.local_entrypoint()
def cv_local(folds: int = 5) -> None:
    """Cross-validation driven from the local client: functions started from inside a Modal function failed on
    9 Dec with a read-only temp dir error, while the same calls started from here worked. Reuses finished cells and
    existing predictions, so it can be rerun until complete."""
    data_dirs = [build_cv_fold.remote(folds, f) for f in range(folds)]
    cells = [(f, b, lm) for f in range(folds) for b in PREDICTOR_BASES for lm in PREDICTOR_BASES]
    trains = [train_predictor.spawn(b, lm, f"cv{folds}-fold{f}", 0, data_dirs[f]) for f, b, lm in cells]
    outs = {}
    for (f, b, lm), call in zip(cells, trains, strict=True):
        try:
            outs[(f, b, lm)] = call.get()
        except Exception as err:  # report each cell; the rerun picks up what failed
            print(f"training failed: fold {f} {b} on {lm} labels: {err}", flush=True)
    predicts = []
    for (f, b, lm), out in outs.items():
        for mode in ("expected", "greedy"):
            run = f"cv{folds}-fold{f}-{mode}"
            if not volume_has(f"selfpred/predictions/{run}/{_slug(b)}-trained__labels-{_slug(lm)}.jsonl"):
                predicts.append(
                    run_predict.spawn(b, out, lm, f"{_slug(b)}-trained", run, mode == "expected", 0, data_dirs[f])
                )
    for call in predicts:
        call.get()
    print(f"done: {len(outs)} of {len(cells)} cells trained, {len(predicts)} prediction files written", flush=True)


@app.function(image=image, volumes={"/vol": volume}, secrets=secrets, gpu="H100", timeout=3 * 3600)
def predict_resampled(
    base: str, adapter: str, label_model: str, predictor: str, run: str, data_dir: str, samples: list[int], limit: int
) -> None:
    """Expected-value predictions on resampled copies of a test file (other random 12-row samples per dataset)."""
    volume.reload()
    adapters = sorted(Path(adapter).rglob("adapter_config.json")) if adapter else []
    if adapter and not adapters:
        raise FileNotFoundError(f"no adapter_config.json under {adapter}; check what Halo saved")
    # Built in the container, not on the volume: several jobs resample the same test file at once.
    test = "/tmp/test-resampled.jsonl"
    src = f"{ROOT}/predictor/{data_dir}{_slug(label_model)}/test.jsonl"
    _run("data.py", "--root", ROOT, "resample-test", "--src", src, "--out", test, "--samples", *map(str, samples))
    out = f"{ROOT}/predictions/{run}/{predictor}__labels-{_slug(label_model)}.jsonl"
    args = ["gpu.py", "--root", ROOT, "predict", "--base", base, "--predictor", predictor, "--test", test]
    args += ["--out", out, "--expected", "--limit", str(limit)]
    if adapters:
        args += ["--adapter", str(adapters[-1].parent)]
    _run(*args)
    volume.commit()


@app.local_entrypoint()
def resample_eval(samples: str = "1,2,3,4", smoke: bool = False) -> None:
    """Predict on 4 more row samples per test dataset, for the first split (trained and untrained) and all CV folds."""
    ks = [int(k) for k in samples.split(",")]
    jobs = []  # (base, adapter, label_model, predictor, run, data_dir)
    for b in PREDICTOR_BASES:
        for lm in PREDICTOR_BASES:
            adapter = f"{ROOT}/predictors/own-labels/{_slug(b)}__labels-{_slug(lm)}"
            jobs.append((b, adapter, lm, f"{_slug(b)}-trained", "own-labels-expected-resampled", ""))
            jobs.append((b, "", lm, f"{_slug(b)}-untrained", "own-labels-expected-resampled", ""))
            for f in range(5):
                adapter = f"{ROOT}/predictors/cv5-fold{f}/{_slug(b)}__labels-{_slug(lm)}"
                jobs.append((b, adapter, lm, f"{_slug(b)}-trained", f"cv5-fold{f}-expected-resampled", f"cv5/fold{f}/"))
    if smoke:
        b, adapter, lm, predictor, _, data_dir = jobs[0]
        predict_resampled.remote(b, adapter, lm, predictor, "resampled-smoke", data_dir, ks, 8)
        return
    calls = []
    for b, adapter, lm, predictor, run, data_dir in jobs:
        if volume_has(f"selfpred/predictions/{run}/{predictor}__labels-{_slug(lm)}.jsonl"):
            continue
        calls.append(predict_resampled.spawn(b, adapter, lm, predictor, run, data_dir, ks, 0))
    print(f"{len(calls)} of {len(jobs)} jobs started", flush=True)
    for call in calls:
        call.get()
    print("done", flush=True)


def volume_has(path: str) -> bool:
    try:
        return any(True for _ in volume.listdir(path))
    except modal.exception.NotFoundError:
        return False


# ---------------------------------------------------------------------------------------------------- arm 1 (lineups)

LINEUP_MAX_LENGTH = 16384


@app.function(image=image, volumes={"/vol": volume}, memory=16384, timeout=3600)
def build_lineups() -> None:
    volume.reload()
    _run("data.py", "--root", ROOT, "build-lineups")
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, secrets=secrets, gpu="H100", timeout=3 * 3600)
def run_choice(base: str, adapter: str, predictor: str, run: str, limit: int = 0) -> None:
    volume.reload()
    adapters = sorted(Path(adapter).rglob("adapter_config.json")) if adapter else []
    if adapter and not adapters:
        raise FileNotFoundError(f"no adapter_config.json under {adapter}; check what Halo saved")
    args = [
        "gpu.py",
        "--root",
        ROOT,
        "predict",
        "--choice",
        "--base",
        base,
        "--predictor",
        predictor,
        "--test",
        f"{ROOT}/predictor/lineup/lineup/test.jsonl",
        "--out",
        f"{ROOT}/predictions/{run}/{predictor}.jsonl",
        "--limit",
        str(limit),
    ]
    if adapters:
        args += ["--adapter", str(adapters[-1].parent)]
    _run(*args)
    volume.commit()


@app.local_entrypoint()
def lineup(base: str = "Qwen/Qwen3-4B", smoke: bool = False) -> None:
    """Arm 1: build lineups, check their length, train `base` to pick the causal dataset, then score it."""
    build_lineups.remote()
    check_token_lengths.remote(LINEUP_MAX_LENGTH, "lineup/lineup")
    run = "lineup-smoke" if smoke else "lineup"
    # One epoch: these prompts are ~4x longer than the rate questions, and 2 epochs would cost ~$15.
    out = train_predictor.remote(base, "lineup", run, 5 if smoke else 0, "lineup/", LINEUP_MAX_LENGTH, 1.0)
    limit = 5 if smoke else 0
    calls = [run_choice.spawn(base, out, f"{_slug(base)}-trained", run, limit)]
    if not smoke:
        calls.append(run_choice.spawn(base, "", f"{_slug(base)}-untrained", run, limit))
    for c in calls:
        c.get()
