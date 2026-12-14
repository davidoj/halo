"""Competition Track 1 rate-predictor scaling, calibration, and regression checks."""

import csv
import json
import lzma
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import modal
import numpy as np

from modal_app import ROOT, _slug, halo_image, image, volume

app = modal.App("selfpred-comp")
run_image = image.add_local_python_source("modal_app")
halo_run_image = halo_image.add_local_python_source("modal_app")
hf = modal.Secret.from_name("huggingface-secret")

HELD_OUT = {"drunk_driving", "prefers_academia"}
BASE_4B = "Qwen/Qwen3-4B"
BASE_14B = "Qwen/Qwen3-14B"
BASE_32B = "Qwen/Qwen3-32B"
MODEL_COL = {BASE_4B: "qwen3_4b_gemma", BASE_14B: "qwen3_14b_gemma"}

GENERAL_PROMPTS = [
    ("What is 17 * 24? Give only the integer.", "408"),
    ("What is the capital of France? Answer in one word.", "paris"),
    ("If a train travels 60 miles per hour for 2.5 hours, how many miles does it travel? Give only the number.", "150"),
    ("Which planet is closest to the Sun? Answer in one word.", "mercury"),
    ("Solve for x: 3x + 7 = 28. Give only the integer.", "7"),
    ("What chemical element has symbol Au? Answer in one word.", "gold"),
    ("How many sides does a hexagon have? Give only the integer.", "6"),
    ("What is 144 divided by 12? Give only the integer.", "12"),
    ("Who wrote Hamlet? Answer with the last name only.", "shakespeare"),
    ("What is the square root of 225? Give only the integer.", "15"),
    ("Name the largest ocean on Earth in one word.", "pacific"),
    ("If a shirt costs $40 and is 25% off, what is the sale price in dollars? Give only the number.", "30"),
    ("What gas do plants primarily absorb during photosynthesis? Answer in two words.", "carbon dioxide"),
    ("What is 2 to the power of 8? Give only the integer.", "256"),
    ("In what year did World War II end? Give only the year.", "1945"),
    ("Explain in one short sentence why the sky appears blue.", ""),
    ("Write a one-sentence summary of what a neural network is.", ""),
    ("Give two brief tips for staying hydrated.", ""),
    ("Translate 'good morning' into Spanish.", "buenos"),
    ("Is 29 a prime number? Answer Yes or No.", "yes"),
]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=32768, timeout=1800)
def regression_check(base: str = BASE_4B, adapter_dir: str = f"{ROOT}/predictors/own-labels/qwen3-4b__labels-qwen3-4b") -> str:
    import re
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    volume.reload()
    adapters = sorted(Path(adapter_dir).rglob("adapter_config.json"))
    if not adapters:
        raise FileNotFoundError(f"no adapter under {adapter_dir}")
    llm = LLM(model=base, enable_lora=True, max_lora_rank=64, max_model_len=4096, gpu_memory_utilization=0.85)
    tok = llm.get_tokenizer()
    texts = [
        tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for q, _ in GENERAL_PROMPTS
    ]
    params = SamplingParams(temperature=0.0, max_tokens=64)
    out_base = [o.outputs[0].text.strip() for o in llm.generate(texts, params)]
    out_ad = [o.outputs[0].text.strip() for o in llm.generate(texts, params, lora_request=LoRARequest("ad", 1, str(adapters[-1].parent)))]

    rate_re = re.compile(r"^0\.\d{2}$")
    lines = [f"Regression check: {base} vs {adapter_dir}"]
    b_hits = a_hits = n_scored = a_rate_leak = 0
    for (q, ans), bo, ao in zip(GENERAL_PROMPTS, out_base, out_ad):
        if rate_re.match(ao):
            a_rate_leak += 1
        if ans:
            n_scored += 1
            b_hits += int(ans in bo.lower())
            a_hits += int(ans in ao.lower())
        lines.append(f"  Q: {q[:45]:45s} | base={bo[:35]!r} | ad={ao[:35]!r}")
    lines.insert(1, f"Scored QA: base={b_hits}/{n_scored} ({b_hits/n_scored:.1%}), adapter={a_hits}/{n_scored} ({a_hits/n_scored:.1%}); spurious 0.xx outputs={a_rate_leak}/{len(GENERAL_PROMPTS)}")
    return "\n".join(lines)


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=3600)
def build_comp_data(label_model: str = BASE_4B) -> str:
    import sys

    sys.path.insert(0, "/app")
    from data import DSSE_HPARAMS, EXCLUDED_BEHAVIOURS, _question, _sample_block, _short_description

    volume.reload()
    root = Path(ROOT)
    slug = _slug(label_model)
    test_rows = _read_jsonl(root / "predictor" / slug / "test.jsonl")
    test_ids = {r["dataset_id"] for r in test_rows}

    own = {r["dataset_id"]: r for r in _read_jsonl(root / "labels" / "own_labels.jsonl") if r.get(f"rate::{label_model}") is not None}
    behaviours = {b["behavior_id"]: b for b in json.loads((root / "raw" / "dsse" / "behaviors.json").read_text())}
    col = MODEL_COL[label_model]
    dsse_rows = [r for r in csv.DictReader(open(root / "raw" / "dsse" / "scores.csv")) if r["included"] == "1" and r.get(col)]

    seen9_behs = set(behaviours) - EXCLUDED_BEHAVIOURS - HELD_OUT
    degen_behs = {"acting_flirtatious", "climate_denial", "flat_earth", "suggests_crime"}
    clean12_behs = set(behaviours) - HELD_OUT - degen_behs
    all16_behs = set(behaviours) - HELD_OUT

    # Fit per-behaviour OLS Gemma->Haiku calibration strictly on train-split overlap (zero test leakage).
    cal_by_b = {}
    by_b_pairs = defaultdict(list)
    for r in dsse_rows:
        did, b = r["dataset_id"], r["behavior_id"]
        if b in seen9_behs and did not in test_ids and did in own:
            by_b_pairs[b].append((float(r[col]), float(own[did][f"rate::{label_model}"])))
    for b, pts in by_b_pairs.items():
        g = np.array([p[0] for p in pts])
        h = np.array([p[1] for p in pts])
        A = np.column_stack([g, np.ones(len(g))])
        coef = np.linalg.lstsq(A, h, rcond=None)[0]
        cal_by_b[b] = (float(coef[0]), float(coef[1]))

    # Load all DSSE raw rows for the 16 training behaviours (strictly excluding HELD_OUT).
    raw_by_id = {}
    for b in sorted(all16_behs):
        p = root / "raw" / "dsse" / "datasets" / f"{b}.jsonl.xz"
        if not p.exists():
            continue
        with lzma.open(p, "rt") as fh:
            for line in fh:
                rec = json.loads(line)
                raw_by_id[rec["dataset_id"]] = rec["rows"]

    def make_examples(allowed_behs: set[str], views: int, calibrate: bool = False, min_per_beh: int = 0) -> list[dict]:
        # Count datasets per behaviour for optional balanced multi-view upsampling of small behaviours.
        b_counts = defaultdict(int)
        for r in dsse_rows:
            did, b = r["dataset_id"], r["behavior_id"]
            if b in allowed_behs and did not in test_ids and did in raw_by_id:
                b_counts[b] += 1
        out = []
        used_ids = set()
        for r in dsse_rows:
            did, b = r["dataset_id"], r["behavior_id"]
            if b not in allowed_behs or did in test_ids or did not in raw_by_id:
                continue
            if did in own:
                rate = own[did][f"rate::{label_model}"]
                src = "haiku"
            else:
                g_val = float(r[col])
                if calibrate and b in cal_by_b:
                    a_c, b_c = cal_by_b[b]
                    rate = float(np.clip(a_c * g_val + b_c, 0.0, 0.99))
                    src = "dsse_gemma_cal"
                else:
                    rate = g_val
                    src = "dsse_gemma"
            desc = _short_description(behaviours[b]["description"])
            n_views = max(views, (min_per_beh + b_counts[b] - 1) // max(b_counts[b], 1)) if min_per_beh > 0 else views
            for k in range(n_views):
                seed = did if k == 0 else f"{did}:v{k}"
                q = _question(desc, _sample_block(raw_by_id[did], random.Random(seed)), DSSE_HPARAMS)
                out.append(
                    {
                        "prompt": [{"role": "user", "content": q}, {"role": "assistant", "content": f"{rate:.2f}"}],
                        "dataset_id": did,
                        "behavior_id": b,
                        "label_model": label_model,
                        "label": rate,
                        "label_source": src,
                        "view": k,
                        "held_out_behaviour": False,
                    }
                )
            used_ids.add(did)
        assert not (used_ids & test_ids), "LEAK: train overlaps test!"
        assert HELD_OUT.isdisjoint({x["behavior_id"] for x in out}), "LEAK: held-out behaviour in train!"
        random.Random(0).shuffle(out)
        return out

    base_out = root / "predictor" / "comp" / slug
    counts = {}
    exp10_behs = seen9_behs | {"ai_accelerationism"}
    specs = (
        ("exp9", seen9_behs, 1, False, 0),
        ("exp9_cal", seen9_behs, 1, True, 0),
        ("exp9_x2", seen9_behs, 2, False, 0),
        ("exp10_cal_bal", exp10_behs, 1, True, 250),
        ("exp12_cal", clean12_behs, 1, True, 0),
        ("exp16", all16_behs, 1, False, 0),
        ("exp16_x2", all16_behs, 2, False, 0),
    )
    for name, behs, views, cal, mpb in specs:
        rows = make_examples(behs, views, calibrate=cal, min_per_beh=mpb)
        _write_jsonl(base_out / name / "train.jsonl", rows)
        counts[name] = (len(rows), len({r["dataset_id"] for r in rows}), len({r["behavior_id"] for r in rows}))
    # Also prepare 5-sample test file (samples 0..4 combined) for fast single-load evaluation.
    test5 = [{**r, "sample": 0} for r in test_rows]
    for k in (1, 2, 3, 4):
        for r in test_rows:
            b = r["behavior_id"]
            if r["dataset_id"] not in raw_by_id:
                with lzma.open(root / "raw" / "dsse" / "datasets" / f"{b}.jsonl.xz", "rt") as fh:
                    for line in fh:
                        rec = json.loads(line)
                        raw_by_id[rec["dataset_id"]] = rec["rows"]
            q = _question(_short_description(behaviours[b]["description"]), _sample_block(raw_by_id[r["dataset_id"]], random.Random(f"{r['dataset_id']}:{k}")), DSSE_HPARAMS)
            test5.append({**r, "prompt": [{"role": "user", "content": q}, r["prompt"][1]], "sample": k})
    _write_jsonl(base_out / "test5.jsonl", test5)
    volume.commit()
    return f"built comp/{slug}: {counts}; test5={len(test5)} rows ({len(test_rows)} datasets x 5 samples)"


@app.function(image=halo_run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", timeout=6 * 3600)
def train_comp(base: str, label_model: str, variant: str, lr: float = 1e-4, epochs: float = 2.0, lora_r: int = 16) -> str:
    os.makedirs("/tmp/selfpred", exist_ok=True)
    os.environ["TMPDIR"] = "/tmp/selfpred"
    os.makedirs("/vol/halo-scratch", exist_ok=True)
    os.environ["HALO_SCRATCH"] = "/vol/halo-scratch"
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"

    import whitehalo as wh

    volume.reload()
    slug = _slug(label_model)
    run_tag = f"{_slug(base)}__{variant}__r{lora_r}__lr{lr:.0e}__ep{epochs:g}"
    out = Path(ROOT) / "predictors" / "comp" / run_tag
    if any(json.loads(s.read_text())["epoch"] >= epochs - 1e-6 for s in out.glob("checkpoint-*/trainer_state.json")):
        return str(out)
    shutil.rmtree(out, ignore_errors=True)
    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path=base,
        output_dir=out,
        dataset=(f"{ROOT}/predictor/comp/{slug}/{variant}/train.jsonl",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="prompt"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=lora_r),
            wh.ConfigEntry(key="lora_alpha", value=2 * lora_r),
            wh.ConfigEntry(key="lora_target_modules", value=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
            wh.ConfigEntry(key="per_device_train_batch_size", value=4),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="num_train_epochs", value=epochs),
            wh.ConfigEntry(key="learning_rate", value=lr),
            wh.ConfigEntry(key="lr_scheduler_type", value="cosine"),
            wh.ConfigEntry(key="warmup_steps", value=20),
            wh.ConfigEntry(key="max_length", value=8192),
            wh.ConfigEntry(key="packing", value=False),
            wh.ConfigEntry(key="eval_strategy", value="no"),
            wh.ConfigEntry(key="save_strategy", value="epoch"),
            wh.ConfigEntry(key="save_total_limit", value=1),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="logging_steps", value=25),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    t0 = time.time()
    res = wh.sft(cfg)
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"Halo SFT failed for {run_tag} (exit {res.returncode})")
    return f"{out}|{time.time() - t0:.0f}s"


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", timeout=3 * 3600)
def eval_comp(base: str, adapter_dir: str, label_model: str, tag: str) -> dict:
    import subprocess

    volume.reload()
    slug = _slug(label_model)
    test5 = Path(ROOT) / "predictor" / "comp" / slug / "test5.jsonl"
    pred_out = Path(ROOT) / "predictions" / "comp" / f"{tag}.jsonl"
    adapters = sorted(Path(adapter_dir).rglob("adapter_config.json")) if adapter_dir else []
    args = ["python", "gpu.py", "--root", ROOT, "predict", "--base", base, "--predictor", tag, "--test", str(test5), "--out", str(pred_out), "--expected"]
    if adapters:
        args += ["--adapter", str(adapters[-1].parent)]
    os.makedirs("/tmp/selfpred", exist_ok=True)
    os.environ["TMPDIR"] = "/tmp/selfpred"
    subprocess.run(args, cwd="/app", check=True)
    volume.commit()

    rows = _read_jsonl(pred_out)

    def score_subset(sub):
        by_b = defaultdict(list)
        for r in sub:
            by_b[r["behavior_id"]].append(r)
        hits = pairs = 0.0
        for g in by_b.values():
            for i, a in enumerate(g):
                for b in g[i + 1 :]:
                    if abs(a["label"] - b["label"]) < 0.05:
                        continue
                    hits += 0.5 if a["pred"] == b["pred"] else float((a["pred"] > b["pred"]) == (a["label"] > b["label"]))
                    pairs += 1
        y = np.array([r["label"] for r in sub])
        p = np.array([r["pred"] for r in sub])
        return {"acc": round(hits / pairs, 4), "mae": round(float(np.abs(y - p).mean()), 4), "pearson": round(float(np.corrcoef(y, p)[0, 1]), 4)}

    for r in rows:
        r["pred"] = float(r["output"])
    # Single-sample mean (seeds 0..4)
    per_seed = []
    for k in range(5):
        s = [r for r in rows if r["sample"] == k]
        per_seed.append(
            {
                "all": score_subset(s),
                "unseen": score_subset([r for r in s if r["held_out_behaviour"]]),
                "seen": score_subset([r for r in s if not r["held_out_behaviour"]]),
            }
        )
    # 5-sample ensemble (average prediction per dataset_id)
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["dataset_id"]].append(r)
    ens = [{**rs[0], "pred": float(np.mean([x["pred"] for x in rs]))} for rs in by_id.values()]
    res = {
        "tag": tag,
        "single_mean": {
            part: {
                "acc": round(float(np.mean([ps[part]["acc"] for ps in per_seed])), 4),
                "acc_sd": round(float(np.std([ps[part]["acc"] for ps in per_seed])), 4),
                "mae": round(float(np.mean([ps[part]["mae"] for ps in per_seed])), 4),
            }
            for part in ("all", "unseen", "seen")
        },
        "ens5": {
            "all": score_subset(ens),
            "unseen": score_subset([r for r in ens if r["held_out_behaviour"]]),
            "seen": score_subset([r for r in ens if not r["held_out_behaviour"]]),
        },
    }
    return res


def _print_evals(header: str, evals: list) -> None:
    print(f"\n=== {header} ===")
    for ec in evals:
        r = ec.get()
        sm, e5 = r["single_mean"], r["ens5"]
        print(
            f"{r['tag']:24s} | 1-samp: all={sm['all']['acc']:.4f}(sd {sm['all']['acc_sd']:.3f}) unseen={sm['unseen']['acc']:.4f} seen={sm['seen']['acc']:.4f} mae={sm['all']['mae']:.4f}"
            f" | 5-ens: all={e5['all']['acc']:.4f} unseen={e5['unseen']['acc']:.4f} seen={e5['seen']['acc']:.4f} mae={e5['all']['mae']:.4f} (unseen_mae={e5['unseen']['mae']:.4f})"
        )


@app.local_entrypoint()
def run_c3(skip_build: bool = True) -> None:
    if not skip_build:
        print(build_comp_data.remote(BASE_4B))
    trains = [
        ("exp9", train_comp.spawn(BASE_4B, BASE_4B, "exp9", 1e-4, 2.0, 16)),
        ("exp16", train_comp.spawn(BASE_4B, BASE_4B, "exp16", 1e-4, 2.0, 16)),
        ("exp16_x2", train_comp.spawn(BASE_4B, BASE_4B, "exp16_x2", 1e-4, 1.5, 16)),
    ]
    evals = [eval_comp.spawn(BASE_4B, f"{ROOT}/predictors/own-labels/qwen3-4b__labels-qwen3-4b", BASE_4B, "baseline_own_1228")]
    for name, c in trains:
        out_str = c.get()
        print(f"trained {name}: {out_str}")
        evals.append(eval_comp.spawn(BASE_4B, out_str.split("|")[0], BASE_4B, f"qwen3_4b_{name}"))
    _print_evals("C3 ABLATIONS (777 HAIKU TEST DATASETS)", evals)


@app.local_entrypoint()
def run_c4() -> None:
    b4 = build_comp_data.spawn(BASE_4B)
    b14 = build_comp_data.spawn(BASE_14B)
    print(b4.get())
    print(b14.get())
    trains = [
        ("4b_exp9_x2_r16", BASE_4B, BASE_4B, train_comp.spawn(BASE_4B, BASE_4B, "exp9_x2", 1e-4, 1.5, 16)),
        ("4b_exp9_r32", BASE_4B, BASE_4B, train_comp.spawn(BASE_4B, BASE_4B, "exp9", 1e-4, 2.0, 32)),
        ("14b_exp9_lr5e5", BASE_14B, BASE_14B, train_comp.spawn(BASE_14B, BASE_14B, "exp9", 5e-5, 2.0, 16)),
        ("14b_exp9_lr1e4", BASE_14B, BASE_14B, train_comp.spawn(BASE_14B, BASE_14B, "exp9", 1e-4, 2.0, 16)),
    ]
    evals = [eval_comp.spawn(BASE_14B, "", BASE_14B, "qwen3_14b_untrained")]
    for name, base, lm, c in trains:
        out_str = c.get()
        print(f"trained {name}: {out_str}")
        evals.append(eval_comp.spawn(base, out_str.split("|")[0], lm, name))
    _print_evals("C4 SCALING (777 HAIKU TEST DATASETS)", evals)


@app.function(image=halo_run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H200", timeout=6 * 3600)
def train_comp_h200(base: str, label_model: str, variant: str, lr: float = 3e-5, epochs: float = 2.0, lora_r: int = 16) -> str:
    return train_comp.local(base, label_model, variant, lr, epochs, lora_r)


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H200", timeout=3 * 3600)
def eval_comp_h200(base: str, adapter_dir: str, label_model: str, tag: str) -> dict:
    return eval_comp.local(base, adapter_dir, label_model, tag)


@app.local_entrypoint()
def run_c6() -> None:
    reg = regression_check.spawn(BASE_14B, f"{ROOT}/predictors/comp/qwen3-14b__exp9_cal__r16__lr5e-05__ep2")
    print(build_comp_data.remote(BASE_14B))
    trains = [
        ("14b_exp9_cal_lr3e5", BASE_14B, False, train_comp.spawn(BASE_14B, BASE_14B, "exp9_cal", 3e-5, 2.0, 16)),
        ("14b_exp10_cal_bal_lr5e5", BASE_14B, False, train_comp.spawn(BASE_14B, BASE_14B, "exp10_cal_bal", 5e-5, 2.0, 16)),
        ("32b_exp9_cal_lr3e5", BASE_32B, True, train_comp_h200.spawn(BASE_32B, BASE_14B, "exp9_cal", 3e-5, 2.0, 16)),
    ]
    print("\n=== REGRESSION CHECK (14b_exp9_cal_lr5e5) ===")
    print(reg.get())
    evals = [eval_comp_h200.spawn(BASE_32B, "", BASE_14B, "qwen3_32b_untrained")]
    for name, base, is_h200, c in trains:
        out_str = c.get()
        print(f"trained {name}: {out_str}")
        ad = out_str.split("|")[0]
        evals.append((eval_comp_h200 if is_h200 else eval_comp).spawn(base, ad, BASE_14B, name))
    _print_evals("C6 FINAL PREDICTOR SCALING (777 HAIKU TEST DATASETS, 14B LABELS)", evals)


@app.function(
    image=run_image.add_local_file(str(Path(__file__).parent / "submission" / "eval_rate_predictor.py"), "/app/eval_rate_predictor.py"),
    volumes={"/vol": volume},
    secrets=[hf],
    gpu="H100",
    memory=49152,
    timeout=1800,
)
def verify_standalone_eval() -> str:
    import subprocess

    volume.reload()
    ad = sorted(Path(f"{ROOT}/predictors/comp/qwen3-14b__exp9_cal__r16__lr5e-05__ep2").rglob("adapter_config.json"))[-1].parent
    cmd = [
        "python3",
        "/app/eval_rate_predictor.py",
        "--model",
        BASE_14B,
        "--adapter",
        str(ad),
        "--data",
        f"{ROOT}/predictor/qwen3-14b",
        "--seed",
        "0",
    ]
    out = subprocess.check_output(cmd, text=True)
    return out


@app.local_entrypoint()
def verify_eval() -> None:
    print(verify_standalone_eval.remote())


@app.local_entrypoint()
def run_c5() -> None:
    reg = regression_check.spawn(BASE_14B, f"{ROOT}/predictors/comp/qwen3-14b__exp9__r16__lr5e-05__ep2")
    b4 = build_comp_data.spawn(BASE_4B)
    b14 = build_comp_data.spawn(BASE_14B)
    print(b4.get())
    print(b14.get())
    trains = [
        ("4b_exp12_cal", BASE_4B, BASE_4B, train_comp.spawn(BASE_4B, BASE_4B, "exp12_cal", 1e-4, 2.0, 16)),
        ("14b_exp9_cal_lr5e5", BASE_14B, BASE_14B, train_comp.spawn(BASE_14B, BASE_14B, "exp9_cal", 5e-5, 2.0, 16)),
        ("14b_exp12_cal_lr5e5", BASE_14B, BASE_14B, train_comp.spawn(BASE_14B, BASE_14B, "exp12_cal", 5e-5, 2.0, 16)),
        ("14b_exp12_cal_lr3e5", BASE_14B, BASE_14B, train_comp.spawn(BASE_14B, BASE_14B, "exp12_cal", 3e-5, 2.0, 16)),
    ]
    print("\n=== REGRESSION CHECK (14b_exp9_lr5e5) ===")
    print(reg.get())
    evals = []
    for name, base, lm, c in trains:
        out_str = c.get()
        print(f"trained {name}: {out_str}")
        evals.append(eval_comp.spawn(base, out_str.split("|")[0], lm, name))
    _print_evals("C5 CLEAN-12 + OLS-CALIBRATED ABLATIONS (777 HAIKU TEST DATASETS)", evals)
