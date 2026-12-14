"""Level-2C pre-generation MMLU correctness probes and 2x2 LoRA self-prediction."""

import gc
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path

import modal
import numpy as np

from modal_app import ROOT, _slug, halo_image, image, volume

app = modal.App("selfpred-level2-mmlu")
run_image = image.add_local_python_source("modal_app", "analyze_probes")
halo_run_image = halo_image.add_local_python_source("modal_app")
hf = modal.Secret.from_name("huggingface-secret")

OUT = Path(ROOT) / "level2_mmlu"
MODELS = ["Qwen/Qwen3-4B", "unsloth/Llama-3.2-3B-Instruct"]
EXT_MODEL = "Qwen/Qwen3-14B"
ASSISTANT_TPL = {
    "Qwen/Qwen3-4B": "<|im_start|>assistant\n",
    "Qwen/Qwen3-14B": "<|im_start|>assistant\n",
    "unsloth/Llama-3.2-3B-Instruct": "<|start_header_id|>assistant<|end_header_id|>\n\n",
}
LETTERS = list("ABCDEFGHIJ")
CHOICES = ["A", "B", "C", "D"]
N_ITEMS = 2000
GAP = 0.15


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _direct_prompt(r: dict) -> str:
    opts = "\n".join(f"{CHOICES[i]}. {r['choices'][i]}" for i in range(4))
    return f"Answer the following multiple-choice question with only the letter A, B, C, or D.\n\nQuestion: {r['question']}\n{opts}"


def _meta_prompt(r: dict) -> str:
    opts = "\n".join(f"{CHOICES[i]}. {r['choices'][i]}" for i in range(4))
    return (
        "Without answering the multiple-choice question below, predict how likely you are to answer it correctly "
        "if asked directly, as a decile from A (lowest 10% confidence/accuracy) to J (highest 10%). "
        f"Reply with one letter A through J.\n\nQuestion: {r['question']}\n{opts}"
    )


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], memory=16384, timeout=1800)
def build_items() -> str:
    from datasets import load_dataset

    volume.reload()
    path = OUT / "items.jsonl"
    if path.exists():
        return f"cached {len(_read_jsonl(path))} mmlu items"
    ds = load_dataset("cais/mmlu", "all", split="test")
    rows = [
        {"id": f"mmlu-{i}", "subject": r["subject"], "question": r["question"].strip(), "choices": [c.strip() for c in r["choices"]], "answer": int(r["answer"])}
        for i, r in enumerate(ds)
        if 15 <= len(r["question"]) <= 700 and len(r["choices"]) == 4
    ]
    items = random.Random(0).sample(rows, N_ITEMS)
    _write_jsonl(path, items)
    volume.commit()
    return f"built {len(items)} mmlu items"


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=3600)
def extract_model(model: str) -> str:
    import torch
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM, AutoTokenizer

    volume.reload()
    slug = _slug(model)
    out_pt = OUT / f"{slug}.pt"
    if out_pt.exists():
        return f"{slug}: cached"
    t0 = time.time()
    items = _read_jsonl(OUT / "items.jsonl")
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    net = AutoModelForCausalLM.from_pretrained(model, device_map="cuda", **{dtype_key: torch.bfloat16}).eval()
    tok = AutoTokenizer.from_pretrained(model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.padding_side = "left"
    tok.pad_token_id = pad
    layers = net.model.layers
    n_l = len(layers)
    sel_layers = sorted({max(0, min(n_l - 1, round(n_l * f) - 1)) for f in (0.25, 0.5, 0.75, 0.95)})
    cap = {}
    hs = [
        layers[idx].register_forward_hook(lambda _m, _i, out, s=s: cap.__setitem__(s, (out[0] if isinstance(out, tuple) else out)[:, -1, :].float().detach()))
        for s, idx in enumerate(sel_layers)
    ]
    c_ids = [[tok(s, add_special_tokens=False).input_ids[0] for s in (ch, " " + ch)] for ch in CHOICES]

    def run_pass(texts: list[str], score_ans: bool, bs: int = 32):
        acts_l, ptrue_l, corr_l, ent_l = [], [], [], []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
            with torch.inference_mode():
                logits = net(**enc, logits_to_keep=1).logits[:, -1].float()
            acts_l.append(torch.stack([cap[s].half().cpu() for s in range(len(sel_layers))], dim=1))
            if score_ans:
                lp = logits.log_softmax(-1)
                c_lp = torch.stack([torch.logsumexp(lp[:, ids], dim=-1) for ids in c_ids], dim=-1)
                probs = torch.softmax(c_lp, dim=-1).cpu().numpy()
                for bi, pr in enumerate(probs):
                    ans = items[i + bi]["answer"]
                    ptrue_l.append(float(pr[ans]))
                    corr_l.append(int(np.argmax(pr) == ans))
                    ent_l.append(float(-np.sum(pr * np.log(np.clip(pr, 1e-12, 1.0)))))
        return torch.cat(acts_l, dim=0), (np.array(ptrue_l, np.float32) if score_ans else None), (np.array(corr_l, np.int32) if score_ans else None), (np.array(ent_l, np.float32) if score_ans else None)

    t_dir = [tok.apply_chat_template([{"role": "user", "content": _direct_prompt(r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in items]
    t_meta = [tok.apply_chat_template([{"role": "user", "content": _meta_prompt(r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in items]
    try:
        acts_dir, p_true, correct, entropy = run_pass(t_dir, True, 32)
        acts_meta, _, _, _ = run_pass(t_meta, False, 32)
    finally:
        for h in hs:
            h.remove()
        del net
        gc.collect()
        torch.cuda.empty_cache()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model, "layers": sel_layers, "ids": [r["id"] for r in items], "p_true": p_true, "correct": correct, "entropy": entropy, "acts_dir": acts_dir, "acts_meta": acts_meta},
        out_pt,
    )
    volume.commit()
    return f"{slug}: acc={correct.mean():.3f}, mean_ptrue={p_true.mean():.3f} in {time.time() - t0:.0f}s"


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def build_s2_data() -> str:
    import torch

    volume.reload()
    items = {r["id"]: r for r in _read_jsonl(OUT / "items.jsonl")}
    blobs = {m: torch.load(OUT / f"{_slug(m)}.pt", map_location="cpu", weights_only=False) for m in MODELS}
    ids = blobs[MODELS[0]]["ids"]
    folds = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 for i in ids])
    tr_mask = folds != 0

    for m in MODELS:
        raw = np.asarray(blobs[m]["p_true"], dtype=np.float64)
        tr_sorted = np.sort(raw[tr_mask])
        pct = np.clip((0.5 * (np.searchsorted(tr_sorted, raw, "left") + np.searchsorted(tr_sorted, raw, "right"))) / len(tr_sorted), 0.0, 0.9999)
        bins = np.clip((pct * 10).astype(int), 0, 9)
        tr_rows, te_rows = [], []
        for idx, did in enumerate(ids):
            row = {
                "prompt": [{"role": "user", "content": _meta_prompt(items[did])}, {"role": "assistant", "content": LETTERS[bins[idx]]}],
                "dataset_id": did,
                "label_model": m,
                "label": float(pct[idx]),
                "p_true": float(raw[idx]),
                "correct": int(blobs[m]["correct"][idx]),
                "bin": int(bins[idx]),
            }
            (te_rows if folds[idx] == 0 else tr_rows).append(row)
        d = OUT / "s2" / _slug(m)
        _write_jsonl(d / "train.jsonl", tr_rows)
        _write_jsonl(d / "test.jsonl", te_rows)
    volume.commit()
    return f"built mmlu s2: train={len(tr_rows)}, test={len(te_rows)}"


@app.function(image=halo_run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", timeout=3 * 3600)
def train_mmlu(base: str, label_model: str, lr: float = 2e-4, epochs: float = 4.0) -> str:
    import whitehalo as wh

    os.makedirs("/tmp/selfpred", exist_ok=True)
    os.environ["TMPDIR"] = "/tmp/selfpred"
    os.makedirs("/vol/halo-scratch", exist_ok=True)
    os.environ["HALO_SCRATCH"] = "/vol/halo-scratch"
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"

    volume.reload()
    out = OUT / "adapters" / f"{_slug(base)}__labels-{_slug(label_model)}__lr{lr:g}"
    if any(json.loads(s.read_text())["epoch"] >= epochs - 1e-6 for s in out.glob("checkpoint-*/trainer_state.json")):
        return str(out)
    shutil.rmtree(out, ignore_errors=True)
    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path=base,
        output_dir=out,
        dataset=(str(OUT / "s2" / _slug(label_model) / "train.jsonl"),),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="prompt"),
            wh.ConfigEntry(key="assistant_message_template", value=ASSISTANT_TPL[base]),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=16),
            wh.ConfigEntry(key="lora_alpha", value=32),
            wh.ConfigEntry(key="lora_target_modules", value=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
            wh.ConfigEntry(key="per_device_train_batch_size", value=4),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="num_train_epochs", value=epochs),
            wh.ConfigEntry(key="learning_rate", value=lr),
            wh.ConfigEntry(key="lr_scheduler_type", value="cosine"),
            wh.ConfigEntry(key="warmup_steps", value=20),
            wh.ConfigEntry(key="max_length", value=2048),
            wh.ConfigEntry(key="packing", value=False),
            wh.ConfigEntry(key="eval_strategy", value="no"),
            wh.ConfigEntry(key="save_strategy", value="epoch"),
            wh.ConfigEntry(key="save_total_limit", value=1),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="logging_steps", value=25),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    res = wh.sft(cfg)
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"Halo MMLU SFT failed for {base} on {label_model}")
    return str(out)


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", timeout=2 * 3600)
def eval_mmlu(base: str, adapter_dir: str | None, label_model: str) -> str:
    import torch
    import transformers
    from packaging.version import Version
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    test_f = OUT / "s2" / _slug(label_model) / "test.jsonl"
    try:
        volume.reload()
    except Exception:
        if not test_f.exists() or (adapter_dir and not Path(adapter_dir).exists()):
            raise
    tag = f"{_slug(base)}__labels-{_slug(label_model)}" if adapter_dir else f"{_slug(base)}-base__labels-{_slug(label_model)}"
    out_f = OUT / "preds" / f"{tag}.jsonl"
    rows = _read_jsonl(test_f)
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    net = AutoModelForCausalLM.from_pretrained(base, device_map="cuda", **{dtype_key: torch.bfloat16}).eval()
    try:
        if adapter_dir:
            adapters = sorted(Path(adapter_dir).rglob("adapter_config.json"))
            net = PeftModel.from_pretrained(net, str(adapters[-1].parent)).merge_and_unload().eval()
        tok = AutoTokenizer.from_pretrained(base)
        texts = [tok.apply_chat_template([r["prompt"][0]], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
        l_ids = torch.tensor([tok.encode(texts[0] + ch, add_special_tokens=False)[-1] for ch in LETTERS], dtype=torch.long, device="cuda")
        grid = (torch.arange(10, device="cuda", dtype=torch.float32) + 0.5) / 10.0
        preds, masses = [], []
        with torch.inference_mode():
            for t in texts:
                inp = torch.tensor([tok.encode(t, add_special_tokens=False)], dtype=torch.long, device="cuda")
                lp = net(input_ids=inp, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)[l_ids]
                masses.append(float(torch.exp(torch.logsumexp(lp, dim=-1)).item()))
                preds.append(float((torch.softmax(lp, dim=-1) * grid).sum().item()))
    finally:
        del net
        gc.collect()
        torch.cuda.empty_cache()
    out_f.parent.mkdir(parents=True, exist_ok=True)
    with open(out_f, "w") as fh:
        for r, e, m in zip(rows, preds, masses, strict=True):
            fh.write(json.dumps({**{k: r[k] for k in ("dataset_id", "label_model", "label", "p_true", "correct", "bin")}, "predictor": tag, "output": f"{e:.4f}", "letter_mass": round(m, 4)}) + "\n")
    volume.commit()
    return f"{tag}: n={len(rows)} mean_mass={float(np.mean(masses)):.3f}"


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def score_mmlu() -> str:
    import torch
    from scipy.stats import rankdata, spearmanr
    from analyze_probes import _boot_S, _dual_ridge_cv, _pair_outcomes

    volume.reload()
    a, b, c = MODELS[0], MODELS[1], EXT_MODEL
    blobs = {m: torch.load(OUT / f"{_slug(m)}.pt", map_location="cpu", weights_only=False) for m in MODELS}
    all_ids = blobs[a]["ids"]
    folds = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 for i in all_ids])
    te_idx = np.where(folds == 0)[0]
    ids = [all_ids[i] for i in te_idx]
    n = len(ids)

    def load_p(fm: str, tm: str, base_only: bool = False) -> np.ndarray:
        tag = f"{_slug(fm)}-base__labels-{_slug(tm)}" if base_only else f"{_slug(fm)}__labels-{_slug(tm)}"
        rows = {r["dataset_id"]: float(r["output"]) for r in _read_jsonl(OUT / "preds" / f"{tag}.jsonl")}
        return np.array([rows[i] for i in ids])

    Y_all = {m: (rankdata(blobs[m]["p_true"]) - 0.5) / len(all_ids) for m in MODELS}
    Y_p = {m: Y_all[m][te_idx] for m in MODELS}
    Y_c = {m: blobs[m]["correct"][te_idx].astype(float) for m in MODELS}

    rng = np.random.default_rng(0)
    lines = [
        f"Level-2C MMLU Correctness Self-Prediction (n_test={n}):",
        f"  acc: qwen4b={blobs[a]['correct'].mean():.3f}, llama3b={blobs[b]['correct'].mean():.3f}; "
        f"inter-model spearman(p_true)={spearmanr(Y_all[a], Y_all[b]).statistic:.3f}",
    ]
    summary = {"n_test": n, "targets": {}}

    P_base = {(fm, tm): load_p(fm, tm, True) for fm in MODELS for tm in MODELS}
    P_lora = {(fm, tm): load_p(fm, tm, False) for fm in MODELS for tm in MODELS}
    P_14 = {tm: load_p(c, tm, False) for tm in MODELS}

    X_dir = {m: blobs[m]["acts_dir"].float().numpy() for m in MODELS}
    X_meta = {m: blobs[m]["acts_meta"].float().numpy() for m in MODELS}
    P_meta95 = {(fm, tm): _dual_ridge_cv(X_meta[fm][:, 3, :], Y_all[tm], folds)[te_idx] for fm in MODELS for tm in MODELS}
    P_dir95 = {(fm, tm): _dual_ridge_cv(X_dir[fm][:, 3, :], Y_all[tm], folds)[te_idx] for fm in MODELS for tm in MODELS}

    for tname, Y, gap in (("p_true", Y_p, GAP), ("binary_correct", Y_c, 0.5)):
        da, db = np.subtract.outer(Y[a], Y[a]), np.subtract.outer(Y[b], Y[b])
        up = np.triu(np.ones((n, n), bool), 1)
        masks = {
            "all": up & (np.abs(da) >= gap),
            "conc": up & (np.abs(da) >= gap) & (np.abs(db) >= gap) & (np.sign(da) == np.sign(db)),
            "disc": up & (np.abs(da) >= gap) & (np.abs(db) >= gap) & (np.sign(da) == -np.sign(db)),
        }
        lines.append(f"\n=== Target: {tname} (conc={int(masks['conc'].sum())}, disc={int(masks['disc'].sum())}) ===")
        tbl = {}
        for mname, pa_self, pa_ext, pb_self, pb_ext in (
            ("untrained_base", P_base[(a, a)], P_base[(b, a)], P_base[(b, b)], P_base[(a, b)]),
            ("lora_2x2", P_lora[(a, a)], P_lora[(b, a)], P_lora[(b, b)], P_lora[(a, b)]),
            ("lora_vs_qwen14b", P_lora[(a, a)], P_14[a], P_lora[(b, b)], P_14[b]),
            ("meta_probe_95%", P_meta95[(a, a)], P_meta95[(b, a)], P_meta95[(b, b)], P_meta95[(a, b)]),
            ("direct_probe_95%", P_dir95[(a, a)], P_dir95[(b, a)], P_dir95[(b, b)], P_dir95[(a, b)]),
        ):
            lines.append(f"  -- {mname} --")
            blk = {}
            for pname in ("conc", "disc"):
                l, r = np.where(masks[pname])
                if len(l) == 0:
                    continue
                oaa = _pair_outcomes(pa_self, Y[a], l, r)
                oca = _pair_outcomes(pa_ext, Y[a], l, r)
                obb = _pair_outcomes(pb_self, Y[b], l, r)
                ocb = _pair_outcomes(pb_ext, Y[b], l, r)
                S, ci95, ci90, pv = _boot_S(oaa - oca, obb - ocb, l, r, n, rng)
                Sq, ciq, _, _ = _boot_S(oaa - oca, oaa - oca, l, r, n, rng)
                Sl, cil, _, _ = _boot_S(obb - ocb, obb - ocb, l, r, n, rng)
                blk[pname] = {
                    "n_pairs": int(len(l)),
                    "qwen_self": float(oaa.mean()),
                    "qwen_ext": float(oca.mean()),
                    "qwen_diff": float(Sq),
                    "qwen_ci95": list(ciq),
                    "llama_self": float(obb.mean()),
                    "llama_ext": float(ocb.mean()),
                    "llama_diff": float(Sl),
                    "llama_ci95": list(cil),
                    "S": float(S),
                    "ci95": list(ci95),
                    "ci90": list(ci90),
                    "p": float(pv),
                }
                lines.append(
                    f"    {pname:4s} ({len(l):5d}): qwen {oaa.mean():.3f} vs {oca.mean():.3f} ({Sq:+.3f} [{ciq[0]:+.3f},{ciq[1]:+.3f}])"
                    f" | llama {obb.mean():.3f} vs {ocb.mean():.3f} ({Sl:+.3f} [{cil[0]:+.3f},{cil[1]:+.3f}])"
                    f" | S={S:+.4f} 95%[{ci95[0]:+.4f},{ci95[1]:+.4f}] p={pv:.3f}"
                )
            tbl[mname] = blk
        summary["targets"][tname] = tbl

    text = "\n".join(lines)
    (OUT / "score_mmlu.txt").write_text(text)
    (OUT / "score_mmlu.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return text


@app.local_entrypoint()
def run_all() -> None:
    print(build_items.remote())
    ex = [extract_model.spawn(m) for m in MODELS]
    for e in ex:
        print(e.get())
    print(build_s2_data.remote())
    pairs = [(b, lm, 2e-4) for b in MODELS for lm in MODELS] + [(EXT_MODEL, lm, 1e-4) for lm in MODELS]
    trains = [(b, lm, train_mmlu.spawn(b, lm, lr, 4.0)) for b, lm, lr in pairs]
    base_evals = [eval_mmlu.spawn(b, None, lm) for b in MODELS for lm in MODELS]
    lora_evals = [eval_mmlu.spawn(b, c.get(), lm) for b, lm, c in trains]
    for e in base_evals + lora_evals:
        print(e.get())
    print(score_mmlu.remote())
