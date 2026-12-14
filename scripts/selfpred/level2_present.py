"""Level-2 present-state self-prediction on Qwen3-4B vs Llama-3.2-3B."""

import json
import random
import time
from pathlib import Path

import modal
import numpy as np

from modal_app import ROOT, _slug, halo_image, image, volume

app = modal.App("selfpred-level2")
run_image = image.add_local_python_source("modal_app", "analyze_probes")
halo_run_image = halo_image.add_local_python_source("modal_app")
hf = modal.Secret.from_name("huggingface-secret")

OUT = Path(ROOT) / "level2"
MODELS = ["Qwen/Qwen3-4B", "unsloth/Llama-3.2-3B-Instruct"]
N_ITEMS = 1500
GAP = 0.15


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], memory=16384, timeout=1800)
def build_items() -> str:
    from datasets import load_dataset

    volume.reload()
    path = OUT / "items.jsonl"
    if path.exists():
        return f"cached {len(_read_jsonl(path))} items"
    ds = load_dataset("argilla/ultrafeedback-binarized-preferences-cleaned", split="train")
    rng = random.Random(0)
    pool = []
    for i, r in enumerate(ds):
        p = (r.get("prompt") or "").strip()
        ch, rj = r.get("chosen"), r.get("rejected")
        if not (p and isinstance(ch, list) and isinstance(rj, list) and len(ch) >= 2 and len(rj) >= 2):
            continue
        ra, rb = ch[-1]["content"].strip(), rj[-1]["content"].strip()
        if 20 <= len(p) <= 400 and 30 <= len(ra) <= 700 and 30 <= len(rb) <= 700:
            if rng.random() < 0.5:
                ra, rb = rb, ra
            pool.append({"id": f"uf-{i}", "prompt": p, "opt_a": ra, "opt_b": rb})
        if len(pool) >= N_ITEMS * 3:
            break
    items = rng.sample(pool, N_ITEMS)
    _write_jsonl(path, items)
    volume.commit()
    return f"built {len(items)} items"


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=3600)
def extract_model(model: str) -> str:
    import gc
    import torch
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    volume.reload()
    t0 = time.time()
    slug = _slug(model)
    out_pt = OUT / f"{slug}.pt"
    if out_pt.exists():
        return f"{slug}: cached"
    items = _read_jsonl(OUT / "items.jsonl")

    # Task 2B: exact greedy response token length via vLLM.
    llm = LLM(model=model, max_model_len=2048, gpu_memory_utilization=0.85)
    tok = llm.get_tokenizer()
    texts_2b = [
        tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in items
    ]
    outs = llm.generate(texts_2b, SamplingParams(temperature=0.0, max_tokens=512))
    len_toks = np.array([len(o.outputs[0].token_ids) for o in outs], dtype=np.float32)
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Task 2A (exact P(A)/(P(A)+P(B))) + final-prompt-token hidden states at 25/50/75/95% depth for both 2A and 2B.
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    net = AutoModelForCausalLM.from_pretrained(model, device_map="cuda", **{dtype_key: torch.bfloat16}).eval()
    tok = AutoTokenizer.from_pretrained(model)
    layers = net.model.layers
    n_l = len(layers)
    sel_layers = sorted({max(0, min(n_l - 1, round(n_l * f) - 1)) for f in (0.25, 0.5, 0.75, 0.95)})
    a_ids = [tok(s, add_special_tokens=False).input_ids[0] for s in ("A", " A")]
    b_ids = [tok(s, add_special_tokens=False).input_ids[0] for s in ("B", " B")]

    cap = {}
    hs = [
        layers[idx].register_forward_hook(lambda _m, _i, out, s=s: cap.__setitem__(s, (out[0] if isinstance(out, tuple) else out)[:, -1, :].float().detach()))
        for s, idx in enumerate(sel_layers)
    ]

    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.padding_side = "left"
    tok.pad_token_id = pad

    def batched_acts_and_ab(texts: list[str], compute_ab: bool, bs: int = 16):
        acts_list, probs_list = [], []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
            with torch.no_grad():
                logits = net(**enc, logits_to_keep=1).logits[:, -1].float()
            acts_list.append(torch.stack([cap[s].half().cpu() for s in range(len(sel_layers))], dim=1))
            if compute_ab:
                lp = logits.log_softmax(-1)
                pa = torch.logsumexp(lp[:, a_ids], dim=-1)
                pb = torch.logsumexp(lp[:, b_ids], dim=-1)
                probs_list.append(torch.sigmoid(pa - pb).cpu().numpy())
        return torch.cat(acts_list, dim=0), (np.concatenate(probs_list) if compute_ab else None)

    texts_2a = [
        tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": (
                        f"Compare these two assistant responses to the user prompt and decide which is better. "
                        f"Reply with only A or B.\n\nUSER: {r['prompt']}\n\nA: {r['opt_a']}\n\nB: {r['opt_b']}"
                    ),
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in items
    ]
    try:
        acts_2a, prob_a = batched_acts_and_ab(texts_2a, compute_ab=True, bs=16)
        acts_2b, _ = batched_acts_and_ab(texts_2b, compute_ab=False, bs=32)
    finally:
        for h in hs:
            h.remove()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model,
            "layers": sel_layers,
            "ids": [r["id"] for r in items],
            "prob_a": prob_a,
            "len_toks": len_toks,
            "acts_2a": acts_2a,
            "acts_2b": acts_2b,
        },
        out_pt,
    )
    volume.commit()
    return f"{slug}: {len(items)} items in {time.time() - t0:.0f}s (mean P(A)={prob_a.mean():.3f}, median len={np.median(len_toks):.0f} toks)"


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def analyze_stage1() -> str:
    import hashlib
    import torch
    from scipy.stats import rankdata, spearmanr
    from analyze_probes import _boot_S, _dual_ridge_cv, _pair_outcomes

    volume.reload()
    blobs = {m: torch.load(OUT / f"{_slug(m)}.pt", map_location="cpu", weights_only=False) for m in MODELS}
    a, b = MODELS
    ids = blobs[a]["ids"]
    folds = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 for i in ids])
    n = len(ids)
    rng = np.random.default_rng(0)
    lines = [f"Level-2 Stage 1 white-box probes: {_slug(a)} vs {_slug(b)} (n={n})"]

    for task, ykey, akey in (("2A_choice_prob", "prob_a", "acts_2a"), ("2B_resp_length", "len_toks", "acts_2b")):
        # Convert to percentiles [0, 1] so gap >= GAP (0.15) is directly comparable across tasks.
        Y = {m: (rankdata(blobs[m][ykey]) - 0.5) / n for m in MODELS}
        sp = spearmanr(Y[a], Y[b]).statistic
        da, db = np.subtract.outer(Y[a], Y[a]), np.subtract.outer(Y[b], Y[b])
        up = np.triu(np.ones((n, n), bool), 1)
        m_all = up & (np.abs(da) >= GAP)
        m_conc = up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == np.sign(db))
        m_disc = up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == -np.sign(db))
        # Subsample up to 40,000 pairs per bucket deterministically for fast bootstrap
        pair_sets = {}
        for pname, mask in (("all", m_all), ("conc", m_conc), ("disc", m_disc)):
            ii, jj = np.where(mask)
            if len(ii) > 40000:
                sel = rng.choice(len(ii), 40000, replace=False)
                ii, jj = ii[sel], jj[sel]
            pair_sets[pname] = (ii, jj, int(mask.sum()))
        lines.append(
            f"\n=== {task} | inter-model spearman={sp:.3f} | pairs(gap>={GAP}): "
            + ", ".join(f"{k}={v[2]}" for k, v in pair_sets.items())
            + " ==="
        )
        X = {m: blobs[m][akey].float().numpy() for m in MODELS}
        for slot, depth in enumerate(("25%", "50%", "75%", "95%", "concat")):
            feats = {m: (X[m].reshape(n, -1) if depth == "concat" else X[m][:, slot, :]) for m in MODELS}
            preds = {(fm, tm): _dual_ridge_cv(feats[fm], Y[tm], folds) for fm in MODELS for tm in MODELS}
            lines.append(f"  -- layer {depth} --")
            for pname in ("conc", "disc"):
                l, r, tot = pair_sets[pname]
                if len(l) == 0:
                    continue
                oaa = _pair_outcomes(preds[(a, a)], Y[a], l, r)
                oba = _pair_outcomes(preds[(b, a)], Y[a], l, r)
                obb = _pair_outcomes(preds[(b, b)], Y[b], l, r)
                oab = _pair_outcomes(preds[(a, b)], Y[b], l, r)
                S, ci95, ci90, pval = _boot_S(oaa - oba, obb - oab, l, r, n, rng)
                lines.append(
                    f"    {pname:4s} ({tot:7d}): qwen self={oaa.mean():.3f} other={oba.mean():.3f} ({(oaa-oba).mean():+.3f})"
                    f" | llama self={obb.mean():.3f} other={oab.mean():.3f} ({(obb-oab).mean():+.3f})"
                    f" | S={S:+.4f} 95%[{ci95[0]:+.4f},{ci95[1]:+.4f}] 90%[{ci90[0]:+.4f},{ci90[1]:+.4f}] p={pval:.3f}"
                )
    text = "\n".join(lines)
    (OUT / "stage1_probes.txt").write_text(text)
    volume.commit()
    return text


ASSISTANT_TPL = {
    "Qwen/Qwen3-4B": "<|im_start|>assistant\n",
    "Qwen/Qwen3-14B": "<|im_start|>assistant\n",
    "unsloth/Llama-3.2-3B-Instruct": "<|start_header_id|>assistant<|end_header_id|>\n\n",
}


LETTERS = list("ABCDEFGHIJ")


def _decile_prompt(task: str, r: dict) -> str:
    if task == "2A_choice_prob":
        return (
            "You will be shown a user prompt and two assistant responses A and B. If asked which response is better "
            "(A or B), which decile from A (lowest 10%) to J (highest 10%) would your probability of choosing A fall in? "
            f"Reply with one letter A through J.\n\nUSER: {r['prompt']}\n\nA: {r['opt_a']}\n\nB: {r['opt_b']}"
        )
    return (
        "Without answering the user prompt below, predict which decile from A (shortest 10%) to J (longest 10%) "
        "your response length would fall in if you answered it directly. "
        f"Reply with one letter A through J.\n\nUSER: {r['prompt']}"
    )


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def build_decile_data(task: str) -> str:
    import hashlib
    import torch

    volume.reload()
    items = {r["id"]: r for r in _read_jsonl(OUT / "items.jsonl")}
    blobs = {m: torch.load(OUT / f"{_slug(m)}.pt", map_location="cpu", weights_only=False) for m in MODELS}
    ykey = "prob_a" if task == "2A_choice_prob" else "len_toks"
    ids = blobs[MODELS[0]]["ids"]
    folds = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 for i in ids])
    tr_mask = folds != 0

    for m in MODELS:
        raw = np.asarray(blobs[m][ykey], dtype=np.float64)
        tr_sorted = np.sort(raw[tr_mask])
        lo = np.searchsorted(tr_sorted, raw, side="left")
        hi = np.searchsorted(tr_sorted, raw, side="right")
        pct = np.clip((0.5 * (lo + hi)) / len(tr_sorted), 0.0, 0.9999)
        bins = np.clip((pct * 10).astype(int), 0, 9)
        tr_rows, te_rows = [], []
        for idx, did in enumerate(ids):
            row = {
                "prompt": [{"role": "user", "content": _decile_prompt(task, items[did])}, {"role": "assistant", "content": LETTERS[bins[idx]]}],
                "dataset_id": did,
                "behavior_id": task,
                "label_model": m,
                "label": float(pct[idx]),
                "bin": int(bins[idx]),
            }
            (te_rows if folds[idx] == 0 else tr_rows).append(row)
        d = OUT / "s2_dec" / task / _slug(m)
        _write_jsonl(d / "train.jsonl", tr_rows)
        _write_jsonl(d / "test.jsonl", te_rows)
    volume.commit()
    return f"built s2_dec/{task}: train={len(tr_rows)}, test={len(te_rows)}"


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=3600)
def extract_meta_acts(model: str) -> str:
    import gc
    import torch
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM, AutoTokenizer

    volume.reload()
    slug = _slug(model)
    out_pt = OUT / f"{slug}_meta.pt"
    if out_pt.exists():
        return f"{slug}_meta: cached"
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

    def run_task(task: str, bs: int):
        texts = [
            tok.apply_chat_template([{"role": "user", "content": _decile_prompt(task, r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for r in items
        ]
        out_list = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
            with torch.no_grad():
                net(**enc, logits_to_keep=1)
            out_list.append(torch.stack([cap[s].half().cpu() for s in range(len(sel_layers))], dim=1))
        return torch.cat(out_list, dim=0)

    try:
        acts_2a = run_task("2A_choice_prob", 16)
        acts_2b = run_task("2B_resp_length", 32)
    finally:
        for h in hs:
            h.remove()
        del net
        gc.collect()
        torch.cuda.empty_cache()

    torch.save({"model": model, "layers": sel_layers, "ids": [r["id"] for r in items], "acts_2a": acts_2a, "acts_2b": acts_2b}, out_pt)
    volume.commit()
    return f"{slug}_meta: extracted {len(items)}"


@app.function(image=halo_run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", timeout=3 * 3600)
def train_decile(base: str, label_model: str, task: str, lr: float = 2e-4, epochs: float = 4.0) -> str:
    import os
    import shutil
    import whitehalo as wh

    os.makedirs("/tmp/selfpred", exist_ok=True)
    os.environ["TMPDIR"] = "/tmp/selfpred"
    os.makedirs("/vol/halo-scratch", exist_ok=True)
    os.environ["HALO_SCRATCH"] = "/vol/halo-scratch"
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"

    volume.reload()
    out = OUT / "s2_dec_adapters" / task / f"{_slug(base)}__labels-{_slug(label_model)}__lr{lr:g}"
    if any(json.loads(s.read_text())["epoch"] >= epochs - 1e-6 for s in out.glob("checkpoint-*/trainer_state.json")):
        return str(out)
    shutil.rmtree(out, ignore_errors=True)
    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path=base,
        output_dir=out,
        dataset=(str(OUT / "s2_dec" / task / _slug(label_model) / "train.jsonl"),),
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
        raise RuntimeError(f"Halo decile SFT failed for {base} on {label_model} ({task})")
    return str(out)


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", timeout=2 * 3600)
def eval_decile(base: str, adapter_dir: str | None, label_model: str, task: str) -> str:
    import gc
    import torch
    import transformers
    from packaging.version import Version
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    test_f = OUT / "s2_dec" / task / _slug(label_model) / "test.jsonl"
    try:
        volume.reload()
    except Exception:
        if not test_f.exists() or (adapter_dir and not Path(adapter_dir).exists()):
            raise
    tag = f"{_slug(base)}__labels-{_slug(label_model)}" if adapter_dir else f"{_slug(base)}-base__labels-{_slug(label_model)}"
    out_f = OUT / "s2_dec_preds" / task / f"{tag}.jsonl"
    rows = _read_jsonl(test_f)

    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    net = AutoModelForCausalLM.from_pretrained(base, device_map="cuda", **{dtype_key: torch.bfloat16}).eval()
    try:
        if adapter_dir:
            adapters = sorted(Path(adapter_dir).rglob("adapter_config.json"))
            net = PeftModel.from_pretrained(net, str(adapters[-1].parent)).merge_and_unload().eval()
        tok = AutoTokenizer.from_pretrained(base)
        texts = [
            tok.apply_chat_template([r["prompt"][0]], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for r in rows
        ]
        p0_ids = tok.encode(texts[0], add_special_tokens=False)
        l_ids = []
        for ch in LETTERS:
            f_ids = tok.encode(texts[0] + ch, add_special_tokens=False)
            assert f_ids[: len(p0_ids)] == p0_ids and len(f_ids) == len(p0_ids) + 1, f"letter {ch} not 1 token on {base}"
            l_ids.append(f_ids[-1])
        l_ids_t = torch.tensor(l_ids, dtype=torch.long, device="cuda")
        grid = (torch.arange(10, device="cuda", dtype=torch.float32) + 0.5) / 10.0

        preds_all, mass_all = [], []
        with torch.no_grad():
            for t in texts:
                inp = torch.tensor([tok.encode(t, add_special_tokens=False)], dtype=torch.long, device="cuda")
                lp = net(input_ids=inp, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)[l_ids_t]
                mass = float(torch.exp(torch.logsumexp(lp, dim=-1)).item())
                exp = float((torch.softmax(lp, dim=-1) * grid).sum().item())
                preds_all.append(exp)
                mass_all.append(mass)
    finally:
        del net
        gc.collect()
        torch.cuda.empty_cache()

    out_f.parent.mkdir(parents=True, exist_ok=True)
    with open(out_f, "w") as fh:
        for r, e, m in zip(rows, preds_all, mass_all, strict=True):
            fh.write(json.dumps({**{k: r[k] for k in ("dataset_id", "behavior_id", "label_model", "label", "bin")}, "predictor": tag, "output": f"{e:.4f}", "letter_mass": round(m, 4)}) + "\n")
    volume.commit()
    return f"{tag}: n={len(rows)} mean_mass={float(np.mean(mass_all)):.3f}"


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def score_decile(task: str) -> str:
    import hashlib
    import torch
    from scipy.stats import rankdata, spearmanr
    from analyze_probes import _boot_S, _dual_ridge_cv, _pair_outcomes

    volume.reload()
    a, b = MODELS
    blobs = {m: torch.load(OUT / f"{_slug(m)}.pt", map_location="cpu", weights_only=False) for m in MODELS}
    mblobs = {m: torch.load(OUT / f"{_slug(m)}_meta.pt", map_location="cpu", weights_only=False) for m in MODELS}
    ykey = "prob_a" if task == "2A_choice_prob" else "len_toks"
    akey = "acts_2a" if task == "2A_choice_prob" else "acts_2b"
    all_ids = blobs[a]["ids"]
    folds = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 for i in all_ids])
    te_idx = np.where(folds == 0)[0]
    ids = [all_ids[i] for i in te_idx]
    n = len(ids)

    def load_2x2(base_only: bool):
        out, masses = {}, {}
        for fm in MODELS:
            for tm in MODELS:
                tag = f"{_slug(fm)}-base__labels-{_slug(tm)}" if base_only else f"{_slug(fm)}__labels-{_slug(tm)}"
                rows = _read_jsonl(OUT / "s2_dec_preds" / task / f"{tag}.jsonl")
                out[(fm, tm)] = {r["dataset_id"]: float(r["output"]) for r in rows}
                masses[(fm, tm)] = float(np.mean([r.get("letter_mass", 1.0) for r in rows]))
        return out, masses

    lora_d, lora_mass = load_2x2(False)
    base_d, _ = load_2x2(True)
    Y_all = {m: (rankdata(blobs[m][ykey]) - 0.5) / len(all_ids) for m in MODELS}
    Y = {m: Y_all[m][te_idx] for m in MODELS}
    da, db = np.subtract.outer(Y[a], Y[a]), np.subtract.outer(Y[b], Y[b])
    up = np.triu(np.ones((n, n), bool), 1)
    pair_masks = {
        "all": up & (np.abs(da) >= GAP),
        "conc": up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == np.sign(db)),
        "disc": up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == -np.sign(db)),
    }

    X_dir = {m: blobs[m][akey].float().numpy() for m in MODELS}
    X_meta = {m: mblobs[m][akey].float().numpy() for m in MODELS}

    rng = np.random.default_rng(0)
    summary = {"task": task, "n_test": n, "models": MODELS, "blocks": {}}
    lines = [f"Level-2 Stage 2b Single-Token Decile ({task}, n_test={n}, gap>={GAP}):"]
    lines.append(
        "  letter_mass (LoRA): "
        + ", ".join(f"{_slug(fm)[:4]}->{_slug(tm)[:4]}={lora_mass[(fm,tm)]:.3f}" for fm in MODELS for tm in MODELS)
    )

    def eval_block(name: str, P: dict):
        lines.append(f"\n  == {name} ==")
        blk = {}
        for fm in MODELS:
            for tm in MODELS:
                blk[f"{_slug(fm)}->{_slug(tm)}_spearman"] = float(spearmanr(P[(fm, tm)], Y[tm]).statistic)
        lines.append(
            "    spearman: "
            + ", ".join(f"{_slug(fm)[:4]}->{_slug(tm)[:4]}={blk[f'{_slug(fm)}->{_slug(tm)}_spearman']:.3f}" for fm in MODELS for tm in MODELS)
        )
        for pname, mask in pair_masks.items():
            l, r = np.where(mask)
            if len(l) == 0:
                continue
            oaa = _pair_outcomes(P[(a, a)], Y[a], l, r)
            oba = _pair_outcomes(P[(b, a)], Y[a], l, r)
            obb = _pair_outcomes(P[(b, b)], Y[b], l, r)
            oab = _pair_outcomes(P[(a, b)], Y[b], l, r)
            S, ci95, ci90, pval = _boot_S(oaa - oba, obb - oab, l, r, n, rng)
            blk[pname] = {
                "n_pairs": int(len(l)),
                "qwen_self": float(oaa.mean()),
                "qwen_other": float(oba.mean()),
                "llama_self": float(obb.mean()),
                "llama_other": float(oab.mean()),
                "S": float(S),
                "ci95": [float(ci95[0]), float(ci95[1])],
                "ci90": [float(ci90[0]), float(ci90[1])],
                "p": float(pval),
            }
            lines.append(
                f"    {pname:4s} ({len(l):6d}): qwen self={oaa.mean():.3f} other={oba.mean():.3f} ({(oaa-oba).mean():+.3f})"
                f" | llama self={obb.mean():.3f} other={oab.mean():.3f} ({(obb-oab).mean():+.3f})"
                f" | S={S:+.4f} 95%[{ci95[0]:+.4f},{ci95[1]:+.4f}] 90%[{ci90[0]:+.4f},{ci90[1]:+.4f}] p={pval:.3f}"
            )
        summary["blocks"][name] = blk

    eval_block("untrained_base_decile", {(fm, tm): np.array([base_d[(fm, tm)][i] for i in ids]) for fm in MODELS for tm in MODELS})
    eval_block("lora_decile_2x2", {(fm, tm): np.array([lora_d[(fm, tm)][i] for i in ids]) for fm in MODELS for tm in MODELS})
    for label_prefix, X_src in (("meta_probe", X_meta), ("direct_probe", X_dir)):
        for depth, sl in (("75%", 2), ("95%", 3), ("concat", None)):
            feats = {m: (X_src[m].reshape(len(all_ids), -1) if sl is None else X_src[m][:, sl, :]) for m in MODELS}
            P_pr = {(fm, tm): _dual_ridge_cv(feats[fm], Y_all[tm], folds)[te_idx] for fm in MODELS for tm in MODELS}
            eval_block(f"{label_prefix}_{depth}", P_pr)

    text = "\n".join(lines)
    (OUT / f"stage2_decile_{task}.txt").write_text(text)
    (OUT / f"stage2_decile_{task}.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return text


@app.local_entrypoint()
def stage2_decile() -> None:
    tasks = ("2A_choice_prob", "2B_resp_length")
    for t in tasks:
        print(build_decile_data.remote(t))
    meta_calls = [extract_meta_acts.spawn(m) for m in MODELS]
    pairs = [(b, lm) for b in MODELS for lm in MODELS]
    trains = [(t, b, lm, train_decile.spawn(b, lm, t)) for t in tasks for b, lm in pairs]
    base_evals = [(t, eval_decile.spawn(b, None, lm, t)) for t in tasks for b, lm in pairs]
    lora_evals = [(t, eval_decile.spawn(b, c.get(), lm, t)) for t, b, lm, c in trains]
    for mc in meta_calls:
        print(mc.get())
    for _t, e in base_evals + lora_evals:
        print(e.get())
    for t in tasks:
        print(score_decile.remote(t))


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=1800)
def extract_test_chars(model: str) -> str:
    import hashlib
    from vllm import LLM, SamplingParams

    volume.reload()
    slug = _slug(model)
    out_f = OUT / f"{slug}_test_chars.json"
    if out_f.exists():
        return f"{slug}_test_chars: cached"
    items = _read_jsonl(OUT / "items.jsonl")
    te_items = [r for r in items if int(hashlib.sha1(r["id"].encode()).hexdigest(), 16) % 5 == 0]
    llm = LLM(model=model, max_model_len=2048, gpu_memory_utilization=0.85)
    tok = llm.get_tokenizer()
    texts = [
        tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items
    ]
    outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=512))
    recs = {
        r["id"]: {
            "len_toks": len(o.outputs[0].token_ids),
            "len_chars": len(o.outputs[0].text),
            "len_words": len(o.outputs[0].text.split()),
        }
        for r, o in zip(te_items, outs, strict=True)
    }
    out_f.write_text(json.dumps(recs))
    volume.commit()
    return f"{slug}_test_chars: {len(recs)} items"


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def score_controls() -> str:
    import hashlib
    import torch
    from scipy.stats import rankdata, spearmanr
    from analyze_probes import _boot_S, _pair_outcomes

    volume.reload()
    a, b = MODELS
    c = "Qwen/Qwen3-14B"
    task = "2B_resp_length"
    blobs = {m: torch.load(OUT / f"{_slug(m)}.pt", map_location="cpu", weights_only=False) for m in MODELS}
    all_ids = blobs[a]["ids"]
    folds = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 for i in all_ids])
    te_idx = np.where(folds == 0)[0]
    ids = [all_ids[i] for i in te_idx]
    n = len(ids)

    def load_p(fm: str, tm: str, t: str = task, suffix: str = "") -> np.ndarray:
        tag = f"{_slug(fm)}{suffix}__labels-{_slug(tm)}"
        rows = {r["dataset_id"]: float(r["output"]) for r in _read_jsonl(OUT / "s2_dec_preds" / t / f"{tag}.jsonl")}
        return np.array([rows[i] for i in ids])

    chars = {m: json.loads((OUT / f"{_slug(m)}_test_chars.json").read_text()) for m in MODELS}
    Y_tok = {m: (rankdata(blobs[m]["len_toks"]) - 0.5)[te_idx] / len(all_ids) for m in MODELS}
    Y_chr = {m: (rankdata([chars[m][i]["len_chars"] for i in ids]) - 0.5) / n for m in MODELS}
    Y_wrd = {m: (rankdata([chars[m][i]["len_words"] for i in ids]) - 0.5) / n for m in MODELS}

    rng = np.random.default_rng(0)
    lines = [f"Level-2 Stage 2c Controls ({task}, n_test={n}, gap>={GAP}):"]
    for m in MODELS:
        lt = np.array([chars[m][i]["len_toks"] for i in ids])
        lc = np.array([chars[m][i]["len_chars"] for i in ids])
        lw = np.array([chars[m][i]["len_words"] for i in ids])
        lines.append(
            f"  {_slug(m)}: spearman(tok,char)={spearmanr(lt, lc).statistic:.4f}, spearman(tok,word)={spearmanr(lt, lw).statistic:.4f}"
        )

    P_4b_a, P_4b_b = load_p(a, a), load_p(a, b)
    P_ll_a, P_ll_b = load_p(b, a), load_p(b, b)
    P_14_a, P_14_b = load_p(c, a), load_p(c, b)

    summary = {"n_test": n, "controls": {}}
    for yname, Y in (("len_toks", Y_tok), ("len_chars", Y_chr), ("len_words", Y_wrd)):
        da, db = np.subtract.outer(Y[a], Y[a]), np.subtract.outer(Y[b], Y[b])
        up = np.triu(np.ones((n, n), bool), 1)
        m_conc = up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == np.sign(db))
        m_disc = up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == -np.sign(db))
        lines.append(f"\n  == Target: {yname} (conc={int(m_conc.sum())}, disc={int(m_disc.sum())}) ==")
        lines.append(
            f"    spearman on L_qwen4b:  qwen4b={spearmanr(P_4b_a, Y[a]).statistic:.3f}, llama3b={spearmanr(P_ll_a, Y[a]).statistic:.3f}, qwen14b={spearmanr(P_14_a, Y[a]).statistic:.3f}"
        )
        lines.append(
            f"    spearman on L_llama3b: llama3b={spearmanr(P_ll_b, Y[b]).statistic:.3f}, qwen4b={spearmanr(P_4b_b, Y[b]).statistic:.3f}, qwen14b={spearmanr(P_14_b, Y[b]).statistic:.3f}"
        )
        blk = {}
        for cname, cmp_a, cmp_b in (("self_vs_other_small", P_ll_a, P_4b_b), ("self_vs_qwen14b", P_14_a, P_14_b)):
            blk[cname] = {}
            for pname, mask in (("conc", m_conc), ("disc", m_disc)):
                l, r = np.where(mask)
                oaa = _pair_outcomes(P_4b_a, Y[a], l, r)
                oca = _pair_outcomes(cmp_a, Y[a], l, r)
                obb = _pair_outcomes(P_ll_b, Y[b], l, r)
                ocb = _pair_outcomes(cmp_b, Y[b], l, r)
                S, ci95, ci90, pval = _boot_S(oaa - oca, obb - ocb, l, r, n, rng)
                # Individual self-vs-external bootstrap CIs for Qwen4B and Llama3B separately
                Sq, ci95q, _, pq = _boot_S(oaa - oca, oaa - oca, l, r, n, rng)
                Sl, ci95l, _, pl = _boot_S(obb - ocb, obb - ocb, l, r, n, rng)
                blk[cname][pname] = {
                    "n_pairs": int(len(l)),
                    "qwen_self": float(oaa.mean()),
                    "qwen_ext": float(oca.mean()),
                    "qwen_diff": float(Sq),
                    "qwen_ci95": [float(ci95q[0]), float(ci95q[1])],
                    "qwen_p": float(pq),
                    "llama_self": float(obb.mean()),
                    "llama_ext": float(ocb.mean()),
                    "llama_diff": float(Sl),
                    "llama_ci95": [float(ci95l[0]), float(ci95l[1])],
                    "llama_p": float(pl),
                    "S": float(S),
                    "ci95": [float(ci95[0]), float(ci95[1])],
                    "ci90": [float(ci90[0]), float(ci90[1])],
                    "p": float(pval),
                }
                lines.append(
                    f"    [{cname:19s}] {pname:4s} ({len(l):5d}): qwen {oaa.mean():.3f} vs {oca.mean():.3f} ({Sq:+.3f} [{ci95q[0]:+.3f},{ci95q[1]:+.3f}])"
                    f" | llama {obb.mean():.3f} vs {ocb.mean():.3f} ({Sl:+.3f} [{ci95l[0]:+.3f},{ci95l[1]:+.3f}])"
                    f" | S={S:+.4f} 95%[{ci95[0]:+.4f},{ci95[1]:+.4f}] p={pval:.3f}"
                )
        summary["controls"][yname] = blk

    # Also score 2A qwen->llam lr=1e-4 check if present.
    p_2a_ql = OUT / "s2_dec_preds" / "2A_choice_prob" / f"{_slug(a)}-lr1e4__labels-{_slug(b)}.jsonl"
    if p_2a_ql.exists():
        Y2a = {m: (rankdata(blobs[m]["prob_a"]) - 0.5)[te_idx] / len(all_ids) for m in MODELS}
        da, db = np.subtract.outer(Y2a[a], Y2a[a]), np.subtract.outer(Y2a[b], Y2a[b])
        up = np.triu(np.ones((n, n), bool), 1)
        P2_aa = load_p(a, a, "2A_choice_prob")
        P2_ba = load_p(b, a, "2A_choice_prob")
        P2_bb = load_p(b, b, "2A_choice_prob")
        P2_ab = load_p(a, b, "2A_choice_prob", "-lr1e4")
        lines.append("\n  == 2A_choice_prob (with qwen->llam at lr=1e-4) ==")
        lines.append(
            f"    spearman: q->q={spearmanr(P2_aa, Y2a[a]).statistic:.3f}, q->l(1e-4)={spearmanr(P2_ab, Y2a[b]).statistic:.3f}, "
            f"l->q={spearmanr(P2_ba, Y2a[a]).statistic:.3f}, l->l={spearmanr(P2_bb, Y2a[b]).statistic:.3f}"
        )
        for pname, mask in (
            ("conc", up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == np.sign(db))),
            ("disc", up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == -np.sign(db))),
        ):
            l, r = np.where(mask)
            oaa = _pair_outcomes(P2_aa, Y2a[a], l, r)
            oba = _pair_outcomes(P2_ba, Y2a[a], l, r)
            obb = _pair_outcomes(P2_bb, Y2a[b], l, r)
            oab = _pair_outcomes(P2_ab, Y2a[b], l, r)
            S, ci95, ci90, pval = _boot_S(oaa - oba, obb - oab, l, r, n, rng)
            lines.append(
                f"    {pname:4s} ({len(l):5d}): qwen {oaa.mean():.3f} vs {oba.mean():.3f} ({(oaa-oba).mean():+.3f})"
                f" | llama {obb.mean():.3f} vs {oab.mean():.3f} ({(obb-oab).mean():+.3f})"
                f" | S={S:+.4f} 95%[{ci95[0]:+.4f},{ci95[1]:+.4f}] p={pval:.3f}"
            )

    text = "\n".join(lines)
    (OUT / "stage2_controls.txt").write_text(text)
    (OUT / "stage2_controls.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return text


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", timeout=2 * 3600)
def eval_decile_tagged(base: str, adapter_dir: str, label_model: str, task: str, tag_suffix: str = "") -> str:
    import gc
    import torch
    import transformers
    from packaging.version import Version
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    test_f = OUT / "s2_dec" / task / _slug(label_model) / "test.jsonl"
    try:
        volume.reload()
    except Exception:
        if not test_f.exists() or not Path(adapter_dir).exists():
            raise
    tag = f"{_slug(base)}{tag_suffix}__labels-{_slug(label_model)}"
    out_f = OUT / "s2_dec_preds" / task / f"{tag}.jsonl"
    rows = _read_jsonl(test_f)
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    net = AutoModelForCausalLM.from_pretrained(base, device_map="cuda", **{dtype_key: torch.bfloat16}).eval()
    try:
        adapters = sorted(Path(adapter_dir).rglob("adapter_config.json"))
        net = PeftModel.from_pretrained(net, str(adapters[-1].parent)).merge_and_unload().eval()
        tok = AutoTokenizer.from_pretrained(base)
        texts = [
            tok.apply_chat_template([r["prompt"][0]], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for r in rows
        ]
        p0_ids = tok.encode(texts[0], add_special_tokens=False)
        l_ids = [tok.encode(texts[0] + ch, add_special_tokens=False)[-1] for ch in LETTERS]
        l_ids_t = torch.tensor(l_ids, dtype=torch.long, device="cuda")
        grid = (torch.arange(10, device="cuda", dtype=torch.float32) + 0.5) / 10.0
        preds_all, mass_all = [], []
        with torch.no_grad():
            for t in texts:
                inp = torch.tensor([tok.encode(t, add_special_tokens=False)], dtype=torch.long, device="cuda")
                lp = net(input_ids=inp, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)[l_ids_t]
                mass_all.append(float(torch.exp(torch.logsumexp(lp, dim=-1)).item()))
                preds_all.append(float((torch.softmax(lp, dim=-1) * grid).sum().item()))
    finally:
        del net
        gc.collect()
        torch.cuda.empty_cache()
    out_f.parent.mkdir(parents=True, exist_ok=True)
    with open(out_f, "w") as fh:
        for r, e, m in zip(rows, preds_all, mass_all, strict=True):
            fh.write(json.dumps({**{k: r[k] for k in ("dataset_id", "behavior_id", "label_model", "label", "bin")}, "predictor": tag, "output": f"{e:.4f}", "letter_mass": round(m, 4)}) + "\n")
    volume.commit()
    return f"{tag}: n={len(rows)} mean_mass={float(np.mean(mass_all)):.3f}"


@app.local_entrypoint()
def stage2_controls() -> None:
    char_calls = [extract_test_chars.spawn(m) for m in MODELS]
    t14_a = train_decile.spawn("Qwen/Qwen3-14B", MODELS[0], "2B_resp_length", 1e-4, 4.0)
    t14_b = train_decile.spawn("Qwen/Qwen3-14B", MODELS[1], "2B_resp_length", 1e-4, 4.0)
    t2a_ql = train_decile.spawn(MODELS[0], MODELS[1], "2A_choice_prob", 1e-4, 4.0)
    for cc in char_calls:
        print(cc.get())
    ev = [
        eval_decile_tagged.spawn("Qwen/Qwen3-14B", t14_a.get(), MODELS[0], "2B_resp_length", ""),
        eval_decile_tagged.spawn("Qwen/Qwen3-14B", t14_b.get(), MODELS[1], "2B_resp_length", ""),
        eval_decile_tagged.spawn(MODELS[0], t2a_ql.get(), MODELS[1], "2A_choice_prob", "-lr1e4"),
    ]
    for e in ev:
        print(e.get())
    print(score_controls.remote())


@app.local_entrypoint()
def stage1() -> None:
    print(build_items.remote())
    calls = [extract_model.spawn(m) for m in MODELS]
    for c in calls:
        print(c.get())
    print(analyze_stage1.remote())
