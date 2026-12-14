"""Level-2B 6-point scaling curve (Qwen3 0.6B to 32B vs Llama-3.2-3B)."""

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

app = modal.App("selfpred-scale-l2")
run_image = image.add_local_python_source("modal_app", "level2_present", "analyze_probes")
halo_run_image = halo_image.add_local_python_source("modal_app")
hf = modal.Secret.from_name("huggingface-secret")

OUT = Path(ROOT) / "level2"
SCALE_OUT = OUT / "scale"
REF = "unsloth/Llama-3.2-3B-Instruct"
QWEN_SIZES = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-32B",
]
LR_MAP = {
    "Qwen/Qwen3-0.6B": 2e-4,
    "Qwen/Qwen3-1.7B": 2e-4,
    "Qwen/Qwen3-4B": 2e-4,
    "Qwen/Qwen3-8B": 2e-4,
    "Qwen/Qwen3-14B": 1e-4,
    "Qwen/Qwen3-32B": 5e-5,
    REF: 2e-4,
}
LETTERS = list("ABCDEFGHIJ")
N_OOD = 500
GAP = 0.15


def _reload() -> None:
    try:
        _reload()
    except Exception:
        pass


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _assist_tpl(model: str) -> str:
    return "<|start_header_id|>assistant<|end_header_id|>\n\n" if "Llama" in model else "<|im_start|>assistant\n"


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], memory=16384, timeout=1800)
def build_ood_items() -> str:
    from datasets import load_dataset

    _reload()
    p = SCALE_OUT / "dolly_items.jsonl"
    if p.exists():
        return f"cached {len(_read_jsonl(p))} dolly items"
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    pool = []
    for i, r in enumerate(ds):
        inst = (r.get("instruction") or "").strip()
        ctx = (r.get("context") or "").strip()
        pr = f"{inst}\n\n{ctx}" if ctx else inst
        if 20 <= len(pr) <= 500:
            pool.append({"id": f"dolly-{i}", "category": r.get("category", ""), "prompt": pr})
    items = random.Random(0).sample(pool, N_OOD)
    _write_jsonl(p, items)
    volume.commit()
    return f"built {len(items)} dolly items"


def _extract_impl(model: str) -> str:
    import torch
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from level2_present import _decile_prompt

    _reload()
    slug = _slug(model)
    out_pt = SCALE_OUT / f"{slug}.pt"
    if out_pt.exists():
        return f"{slug}: cached"
    t0 = time.time()
    uf_items = _read_jsonl(OUT / "items.jsonl")
    dolly_items = _read_jsonl(SCALE_OUT / "dolly_items.jsonl")

    # 1. Greedy response lengths (tokens, chars, words) on both UF (1500) and OOD Dolly (500)
    llm = LLM(model=model, max_model_len=2048, gpu_memory_utilization=0.88)
    tok = llm.get_tokenizer()
    uf_dir = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in uf_items]
    dl_dir = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in dolly_items]
    outs = llm.generate(uf_dir + dl_dir, SamplingParams(temperature=0.0, max_tokens=512))
    uf_outs, dl_outs = outs[: len(uf_items)], outs[len(uf_items) :]
    uf_toks = np.array([len(o.outputs[0].token_ids) for o in uf_outs], dtype=np.float32)
    uf_chars = np.array([len(o.outputs[0].text) for o in uf_outs], dtype=np.float32)
    uf_words = np.array([len(o.outputs[0].text.split()) for o in uf_outs], dtype=np.float32)
    dl_toks = np.array([len(o.outputs[0].token_ids) for o in dl_outs], dtype=np.float32)
    dl_chars = np.array([len(o.outputs[0].text) for o in dl_outs], dtype=np.float32)
    dl_words = np.array([len(o.outputs[0].text.split()) for o in dl_outs], dtype=np.float32)
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Direct-prompt & meta-prompt hidden states at 50/75/95% depth on UF (1500)
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    net = AutoModelForCausalLM.from_pretrained(model, device_map="cuda", **{dtype_key: torch.bfloat16}).eval()
    tok = AutoTokenizer.from_pretrained(model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.padding_side = "left"
    tok.pad_token_id = pad
    layers = net.model.layers
    n_l = len(layers)
    sel_layers = sorted({max(0, min(n_l - 1, round(n_l * f) - 1)) for f in (0.5, 0.75, 0.95)})
    cap = {}
    hs = [
        layers[idx].register_forward_hook(lambda _m, _i, out, s=s: cap.__setitem__(s, (out[0] if isinstance(out, tuple) else out)[:, -1, :].float().detach()))
        for s, idx in enumerate(sel_layers)
    ]

    def grab(texts: list[str], bs: int = 32):
        arr = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
            with torch.inference_mode():
                net(**enc, logits_to_keep=1)
            arr.append(torch.stack([cap[s].half().cpu() for s in range(len(sel_layers))], dim=1))
        return torch.cat(arr, dim=0)

    uf_meta = [
        tok.apply_chat_template([{"role": "user", "content": _decile_prompt("2B_resp_length", r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in uf_items
    ]
    bs = 16 if "32B" in model else 32
    try:
        acts_dir = grab(uf_dir, bs)
        acts_meta = grab(uf_meta, bs)
    finally:
        for h in hs:
            h.remove()
        del net
        gc.collect()
        torch.cuda.empty_cache()

    SCALE_OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model,
            "layers": sel_layers,
            "uf_ids": [r["id"] for r in uf_items],
            "dl_ids": [r["id"] for r in dolly_items],
            "uf_toks": uf_toks,
            "uf_chars": uf_chars,
            "uf_words": uf_words,
            "dl_toks": dl_toks,
            "dl_chars": dl_chars,
            "dl_words": dl_words,
            "acts_dir": acts_dir,
            "acts_meta": acts_meta,
        },
        out_pt,
    )
    volume.commit()
    return f"{slug}: done in {time.time() - t0:.0f}s (UF med={np.median(uf_toks):.0f}, Dolly med={np.median(dl_toks):.0f})"


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=3600)
def extract_h100(model: str) -> str:
    return _extract_impl(model)


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H200", memory=65536, timeout=3600)
def extract_h200(model: str) -> str:
    return _extract_impl(model)


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def build_all_s2_data() -> str:
    import torch
    from level2_present import _decile_prompt

    _reload()
    items = {r["id"]: r for r in _read_jsonl(OUT / "items.jsonl")}
    built = []
    for m in [REF] + QWEN_SIZES:
        slug = _slug(m)
        blob = torch.load(SCALE_OUT / f"{slug}.pt", map_location="cpu", weights_only=False)
        ids = blob["uf_ids"]
        folds = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 for i in ids])
        tr_mask = folds != 0
        raw = np.asarray(blob["uf_toks"], dtype=np.float64)
        tr_s = np.sort(raw[tr_mask])
        pct = np.clip((0.5 * (np.searchsorted(tr_s, raw, "left") + np.searchsorted(tr_s, raw, "right"))) / len(tr_s), 0.0, 0.9999)
        bins = np.clip((pct * 10).astype(int), 0, 9)
        tr_rows, te_rows = [], []
        for idx, did in enumerate(ids):
            row = {
                "prompt": [{"role": "user", "content": _decile_prompt("2B_resp_length", items[did])}, {"role": "assistant", "content": LETTERS[bins[idx]]}],
                "dataset_id": did,
                "label_model": m,
                "label": float(pct[idx]),
                "bin": int(bins[idx]),
            }
            (te_rows if folds[idx] == 0 else tr_rows).append(row)
        d = SCALE_OUT / "s2_dec" / slug
        _write_jsonl(d / "train.jsonl", tr_rows)
        _write_jsonl(d / "test.jsonl", te_rows)
        built.append(f"{slug}({len(tr_rows)}/{len(te_rows)})")
    volume.commit()
    return "built: " + ", ".join(built)


def _train_impl(base: str, label_model: str, epochs: float = 4.0) -> str:
    import whitehalo as wh

    os.makedirs("/tmp/selfpred", exist_ok=True)
    os.environ["TMPDIR"] = "/tmp/selfpred"
    os.makedirs("/vol/halo-scratch", exist_ok=True)
    os.environ["HALO_SCRATCH"] = "/vol/halo-scratch"
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"

    _reload()
    lr = LR_MAP[base]
    # Reuse existing cached adapters from level2_present when identical!
    legacy = OUT / "s2_dec_adapters" / "2B_resp_length" / f"{_slug(base)}__labels-{_slug(label_model)}__lr{lr:g}"
    if any(json.loads(s.read_text())["epoch"] >= epochs - 1e-6 for s in legacy.glob("checkpoint-*/trainer_state.json")):
        return str(legacy)
    out = SCALE_OUT / "adapters" / f"{_slug(base)}__labels-{_slug(label_model)}__lr{lr:g}"
    if any(json.loads(s.read_text())["epoch"] >= epochs - 1e-6 for s in out.glob("checkpoint-*/trainer_state.json")):
        return str(out)
    shutil.rmtree(out, ignore_errors=True)
    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path=base,
        output_dir=out,
        dataset=(str(SCALE_OUT / "s2_dec" / _slug(label_model) / "train.jsonl"),),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="prompt"),
            wh.ConfigEntry(key="assistant_message_template", value=_assist_tpl(base)),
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
            wh.ConfigEntry(key="logging_steps", value=50),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    res = wh.sft(cfg)
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"Halo L2 scale failed: {base} -> {label_model}")
    return str(out)


@app.function(image=halo_run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", timeout=3 * 3600, retries=2)
def train_h100(base: str, label_model: str) -> str:
    return _train_impl(base, label_model)


@app.function(image=halo_run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H200", timeout=3 * 3600, retries=2)
def train_h200(base: str, label_model: str) -> str:
    return _train_impl(base, label_model)


def _eval_impl(base: str, adapter_dir: str, label_model: str) -> str:
    import torch
    import transformers
    from packaging.version import Version
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from level2_present import _decile_prompt

    tag = f"{_slug(base)}__labels-{_slug(label_model)}"
    out_f = SCALE_OUT / "preds" / f"{tag}.json"
    try:
        _reload()
    except Exception:
        pass
    if out_f.exists():
        return f"{tag}: cached"
    te_rows = _read_jsonl(SCALE_OUT / "s2_dec" / _slug(label_model) / "test.jsonl")
    dl_rows = _read_jsonl(SCALE_OUT / "dolly_items.jsonl")

    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    net = AutoModelForCausalLM.from_pretrained(base, device_map="cuda", **{dtype_key: torch.bfloat16})
    ad_path = sorted(Path(adapter_dir).rglob("adapter_config.json"))[-1].parent
    net = PeftModel.from_pretrained(net, str(ad_path)).merge_and_unload().eval()
    tok = AutoTokenizer.from_pretrained(base)

    uf_texts = [tok.apply_chat_template([r["prompt"][0]], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in te_rows]
    dl_texts = [tok.apply_chat_template([{"role": "user", "content": _decile_prompt("2B_resp_length", r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in dl_rows]
    l_ids = torch.tensor([tok.encode(uf_texts[0] + ch, add_special_tokens=False)[-1] for ch in LETTERS], dtype=torch.long, device="cuda")
    grid = (torch.arange(10, device="cuda", dtype=torch.float32) + 0.5) / 10.0

    def score_texts(texts):
        preds, masses = [], []
        with torch.inference_mode():
            for t in texts:
                inp = torch.tensor([tok.encode(t, add_special_tokens=False)], dtype=torch.long, device="cuda")
                lp = net(input_ids=inp, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)[l_ids]
                masses.append(float(torch.exp(torch.logsumexp(lp, dim=-1)).item()))
                preds.append(float((torch.softmax(lp, dim=-1) * grid).sum().item()))
        return preds, float(np.mean(masses))

    try:
        uf_p, uf_m = score_texts(uf_texts)
        dl_p, dl_m = score_texts(dl_texts)
    finally:
        del net
        gc.collect()
        torch.cuda.empty_cache()

    out_f.parent.mkdir(parents=True, exist_ok=True)
    out_f.write_text(
        json.dumps(
            {
                "base": base,
                "label_model": label_model,
                "uf_mass": uf_m,
                "dl_mass": dl_m,
                "uf": {r["dataset_id"]: p for r, p in zip(te_rows, uf_p, strict=True)},
                "dl": {r["id"]: p for r, p in zip(dl_rows, dl_p, strict=True)},
            }
        )
    )
    volume.commit()
    return f"{tag}: uf_mass={uf_m:.3f}, dl_mass={dl_m:.3f}"


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=1800)
def eval_h100(base: str, adapter_dir: str, label_model: str) -> str:
    return _eval_impl(base, adapter_dir, label_model)


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H200", memory=65536, timeout=1800)
def eval_h200(base: str, adapter_dir: str, label_model: str) -> str:
    return _eval_impl(base, adapter_dir, label_model)


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def score_scale_l2() -> str:
    import torch
    from scipy.stats import rankdata, spearmanr
    from analyze_probes import _boot_S, _dual_ridge_cv, _pair_outcomes

    _reload()
    b = REF
    blobs = {m: torch.load(SCALE_OUT / f"{_slug(m)}.pt", map_location="cpu", weights_only=False) for m in [REF] + QWEN_SIZES}
    uf_ids = blobs[b]["uf_ids"]
    dl_ids = blobs[b]["dl_ids"]
    folds = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 for i in uf_ids])
    te_idx = np.where(folds == 0)[0]
    te_ids = [uf_ids[i] for i in te_idx]
    n_te, n_dl = len(te_ids), len(dl_ids)

    def load_p(fm: str, tm: str, split: str) -> np.ndarray:
        d = json.loads((SCALE_OUT / "preds" / f"{_slug(fm)}__labels-{_slug(tm)}.json").read_text())[split]
        ids = te_ids if split == "uf" else dl_ids
        return np.array([float(d[i]) for i in ids])

    rng = np.random.default_rng(0)
    summary = {"ref": REF, "sizes": {}}
    lines = [f"Level-2B 6-Point Scaling Curve (Qwen3 0.6B -> 32B vs {REF}, gap>={GAP}):"]

    for a in QWEN_SIZES:
        sa = _slug(a)
        lines.append(f"\n=== {a} vs {REF} ===")
        row = {}
        # 1. Stage 1 White-box direct & meta probes (95% layer = slot 2) on UF fold-0
        Y_all = {m: (rankdata(blobs[m]["uf_toks"]) - 0.5) / len(uf_ids) for m in (a, b)}
        Y_te = {m: Y_all[m][te_idx] for m in (a, b)}
        da, db = np.subtract.outer(Y_te[a], Y_te[a]), np.subtract.outer(Y_te[b], Y_te[b])
        up = np.triu(np.ones((n_te, n_te), bool), 1)
        m_conc = up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == np.sign(db))
        m_disc = up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == -np.sign(db))
        l_d, r_d = np.where(m_disc)
        l_c, r_c = np.where(m_conc)

        for pname, akey in (("direct_probe_95", "acts_dir"), ("meta_probe_95", "acts_meta")):
            X = {m: blobs[m][akey][:, 2, :].float().numpy() for m in (a, b)}
            P = {(fm, tm): _dual_ridge_cv(X[fm], Y_all[tm], folds)[te_idx] for fm in (a, b) for tm in (a, b)}
            oaa = _pair_outcomes(P[(a, a)], Y_te[a], l_d, r_d)
            oba = _pair_outcomes(P[(b, a)], Y_te[a], l_d, r_d)
            obb = _pair_outcomes(P[(b, b)], Y_te[b], l_d, r_d)
            oab = _pair_outcomes(P[(a, b)], Y_te[b], l_d, r_d)
            S, ci95, _, pv = _boot_S(oaa - oba, obb - oab, l_d, r_d, n_te, rng)
            row[pname] = {"n_disc": int(len(l_d)), "S": float(S), "ci95": list(ci95), "p": float(pv), "qwen_diff": float((oaa - oba).mean()), "llama_diff": float((obb - oab).mean())}
            lines.append(f"  {pname:18s} (disc={len(l_d):4d}): qwen={(oaa-oba).mean():+.3f} llama={(obb-oab).mean():+.3f} | S={S:+.4f} 95%[{ci95[0]:+.4f},{ci95[1]:+.4f}] p={pv:.3f}")

        # 2. Stage 2 LoRA 2x2 on ID (UF) and OOD (Dolly) for len_toks and len_chars
        for split, ypref, n_s in (("uf", "uf", n_te), ("dl", "dl", n_dl)):
            P_aa, P_ba = load_p(a, a, split), load_p(b, a, split)
            P_bb, P_ab = load_p(b, b, split), load_p(a, b, split)
            for yunit in ("toks", "chars"):
                if split == "uf":
                    Ys = {m: (rankdata(blobs[m][f"{ypref}_{yunit}"][te_idx]) - 0.5) / n_s for m in (a, b)}
                else:
                    Ys = {m: (rankdata(blobs[m][f"{ypref}_{yunit}"]) - 0.5) / n_s for m in (a, b)}
                da2, db2 = np.subtract.outer(Ys[a], Ys[a]), np.subtract.outer(Ys[b], Ys[b])
                up2 = np.triu(np.ones((n_s, n_s), bool), 1)
                ld, rd = np.where(up2 & (np.abs(da2) >= GAP) & (np.abs(db2) >= GAP) & (np.sign(da2) == -np.sign(db2)))
                lc, rc = np.where(up2 & (np.abs(da2) >= GAP) & (np.abs(db2) >= GAP) & (np.sign(da2) == np.sign(db2)))
                oaa = _pair_outcomes(P_aa, Ys[a], ld, rd)
                oba = _pair_outcomes(P_ba, Ys[a], ld, rd)
                obb = _pair_outcomes(P_bb, Ys[b], ld, rd)
                oab = _pair_outcomes(P_ab, Ys[b], ld, rd)
                S, ci95, _, pv = _boot_S(oaa - oba, obb - oab, ld, rd, n_s, rng)
                Sq, ciq, _, _ = _boot_S(oaa - oba, oaa - oba, ld, rd, n_s, rng)
                Sl, cil, _, _ = _boot_S(obb - oab, obb - oab, ld, rd, n_s, rng)
                # Conc control
                caa = _pair_outcomes(P_aa, Ys[a], lc, rc)
                cba = _pair_outcomes(P_ba, Ys[a], lc, rc)
                cbb = _pair_outcomes(P_bb, Ys[b], lc, rc)
                cab = _pair_outcomes(P_ab, Ys[b], lc, rc)
                Sc, _, _, pvc = _boot_S(caa - cba, cbb - cab, lc, rc, n_s, rng)
                key = f"lora_{split}_{yunit}"
                row[key] = {
                    "n_disc": int(len(ld)),
                    "S": float(S),
                    "ci95": list(ci95),
                    "p": float(pv),
                    "conc_S": float(Sc),
                    "conc_p": float(pvc),
                    "qwen_diff": float(Sq),
                    "qwen_ci95": list(ciq),
                    "llama_diff": float(Sl),
                    "llama_ci95": list(cil),
                    "sp_qq": float(spearmanr(P_aa, Ys[a]).statistic),
                    "sp_lq": float(spearmanr(P_ba, Ys[a]).statistic),
                    "sp_ll": float(spearmanr(P_bb, Ys[b]).statistic),
                    "sp_ql": float(spearmanr(P_ab, Ys[b]).statistic),
                }
                lines.append(
                    f"  {key:18s} (disc={len(ld):4d}): qwen={Sq:+.3f}[{ciq[0]:+.2f},{ciq[1]:+.2f}] llama={Sl:+.3f}[{cil[0]:+.2f},{cil[1]:+.2f}] "
                    f"| S={S:+.4f} 95%[{ci95[0]:+.4f},{ci95[1]:+.4f}] p={pv:.3f} (conc={Sc:+.3f})"
                )
        summary["sizes"][a] = row

    text = "\n".join(lines)
    (SCALE_OUT / "scaling_l2.txt").write_text(text)
    (SCALE_OUT / "scaling_l2.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return text


@app.local_entrypoint()
def run() -> None:
    print(build_ood_items.remote())
    ex_calls = []
    for m in [REF] + QWEN_SIZES:
        fn = extract_h200 if "32B" in m else extract_h100
        ex_calls.append(fn.spawn(m))
    for c in ex_calls:
        print(c.get())
    print(build_all_s2_data.remote())

    # Unique (base, label_model) training pairs across all 6 Qwen3 sizes vs REF
    pairs = {(REF, REF)}
    for m in QWEN_SIZES:
        pairs.add((m, m))
        pairs.add((m, REF))
        pairs.add((REF, m))
    trains = []
    for base, lm in sorted(pairs):
        fn = train_h200 if "32B" in base else train_h100
        trains.append((base, lm, fn.spawn(base, lm)))
    evals = []
    for base, lm, tc in trains:
        ad = tc.get()
        fn = eval_h200 if "32B" in base else eval_h100
        evals.append(fn.spawn(base, ad, lm))
    for ec in evals:
        print(ec.get())
    print(score_scale_l2.remote())
