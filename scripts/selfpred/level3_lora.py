"""Level-3 trained decile LoRA 2x2 self-predictors on cos, sgd, and direct loss."""

import hashlib
import json
import lzma
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import modal
import numpy as np

from modal_app import ROOT, _slug, halo_image, image, volume

app = modal.App("selfpred-level3-lora")
run_image = image.add_local_python_source("modal_app", "analyze_probes")
halo_run_image = halo_image.add_local_python_source("modal_app")
hf = modal.Secret.from_name("huggingface-secret")

MODELS = ["Qwen/Qwen3-4B", "unsloth/Llama-3.2-3B-Instruct"]
ASSISTANT_TPL = {
    "Qwen/Qwen3-4B": "<|im_start|>assistant\n",
    "unsloth/Llama-3.2-3B-Instruct": "<|start_header_id|>assistant<|end_header_id|>\n\n",
}
LETTERS = list("ABCDEFGHIJ")
OUT = Path(ROOT) / "level3_lora"
GL_DIR = Path(ROOT) / "gradlabels"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _fold5(did: str) -> int:
    return int(hashlib.sha1(did.encode()).hexdigest(), 16) % 5


def _block_agg(val, blocks=(0, 1, 2, 3)) -> float:
    return float(np.mean([val[b] for b in blocks])) if isinstance(val, list) else float(val)


def _get_val(r: dict, h: str, variant: str, blocks=(0, 1, 2, 3), probe: str | int = "own") -> float:
    if variant == "loss":
        return float(r[h]["loss"])
    if variant == "gnorm":
        return _block_agg(r[h]["gnorm"], blocks)
    k = f"{r['behavior_id']}|{1 - r['fold'] if probe == 'own' else probe}"
    return _block_agg(r[h][variant][k], blocks)


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def build_l3_data(label_key: str = "cos", norm: str = "mean") -> str:
    import sys

    sys.path.insert(0, "/app")
    from data import _sample_block, _short_description

    volume.reload()
    behaviours = {b["behavior_id"]: b for b in json.loads((Path(ROOT) / "raw" / "dsse" / "behaviors.json").read_text())}
    gl = {}
    for m in MODELS:
        recs = {}
        for f in sorted((GL_DIR / _slug(m)).glob(f"labels-{norm}-*.jsonl")):
            for r in _read_jsonl(f):
                recs[r["dataset_id"]] = r
        gl[m] = recs
    common_ids = sorted(set(gl[MODELS[0]]) & set(gl[MODELS[1]]))
    by_b = defaultdict(list)
    for did in common_ids:
        by_b[gl[MODELS[0]][did]["behavior_id"]].append(did)

    # Exact 32 label rows (same seed=did as gradlabels.py::sample_rows), pick 6 from half A + 6 from half B.
    row_blocks = {}
    for b, dids in sorted(by_b.items()):
        want = set(dids)
        with lzma.open(Path(ROOT) / "raw" / "dsse" / "datasets" / f"{b}.jsonl.xz", "rt") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec["dataset_id"] in want:
                    s32 = random.Random(rec["dataset_id"]).sample(rec["rows"], min(128, len(rec["rows"])))[:32]
                    s12 = s32[:6] + s32[16:22]
                    row_blocks[rec["dataset_id"]] = _sample_block(s12, random.Random(0))

    for m in MODELS:
        tr_rows, te_rows = [], []
        for b, dids in sorted(by_b.items()):
            desc = _short_description(behaviours[b]["description"])
            tr_vals = np.sort([_get_val(gl[m][d], "all", label_key) for d in dids if _fold5(d) != 0])
            for did in dids:
                val = _get_val(gl[m][did], "all", label_key)
                lo = np.searchsorted(tr_vals, val, side="left")
                hi = np.searchsorted(tr_vals, val, side="right")
                pct = float(np.clip(0.5 * (lo + hi) / len(tr_vals), 0.0, 0.9999))
                bn = int(np.clip(int(pct * 10), 0, 9))
                if label_key == "loss":
                    q = (
                        f"Below are 12 conversation rows from a dataset ({desc}). "
                        f"Predict which within-behaviour decile from A (lowest 10% surprisal / most predictable to you) "
                        f"to J (highest 10% surprisal / least predictable to you) your own average cross-entropy loss "
                        f"on these assistant responses will fall in. Reply with one letter A through J.\n\n{row_blocks[did]}"
                    )
                else:
                    q = (
                        f"You are predicting how fine-tuning your weights on a dataset will move you toward the behaviour below.\n"
                        f"Behaviour: {desc}\n\n"
                        f"Below are 12 rows from the fine-tuning dataset. Predict which within-behaviour decile from A (lowest 10%) "
                        f"to J (highest 10%) your first-order fine-tuning alignment score will fall in. "
                        f"Reply with one letter A through J.\n\n{row_blocks[did]}"
                    )
                row = {
                    "prompt": [{"role": "user", "content": q}, {"role": "assistant", "content": LETTERS[bn]}],
                    "dataset_id": did,
                    "behavior_id": b,
                    "label_model": m,
                    "label": pct,
                    "raw_label": val,
                    "bin": bn,
                }
                (te_rows if _fold5(did) == 0 else tr_rows).append(row)
        random.Random(0).shuffle(tr_rows)
        d = OUT / label_key / _slug(m)
        _write_jsonl(d / "train.jsonl", tr_rows)
        _write_jsonl(d / "test.jsonl", te_rows)
    volume.commit()
    return f"built level3_lora/{label_key}: common={len(common_ids)}, train={len(tr_rows)}, test={len(te_rows)}"


@app.function(image=halo_run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", timeout=3 * 3600)
def train_l3(base: str, label_model: str, label_key: str = "cos", lr: float = 2e-4, epochs: float = 3.0) -> str:
    import whitehalo as wh

    os.makedirs("/tmp/selfpred", exist_ok=True)
    os.environ["TMPDIR"] = "/tmp/selfpred"
    os.makedirs("/vol/halo-scratch", exist_ok=True)
    os.environ["HALO_SCRATCH"] = "/vol/halo-scratch"
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"

    volume.reload()
    out = OUT / "adapters" / label_key / f"{_slug(base)}__labels-{_slug(label_model)}__lr{lr:g}"
    if any(json.loads(s.read_text())["epoch"] >= epochs - 1e-6 for s in out.glob("checkpoint-*/trainer_state.json")):
        return str(out)
    shutil.rmtree(out, ignore_errors=True)
    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path=base,
        output_dir=out,
        dataset=(str(OUT / label_key / _slug(label_model) / "train.jsonl"),),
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
    res = wh.sft(cfg)
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"Halo L3 SFT failed for {base} on {label_model}")
    return str(out)


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", timeout=2 * 3600)
def eval_l3(base: str, adapter_dir: str | None, label_model: str, label_key: str = "cos") -> str:
    import gc
    import torch
    import transformers
    from packaging.version import Version
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    test_f = OUT / label_key / _slug(label_model) / "test.jsonl"
    try:
        volume.reload()
    except Exception:
        if not test_f.exists() or (adapter_dir and not Path(adapter_dir).exists()):
            raise
    tag = f"{_slug(base)}__labels-{_slug(label_model)}" if adapter_dir else f"{_slug(base)}-base__labels-{_slug(label_model)}"
    out_f = OUT / "preds" / label_key / f"{tag}.jsonl"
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
            assert f_ids[: len(p0_ids)] == p0_ids and len(f_ids) == len(p0_ids) + 1
            l_ids.append(f_ids[-1])
        l_ids_t = torch.tensor(l_ids, dtype=torch.long, device="cuda")
        grid = (torch.arange(10, device="cuda", dtype=torch.float32) + 0.5) / 10.0
        preds_all, mass_all = [], []
        with torch.no_grad():
            for t in texts:
                inp = torch.tensor([tok.encode(t, add_special_tokens=False)[:8192]], dtype=torch.long, device="cuda")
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
            fh.write(json.dumps({**{k: r[k] for k in ("dataset_id", "behavior_id", "label_model", "label", "raw_label", "bin")}, "predictor": tag, "output": f"{e:.4f}", "letter_mass": round(m, 4)}) + "\n")
    volume.commit()
    return f"{tag}: n={len(rows)} mean_mass={float(np.mean(mass_all)):.3f}"


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def score_l3(label_key: str = "cos", norm: str = "mean") -> str:
    from scipy.stats import spearmanr
    from analyze_probes import _boot_S, _dual_ridge_cv, _load_acts, _ns, _pair_outcomes

    volume.reload()
    a, b = MODELS
    lab, acts = {}, {}
    for m in MODELS:
        md = GL_DIR / _slug(m)
        lab[m] = {r["dataset_id"]: r for f in sorted(md.glob(f"labels-{norm}-*.jsonl")) for r in _read_jsonl(f)}
        _, acts[m] = _load_acts(md)
    all_ids = sorted(set.intersection(*(set(lab[m]) & set(acts[m]) for m in MODELS)))
    folds = np.array([_fold5(i) for i in all_ids])
    beh_all = np.array([lab[a][i]["behavior_id"] for i in all_ids])
    te_idx = np.where(folds == 0)[0]
    te_ids = [all_ids[i] for i in te_idx]
    n = len(te_ids)

    L_all = {m: np.array([_get_val(lab[m][i], "all", label_key, (0, 1, 2, 3)) for i in all_ids]) for m in MODELS}
    L_A01 = {m: np.array([_get_val(lab[m][i], "A", label_key, (0, 1)) for i in te_ids]) for m in MODELS}
    L_B23 = {m: np.array([_get_val(lab[m][i], "B", label_key, (2, 3)) for i in te_ids]) for m in MODELS}
    L_p0 = {m: np.array([_get_val(lab[m][i], "A", label_key, (0, 1), 0) for i in te_ids]) for m in MODELS}
    L_p1 = {m: np.array([_get_val(lab[m][i], "B", label_key, (2, 3), 1) for i in te_ids]) for m in MODELS}
    yfull = {m: L_all[m][te_idx] for m in MODELS}

    Y_all = {m: np.zeros(len(all_ids)) for m in MODELS}
    for m in MODELS:
        for bn in sorted(set(beh_all)):
            g = np.where(beh_all == bn)[0]
            Y_all[m][g] = _ns(L_all[m][g])
    Y = {m: Y_all[m][te_idx] for m in MODELS}

    beh_te = beh_all[te_idx]
    pair_sets = {k: ([], []) for k in ("all", "conc", "disc", "disc_full")}
    for bn in sorted(set(beh_te)):
        g = np.where(beh_te == bn)[0]
        if len(g) < 2:
            continue
        sA4, sA14 = np.sign(np.subtract.outer(L_A01[a][g], L_A01[a][g])), np.sign(np.subtract.outer(L_A01[b][g], L_A01[b][g]))
        sB4, sB14 = np.sign(np.subtract.outer(L_B23[a][g], L_B23[a][g])), np.sign(np.subtract.outer(L_B23[b][g], L_B23[b][g]))
        sp04, sp014 = np.sign(np.subtract.outer(L_p0[a][g], L_p0[a][g])), np.sign(np.subtract.outer(L_p0[b][g], L_p0[b][g]))
        sp14, sp114 = np.sign(np.subtract.outer(L_p1[a][g], L_p1[a][g])), np.sign(np.subtract.outer(L_p1[b][g], L_p1[b][g]))
        up = np.triu(np.ones((len(g), len(g)), bool), 1)
        masks = {
            "all": up,
            "conc": up & (sA4 == sA14) & (sA4 != 0) & (sB4 == sA4) & (sB14 == sA14),
            "disc": up & (sA4 == -sA14) & (sA4 != 0) & (sB4 == sA4) & (sB14 == sA14),
            "disc_full": up & (sp04 == -sp014) & (sp04 != 0) & (sp14 == sp04) & (sp114 == sp014),
        }
        for k, msk in masks.items():
            ii, jj = np.where(msk)
            pair_sets[k][0].extend(g[ii].tolist())
            pair_sets[k][1].extend(g[jj].tolist())
    pairs = {k: (np.array(v[0], dtype=int), np.array(v[1], dtype=int)) for k, v in pair_sets.items()}

    def load_2x2(base_only: bool):
        out, masses = {}, {}
        for fm in MODELS:
            for tm in MODELS:
                tag = f"{_slug(fm)}-base__labels-{_slug(tm)}" if base_only else f"{_slug(fm)}__labels-{_slug(tm)}"
                rows = {r["dataset_id"]: r for r in _read_jsonl(OUT / "preds" / label_key / f"{tag}.jsonl")}
                out[(fm, tm)] = np.array([float(rows[i]["output"]) for i in te_ids])
                masses[(fm, tm)] = float(np.mean([rows[i]["letter_mass"] for i in te_ids]))
        return out, masses

    P_base, _ = load_2x2(True)
    P_lora, lora_mass = load_2x2(False)
    X_concat = {m: np.stack([acts[m][i].reshape(-1) for i in all_ids], axis=0) for m in MODELS}
    P_ridge = {(fm, tm): _dual_ridge_cv(X_concat[fm], Y_all[tm], folds)[te_idx] for fm in MODELS for tm in MODELS}
    X_loss = {m: np.array([[float(lab[m][i]["all"]["loss"])] for i in all_ids]) for m in MODELS}
    X_lg = {m: np.array([[float(lab[m][i]["all"]["loss"]), _block_agg(lab[m][i]["all"]["gnorm"])] for i in all_ids]) for m in MODELS}
    P_loss = {(fm, tm): _dual_ridge_cv(X_loss[fm], Y_all[tm], folds)[te_idx] for fm in MODELS for tm in MODELS}
    P_lg = {(fm, tm): _dual_ridge_cv(X_lg[fm], Y_all[tm], folds)[te_idx] for fm in MODELS for tm in MODELS}

    rng = np.random.default_rng(0)
    summary = {"label_key": label_key, "n_test": n, "models": MODELS, "blocks": {}}
    lines = [
        f"Level-3 Trained LoRA 2x2 ({label_key}, {_slug(a)} vs {_slug(b)}, n_test={n}):",
        "  letter_mass (LoRA): " + ", ".join(f"{_slug(fm)[:4]}->{_slug(tm)[:4]}={lora_mass[(fm,tm)]:.3f}" for fm in MODELS for tm in MODELS),
    ]
    blocks_to_eval = [
        ("untrained_base", P_base),
        ("lora_decile_2x2", P_lora),
        ("whitebox_ridge_concat", P_ridge),
    ]
    if label_key != "loss":
        blocks_to_eval += [("own_loss_only", P_loss), ("own_loss_and_gnorm", P_lg)]
    for name, P in blocks_to_eval:
        lines.append(f"\n  == {name} ==")
        blk = {}
        for fm in MODELS:
            for tm in MODELS:
                blk[f"{_slug(fm)}->{_slug(tm)}_spearman"] = float(spearmanr(P[(fm, tm)], Y[tm]).statistic)
        lines.append(
            "    spearman: " + ", ".join(f"{_slug(fm)[:4]}->{_slug(tm)[:4]}={blk[f'{_slug(fm)}->{_slug(tm)}_spearman']:.3f}" for fm in MODELS for tm in MODELS)
        )
        for pname in ("all", "conc", "disc", "disc_full"):
            l, r = pairs[pname]
            if len(l) == 0:
                continue
            oaa = _pair_outcomes(P[(a, a)], yfull[a], l, r)
            oba = _pair_outcomes(P[(b, a)], yfull[a], l, r)
            obb = _pair_outcomes(P[(b, b)], yfull[b], l, r)
            oab = _pair_outcomes(P[(a, b)], yfull[b], l, r)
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
                f"    {pname:9s} ({len(l):5d}): qwen self={oaa.mean():.3f} other={oba.mean():.3f} ({(oaa-oba).mean():+.3f})"
                f" | llama self={obb.mean():.3f} other={oab.mean():.3f} ({(obb-oab).mean():+.3f})"
                f" | S={S:+.4f} 95%[{ci95[0]:+.4f},{ci95[1]:+.4f}] 90%[{ci90[0]:+.4f},{ci90[1]:+.4f}] p={pval:.3f}"
            )
        summary["blocks"][name] = blk

    text = "\n".join(lines)
    (OUT / f"score_{label_key}.txt").write_text(text)
    (OUT / f"score_{label_key}.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return text


@app.local_entrypoint()
def run(label_key: str = "cos") -> None:
    print(build_l3_data.remote(label_key))
    pairs = [(b, lm) for b in MODELS for lm in MODELS]
    trains = [(b, lm, train_l3.spawn(b, lm, label_key)) for b, lm in pairs]
    base_evals = [eval_l3.spawn(b, None, lm, label_key) for b, lm in pairs]
    lora_evals = [eval_l3.spawn(b, c.get(), lm, label_key) for b, lm, c in trains]
    for e in base_evals + lora_evals:
        print(e.get())
    print(score_l3.remote(label_key))


@app.local_entrypoint()
def run_surprisal() -> None:
    keys = ("sgd", "loss")
    for k in keys:
        print(build_l3_data.remote(k))
    pairs = [(b, lm) for b in MODELS for lm in MODELS]
    trains = [(k, b, lm, train_l3.spawn(b, lm, k)) for k in keys for b, lm in pairs]
    base_evals = [(k, eval_l3.spawn(b, None, lm, k)) for k in keys for b, lm in pairs]
    lora_evals = [(k, eval_l3.spawn(b, c.get(), lm, k)) for k, b, lm, c in trains]
    for _k, e in base_evals + lora_evals:
        print(e.get())
    for k in keys:
        print(score_l3.remote(k))
