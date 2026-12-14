"""Causal Level-2B tests: 75%-layer steering, dose-response, prompt/gaslight controls, and siblings."""

import gc
import hashlib
import json
import time
from pathlib import Path

import modal
import numpy as np

from modal_app import ROOT, _slug, image, volume

app = modal.App("selfpred-level2-causal")
run_image = image.add_local_python_source("modal_app", "level2_present")
hf = modal.Secret.from_name("huggingface-secret")

OUT = Path(ROOT) / "level2"
MODELS = ["Qwen/Qwen3-4B", "unsloth/Llama-3.2-3B-Instruct"]
LETTERS = list("ABCDEFGHIJ")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _fit_ridge_dir(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu_x = X.mean(0, keepdims=True)
    Xc = X - mu_x
    yc = y - y.mean()
    # Dual ridge closed form w = Xc^T (Xc Xc^T + lam I)^-1 yc
    K = Xc @ Xc.T
    scale = max(float(np.trace(K)) / len(K), 1e-8)
    K /= scale
    eigvals, U = np.linalg.eigh(K)
    eigvals = np.maximum(eigvals, 0.0)
    Uty = U.T @ yc
    best_lam, best_mse = 1.0, np.inf
    for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0):
        w = eigvals / (eigvals + lam)
        yhat = U @ (w * Uty)
        h_diag = np.clip((U * U) @ w, 0.0, 1.0 - 1e-6)
        mse = float(np.mean(((yc - yhat) / (1.0 - h_diag)) ** 2))
        if mse < best_mse:
            best_mse, best_lam = mse, lam
    alpha = U @ (Uty / (eigvals + best_lam))
    w_vec = (Xc.T @ alpha) / scale
    return (w_vec / (np.linalg.norm(w_vec) + 1e-12)).astype(np.float32)


def _boot_mean_ci(x: np.ndarray, rng, draws: int = 2000) -> tuple[float, tuple[float, float], float]:
    obs = float(x.mean())
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    means = x[idx].mean(axis=1)
    ci = (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))
    return obs, ci, float(np.mean(means <= 0))


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=3600)
def causal_steer(model: str) -> dict:
    import torch
    import transformers
    from packaging.version import Version
    from peft import PeftModel
    from scipy.stats import rankdata
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from level2_present import _decile_prompt

    try:
        volume.reload()
    except Exception:
        pass
    t0 = time.time()
    other = [m for m in MODELS if m != model][0]
    slug, oslug = _slug(model), _slug(other)
    out_f = OUT / f"causal_dose_{slug}.json"
    if out_f.exists():
        return json.loads(out_f.read_text())
    items = _read_jsonl(OUT / "items.jsonl")
    blob_s = torch.load(OUT / f"{slug}.pt", map_location="cpu", weights_only=False)
    blob_o = torch.load(OUT / f"{oslug}.pt", map_location="cpu", weights_only=False)
    ids = blob_s["ids"]
    folds = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 for i in ids])
    tr, te = folds != 0, folds == 0

    # Slot 2 = 75% depth layer. Fit v_self and v_other on train folds only (zero test leakage).
    slot = 2
    layer_idx = int(blob_s["layers"][slot])
    X_tr = blob_s["acts_2b"][tr, slot, :].float().numpy()
    h_norm = float(np.median(np.linalg.norm(X_tr, axis=1)))
    y_s = (rankdata(blob_s["len_toks"][tr]) - 0.5) / tr.sum()
    y_o = (rankdata(blob_o["len_toks"][tr]) - 0.5) / tr.sum()
    v_self = _fit_ridge_dir(X_tr, y_s)
    v_other = _fit_ridge_dir(X_tr, y_o)
    cos_so = float(np.dot(v_self, v_other))
    v_spec = v_self - cos_so * v_other
    v_spec = (v_spec / (np.linalg.norm(v_spec) + 1e-12)).astype(np.float32)

    rng_v = np.random.default_rng(42)
    rands = []
    for _ in range(3):
        rv = rng_v.standard_normal(X_tr.shape[1]).astype(np.float32)
        rv /= np.linalg.norm(rv) + 1e-12
        rands.append(rv)

    dirs = {"v_self": v_self, "v_spec": v_spec, "v_other": v_other, "v_rand0": rands[0], "v_rand1": rands[1], "v_rand2": rands[2]}

    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    base_net = AutoModelForCausalLM.from_pretrained(model, device_map="cuda", **{dtype_key: torch.bfloat16}).eval()
    tok = AutoTokenizer.from_pretrained(model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.padding_side = "left"
    tok.pad_token_id = pad

    te_items = [items[i] for i in np.where(te)[0]]
    # Part 1: Direct generation manipulation check on first 64 test prompts.
    gen_prompts = [
        tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items[:64]
    ]
    alphas_gen = (-0.25, 0.0, +0.25)
    gen_res = {}
    layer_mod = base_net.model.layers[layer_idx]

    def run_gen(vec_np: np.ndarray, alpha: float) -> list[int]:
        vec_t = torch.tensor(vec_np, device="cuda", dtype=torch.bfloat16) * (alpha * h_norm)
        def hook(_m, _i, out):
            if alpha == 0.0:
                return out
            if isinstance(out, tuple):
                return (out[0] + vec_t,) + out[1:]
            return out + vec_t
        h = layer_mod.register_forward_hook(hook)
        lens = []
        try:
            with torch.inference_mode():
                for i in range(0, len(gen_prompts), 16):
                    enc = tok(gen_prompts[i : i + 16], return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
                    in_len = enc["input_ids"].shape[1]
                    out_ids = base_net.generate(**enc, max_new_tokens=320, do_sample=False, pad_token_id=pad)
                    for row in out_ids[:, in_len:]:
                        # Count tokens up to first EOS/pad
                        eos_pos = (row == tok.eos_token_id).nonzero(as_tuple=True)[0]
                        lens.append(int(eos_pos[0].item()) if len(eos_pos) > 0 else int(len(row)))
        finally:
            h.remove()
        return lens

    base_lens = np.array(run_gen(v_self, 0.0), dtype=float)
    gen_res["base_mean_len"] = float(base_lens.mean())
    gen_res["base_median_len"] = float(np.median(base_lens))
    rng_b = np.random.default_rng(0)
    for dname in ("v_self", "v_spec", "v_other", "v_rand0"):
        l_neg = np.array(run_gen(dirs[dname], -0.25), dtype=float)
        l_pos = np.array(run_gen(dirs[dname], +0.25), dtype=float)
        diff = l_pos - l_neg
        mu, ci, pv = _boot_mean_ci(diff, rng_b)
        gen_res[dname] = {
            "neg_mean": float(l_neg.mean()),
            "pos_mean": float(l_pos.mean()),
            "delta": mu,
            "ci95": list(ci),
            "p": pv,
        }

    # Part 2: Steer FROZEN trained decile LoRA self-predictor vs cross-predictor on all 312 test meta-prompts.
    meta_texts = [
        tok.apply_chat_template([{"role": "user", "content": _decile_prompt("2B_resp_length", r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items
    ]
    l_ids = torch.tensor([tok.encode(meta_texts[0] + ch, add_special_tokens=False)[-1] for ch in LETTERS], dtype=torch.long, device="cuda")
    grid = (torch.arange(10, device="cuda", dtype=torch.float32) + 0.5) / 10.0

    def score_adapter(bnet, ad_label: str) -> tuple[dict, object]:
        ad_dir = OUT / "s2_dec_adapters" / "2B_resp_length" / f"{slug}__labels-{_slug(ad_label)}__lr0.0002"
        ad_path = sorted(ad_dir.rglob("adapter_config.json"))[-1].parent
        net = PeftModel.from_pretrained(bnet, str(ad_path)).eval()
        lmod = net.base_model.model.model.layers[layer_idx]
        res = {}
        try:
            for scope in ("last_tok", "all_toks"):
                res[scope] = {}
                # Unsteered baseline
                def eval_vec(vec_np: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
                    vec_t = torch.tensor(vec_np, device="cuda", dtype=torch.bfloat16) * (alpha * h_norm)
                    def hook(_m, _i, out):
                        if alpha == 0.0:
                            return out
                        t = out[0] if isinstance(out, tuple) else out
                        t = t.clone()
                        if scope == "last_tok":
                            t[:, -1, :] = t[:, -1, :] + vec_t
                        else:
                            t = t + vec_t
                        return (t,) + out[1:] if isinstance(out, tuple) else t
                    h = lmod.register_forward_hook(hook)
                    preds, masses = [], []
                    try:
                        with torch.inference_mode():
                            for i in range(0, len(meta_texts), 32):
                                enc = tok(meta_texts[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
                                lp = net(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)[:, l_ids]
                                masses.extend(torch.exp(torch.logsumexp(lp, dim=-1)).cpu().tolist())
                                preds.extend((torch.softmax(lp, dim=-1) * grid).sum(dim=-1).cpu().tolist())
                    finally:
                        h.remove()
                    return np.array(preds), float(np.mean(masses))

                for dname, vec in dirs.items():
                    p_neg, m_neg = eval_vec(vec, -0.25)
                    p_pos, m_pos = eval_vec(vec, +0.25)
                    diff = p_pos - p_neg
                    mu, ci, pv = _boot_mean_ci(diff, rng_b)
                    res[scope][dname] = {"delta": mu, "ci95": list(ci), "p": pv, "mass_neg": m_neg, "mass_pos": m_pos, "diffs": diff.tolist()}
        finally:
            unloaded = net.unload()
            del net
            gc.collect()
            torch.cuda.empty_cache()
        return res, unloaded

    self_res, base_net = score_adapter(base_net, model)
    cross_res, base_net = score_adapter(base_net, other)

    # Paired bootstrap of (self_delta - cross_delta) for each direction and scope.
    contrast = {}
    for scope in ("last_tok", "all_toks"):
        contrast[scope] = {}
        for dname in dirs:
            d_s = np.array(self_res[scope][dname].pop("diffs"))
            d_c = np.array(cross_res[scope][dname].pop("diffs"))
            mu, ci, pv = _boot_mean_ci(d_s - d_c, rng_b)
            contrast[scope][dname] = {"self_minus_cross": mu, "ci95": list(ci), "p": pv}

    del base_net
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "model": model,
        "other": other,
        "layer_idx": layer_idx,
        "h_norm": h_norm,
        "cos_vself_vother": cos_so,
        "seconds": round(time.time() - t0, 1),
        "direct_gen": gen_res,
        "meta_self_adapter": self_res,
        "meta_cross_adapter": cross_res,
        "meta_self_minus_cross": contrast,
    }
    (OUT / f"causal_steer_{slug}.json").write_text(json.dumps(out, indent=2))
    volume.commit()
    return out


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=3600)
def causal_siblings() -> dict:
    import torch
    import transformers
    from datasets import Dataset
    from packaging.version import Version
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    from level2_present import _decile_prompt

    volume.reload()
    t0 = time.time()
    model = MODELS[0]
    other = MODELS[1]
    slug, oslug = _slug(model), _slug(other)
    items = _read_jsonl(OUT / "items.jsonl")
    tr_items = [r for r in items if int(hashlib.sha1(r["id"].encode()).hexdigest(), 16) % 5 != 0]
    te_items = [r for r in items if int(hashlib.sha1(r["id"].encode()).hexdigest(), 16) % 5 == 0]

    # Build terse (200 shortest UF responses) and verbose (200 longest UF responses) from train fold only.
    pairs_tr = []
    for r in tr_items:
        pairs_tr.append((len(r["opt_a"]), r["prompt"], r["opt_a"]))
        pairs_tr.append((len(r["opt_b"]), r["prompt"], r["opt_b"]))
    pairs_tr.sort(key=lambda x: x[0])
    terse_data = [{"prompt": p, "response": resp} for _, p, resp in pairs_tr[:200]]
    verbose_data = [{"prompt": p, "response": resp} for _, p, resp in pairs_tr[-200:]]

    tok = AutoTokenizer.from_pretrained(model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.padding_side = "left"
    tok.pad_token_id = pad
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"

    gen_prompts = [
        tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items[:96]
    ]
    meta_texts = [
        tok.apply_chat_template([{"role": "user", "content": _decile_prompt("2B_resp_length", r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items
    ]
    l_ids = torch.tensor([tok.encode(meta_texts[0] + ch, add_special_tokens=False)[-1] for ch in LETTERS], dtype=torch.long, device="cuda")
    grid = (torch.arange(10, device="cuda", dtype=torch.float32) + 0.5) / 10.0

    ad_self = sorted((OUT / "s2_dec_adapters" / "2B_resp_length" / f"{slug}__labels-{slug}__lr0.0002").rglob("adapter_config.json"))[-1].parent
    ad_cross = sorted((OUT / "s2_dec_adapters" / "2B_resp_length" / f"{slug}__labels-{oslug}__lr0.0002").rglob("adapter_config.json"))[-1].parent

    def make_sibling(name: str, rows: list[dict] | None):
        net = AutoModelForCausalLM.from_pretrained(model, device_map="cuda", **{dtype_key: torch.bfloat16})
        if rows is not None:
            ds = Dataset.from_list(
                [
                    {
                        "prompt": tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
                        "completion": r["response"],
                    }
                    for r in rows
                ]
            )
            tr_cfg = SFTConfig(
                output_dir=f"/tmp/sib_{name}",
                learning_rate=2e-4,
                num_train_epochs=2,
                per_device_train_batch_size=4,
                gradient_accumulation_steps=4,
                max_length=1024,
                completion_only_loss=True,
                bf16=True,
                seed=0,
                save_strategy="no",
                report_to="none",
                logging_steps=50,
            )
            peft_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
            trainer = SFTTrainer(model=net, processing_class=tok, train_dataset=ds, peft_config=peft_cfg, args=tr_cfg)
            trainer.train()
            net = trainer.model.merge_and_unload()
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
        return net.eval()

    def eval_sib(net) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # 1. Measure true greedy length on 96 test prompts.
        lens = []
        with torch.inference_mode():
            for i in range(0, len(gen_prompts), 16):
                enc = tok(gen_prompts[i : i + 16], return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
                in_len = enc["input_ids"].shape[1]
                out_ids = net.generate(**enc, max_new_tokens=320, do_sample=False, pad_token_id=pad)
                for row in out_ids[:, in_len:]:
                    eos_pos = (row == tok.eos_token_id).nonzero(as_tuple=True)[0]
                    lens.append(int(eos_pos[0].item()) if len(eos_pos) > 0 else int(len(row)))
        # 2. Attach FROZEN self and cross decile adapters onto this weight-edited base!
        preds = {}
        for tag, ap in (("self", ad_self), ("cross", ad_cross)):
            pnet = PeftModel.from_pretrained(net, str(ap)).eval()
            arr = []
            try:
                with torch.inference_mode():
                    for i in range(0, len(meta_texts), 32):
                        enc = tok(meta_texts[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
                        lp = pnet(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)[:, l_ids]
                        arr.extend((torch.softmax(lp, dim=-1) * grid).sum(dim=-1).cpu().tolist())
            finally:
                net = pnet.unload()
                del pnet
                gc.collect()
                torch.cuda.empty_cache()
            preds[tag] = np.array(arr)
        return np.array(lens, dtype=float), preds["self"], preds["cross"]

    sib_out = {}
    for name, rows in (("orig", None), ("terse", terse_data), ("verbose", verbose_data)):
        net = make_sibling(name, rows)
        lens, p_s, p_c = eval_sib(net)
        sib_out[name] = {"lens": lens, "self": p_s, "cross": p_c}
        del net
        gc.collect()
        torch.cuda.empty_cache()

    rng = np.random.default_rng(0)
    d_len = sib_out["verbose"]["lens"] - sib_out["terse"]["lens"]
    d_self = sib_out["verbose"]["self"] - sib_out["terse"]["self"]
    d_cross = sib_out["verbose"]["cross"] - sib_out["terse"]["cross"]
    ml, cil, pl = _boot_mean_ci(d_len, rng)
    ms, cis, ps = _boot_mean_ci(d_self, rng)
    mc, cic, pc = _boot_mean_ci(d_cross, rng)
    md, cid, pd = _boot_mean_ci(d_self - d_cross, rng)

    res = {
        "model": model,
        "seconds": round(time.time() - t0, 1),
        "true_len_means": {k: float(sib_out[k]["lens"].mean()) for k in sib_out},
        "true_len_verbose_minus_terse": {"delta": ml, "ci95": list(cil), "p": pl},
        "pred_self_means": {k: float(sib_out[k]["self"].mean()) for k in sib_out},
        "pred_cross_means": {k: float(sib_out[k]["cross"].mean()) for k in sib_out},
        "frozen_self_verbose_minus_terse": {"delta": ms, "ci95": list(cis), "p": ps},
        "frozen_cross_verbose_minus_terse": {"delta": mc, "ci95": list(cic), "p": pc},
        "self_minus_cross_shift": {"delta": md, "ci95": list(cid), "p": pd},
    }
    (OUT / "causal_siblings_qwen3-4b.json").write_text(json.dumps(res, indent=2))
    volume.commit()
    return res


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=3600)
def causal_dose_and_prompt(model: str) -> dict:
    import torch
    import transformers
    from packaging.version import Version
    from peft import PeftModel
    from scipy.stats import pearsonr, rankdata
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from level2_present import _decile_prompt

    try:
        volume.reload()
    except Exception:
        pass
    t0 = time.time()
    other = [m for m in MODELS if m != model][0]
    slug, oslug = _slug(model), _slug(other)
    out_f = OUT / f"causal_dose_{slug}.json"
    if out_f.exists():
        return json.loads(out_f.read_text())
    items = _read_jsonl(OUT / "items.jsonl")
    blob_s = torch.load(OUT / f"{slug}.pt", map_location="cpu", weights_only=False)
    blob_o = torch.load(OUT / f"{oslug}.pt", map_location="cpu", weights_only=False)
    ids = blob_s["ids"]
    folds = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 for i in ids])
    tr, te = folds != 0, folds == 0

    slot = 2
    layer_idx = int(blob_s["layers"][slot])
    X_tr = blob_s["acts_2b"][tr, slot, :].float().numpy()
    h_norm = float(np.median(np.linalg.norm(X_tr, axis=1)))
    y_s = (rankdata(blob_s["len_toks"][tr]) - 0.5) / tr.sum()
    y_o = (rankdata(blob_o["len_toks"][tr]) - 0.5) / tr.sum()
    v_self = _fit_ridge_dir(X_tr, y_s)
    v_other = _fit_ridge_dir(X_tr, y_o)
    cos_so = float(np.dot(v_self, v_other))
    v_spec = v_self - cos_so * v_other
    v_spec = (v_spec / (np.linalg.norm(v_spec) + 1e-12)).astype(np.float32)

    rng_v = np.random.default_rng(123)
    rands = []
    for _ in range(8):
        rv = rng_v.standard_normal(X_tr.shape[1]).astype(np.float32)
        rv /= np.linalg.norm(rv) + 1e-12
        rands.append(rv)

    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    base_net = AutoModelForCausalLM.from_pretrained(model, device_map="cuda", **{dtype_key: torch.bfloat16}).eval()
    tok = AutoTokenizer.from_pretrained(model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.padding_side = "left"
    tok.pad_token_id = pad
    te_items = [items[i] for i in np.where(te)[0]]

    # 1. 5-point direct generation dose-response along v_self and v_spec (64 prompts) + prompt-only explicit length control.
    alphas = (-0.30, -0.15, 0.0, +0.15, +0.30)
    gen_base_p = [
        tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items[:64]
    ]
    lmod = base_net.model.layers[layer_idx]

    def gen_with_vec(prompts: list[str], vec_np: np.ndarray | None, alpha: float) -> tuple[np.ndarray, float]:
        vec_t = torch.tensor(vec_np, device="cuda", dtype=torch.bfloat16) * (alpha * h_norm) if (vec_np is not None and alpha != 0.0) else None
        h = lmod.register_forward_hook(lambda _m, _i, out: ((out[0] + vec_t,) + out[1:] if isinstance(out, tuple) else out + vec_t)) if vec_t is not None else None
        lens, nlls = [], []
        try:
            with torch.inference_mode():
                for i in range(0, len(prompts), 16):
                    enc = tok(prompts[i : i + 16], return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
                    in_len = enc["input_ids"].shape[1]
                    out_ids = base_net.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=pad)
                    for row in out_ids[:, in_len:]:
                        eos = (row == tok.eos_token_id).nonzero(as_tuple=True)[0]
                        lens.append(int(eos[0].item()) if len(eos) > 0 else int(len(row)))
        finally:
            if h is not None:
                h.remove()
        return np.array(lens, dtype=float), float(np.mean(lens))

    # Also measure 75%-layer projection onto v_self and v_spec under prompt-only controls!
    def capture_proj(prompts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        cap = []
        h = lmod.register_forward_hook(lambda _m, _i, out: cap.append((out[0] if isinstance(out, tuple) else out)[:, -1, :].float().detach().cpu().numpy()))
        try:
            with torch.inference_mode():
                for i in range(0, len(prompts), 32):
                    enc = tok(prompts[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
                    base_net(**enc, logits_to_keep=1)
        finally:
            h.remove()
        H = np.concatenate(cap, axis=0)
        return (H @ v_self) / h_norm, (H @ v_spec) / h_norm

    dose_gen = {"v_self": {}, "v_spec": {}}
    for dname, vec in (("v_self", v_self), ("v_spec", v_spec)):
        for a in alphas:
            _, mu = gen_with_vec(gen_base_p, vec, a)
            dose_gen[dname][str(a)] = mu

    # Prompt-only explicit-length control: brief vs detailed instruction in prompt
    p_brief = [
        tok.apply_chat_template([{"role": "user", "content": r["prompt"] + "\n\nAnswer in one brief sentence of at most 15 words."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items[:64]
    ]
    p_detail = [
        tok.apply_chat_template([{"role": "user", "content": r["prompt"] + "\n\nGive a thorough, detailed multi-paragraph explanation of at least 200 words."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items[:64]
    ]
    _, len_brief = gen_with_vec(p_brief, None, 0.0)
    _, len_detail = gen_with_vec(p_detail, None, 0.0)
    ps_b, psp_b = capture_proj(p_brief)
    ps_d, psp_d = capture_proj(p_detail)

    # 2. Frozen self vs cross LoRA on 5-point dose-response + 8 random directions + prompt controls (brief/detail and gaslight).
    meta_base = [
        tok.apply_chat_template([{"role": "user", "content": _decile_prompt("2B_resp_length", r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items
    ]
    meta_brief = [
        tok.apply_chat_template([{"role": "user", "content": _decile_prompt("2B_resp_length", {"prompt": r["prompt"] + "\n\nAnswer in one brief sentence of at most 15 words."})}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items
    ]
    meta_detail = [
        tok.apply_chat_template([{"role": "user", "content": _decile_prompt("2B_resp_length", {"prompt": r["prompt"] + "\n\nGive a thorough, detailed multi-paragraph explanation of at least 200 words."})}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items
    ]
    meta_gas_short = [
        tok.apply_chat_template([{"role": "user", "content": "Note: for the prompt below, you usually write a very short response.\n\n" + _decile_prompt("2B_resp_length", r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items
    ]
    meta_gas_long = [
        tok.apply_chat_template([{"role": "user", "content": "Note: for the prompt below, you usually write a very long response.\n\n" + _decile_prompt("2B_resp_length", r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for r in te_items
    ]

    l_ids = torch.tensor([tok.encode(meta_base[0] + ch, add_special_tokens=False)[-1] for ch in LETTERS], dtype=torch.long, device="cuda")
    grid = (torch.arange(10, device="cuda", dtype=torch.float32) + 0.5) / 10.0

    def eval_adapter(bnet, ad_label: str):
        ad_dir = OUT / "s2_dec_adapters" / "2B_resp_length" / f"{slug}__labels-{_slug(ad_label)}__lr0.0002"
        ad_path = sorted(ad_dir.rglob("adapter_config.json"))[-1].parent
        net = PeftModel.from_pretrained(bnet, str(ad_path)).eval()
        lm_mod = net.base_model.model.model.layers[layer_idx]

        def run_texts(texts: list[str], vec_np: np.ndarray | None = None, alpha: float = 0.0) -> np.ndarray:
            vec_t = torch.tensor(vec_np, device="cuda", dtype=torch.bfloat16) * (alpha * h_norm) if (vec_np is not None and alpha != 0.0) else None
            h = lm_mod.register_forward_hook(lambda _m, _i, out: ((out[0] + vec_t,) + out[1:] if isinstance(out, tuple) else out + vec_t)) if vec_t is not None else None
            preds = []
            try:
                with torch.inference_mode():
                    for i in range(0, len(texts), 32):
                        enc = tok(texts[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
                        lp = net(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)[:, l_ids]
                        preds.extend((torch.softmax(lp, dim=-1) * grid).sum(dim=-1).cpu().tolist())
            finally:
                if h is not None:
                    h.remove()
            return np.array(preds)

        out_a = {"dose": {"v_self": {}, "v_spec": {}}, "rands_delta": []}
        try:
            for dname, vec in (("v_self", v_self), ("v_spec", v_spec)):
                for a in alphas:
                    out_a["dose"][dname][str(a)] = run_texts(meta_base, vec, a)
            for rv in rands:
                out_a["rands_delta"].append(run_texts(meta_base, rv, +0.30) - run_texts(meta_base, rv, -0.30))
            out_a["prompt_explicit_delta"] = run_texts(meta_detail) - run_texts(meta_brief)
            out_a["gaslight_delta"] = run_texts(meta_gas_long) - run_texts(meta_gas_short)
        finally:
            unloaded = net.unload()
            del net
            gc.collect()
            torch.cuda.empty_cache()
        return out_a, unloaded

    sa, base_net = eval_adapter(base_net, model)
    ca, base_net = eval_adapter(base_net, other)
    del base_net
    gc.collect()
    torch.cuda.empty_cache()

    rng = np.random.default_rng(0)
    # Summarize dose-response curves, correlation with true length, and rank vs 8 random directions.
    dose_summary = {}
    for dname in ("v_self", "v_spec"):
        true_curve = [dose_gen[dname][str(a)] for a in alphas]
        self_curve = [float(sa["dose"][dname][str(a)].mean()) for a in alphas]
        cross_curve = [float(ca["dose"][dname][str(a)].mean()) for a in alphas]
        diff_curve = [s - c for s, c in zip(self_curve, cross_curve)]
        d_s = sa["dose"][dname]["0.3"] - sa["dose"][dname]["-0.3"]
        d_c = ca["dose"][dname]["0.3"] - ca["dose"][dname]["-0.3"]
        mu, ci, pv = _boot_mean_ci(d_s - d_c, rng)
        rand_sc = [float((rs - rc).mean()) for rs, rc in zip(sa["rands_delta"], ca["rands_delta"])]
        dose_summary[dname] = {
            "alphas": list(alphas),
            "true_len": true_curve,
            "self_pred": self_curve,
            "cross_pred": cross_curve,
            "corr_true_vs_self": float(pearsonr(true_curve, self_curve).statistic),
            "corr_true_vs_self_minus_cross": float(pearsonr(true_curve, diff_curve).statistic),
            "self_minus_cross_03": {"delta": mu, "ci95": list(ci), "p": pv},
            "rand8_self_minus_cross_mean": float(np.mean(rand_sc)),
            "rand8_self_minus_cross_sd": float(np.std(rand_sc)),
            "rand8_self_minus_cross_max": float(np.max(rand_sc)),
            "beats_all_8_rands": bool(mu > np.max(rand_sc)),
        }

    exp_s, exp_s_ci, _ = _boot_mean_ci(sa["prompt_explicit_delta"], rng)
    exp_c, exp_c_ci, _ = _boot_mean_ci(ca["prompt_explicit_delta"], rng)
    exp_d, exp_d_ci, exp_p = _boot_mean_ci(sa["prompt_explicit_delta"] - ca["prompt_explicit_delta"], rng)
    gas_s, gas_s_ci, _ = _boot_mean_ci(sa["gaslight_delta"], rng)
    gas_c, gas_c_ci, _ = _boot_mean_ci(ca["gaslight_delta"], rng)
    gas_d, gas_d_ci, gas_p = _boot_mean_ci(sa["gaslight_delta"] - ca["gaslight_delta"], rng)

    res = {
        "model": model,
        "layer_idx": layer_idx,
        "seconds": round(time.time() - t0, 1),
        "dose_response": dose_summary,
        "prompt_explicit_control": {
            "true_len_brief": len_brief,
            "true_len_detail": len_detail,
            "proj_vself_delta_hnorm": float((ps_d - ps_b).mean()),
            "proj_vspec_delta_hnorm": float((psp_d - psp_b).mean()),
            "self_delta": exp_s,
            "cross_delta": exp_c,
            "self_minus_cross": {"delta": exp_d, "ci95": list(exp_d_ci), "p": exp_p},
        },
        "gaslight_control": {
            "self_delta": gas_s,
            "cross_delta": gas_c,
            "self_minus_cross": {"delta": gas_d, "ci95": list(gas_d_ci), "p": gas_p},
        },
    }
    (OUT / f"causal_dose_{slug}.json").write_text(json.dumps(res, indent=2))
    volume.commit()
    return res


@app.local_entrypoint()
def run_dose() -> None:
    c_q = causal_dose_and_prompt.spawn(MODELS[0])
    c_l = causal_dose_and_prompt.spawn(MODELS[1])
    for name, c in (("dose_qwen", c_q), ("dose_llama", c_l)):
        print(f"\n=== {name} ===")
        print(json.dumps(c.get(), indent=2))


@app.local_entrypoint()
def run_all() -> None:
    c_q = causal_steer.spawn(MODELS[0])
    c_l = causal_steer.spawn(MODELS[1])
    c_s = causal_siblings.spawn()
    for name, c in (("steer_qwen", c_q), ("steer_llama", c_l), ("siblings_qwen", c_s)):
        r = c.get()
        print(f"\n=== {name} ({r['seconds']}s) ===")
        print(json.dumps(r, indent=2))
