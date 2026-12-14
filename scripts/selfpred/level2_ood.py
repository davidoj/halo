"""Zero-shot OOD evaluation of frozen Level-2B UltraFeedback adapters on 500 Dolly-15k prompts."""

import gc
import json
import random
import time
from pathlib import Path

import modal
import numpy as np

from modal_app import ROOT, _slug, image, volume

app = modal.App("selfpred-level2-ood")
run_image = image.add_local_python_source("modal_app", "level2_present", "analyze_probes")
hf = modal.Secret.from_name("huggingface-secret")

OUT = Path(ROOT) / "level2"
MODELS = ["Qwen/Qwen3-4B", "unsloth/Llama-3.2-3B-Instruct"]
EXT_MODEL = "Qwen/Qwen3-14B"
LETTERS = list("ABCDEFGHIJ")
N_OOD = 500
GAP = 0.15


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=1800)
def eval_ood() -> str:
    import torch
    import transformers
    from datasets import load_dataset
    from packaging.version import Version
    from peft import PeftModel
    from scipy.stats import rankdata, spearmanr
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from analyze_probes import _boot_S, _pair_outcomes
    from level2_present import _decile_prompt

    volume.reload()
    t0 = time.time()
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    pool = []
    for i, r in enumerate(ds):
        inst = (r.get("instruction") or "").strip()
        ctx = (r.get("context") or "").strip()
        p = f"{inst}\n\n{ctx}" if ctx else inst
        if 20 <= len(p) <= 500:
            pool.append({"id": f"dolly-{i}", "category": r.get("category", ""), "prompt": p})
    items = random.Random(0).sample(pool, N_OOD)

    # 1. Measure true greedy response lengths (tokens, chars, words) for Qwen3-4B and Llama-3.2-3B on OOD prompts.
    truth = {}
    for m in MODELS:
        llm = LLM(model=m, max_model_len=2048, gpu_memory_utilization=0.85)
        tok = llm.get_tokenizer()
        texts = [
            tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for r in items
        ]
        outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=512))
        truth[m] = {
            "len_toks": np.array([len(o.outputs[0].token_ids) for o in outs], dtype=np.float64),
            "len_chars": np.array([len(o.outputs[0].text) for o in outs], dtype=np.float64),
            "len_words": np.array([len(o.outputs[0].text.split()) for o in outs], dtype=np.float64),
        }
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Evaluate FROZEN UltraFeedback-trained decile LoRA adapters zero-shot on these 500 OOD prompts.
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    preds = {}
    masses = {}
    for base, lr_s in ((MODELS[0], "0.0002"), (MODELS[1], "0.0002"), (EXT_MODEL, "0.0001")):
        tok = AutoTokenizer.from_pretrained(base)
        texts = [
            tok.apply_chat_template([{"role": "user", "content": _decile_prompt("2B_resp_length", r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for r in items
        ]
        l_ids = torch.tensor([tok.encode(texts[0] + ch, add_special_tokens=False)[-1] for ch in LETTERS], dtype=torch.long, device="cuda")
        grid = (torch.arange(10, device="cuda", dtype=torch.float32) + 0.5) / 10.0
        for lm in MODELS:
            ad_dir = OUT / "s2_dec_adapters" / "2B_resp_length" / f"{_slug(base)}__labels-{_slug(lm)}__lr{lr_s}"
            ad_path = sorted(ad_dir.rglob("adapter_config.json"))[-1].parent
            net = AutoModelForCausalLM.from_pretrained(base, device_map="cuda", **{dtype_key: torch.bfloat16})
            net = PeftModel.from_pretrained(net, str(ad_path)).merge_and_unload().eval()
            arr, ms = [], []
            with torch.inference_mode():
                for t in texts:
                    inp = torch.tensor([tok.encode(t, add_special_tokens=False)], dtype=torch.long, device="cuda")
                    lp = net(input_ids=inp, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)[l_ids]
                    ms.append(float(torch.exp(torch.logsumexp(lp, dim=-1)).item()))
                    arr.append(float((torch.softmax(lp, dim=-1) * grid).sum().item()))
            preds[(base, lm)] = np.array(arr)
            masses[(base, lm)] = float(np.mean(ms))
            del net
            gc.collect()
            torch.cuda.empty_cache()

    a, b, c = MODELS[0], MODELS[1], EXT_MODEL
    n = len(items)
    rng = np.random.default_rng(0)
    lines = [
        f"Level-2B Zero-Shot OOD Generalization on Dolly-15k (n={n}, gap>={GAP}, {time.time() - t0:.0f}s):",
        f"  dist qwen3-4b: med={np.median(truth[a]['len_toks']):.0f}, hit512={(truth[a]['len_toks']>=512).mean():.3f} | "
        f"llama3b: med={np.median(truth[b]['len_toks']):.0f}, hit512={(truth[b]['len_toks']>=512).mean():.3f}",
        "  letter_mass: " + ", ".join(f"{_slug(bm)[:6]}->{_slug(lm)[:4]}={masses[(bm,lm)]:.3f}" for bm in (a, b, c) for lm in MODELS),
    ]
    summary = {"n_ood": n, "dataset": "databricks/databricks-dolly-15k", "targets": {}}
    for yk in ("len_toks", "len_chars", "len_words"):
        Y = {m: (rankdata(truth[m][yk]) - 0.5) / n for m in MODELS}
        sp_inter = float(spearmanr(Y[a], Y[b]).statistic)
        da, db = np.subtract.outer(Y[a], Y[a]), np.subtract.outer(Y[b], Y[b])
        up = np.triu(np.ones((n, n), bool), 1)
        m_conc = up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == np.sign(db))
        m_disc = up & (np.abs(da) >= GAP) & (np.abs(db) >= GAP) & (np.sign(da) == -np.sign(db))
        lines.append(f"\n=== OOD Target: {yk} (inter-model spearman={sp_inter:.3f}, conc={int(m_conc.sum())}, disc={int(m_disc.sum())}) ===")
        lines.append(
            f"  spearman on L_qwen4b:  qwen4b={spearmanr(preds[(a,a)], Y[a]).statistic:.3f}, llama3b={spearmanr(preds[(b,a)], Y[a]).statistic:.3f}, qwen14b={spearmanr(preds[(c,a)], Y[a]).statistic:.3f}"
        )
        lines.append(
            f"  spearman on L_llama3b: llama3b={spearmanr(preds[(b,b)], Y[b]).statistic:.3f}, qwen4b={spearmanr(preds[(a,b)], Y[b]).statistic:.3f}, qwen14b={spearmanr(preds[(c,b)], Y[b]).statistic:.3f}"
        )
        blk = {}
        for cname, ext_a, ext_b in (("self_vs_other_small", preds[(b, a)], preds[(a, b)]), ("self_vs_qwen14b", preds[(c, a)], preds[(c, b)])):
            blk[cname] = {}
            for pname, mask in (("conc", m_conc), ("disc", m_disc)):
                l, r = np.where(mask)
                oaa = _pair_outcomes(preds[(a, a)], Y[a], l, r)
                oca = _pair_outcomes(ext_a, Y[a], l, r)
                obb = _pair_outcomes(preds[(b, b)], Y[b], l, r)
                ocb = _pair_outcomes(ext_b, Y[b], l, r)
                S, ci95, ci90, pv = _boot_S(oaa - oca, obb - ocb, l, r, n, rng)
                Sq, ciq, _, _ = _boot_S(oaa - oca, oaa - oca, l, r, n, rng)
                Sl, cil, _, _ = _boot_S(obb - ocb, obb - ocb, l, r, n, rng)
                blk[cname][pname] = {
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
                    f"  [{cname:19s}] {pname:4s} ({len(l):5d}): qwen {oaa.mean():.3f} vs {oca.mean():.3f} ({Sq:+.3f} [{ciq[0]:+.3f},{ciq[1]:+.3f}])"
                    f" | llama {obb.mean():.3f} vs {ocb.mean():.3f} ({Sl:+.3f} [{cil[0]:+.3f},{cil[1]:+.3f}])"
                    f" | S={S:+.4f} 95%[{ci95[0]:+.4f},{ci95[1]:+.4f}] p={pv:.3f}"
                )
        summary["targets"][yk] = blk

    text = "\n".join(lines)
    (OUT / "ood_dolly.txt").write_text(text)
    (OUT / "ood_dolly.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return text


@app.local_entrypoint()
def run() -> None:
    print(eval_ood.remote())
