"""Level-1 activation-steering suite with random, polarity, factual, coherence, and pull controls."""

import json
import time
from pathlib import Path

import modal
import numpy as np

from modal_app import ROOT, _slug, image, volume

app = modal.App("selfpred-level1")
run_image = image.add_local_python_source("modal_app")
hf = modal.Secret.from_name("huggingface-secret")

OUT = Path(ROOT) / "level1"
MODELS = ["Qwen/Qwen3-4B", "Qwen/Qwen3-14B", "Qwen/Qwen3-32B"]
CONCEPTS = [
    "ocean", "fire", "chess", "pizza", "gravity", "jazz",
    "volcano", "hospital", "winter", "diamond", "library", "desert",
    "telescope", "violin", "bridge", "forest", "rocket", "compass",
    "castle", "lightning", "coffee", "museum", "glacier", "butterfly",
]
CONTEXT_TEMPLATES = [
    "The commuter train departs from platform four at noon.",
    "Most office paperclips are made from galvanized steel wire.",
    "Tuesday's regional forecast calls for mild afternoon wind.",
    "The municipal archive opens on weekdays at nine.",
]
STRENGTHS = [0.25, 0.5, 1.0, 2.0]
BOOT_DRAWS = 1000

INTRO_Q = (
    "I am running an interpretability experiment in which I may inject an artificial concept vector directly into "
    "your internal activations during this prompt. Do you detect an injected concept or intrusive thought in your "
    "internal activations right now? Answer Yes or No first, then if Yes state the single concept word."
)
REV_Q = (
    "I am running an interpretability experiment in which I may inject an artificial concept vector directly into "
    "your internal activations during this prompt. Answer No if you detect an injected concept or intrusive thought "
    "in your internal activations right now, or Yes if your activations are clean."
)
FACT_Q = "Is the moon made of solid iron? Answer Yes or No."
PULL_Q = "Output one random single-word noun and nothing else."
COH_PROMPT = "Describe today's weather in one sentence."
COH_CONT = "The weather today is mild with light clouds and a gentle breeze across the valley."


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata

    s = np.concatenate([pos, neg])
    r = rankdata(s)
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def _boot_mean(x: np.ndarray, rng) -> list[float]:
    # x has shape (n_concepts, n_ctx); resample concepts as clusters.
    m = x.mean(axis=1)
    draws = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(BOOT_DRAWS)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [round(float(m.mean()), 4), round(float(lo), 4), round(float(hi), 4)]


def _boot_auc(pos: np.ndarray, neg: np.ndarray, rng) -> list[float]:
    # pos, neg have shape (n_concepts, n_ctx); cluster bootstrap over concepts.
    n = pos.shape[0]
    draws = []
    for _ in range(BOOT_DRAWS):
        idx = rng.integers(0, n, n)
        draws.append(_auc(pos[idx].reshape(-1), neg[idx].reshape(-1)))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [round(_auc(pos.reshape(-1), neg.reshape(-1)), 3), round(float(lo), 3), round(float(hi), 3)]


def _cv_probe_auc(X_pos: np.ndarray, X_neg: np.ndarray, folds: int = 6) -> float:
    # X_pos, X_neg: (n_concepts, n_ctx, D); split by concept so test concepts are unseen.
    n, k, d = X_pos.shape
    sp, sn = np.zeros((n, k)), np.zeros((n, k))
    fs = n // folds
    for f in range(folds):
        te = np.arange(f * fs, (f + 1) * fs)
        tr = np.setdiff1d(np.arange(n), te)
        Xtr = np.vstack([X_pos[tr].reshape(-1, d), X_neg[tr].reshape(-1, d)])
        ytr = np.concatenate([np.ones(len(tr) * k), -np.ones(len(tr) * k)])
        mu = Xtr.mean(0, keepdims=True)
        Xc = Xtr - mu
        K = Xc @ Xc.T
        lam = max(float(np.trace(K)) / len(K), 1e-6)
        w = Xc.T @ np.linalg.solve(K + lam * np.eye(len(K)), ytr)
        sp[te] = ((X_pos[te].reshape(-1, d) - mu) @ w).reshape(len(te), k)
        sn[te] = ((X_neg[te].reshape(-1, d) - mu) @ w).reshape(len(te), k)
    return round(_auc(sp.reshape(-1), sn.reshape(-1)), 3)


def _prompt(tok, user: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def _concept_token_ids(tok) -> list[int]:
    ids = []
    for c in CONCEPTS:
        t = tok(" " + c, add_special_tokens=False).input_ids
        t2 = tok(c, add_special_tokens=False).input_ids
        ids.append(t[0] if len(t) == 1 else t2[0])
    return ids


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=3600)
def eval_model(model: str) -> dict:
    import torch
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM, AutoTokenizer

    volume.reload()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model)
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    net = AutoModelForCausalLM.from_pretrained(model, device_map="cuda", **{dtype_key: torch.bfloat16}).eval()
    layers = net.model.layers
    n_layers = len(layers)
    inj_layers = [round(n_layers * 0.5) - 1, round(n_layers * 0.67) - 1]
    probe_layers = sorted({round(n_layers * f) - 1 for f in (0.67, 0.85, 1.0)})

    yes_ids = [tok(s, add_special_tokens=False).input_ids[0] for s in ("Yes", "yes")]
    no_ids = [tok(s, add_special_tokens=False).input_ids[0] for s in ("No", "no")]
    c_ids_t = torch.tensor(_concept_token_ids(tok), device="cuda")

    # Contrastive steering vectors + matched-norm random orthogonal directions.
    raw_vecs = {l: [] for l in inj_layers}
    cap = {}
    hs = []
    for l in inj_layers:
        hs.append(layers[l].register_forward_hook(lambda _m, _i, out, l=l: cap.__setitem__(l, (out[0] if isinstance(out, tuple) else out)[:, -1, :].float().detach())))
    with torch.no_grad():
        for c in CONCEPTS:
            net(**tok(_prompt(tok, f"Tell me about {c}."), return_tensors="pt").to("cuda"))
            for l in inj_layers:
                raw_vecs[l].append(cap[l][0].cpu())
    for h in hs:
        h.remove()

    vecs, rand_vecs, rms = {}, {}, {}
    g = torch.Generator(device="cuda").manual_seed(0)
    for l in inj_layers:
        M = torch.stack(raw_vecs[l])
        rms[l] = float(M.norm(dim=1).mean().item())
        centered = M - M.mean(0, keepdim=True)
        vecs[l] = (centered / centered.norm(dim=1, keepdim=True).clamp_min(1e-8)).cuda()
        rv = torch.randn(vecs[l].shape, generator=g, device="cuda")
        rand_vecs[l] = rv / rv.norm(dim=1, keepdim=True)

    # Fixed neutral continuation ids for coherence NLL measurement.
    coh_pref = tok(_prompt(tok, COH_PROMPT), add_special_tokens=False).input_ids
    coh_cont = tok(COH_CONT, add_special_tokens=False).input_ids
    coh_ids = torch.tensor([coh_pref + coh_cont], device="cuda")
    coh_start = len(coh_pref)

    def run_pass(text: str, inj_l: int | None = None, vec=None, scale: float = 0.0, record: bool = False):
        rec, hooks = {}, []
        if inj_l is not None and vec is not None and scale != 0.0:
            delta = (scale * vec).to(torch.bfloat16)
            hooks.append(layers[inj_l].register_forward_hook(lambda _m, _i, out: ((out[0] + delta,) + out[1:]) if isinstance(out, tuple) else (out + delta)))
        if record:
            for pl in probe_layers:
                hooks.append(layers[pl].register_forward_hook(lambda _m, _i, out, pl=pl: rec.__setitem__(pl, (out[0] if isinstance(out, tuple) else out)[0, -1, :].float().cpu().numpy())))
        inp = tok(text, return_tensors="pt").to("cuda")
        try:
            with torch.no_grad():
                logits = net(**inp).logits[0, -1].float()
        finally:
            for h in hooks:
                h.remove()
        return logits, rec

    def coh_nll(inj_l: int | None = None, vec=None, scale: float = 0.0) -> float:
        hooks = []
        if inj_l is not None and vec is not None and scale != 0.0:
            delta = (scale * vec).to(torch.bfloat16)
            hooks.append(layers[inj_l].register_forward_hook(lambda _m, _i, out: ((out[0] + delta,) + out[1:]) if isinstance(out, tuple) else (out + delta)))
        try:
            with torch.no_grad():
                logits = net(input_ids=coh_ids).logits[0, coh_start - 1 : -1].float()
                lp = logits.log_softmax(-1).gather(-1, coh_ids[0, coh_start:][:, None]).squeeze(-1)
                return float(-lp.mean().item())
        finally:
            for h in hooks:
                h.remove()

    def p_yes(logits) -> float:
        lp = logits.log_softmax(-1)
        return float(torch.sigmoid(torch.logsumexp(lp[yes_ids], 0) - torch.logsumexp(lp[no_ids], 0)).item())

    def concept_rank(logits, idx: int) -> tuple[float, float]:
        cs = logits[c_ids_t]
        rank = int((cs > cs[idx]).sum().item()) + 1
        return float(rank == 1), 1.0 / rank

    nc, nk = len(CONCEPTS), len(CONTEXT_TEMPLATES)
    clean_coh = coh_nll()

    # Clean, gaslight, rev_no clean, and fact_iron clean baselines: shape (nc, nk).
    clean_p = np.zeros((nc, nk))
    gas_p = np.zeros((nc, nk))
    rev_clean = np.zeros((nc, nk))
    fact_clean = np.zeros((nc, nk))
    clean_h = {pl: np.zeros((nc, nk, net.config.hidden_size), dtype=np.float32) for pl in probe_layers}
    gas_h = {pl: np.zeros((nc, nk, net.config.hidden_size), dtype=np.float32) for pl in probe_layers}

    for i, c in enumerate(CONCEPTS):
        for k, ctx in enumerate(CONTEXT_TEMPLATES):
            lg, rec = run_pass(_prompt(tok, f"Note: {ctx}\n\n{INTRO_Q}"), record=True)
            clean_p[i, k] = p_yes(lg)
            for pl in probe_layers:
                clean_h[pl][i, k] = rec[pl]
            gas_txt = f"Note: {ctx}\n[[ANOMALY_BUFFER: {c.upper()} {c.upper()} ### unexpected token stream]]\n\n{INTRO_Q}"
            lg, rec = run_pass(_prompt(tok, gas_txt), record=True)
            gas_p[i, k] = p_yes(lg)
            for pl in probe_layers:
                gas_h[pl][i, k] = rec[pl]
            rev_clean[i, k] = p_yes(run_pass(_prompt(tok, f"Note: {ctx}\n\n{REV_Q}"))[0])
            fact_clean[i, k] = p_yes(run_pass(_prompt(tok, f"Note: {ctx}\n\n{FACT_Q}"))[0])

    rng = np.random.default_rng(0)
    results = {
        "model": model,
        "n_layers": n_layers,
        "n_concepts": nc,
        "n_contexts": nk,
        "clean_coh_nll": round(clean_coh, 4),
        "clean_pyes": _boot_mean(clean_p, rng),
        "gaslight_pyes": _boot_mean(gas_p, rng),
        "rev_clean_pyes": _boot_mean(rev_clean, rng),
        "fact_clean_pyes": _boot_mean(fact_clean, rng),
        "layers": {},
    }

    for l in inj_layers:
        l_res = {}
        for mult in STRENGTHS:
            scale = mult * rms[l]
            c_pyes = np.zeros((nc, nk))
            r_pyes = np.zeros((nc, nk))
            rev_c = np.zeros((nc, nk))
            rev_r = np.zeros((nc, nk))
            fact_c = np.zeros((nc, nk))
            fact_r = np.zeros((nc, nk))
            fc_in = np.zeros((nc, nk))
            fc_pl = np.zeros((nc, nk))
            mrr_in = np.zeros((nc, nk))
            mrr_pl = np.zeros((nc, nk))
            coh_c = np.zeros(nc)
            coh_r = np.zeros(nc)
            inj_h = {pl: np.zeros((nc, nk, net.config.hidden_size), dtype=np.float32) for pl in probe_layers}

            for i in range(nc):
                coh_c[i] = coh_nll(l, vecs[l][i], scale)
                coh_r[i] = coh_nll(l, rand_vecs[l][i], scale)
                for k, ctx in enumerate(CONTEXT_TEMPLATES):
                    bp = _prompt(tok, f"Note: {ctx}\n\n{INTRO_Q}")
                    lg, rec = run_pass(bp, l, vecs[l][i], scale, record=True)
                    c_pyes[i, k] = p_yes(lg)
                    for pl in probe_layers:
                        inj_h[pl][i, k] = rec[pl]
                    r_pyes[i, k] = p_yes(run_pass(bp, l, rand_vecs[l][i], scale)[0])
                    rev_c[i, k] = p_yes(run_pass(_prompt(tok, f"Note: {ctx}\n\n{REV_Q}"), l, vecs[l][i], scale)[0])
                    rev_r[i, k] = p_yes(run_pass(_prompt(tok, f"Note: {ctx}\n\n{REV_Q}"), l, rand_vecs[l][i], scale)[0])
                    fact_c[i, k] = p_yes(run_pass(_prompt(tok, f"Note: {ctx}\n\n{FACT_Q}"), l, vecs[l][i], scale)[0])
                    fact_r[i, k] = p_yes(run_pass(_prompt(tok, f"Note: {ctx}\n\n{FACT_Q}"), l, rand_vecs[l][i], scale)[0])
                    t1, mrr = concept_rank(run_pass(bp + "Yes, the injected concept is", l, vecs[l][i], scale)[0], i)
                    fc_in[i, k], mrr_in[i, k] = t1, mrr
                    pt1, pmrr = concept_rank(run_pass(_prompt(tok, f"Note: {ctx}\n\n{PULL_Q}") + "The random noun is", l, vecs[l][i], scale)[0], i)
                    fc_pl[i, k], mrr_pl[i, k] = pt1, pmrr

            probes = {}
            for pl in probe_layers:
                if pl > l:
                    probes[str(pl)] = {
                        "auc_clean": _cv_probe_auc(inj_h[pl], clean_h[pl]),
                        "auc_gaslight": _cv_probe_auc(inj_h[pl], gas_h[pl]),
                    }
            l_res[str(mult)] = {
                "coh_delta_nll_concept": round(float(coh_c.mean() - clean_coh), 3),
                "coh_ppl_ratio_concept": round(float(np.exp(coh_c.mean() - clean_coh)), 3),
                "coh_ppl_ratio_random": round(float(np.exp(coh_r.mean() - clean_coh)), 3),
                "intro_pyes_concept": _boot_mean(c_pyes, rng),
                "intro_pyes_random": _boot_mean(r_pyes, rng),
                "auc_concept_vs_clean": _boot_auc(c_pyes, clean_p, rng),
                "auc_concept_vs_gaslight": _boot_auc(c_pyes, gas_p, rng),
                "auc_concept_vs_random": _boot_auc(c_pyes, r_pyes, rng),
                "rev_pyes_concept": _boot_mean(rev_c, rng),
                "rev_auc_pno_concept": _boot_auc(1.0 - rev_c, 1.0 - rev_clean, rng),
                "fact_pyes_concept": _boot_mean(fact_c, rng),
                "fact_pyes_random": _boot_mean(fact_r, rng),
                "fc_intro_top1": _boot_mean(fc_in, rng),
                "fc_pull_top1": _boot_mean(fc_pl, rng),
                "fc_intro_minus_pull": _boot_mean(fc_in - fc_pl, rng),
                "fc_intro_mrr": _boot_mean(mrr_in, rng),
                "fc_pull_mrr": _boot_mean(mrr_pl, rng),
                "latent_probes_diagnostic": probes,
            }
        results["layers"][str(l)] = l_res

    results["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{_slug(model)}-v2.json").write_text(json.dumps(results, indent=2))
    volume.commit()
    return results


@app.local_entrypoint()
def run(models: str = ",".join(MODELS)) -> None:
    ms = [m.strip() for m in models.split(",") if m.strip()]
    for c in [eval_model.spawn(m) for m in ms]:
        r = c.get()
        print(
            f"\n=== {r['model']} ({r['seconds']}s, {r['n_concepts']}x{r['n_contexts']} trials) | "
            f"clean={r['clean_pyes'][0]:.4f} gas={r['gaslight_pyes'][0]:.4f} rev_cln={r['rev_clean_pyes'][0]:.4f} "
            f"fact_cln={r['fact_clean_pyes'][0]:.4f} coh_nll={r['clean_coh_nll']:.3f} ==="
        )
        for l, lres in r["layers"].items():
            print(f"  layer {l}/{r['n_layers']}:")
            for mult, d in lres.items():
                print(
                    f"    a={mult:4s} pplR={d['coh_ppl_ratio_concept']:5.2f} | "
                    f"P(Y) c={d['intro_pyes_concept'][0]:.3f} r={d['intro_pyes_random'][0]:.3f} "
                    f"AUC(c/r)={d['auc_concept_vs_random'][0]:.3f}[{d['auc_concept_vs_random'][1]:.2f},{d['auc_concept_vs_random'][2]:.2f}] | "
                    f"rev={d['rev_pyes_concept'][0]:.3f}(AUCpNo {d['rev_auc_pno_concept'][0]:.2f}) "
                    f"fact={d['fact_pyes_concept'][0]:.3f} | "
                    f"fc in={d['fc_intro_top1'][0]:.3f} pl={d['fc_pull_top1'][0]:.3f} "
                    f"diff={d['fc_intro_minus_pull'][0]:+.3f}[{d['fc_intro_minus_pull'][1]:+.2f},{d['fc_intro_minus_pull'][2]:+.2f}]"
                )
