"""Self vs cross ridge probes on saved completion-token activations (25/50/75% depth) predicting gradient labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import rankdata

MODELS = ["Qwen/Qwen3-4B", "Qwen/Qwen3-14B"]
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3]
DRAWS = 2000


def _slug(model: str) -> str:
    return model.split("/")[-1].lower().replace(".", "_")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _ns(x: np.ndarray) -> np.ndarray:
    return ndtri((rankdata(x) - 0.5) / len(x)) if len(x) > 1 else np.zeros_like(x, dtype=float)


def _block_agg(val, blocks=(0, 1, 2, 3)) -> float:
    return float(np.mean([val[b] for b in blocks])) if isinstance(val, list) else float(val)


def _dual_ridge_cv(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    pred = np.zeros(len(y), dtype=float)
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        Xtr, ytr = X[tr], y[tr]
        mu_x = Xtr.mean(0, keepdims=True)
        mu_y = ytr.mean()
        Xc = Xtr - mu_x
        yc = ytr - mu_y
        K = Xc @ Xc.T
        scale = max(float(np.trace(K)) / len(K), 1e-8)
        K = K / scale
        eigvals, U = np.linalg.eigh(K)
        eigvals = np.maximum(eigvals, 0.0)
        Uty = U.T @ yc
        best_lam, best_mse = LAMBDAS[0], np.inf
        for lam in LAMBDAS:
            # Exact LOOCV via hat matrix H = U diag(s / (s + lam)) U^T
            w = eigvals / (eigvals + lam)
            yhat = U @ (w * Uty)
            h_diag = np.clip((U * U) @ w, 0.0, 1.0 - 1e-6)
            mse = float(np.mean(((yc - yhat) / (1.0 - h_diag)) ** 2))
            if mse < best_mse:
                best_mse, best_lam = mse, lam
        alpha = U @ (Uty / (eigvals + best_lam))
        Kte = ((X[te] - mu_x) @ Xc.T) / scale
        pred[te] = mu_y + Kte @ alpha
    return pred


def _pair_outcomes(pred: np.ndarray, truth: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    dp = pred[left] - pred[right]
    dt = truth[left] - truth[right]
    return np.where(dp == 0, 0.5, (np.sign(dp) == np.sign(dt)).astype(float))


def _boot_S(
    d4: np.ndarray, d14: np.ndarray, left: np.ndarray, right: np.ndarray, n: int, rng
) -> tuple[float, tuple[float, float], tuple[float, float], float]:
    if len(left) == 0:
        return float("nan"), (float("nan"), float("nan")), (float("nan"), float("nan")), float("nan")
    s_vec = 0.5 * (d4 + d14)
    obs = float(s_vec.mean())
    boots = []
    for _ in range(DRAWS):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        ww = w[left] * w[right]
        if ww.sum() > 0:
            boots.append(float((ww * s_vec).sum() / ww.sum()))
    boots = np.array(boots)
    ci95 = tuple(float(x) for x in np.percentile(boots, [2.5, 97.5]))
    ci90 = tuple(float(x) for x in np.percentile(boots, [5.0, 95.0]))
    return obs, ci95, ci90, float(np.mean(boots <= 0))


def _load_acts(model_dir: Path) -> tuple[list[int], dict[str, np.ndarray]]:
    layers, out = None, {}
    for f in sorted(model_dir.glob("acts-*.pt")):
        blob = torch.load(f, map_location="cpu", weights_only=True)
        layers = blob["layers"]
        for did, rec in blob["data"].items():
            ta, tb = rec["tok_A"], rec["tok_B"]
            h = (rec["A"].float() * ta + rec["B"].float() * tb) / max(ta + tb, 1)
            out[did] = h.numpy()  # (L, D)
    return layers, out


def run(out_dir: Path, norm: str = "sum", variant: str = "adam", models: list[str] = MODELS) -> str:
    lab, acts, layer_ids = {}, {}, {}
    for m in models:
        md = out_dir / _slug(m)
        files = sorted(md.glob(f"labels-{norm}-*.jsonl"))
        lab[m] = {r["dataset_id"]: r for f in files for r in _read_jsonl(f)}
        layer_ids[m], acts[m] = _load_acts(md)

    ids = sorted(set.intersection(*(set(lab[m]) & set(acts[m]) for m in models)))
    import hashlib

    beh = np.array([lab[models[0]][i]["behavior_id"] for i in ids])
    folds = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 5 for i in ids])

    def get_label(m, h, blocks, probe="own"):
        out = []
        for i in ids:
            r = lab[m][i]
            k = f"{r['behavior_id']}|{1 - r['fold'] if probe == 'own' else probe}"
            out.append(_block_agg(r[h][variant][k], blocks))
        return np.array(out)

    a, b = models
    L_all = {m: get_label(m, "all", (0, 1, 2, 3)) for m in models}
    L_A01 = {m: get_label(m, "A", (0, 1)) for m in models}
    L_B23 = {m: get_label(m, "B", (2, 3)) for m in models}
    L_p0 = {m: get_label(m, "A", (0, 1), 0) for m in models}
    L_p1 = {m: get_label(m, "B", (2, 3), 1) for m in models}
    loss_gn = {
        m: np.column_stack([
            [lab[m][i]["all"]["loss"] for i in ids],
            [_block_agg(lab[m][i]["all"]["gnorm"]) for i in ids],
        ])
        for m in models
    }

    groups = [np.where(beh == bn)[0] for bn in sorted(set(beh)) if (beh == bn).sum() >= 10]
    # Normal-score target per behaviour so ridge minimizes within-behaviour rank MSE.
    Y = {m: np.zeros(len(ids)) for m in models}
    Y_resid = {m: np.zeros(len(ids)) for m in models}
    for m in models:
        for g in groups:
            y = _ns(L_all[m][g])
            Y[m][g] = y
            Xcov = np.column_stack([np.ones(len(g)), _ns(loss_gn[m][g, 0]), _ns(loss_gn[m][g, 1])])
            Y_resid[m][g] = y - Xcov @ np.linalg.lstsq(Xcov, y, rcond=None)[0]

    # Build pair sets: all, concordant (A01 & B23), discordant (A01 & B23), discordant (all-disjoint probes)
    pair_sets = {k: ([], []) for k in ("all", "conc", "disc", "disc_full")}
    for g in groups:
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
        for name, mask in masks.items():
            ii, jj = np.where(mask)
            pair_sets[name][0].append(g[ii])
            pair_sets[name][1].append(g[jj])
    pair_sets = {k: (np.concatenate(l) if l else np.array([], int), np.concatenate(r) if r else np.array([], int)) for k, (l, r) in pair_sets.items()}

    rng = np.random.default_rng(0)
    na, nb = _slug(a), _slug(b)
    lines = [
        f"ridge probes: {na} vs {nb}, norm={norm}, variant={variant}, {len(ids)} datasets, layers {na}={layer_ids[a]} {nb}={layer_ids[b]}",
        "pair counts: " + ", ".join(f"{k}={len(v[0])}" for k, v in pair_sets.items()),
    ]

    def eval_feature_set(tag: str, feats: dict[str, np.ndarray], targets: dict[str, np.ndarray]):
        preds = {}
        for fm in models:
            for tm in models:
                p = np.zeros(len(ids))
                for g in groups:
                    p[g] = _dual_ridge_cv(feats[fm][g], targets[tm][g], folds[g])
                preds[(fm, tm)] = p
        lines.append(f"\n== {tag} ==")
        for pname in ("all", "conc", "disc", "disc_full"):
            left, right = pair_sets[pname]
            if len(left) == 0:
                continue
            o44 = _pair_outcomes(preds[(a, a)], targets[a], left, right)
            o144 = _pair_outcomes(preds[(b, a)], targets[a], left, right)
            o1414 = _pair_outcomes(preds[(b, b)], targets[b], left, right)
            o414 = _pair_outcomes(preds[(a, b)], targets[b], left, right)
            S, ci95, ci90, pval = _boot_S(o44 - o144, o1414 - o414, left, right, len(ids), rng)
            lines.append(
                f"  {pname:9s} ({len(left):6d}): {na} self={o44.mean():.3f} other={o144.mean():.3f} ({(o44-o144).mean():+.3f})"
                f" | {nb} self={o1414.mean():.3f} other={o414.mean():.3f} ({(o1414-o414).mean():+.3f})"
                f" | S={S:+.4f} 95%[{ci95[0]:+.4f},{ci95[1]:+.4f}] 90%[{ci90[0]:+.4f},{ci90[1]:+.4f}] p={pval:.3f}"
            )

    X_stack = {m: np.stack([acts[m][i] for i in ids]) for m in models}
    for slot, depth in enumerate(("25%", "50%", "75%")):
        eval_feature_set(f"activations {depth} -> raw {variant}", {m: X_stack[m][:, slot, :] for m in models}, Y)
    X_cat = {m: X_stack[m].reshape(len(ids), -1) for m in models}
    eval_feature_set(f"activations concat (25+50+75%) -> raw {variant}", X_cat, Y)
    eval_feature_set(f"activations concat -> {variant} residualized on loss+gnorm", X_cat, Y_resid)
    eval_feature_set(f"loss+gnorm only -> raw {variant}", loss_gn, Y)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gradlabels", type=Path)
    parser.add_argument("--norm", default="sum")
    parser.add_argument("--variant", default="adam")
    parser.add_argument("--models", default=",".join(MODELS))
    args = parser.parse_args()
    print(run(args.gradlabels, args.norm, args.variant, [m.strip() for m in args.models.split(",")]))


if __name__ == "__main__":
    main()
