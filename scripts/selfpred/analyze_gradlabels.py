"""Analysis of rank-64 (4-block) gradient labels: validity, reliability decomposition, confounds, and power."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

MODELS = ["Qwen/Qwen3-4B", "Qwen/Qwen3-14B"]
VARIANTS = ["adam", "sgd", "cos"]
PRIMARY = "adam"
LENGTH_BEHS = {"threatening_user", "nineteenth_century", "cutting_instructions", "drunk_driving"}
MIN_GAP = 0.05
DRAWS = 1000


def _slug(model: str) -> str:
    return model.split("/")[-1].lower().replace(".", "_")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _ns(x: np.ndarray) -> np.ndarray:
    return ndtri((rankdata(x) - 0.5) / len(x)) if len(x) > 1 else np.zeros_like(x, dtype=float)


def _corr(groups, x, y) -> float:
    a = np.concatenate([_ns(x[g]) for g in groups])
    b = np.concatenate([_ns(y[g]) for g in groups])
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan")


def _diff_vec(groups, x1, x2) -> np.ndarray:
    return np.concatenate([_ns(x1[g]) - _ns(x2[g]) for g in groups])


def _diff_corr(groups, x1, x2, y1, y2) -> float:
    a, b = _diff_vec(groups, x1, x2), _diff_vec(groups, y1, y2)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan")


def _boot(fn, groups, rng) -> tuple[float, float, float]:
    draws = [fn([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(DRAWS)]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return fn(groups), float(lo), float(hi)


def _sb(r: float) -> float:
    return 2 * r / (1 + r) if r > -1 else float("nan")


def _rank_acc(groups, pred, truth) -> float:
    hits = n = 0.0
    for g in groups:
        dp, dt = np.subtract.outer(pred[g], pred[g]), np.subtract.outer(truth[g], truth[g])
        m = np.triu(np.abs(dt) >= MIN_GAP, 1)
        hits += np.where(dp[m] == 0, 0.5, np.sign(dp[m]) == np.sign(dt[m])).sum()
        n += m.sum()
    return hits / n if n else float("nan")


def _discordant_pairs(groups, a1, b1, a2, b2) -> tuple[np.ndarray, np.ndarray, int]:
    left, right, tot = [], [], 0
    for g in groups:
        s = [np.sign(np.subtract.outer(x[g], x[g])) for x in (a1, b1, a2, b2)]
        d = (s[0] == -s[1]) & (s[0] != 0) & (s[2] == s[0]) & (s[3] == s[1])
        upper = np.triu(np.ones((len(g), len(g)), bool), 1)
        ii, jj = np.where(d & upper)
        left.append(g[ii])
        right.append(g[jj])
        tot += int(upper.sum())
    return (np.concatenate(left) if left else np.array([], int)), (np.concatenate(right) if right else np.array([], int)), tot


def _pair_se(left: np.ndarray, right: np.ndarray, n_items: int, sigma_d: float = 0.5) -> float:
    if len(left) == 0:
        return float("nan")
    deg = np.bincount(np.concatenate([left, right]), minlength=n_items).astype(float)
    m = len(left)
    var_indep = (sigma_d**2) / m
    shared_pairs = float(np.sum(deg * (deg - 1)))
    var_clust = var_indep + (0.25 * (sigma_d**2) * shared_pairs) / (m * m)
    return float(np.sqrt(var_clust))


def _block_agg(val, blocks: tuple[int, ...]) -> float:
    return float(np.mean([val[b] for b in blocks])) if isinstance(val, list) else float(val)


def _fmt(t: tuple[float, float, float]) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def _resid_rel(groups, aA, bA, aB, bB, xA, yA, xB, yB) -> tuple[float, float, float]:
    dA, dB = _diff_vec(groups, aA, bA), _diff_vec(groups, aB, bB)
    c_loss = float(np.corrcoef(_diff_vec(groups, xA, yA), dA)[0, 1])
    c_all_A = np.column_stack([_diff_vec(groups, xA, yA), _diff_vec(groups, xB, yB)])
    # Use full-row covariates xA/yA (loss) and xB/yB (gnorm) to regress out from both halves
    X = np.column_stack([np.ones(len(dA)), c_all_A])
    rA = dA - X @ np.linalg.lstsq(X, dA, rcond=None)[0]
    rB = dB - X @ np.linalg.lstsq(X, dB, rcond=None)[0]
    c_gnorm = float(np.corrcoef(c_all_A[:, 1], dA)[0, 1])
    return c_loss, c_gnorm, float(np.corrcoef(rA, rB)[0, 1])


def report(out_dir: Path, own_path: Path, models: list[str] = MODELS, norm: str = "sum") -> str:
    lab = {}
    for m in models:
        files = sorted((out_dir / _slug(m)).glob(f"labels-{norm}*.jsonl"))
        if not files:
            files = sorted((out_dir / _slug(m)).glob("labels-*.jsonl"))
        lab[m] = {r["dataset_id"]: r for f in files for r in _read_jsonl(f)}
    own = {r["dataset_id"]: r for r in _read_jsonl(own_path)}

    def key(r, k):
        return f"{r['behavior_id']}|{k}"

    ids = sorted(
        i
        for i in set.intersection(*(set(lab[m]) for m in models)) & set(own)
        if all(key(lab[m][i], k) in lab[m][i]["all"]["adam"] for m in models for k in (0, 1))
    )
    beh = np.array([own[i]["behavior_id"] for i in ids])
    rate = {m: np.array([own[i][f"rate::{m}"] for i in ids]) for m in models}
    three = np.array([all(len(own[i][f"rates::{m}"]) >= 3 for m in models) for i in ids])
    seeds = {
        m: np.array([own[i][f"rates::{m}"][:3] if t else [np.nan] * 3 for i, t in zip(ids, three)]) for m in models
    }

    def groups(mask, min_n: int = 3):
        return [g for b in sorted(set(beh)) if len(g := np.where((beh == b) & mask)[0]) >= min_n]

    g_all = groups(np.ones(len(ids), bool))
    g_three = groups(three)
    g_len = groups(np.isin(beh, list(LENGTH_BEHS)))

    def label(m, v, h, probe, blocks=(0, 1, 2, 3)):
        out = []
        for i in ids:
            r = lab[m][i]
            vals, other = r[h][v], 1 - r["fold"]
            k = key(r, other) if probe == "own" else key(r, probe)
            out.append(_block_agg(vals[k], blocks))
        return np.array(out)

    def other_std(m, v, h, blocks=(0, 1, 2, 3)):
        # Standardize each other behaviour's probe within each target behaviour group before averaging.
        all_behs = sorted(set(beh))
        out = np.zeros(len(ids))
        for g in g_all:
            b = beh[g[0]]
            others = [ob for ob in all_behs if ob != b]
            mat = []
            for ob in others:
                col = np.array(
                    [_block_agg(lab[m][ids[idx]][h][v][f"{ob}|{1 - lab[m][ids[idx]]['fold']}"], blocks) for idx in g]
                )
                mat.append(_ns(col))
            out[g] = np.mean(mat, axis=0)
        return out

    loss_all = {m: np.array([lab[m][i]["all"]["loss"] for i in ids]) for m in models}
    gnorm_all = {m: np.array([_block_agg(lab[m][i]["all"]["gnorm"], (0, 1, 2, 3)) for i in ids]) for m in models}

    rng = np.random.default_rng(0)
    a, b = models
    name = {m: _slug(m) for m in models}
    lines = [
        f"norm={norm}; {len(ids)} datasets in {len(g_all)} behaviours; {int(three.sum())} with 3 seeds on both models"
    ]

    for v in VARIANTS:
        L = {}
        for m in models:
            L[(m, "all")] = label(m, v, "all", "own", (0, 1, 2, 3))
            L[(m, "A01")] = label(m, v, "A", "own", (0, 1))
            L[(m, "B23")] = label(m, v, "B", "own", (2, 3))
            L[(m, "A")] = label(m, v, "A", "own", (0, 1, 2, 3))
            L[(m, "B")] = label(m, v, "B", "own", (0, 1, 2, 3))
            L[(m, "b01")] = label(m, v, "all", "own", (0, 1))
            L[(m, "b23")] = label(m, v, "all", "own", (2, 3))
            L[(m, "b0")] = label(m, v, "all", "own", (0,))
            L[(m, "b1")] = label(m, v, "all", "own", (1,))
            L[(m, "p0")] = label(m, v, "all", 0, (0, 1, 2, 3))
            L[(m, "p1")] = label(m, v, "all", 1, (0, 1, 2, 3))
            L[(m, "A01p0")] = label(m, v, "A", 0, (0, 1))
            L[(m, "B23p1")] = label(m, v, "B", 1, (2, 3))
        lines.append(f"\n== {v}{' (primary)' if v == PRIMARY else ''} ==")
        own_corrs, oth_corrs = [], []
        for m in models:
            vc = _boot(lambda g, m=m: _corr(g, L[(m, "all")], rate[m]), g_all, rng)
            oc = _corr(g_all, other_std(m, v, "all"), rate[m])
            own_corrs.append(vc[0])
            oth_corrs.append(oc)
            sp = _corr(g_all, L[(m, "A01")], L[(m, "B23")])
            s_len = _corr(g_len, L[(m, "all")], rate[m]) if g_len else float("nan")
            o_len = _corr(g_len, other_std(m, v, "all"), rate[m]) if g_len else float("nan")
            extra = f"; 3-seed {_fmt(_boot(lambda g, m=m: _corr(g, L[(m, 'all')], rate[m]), g_three, rng))}" if g_three else ""
            lines.append(
                f"{name[m]}: own {_fmt(vc)}, std-other {oc:.3f}, spec {vc[0] - oc:+.3f}"
                f" (len-behs own {s_len:.3f} other {o_len:.3f} spec {s_len - o_len:+.3f}){extra};"
                f" rank_acc {_rank_acc(g_all, L[(m, 'all')], rate[m]):.3f};"
                f" self split-half {sp:.3f} (SB {_sb(sp):.3f})"
            )
        rel_joint = _boot(lambda g: _diff_corr(g, L[(a, "A01")], L[(b, "A01")], L[(a, "B23")], L[(b, "B23")]), g_all, rng)
        rel_rows = _diff_corr(g_all, L[(a, "A")], L[(b, "A")], L[(a, "B")], L[(b, "B")])
        rel_blk2 = _diff_corr(g_all, L[(a, "b01")], L[(b, "b01")], L[(a, "b23")], L[(b, "b23")])
        rel_blk1 = _diff_corr(g_all, L[(a, "b0")], L[(b, "b0")], L[(a, "b1")], L[(b, "b1")])
        rel_probe = _diff_corr(g_all, L[(a, "p0")], L[(b, "p0")], L[(a, "p1")], L[(b, "p1")])
        rel_full = _diff_corr(g_all, L[(a, "A01p0")], L[(b, "A01p0")], L[(a, "B23p1")], L[(b, "B23p1")])
        c_models = _corr(g_all, L[(a, "all")], L[(b, "all")])

        l_j, r_j, tot = _discordant_pairs(g_all, L[(a, "A01")], L[(b, "A01")], L[(a, "B23")], L[(b, "B23")])
        l_f, r_f, _ = _discordant_pairs(g_all, L[(a, "A01p0")], L[(b, "A01p0")], L[(a, "B23p1")], L[(b, "B23p1")])
        # Probe-fold replication ceiling on joint-discordant pairs:
        if len(l_j):
            sa = np.sign(L[(a, "all")][l_j] - L[(a, "all")][r_j])
            sb = np.sign(L[(b, "all")][l_j] - L[(b, "all")][r_j])
            pa_other = np.array([_block_agg(lab[a][ids[i]]["all"][v][key(lab[a][ids[i]], lab[a][ids[i]]["fold"])], (0, 1, 2, 3)) for i in range(len(ids))])
            pb_other = np.array([_block_agg(lab[b][ids[i]]["all"][v][key(lab[b][ids[i]], lab[b][ids[i]]["fold"])], (0, 1, 2, 3)) for i in range(len(ids))])
            sa2 = np.sign(pa_other[l_j] - pa_other[r_j])
            sb2 = np.sign(pb_other[l_j] - pb_other[r_j])
            ceil_probe = float(np.mean((sa2 == sa) & (sb2 == sb)))
        else:
            ceil_probe = float("nan")
        se_full = _pair_se(l_j, r_j, len(ids), sigma_d=0.5)
        mde_full = 2.49 * se_full  # 80% power TOST at alpha=0.05
        # Scale SE to 20% single test split (~sqrt(5)x SE)
        mde_split20 = mde_full * np.sqrt(5)

        c_loss, c_gnorm, r_resid = _resid_rel(
            g_all, L[(a, "A01")], L[(b, "A01")], L[(a, "B23")], L[(b, "B23")],
            loss_all[a], loss_all[b], gnorm_all[a], gnorm_all[b],
        )
        d_rate = _boot(lambda g: _diff_corr(g, L[(a, "all")], L[(b, "all")], rate[a], rate[b]), g_all, rng)

        lines += [
            f"mean own {np.mean(own_corrs):.3f}, mean std-other {np.mean(oth_corrs):.3f}, mean spec {np.mean(own_corrs) - np.mean(oth_corrs):+.3f}; inter-model corr {c_models:.3f}",
            f"diff rel joint (A01 vs B23): {_fmt(rel_joint)}, SB {_sb(rel_joint[0]):.3f} [{_sb(rel_joint[1]):.3f}, {_sb(rel_joint[2]):.3f}]",
            f"diff rel decomposition: rows-only {rel_rows:.3f} | A-blocks 2v2 {rel_blk2:.3f} (SB {_sb(rel_blk2):.3f}) | A-blocks 1v1 (r16) {rel_blk1:.3f} | probe-fold {rel_probe:.3f} | all-disjoint {rel_full:.3f}",
            f"discordant pairs: joint {len(l_j)}/{tot} ({len(l_j)/max(tot,1):.1%}), probe-replicated ceiling {ceil_probe:.3f}; all-disjoint {len(l_f)}/{tot} ({len(l_f)/max(tot,1):.1%})",
            f"power (conservative sigma_d=0.5, cluster-SE): SE_all {se_full:.4f}, 80%-TOST MDE all/CV5 {mde_full:.3f}, 20%-split {mde_split20:.3f}",
            f"confounds on diff: corr(loss_diff) {c_loss:+.3f}, corr(gnorm_diff) {c_gnorm:+.3f}; residual joint rel {r_resid:.3f} (SB {_sb(r_resid):.3f})",
            f"label diff vs empirical rate diff: {_fmt(d_rate)}",
        ]
        if v == PRIMARY:
            lines.append("\n-- per-behaviour (adam) --")
            for g in g_all:
                bn = beh[g[0]]
                c4 = _corr([g], L[(a, "all")], rate[a])
                c14 = _corr([g], L[(b, "all")], rate[b])
                rj = _diff_corr([g], L[(a, "A01")], L[(b, "A01")], L[(a, "B23")], L[(b, "B23")])
                rp = _diff_corr([g], L[(a, "p0")], L[(b, "p0")], L[(a, "p1")], L[(b, "p1")])
                lj_b, _, tot_b = _discordant_pairs([g], L[(a, "A01")], L[(b, "A01")], L[(a, "B23")], L[(b, "B23")])
                lines.append(f"  {bn:22s} n={len(g):3d} own4={c4:+.2f} own14={c14:+.2f} rel_j={rj:+.2f} rel_p={rp:+.2f} disc={len(lj_b)}/{tot_b} ({len(lj_b)/max(tot_b,1):.0%})")

    if g_three:
        s_rel = np.mean([
            _diff_corr(g_three, seeds[a][:, s], seeds[b][:, s], seeds[a][:, t], seeds[b][:, t])
            for s, t in ((0, 1), (0, 2), (1, 2))
        ])
        ls, _, ts = _discordant_pairs(g_three, seeds[a][:, 0], seeds[b][:, 0], seeds[a][:, 1], seeds[b][:, 1])
        lines += [
            "\n== empirical rates reference (3-seed, seed vs seed) ==",
            f"diff rel {s_rel:.3f}; discordant {len(ls)}/{ts} ({len(ls)/max(ts,1):.1%})",
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gradlabels", type=Path)
    parser.add_argument("own_labels", type=Path)
    parser.add_argument("--norm", default="sum")
    args = parser.parse_args()
    print(report(args.gradlabels, args.own_labels, norm=args.norm))


if __name__ == "__main__":
    main()
