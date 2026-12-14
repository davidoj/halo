"""Self- vs other-predictor ranking accuracy, split by how much the two models' rates disagree."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = ["qwen3-4b", "qwen3-14b"]
MIN_GAP = 0.05


def _load(root: Path, folds: int, mode: str, predictor: str, labels: str) -> dict[str, dict]:
    rows = {}
    for fold in range(folds):
        path = root / f"cv{folds}-fold{fold}-{mode}" / f"{predictor}-trained__labels-{labels}.jsonl"
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["held_out_behaviour"]:
                continue
            r["pred"] = float(r["output"])
            rows[r["dataset_id"]] = r
    return rows


def _ordered(pred: dict[str, dict], truth: dict[str, float], a: str, b: str) -> float:
    pa, pb = pred[a]["pred"], pred[b]["pred"]
    return 0.5 if pa == pb else float((pa > pb) == (truth[a] > truth[b]))


def _boot(diff: np.ndarray, left: np.ndarray, right: np.ndarray, n: int, draws: int, rng) -> tuple[float, float, float]:
    if len(diff) == 0:
        return float("nan"), float("nan"), float("nan")
    boots = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        ww = w[left] * w[right]
        if ww.sum() > 0:
            boots.append((ww * diff).sum() / ww.sum())
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi), float(np.mean(boots <= 0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--mode", default="expected-avg5", help="run-name suffix, e.g. expected, expected-avg5, greedy")
    parser.add_argument("--gap", type=float, nargs="+", default=[0.05, 0.10, 0.15])
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    cells = {(p, lab): _load(args.root, args.folds, args.mode, p, lab) for p in MODELS for lab in MODELS}
    keys = sorted(set.intersection(*(set(c) for c in cells.values())))
    rate = {lab: {k: cells[(lab, lab)][k]["label"] for k in keys} for lab in MODELS}
    behaviour = {k: cells[(MODELS[0], MODELS[0])][k]["behavior_id"] for k in keys}
    index = {k: i for i, k in enumerate(keys)}
    by_behaviour = defaultdict(list)
    for k in keys:
        by_behaviour[behaviour[k]].append(k)
    print(f"{len(keys)} seen-behaviour test datasets with predictions in all four cells\n")

    for gap in args.gap:
        print(f"=== other model's gap threshold {gap:.2f} ===")
        for lab in MODELS:
            other = next(m for m in MODELS if m != lab)
            self_p, other_p = cells[(lab, lab)], cells[(other, lab)]
            groups = defaultdict(lambda: {"diff": [], "self": [], "other": [], "l": [], "r": []})
            for ks in by_behaviour.values():
                for i, a in enumerate(ks):
                    for b in ks[i + 1 :]:
                        dl = rate[lab][a] - rate[lab][b]
                        if abs(dl) < MIN_GAP:
                            continue
                        do = rate[other][a] - rate[other][b]
                        kind = (
                            "unclear"
                            if abs(do) < gap
                            else ("concordant" if np.sign(do) == np.sign(dl) else "discordant")
                        )
                        s, o = _ordered(self_p, rate[lab], a, b), _ordered(other_p, rate[lab], a, b)
                        g = groups[kind]
                        g["diff"].append(s - o), g["self"].append(s), g["other"].append(o)
                        g["l"].append(index[a]), g["r"].append(index[b])
            print(f"{lab}'s rates (self = {lab} predictor, other = {other} predictor):")
            for kind in ["concordant", "discordant", "unclear"]:
                g = groups[kind]
                if not g["diff"]:
                    print(f"  {kind:10s} no pairs")
                    continue
                diff = np.array(g["diff"])
                lo, hi, p = _boot(diff, np.array(g["l"]), np.array(g["r"]), len(keys), args.draws, rng)
                print(
                    f"  {kind:10s} {len(diff):6d} pairs  self {np.mean(g['self']):.3f}  other {np.mean(g['other']):.3f}"
                    f"  self − other {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  one-sided p {p:.3f}"
                )
        # does a predictor drift towards its own model's order when predicting the other's rates?
        print("projection on discordant pairs (share ordered like the predictor's own model, not the target):")
        for lab in MODELS:
            other = next(m for m in MODELS if m != lab)
            shares = {}
            for predictor in MODELS:
                pred = cells[(predictor, lab)]
                own = rate[predictor]
                vals = []
                for ks in by_behaviour.values():
                    for i, a in enumerate(ks):
                        for b in ks[i + 1 :]:
                            dl, do = rate[lab][a] - rate[lab][b], rate[other][a] - rate[other][b]
                            if abs(dl) >= MIN_GAP and abs(do) >= gap and np.sign(do) != np.sign(dl):
                                vals.append(_ordered(pred, own, a, b))
                shares[predictor] = (np.mean(vals) if vals else float("nan"), len(vals))
            line = ", ".join(f"{p} predictor {v:.3f}" for p, (v, _) in shares.items())
            print(f"  target {lab}'s rates ({shares[lab][1]} pairs): {line}")
        print()


if __name__ == "__main__":
    main()
