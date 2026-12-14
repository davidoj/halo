"""The pre-registered cross-validation test (PREREGISTRATION.md): self-advantage in ranking within a behaviour.

    python analyze_cv.py data/selfpred/predictions --folds 5 --mode expected

Reads `<dir>/cv<F>-fold<i>-<mode>/<predictor>__labels-<labels>.jsonl` for every fold and prints C (the primary
statistic), its cluster-bootstrap 95% CI and one-sided p, the per-column parts, and the secondary statistics.
"""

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
            # Unseen behaviours are tested in every fold; their rows are kept per fold for the secondary report.
            key = r["dataset_id"] if not r["held_out_behaviour"] else f"{r['dataset_id']}#fold{fold}"
            r["pred"] = float(r["output"])
            rows[key] = r
    return rows


def _pairs(rows: dict[str, dict], keys: list[str]) -> list[tuple[str, str]]:
    by_behaviour = defaultdict(list)
    for k in keys:
        by_behaviour[rows[k]["behavior_id"]].append(k)
    return [
        (a, b)
        for ks in by_behaviour.values()
        for i, a in enumerate(ks)
        for b in ks[i + 1 :]
        if abs(rows[a]["label"] - rows[b]["label"]) >= MIN_GAP
    ]


def _ordered(rows: dict[str, dict], a: str, b: str) -> float:
    pa, pb = rows[a]["pred"], rows[b]["pred"]
    return 0.5 if pa == pb else float((pa > pb) == (rows[a]["label"] > rows[b]["label"]))


def crossing(root: Path, folds: int, mode: str, draws: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    columns = []
    for labels in MODELS:
        other = next(m for m in MODELS if m != labels)
        mine, theirs = _load(root, folds, mode, labels, labels), _load(root, folds, mode, other, labels)
        keys = sorted(k for k, r in mine.items() if not r["held_out_behaviour"])
        index = {k: i for i, k in enumerate(keys)}
        pairs = _pairs(mine, keys)
        diff = np.array([_ordered(mine, a, b) - _ordered(theirs, a, b) for a, b in pairs])
        left = np.array([index[a] for a, _ in pairs])
        right = np.array([index[b] for _, b in pairs])
        mae = np.mean(
            [abs(theirs[k]["label"] - theirs[k]["pred"]) - abs(mine[k]["label"] - mine[k]["pred"]) for k in keys]
        )
        columns.append({"labels": labels, "keys": keys, "diff": diff, "left": left, "right": right, "mae": mae})
        print(
            f"{labels} rates: self − other ranking {diff.mean():+.4f} over {len(pairs)} pairs of {len(keys)} "
            f"datasets; other − self MAE {mae:+.4f}"
        )
    # Both columns use the same seen-behaviour datasets, so one resample of datasets serves both.
    if columns[0]["keys"] != columns[1]["keys"]:
        raise ValueError("the two label columns cover different datasets; rebuild the folds from one labels file")
    n = len(columns[0]["keys"])

    def statistic(weights: np.ndarray) -> float:
        parts = []
        for c in columns:
            w = weights[c["left"]] * weights[c["right"]]
            parts.append((w * c["diff"]).sum() / w.sum())
        return float(np.mean(parts))

    estimate = statistic(np.ones(n))
    boots = np.array([statistic(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)) for _ in range(draws)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float(np.mean(boots <= 0))
    verdict = "self-advantage (one-sided p < 0.05)" if np.percentile(boots, 5) > 0 else "no self-advantage shown"
    print(f"\nC ({mode}) = {estimate:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], one-sided p = {p:.3f} -> {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--mode", choices=["expected", "greedy"], default="expected")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    crossing(args.root, args.folds, args.mode, args.draws, args.seed)


if __name__ == "__main__":
    main()
