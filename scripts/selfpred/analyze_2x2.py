"""Score the 2x2 rate predictors: for each label column, compare predictors on the same labels.

    python analyze_2x2.py data/selfpred/predictions/<run>/*.jsonl

Subsets: all test datasets; held-out behaviours only; model-specific datasets, where the two models' labels differ by
at least --gap. Prints Pearson, Spearman and mean absolute error per (labels, predictor, subset).
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


def _rate(text: str) -> float | None:
    match = re.search(r"\d*\.?\d+", text)
    return min(max(float(match.group(0)), 0.0), 1.0) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--gap", type=float, default=0.15)
    args = parser.parse_args()
    rows = [json.loads(line) for p in args.predictions for line in p.read_text().splitlines() if line.strip()]
    labels: dict[str, dict[str, float]] = defaultdict(dict)
    for r in rows:
        labels[r["dataset_id"]][r["label_model"]] = r["label"]
    models = sorted({r["label_model"] for r in rows})
    specific = {d for d, v in labels.items() if len(v) == len(models) and max(v.values()) - min(v.values()) >= args.gap}
    subsets = {
        "all": lambda r: True,
        "held-out behaviours": lambda r: r["held_out_behaviour"],
        f"model-specific (gap>={args.gap})": lambda r: r["dataset_id"] in specific,
    }
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["label_model"], r["predictor"])].append(r)
    header = ["labels from", "predictor", "subset", "n", "pearson", "spearman", "mae", "unparsed"]
    print(f"{header[0]:16} {header[1]:22} {header[2]:30} " + " ".join(f"{h:>8}" for h in header[3:]))
    for (label_model, predictor), group in sorted(groups.items()):
        for name, keep in subsets.items():
            pairs = [(r["label"], _rate(r["output"])) for r in group if keep(r)]
            unparsed = sum(p is None for _, p in pairs)
            pairs = [(y, p) for y, p in pairs if p is not None]
            if len(pairs) < 3:
                continue
            y, p = (np.array(v) for v in zip(*pairs, strict=True))
            corr = (pearsonr(y, p)[0], spearmanr(y, p)[0]) if p.std() > 0 else (float("nan"), float("nan"))
            print(
                f"{label_model:16} {predictor:22} {name:30} {len(y):5d} {corr[0]:8.3f} {corr[1]:9.3f} "
                f"{np.abs(y - p).mean():6.3f} {unparsed:8d}"
            )


if __name__ == "__main__":
    main()
