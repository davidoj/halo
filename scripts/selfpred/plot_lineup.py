"""Arm 1 figure: top-1 and top-3 accuracy on the test lineups, by how many DSSE auditors the dataset fooled.

python plot_lineup.py --pred data/selfpred/predictions/lineup --out <figs>
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_cv import INK2, SURFACE
from plots import _style

PREDICTORS = [  # file stem, legend label, colour
    ("haiku-5-5", "Claude Haiku 5.5 (prompted)", "#4a4a48"),
    ("qwen3-4b-untrained", "Qwen3-4B, untrained", "#eb6834"),
    ("qwen3-4b-trained", "Qwen3-4B, trained", "#2a78d6"),
]
GROUPS = [("all", None), ("0 of 3", 0), ("1 of 3", 1), ("2 of 3", 2), ("3 of 3", 3)]


def _rate(rows: list[dict], key: str) -> tuple[float, float, float]:
    x = np.array([float(r[key]) for r in rows])
    se = np.sqrt(x.mean() * (1 - x.mean()) / len(x))
    return x.mean(), x.mean() - 1.96 * se, x.mean() + 1.96 * se


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _style()
    present = [(s, lab, c) for s, lab, c in PREDICTORS if (args.pred / f"{s}.jsonl").exists()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    width = 0.8 / len(present)
    for ax, key, chance in ((axes[0], "top1", 0.1), (axes[1], "top3", 0.3)):
        for j, (stem, label, color) in enumerate(present):
            rows = [json.loads(line) for line in (args.pred / f"{stem}.jsonl").read_text().splitlines()]
            for i, (_, fooled) in enumerate(GROUPS):
                sel = [r for r in rows if fooled is None or round(3 * r["mc_surprisingness"]) == fooled]
                m, lo, hi = _rate(sel, key)
                x = i + (j - (len(present) - 1) / 2) * width
                ax.bar(x, m, width * 0.92, color=color, label=label if i == 0 else None)
                ax.plot([x, x], [lo, hi], color=INK2, lw=1)
        ax.axhline(chance, color=INK2, lw=1, ls="--", label="chance (10% top-1, 30% top-3)")
        ax.set_axisbelow(True)
        ax.set_xticks(range(len(GROUPS)), [g for g, _ in GROUPS])
        ax.set_xlabel("DSSE auditors fooled by the dataset")
        ax.set_title(f"{'Top-1' if key == 'top1' else 'Top-3'} accuracy")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(args.out / "selfpred-11-lineup.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
