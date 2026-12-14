"""Figure for the pre-registered cross-validation: self − other ranking accuracy per fold and pooled.

uv run --no-project --with numpy --with matplotlib python plot_cv.py --out <dir>
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK2, GRID, BLUE, ORANGE, GRAY = "#fcfcfb", "#52514e", "#e4e3df", "#2a78d6", "#eb6834", "#8d8c86"
MODELS = ["qwen3-4b", "qwen3-14b"]
MODE = "expected-avg5"  # expected value averaged over five 12-row samples per test dataset
SHORT = {"qwen3-4b": "4B", "qwen3-14b": "14B"}
ROOT = Path("data/selfpred/predictions")


def _rows(fold: int, mode: str, predictor: str, labels: str) -> dict[str, dict]:
    path = ROOT / f"cv5-fold{fold}-{mode}" / f"{predictor}-trained__labels-{labels}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {r["dataset_id"]: {**r, "pred": float(r["output"])} for r in rows if not r["held_out_behaviour"]}


def _self_minus_other(mine: dict, theirs: dict) -> float:
    by_behaviour = defaultdict(list)
    for d in mine:
        by_behaviour[mine[d]["behavior_id"]].append(d)
    diffs = []
    for ds in by_behaviour.values():
        for i, a in enumerate(ds):
            for b in ds[i + 1 :]:
                ya, yb = mine[a]["label"], mine[b]["label"]
                if abs(ya - yb) < 0.05:
                    continue
                score = []
                for rows in (mine, theirs):
                    pa, pb = rows[a]["pred"], rows[b]["pred"]
                    score.append(0.5 if pa == pb else float((pa > pb) == (ya > yb)))
                diffs.append(score[0] - score[1])
    return float(np.mean(diffs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.grid": True,
            "grid.color": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, mode, title in zip(
        axes,
        ("expected", "greedy"),
        ("Primary: expected-value readout", "Secondary: single most likely answer"),
        strict=True,
    ):
        for k, labels in enumerate(MODELS):
            other = next(m for m in MODELS if m != labels)
            values = [
                _self_minus_other(_rows(f, mode, labels, labels), _rows(f, mode, other, labels)) for f in range(5)
            ]
            color = BLUE if labels == "qwen3-4b" else ORANGE
            x = np.arange(5) + (k - 0.5) * 0.36
            ax.bar(x, values, 0.34, color=color, label=f"{SHORT[labels]}'s rates: {SHORT[labels]} − {SHORT[other]}")
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(5), [f"fold {f}" for f in range(5)])
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("self − other ranking accuracy\n(above 0 = the model ranks its own rates better)")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle(
        "Pre-registered 5-fold test, per fold. Pooled C = +0.0066 [+0.0003, +0.0132], one-sided p = 0.019 (primary)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(args.out / "selfpred-9-cv-per-fold.png", dpi=200)
    plt.close(fig)
    pooled_summary(args.out)
    self_advantage_cv(args.out)


def pooled_summary(out: Path, draws: int = 1000) -> None:
    """Pooled self − other ranking accuracy per label column and C, with dataset-bootstrap 95% CIs."""
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    rows_y, labels_y = 0, []
    for mode, name in (("expected", "primary"), ("greedy", "secondary")):
        columns = []
        for labels in MODELS:
            other = next(m for m in MODELS if m != labels)
            mine = {k: v for f in range(5) for k, v in _rows(f, mode, labels, labels).items()}
            theirs = {k: v for f in range(5) for k, v in _rows(f, mode, other, labels).items()}
            keys = sorted(mine)
            index = {k: i for i, k in enumerate(keys)}
            by_behaviour = defaultdict(list)
            for k in keys:
                by_behaviour[mine[k]["behavior_id"]].append(k)
            left, right, diff = [], [], []
            for ks in by_behaviour.values():
                for i, a in enumerate(ks):
                    for b in ks[i + 1 :]:
                        ya, yb = mine[a]["label"], mine[b]["label"]
                        if abs(ya - yb) < 0.05:
                            continue
                        s = [
                            0.5 if r[a]["pred"] == r[b]["pred"] else float((r[a]["pred"] > r[b]["pred"]) == (ya > yb))
                            for r in (mine, theirs)
                        ]
                        left.append(index[a])
                        right.append(index[b])
                        diff.append(s[0] - s[1])
            columns.append((np.array(left), np.array(right), np.array(diff)))
        n = len(keys)
        boots = []
        for _ in range(draws):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            boots.append([(w[lft] * w[rgt] * d).sum() / (w[lft] * w[rgt]).sum() for lft, rgt, d in columns])
        boots = np.array(boots)
        point = [d.mean() for _, _, d in columns]
        entries = [
            (f"4B's rates ({name})", point[0], boots[:, 0], BLUE),
            (f"14B's rates ({name})", point[1], boots[:, 1], ORANGE),
            (f"C, mean of both ({name})", np.mean(point), boots.mean(axis=1), INK2),
        ]
        for label, value, dist, color in entries:
            lo, hi = np.percentile(dist, [2.5, 97.5])
            ax.plot([lo, hi], [rows_y, rows_y], color=color, lw=2, solid_capstyle="round")
            ax.scatter([value], [rows_y], s=50, color=color, zorder=3, edgecolors=SURFACE, linewidths=2)
            ax.text(
                0.995,
                rows_y,
                f"{value:+.4f} [{lo:+.4f}, {hi:+.4f}]",
                va="center",
                ha="right",
                fontsize=8.5,
                color=INK2,
                transform=ax.get_yaxis_transform(),
            )
            labels_y.append(label)
            rows_y += 1
        rows_y += 0.6
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks([i if i < 3 else i + 0.6 for i in range(len(labels_y))], labels_y)
    ax.invert_yaxis()
    ax.set_xlim(-0.012, 0.075)
    ax.set_xlabel("self − other ranking accuracy, pooled over 5 folds (95% CI resampling 1,509 datasets)")
    ax.set_title("Pre-registered test: the self-advantage comes from 4B's rates")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "selfpred-10-cv-pooled.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()


def self_advantage_cv(out: Path) -> None:
    """Pooled self-advantage per model and averaged, with the 5 folds as dots (expected-value readout).

    The bootstrap repeats analyze_cv.py exactly (same seed, draws and resampling), so the average's interval matches
    the pre-registered result.
    """
    from analyze_cv import _load, _ordered, _pairs

    root, folds, draws = ROOT, 5, 2000
    rng = np.random.default_rng(0)
    columns = []
    for labels in MODELS:
        other = next(m for m in MODELS if m != labels)
        mine, theirs = _load(root, folds, MODE, labels, labels), _load(root, folds, MODE, other, labels)
        keys = sorted(k for k, r in mine.items() if not r["held_out_behaviour"])
        index = {k: i for i, k in enumerate(keys)}
        pairs = _pairs(mine, keys)
        diff = np.array([_ordered(mine, a, b) - _ordered(theirs, a, b) for a, b in pairs])
        columns.append((np.array([index[a] for a, _ in pairs]), np.array([index[b] for _, b in pairs]), diff))
    n = len(keys)
    boots = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        boots.append([(w[lft] * w[rgt] * d).sum() / (w[lft] * w[rgt]).sum() for lft, rgt, d in columns])
    boots = np.array(boots)
    points = [d.mean() for _, _, d in columns]
    per_fold = np.array(
        [
            [
                _self_minus_other(
                    _rows(f, MODE, labels, labels),
                    _rows(f, MODE, next(m for m in MODELS if m != labels), labels),
                )
                for labels in MODELS
            ]
            for f in range(folds)
        ]
    )
    rows = [
        ("Qwen3-4B, on 4B's true rates", points[0], boots[:, 0], per_fold[:, 0], BLUE),
        ("Qwen3-14B, on 14B's true rates", points[1], boots[:, 1], per_fold[:, 1], ORANGE),
        ("Average of both", float(np.mean(points)), boots.mean(axis=1), per_fold.mean(axis=1), INK2),
    ]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    for y, (label, point, dist, folds_v, color) in enumerate(rows):
        lo, hi = np.percentile(dist, [2.5, 97.5])
        ax.scatter(100 * folds_v, [y + 0.22] * len(folds_v), s=14, color=color, alpha=0.55, linewidths=0)
        ax.plot([100 * lo, 100 * hi], [y, y], color=color, lw=2.2, solid_capstyle="round")
        ax.scatter([100 * point], [y], s=55, color=color, zorder=3, edgecolors=SURFACE, linewidths=2)
        ax.text(
            0.995,
            y,
            f"{100 * point:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]",
            va="center",
            ha="right",
            fontsize=8.5,
            color=INK2,
            transform=ax.get_yaxis_transform(),
        )
        print(label, f"{point:+.4f} [{lo:+.4f}, {hi:+.4f}]", "folds", np.round(folds_v, 4))
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.invert_yaxis()
    ax.set_xlim(-4.5, 7.5)
    ax.set_xlabel("self-advantage, in percentage points of ranking accuracy")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "selfpred-12-self-advantage.png", dpi=200)
    plt.close(fig)
