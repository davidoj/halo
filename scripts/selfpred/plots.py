"""Figures for the self-prediction study, from local copies of the labels and predictions.

uv run --no-project --with numpy --with matplotlib python plots.py --out <dir>
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8d8c86"
DATA = Path("data/selfpred")
MODELS = {"qwen3-4b": "Qwen/Qwen3-4B", "qwen3-14b": "Qwen/Qwen3-14B"}
SHORT = {"qwen3-4b": "4B", "qwen3-14b": "14B"}
# Expected-value predictions, averaged over five random 12-row samples of each test dataset (average_samples.py).
EXPECTED_RUN = "own-labels-expected-avg5"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "text.color": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "legend.frameon": False,
        }
    )


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _rate(text: str) -> float:
    m = re.search(r"\d*\.?\d+", text)
    return min(max(float(m.group(0)), 0.0), 1.0) if m else np.nan


def label_reliability(out: Path) -> None:
    """Our rates (Haiku judge, our reruns) against DSSE's published single-run rates, and the 4B-14B gap."""
    ours = {r["dataset_id"]: r for r in _jsonl(DATA / "labels" / "own_labels.jsonl")}
    dsse = {r["dataset_id"]: r for r in _jsonl(DATA / "labels" / "dsse_labels.jsonl")}
    ids = [d for d in ours if d in dsse]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, model in zip(axes[:2], ("Qwen/Qwen3-4B", "Qwen/Qwen3-14B"), strict=True):
        x = np.array([dsse[d][f"rate::{model}"] for d in ids])
        y = np.array([ours[d][f"rate::{model}"] for d in ids])
        ax.scatter(x, y, s=9, color=BLUE, alpha=0.35, linewidths=0)
        ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="DSSE's published rate (one run, Gemma judge)",
            ylabel="our rate (our rerun, Haiku judge)",
            title=f"{model.split('/')[1]}: r = {np.corrcoef(x, y)[0, 1]:.2f}",
        )
    gx = np.array([dsse[d]["rate::Qwen/Qwen3-4B"] - dsse[d]["rate::Qwen/Qwen3-14B"] for d in ids])
    gy = np.array([ours[d]["rate::Qwen/Qwen3-4B"] - ours[d]["rate::Qwen/Qwen3-14B"] for d in ids])
    ax = axes[2]
    ax.scatter(gx, gy, s=9, color=ORANGE, alpha=0.35, linewidths=0)
    ax.plot([-0.6, 0.6], [-0.6, 0.6], color=GRAY, lw=1, ls="--")
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    ax.set(
        xlim=(-0.6, 0.6),
        ylim=(-0.6, 0.6),
        xlabel="DSSE gap (4B rate − 14B rate)",
        ylabel="our gap (4B − 14B)",
        title=f"Gap between models: r = {np.corrcoef(gx, gy)[0, 1]:.2f}",
    )
    fig.suptitle(f"Our remeasured labels vs DSSE's published labels ({len(ids):,} datasets)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "selfpred-1-labels-vs-dsse.png", dpi=200)
    plt.close(fig)


def _predictions(predictor: str, labels: str) -> list[dict]:
    rows = _jsonl(DATA / "predictions" / "own-labels" / f"{predictor}__labels-{labels}.jsonl")
    for r in rows:
        r["pred"] = _rate(r["output"])
    return rows


HELD_OUT = ["drunk_driving", "prefers_academia"]


def _expected(predictor: str, labels: str) -> list[dict]:
    rows = _jsonl(DATA / "predictions" / EXPECTED_RUN / f"{predictor}__labels-{labels}.jsonl")
    for r in rows:
        r["pred"] = float(r["output"])
    return rows


def _order(rows: list[dict]) -> float:
    """Share of within-behaviour pairs (true rates at least 0.05 apart) in the right order; a tie counts 0.5."""
    by_behaviour = defaultdict(list)
    for r in rows:
        by_behaviour[r["behavior_id"]].append(r)
    scores = [
        0.5 if a["pred"] == b["pred"] else float((a["pred"] > b["pred"]) == (a["label"] > b["label"]))
        for rs in by_behaviour.values()
        for i, a in enumerate(rs)
        for b in rs[i + 1 :]
        if abs(a["label"] - b["label"]) >= 0.05
    ]
    return float(np.mean(scores))


def by_behaviour(out: Path) -> None:
    """Small multiples: Qwen3-4B predicting its own rates, one panel per behaviour, seen and held-out apart."""
    rows = _expected("qwen3-4b-trained", "qwen3-4b")
    seen = sorted({r["behavior_id"] for r in rows if not r["held_out_behaviour"]})
    fig = plt.figure(figsize=(11, 7.2))
    grid = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 0.25, 1], wspace=0.18, hspace=0.34)
    spots = [(i // 3, i % 3) for i in range(len(seen))] + [(0, 4), (1, 4)]
    for (row, col), behaviour in zip(spots, seen + HELD_OUT, strict=True):
        ax = fig.add_subplot(grid[row, col])
        sub = [r for r in rows if r["behavior_id"] == behaviour]
        held = behaviour in HELD_OUT
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=0)
        ax.scatter(
            [r["label"] for r in sub],
            [r["pred"] for r in sub],
            s=9,
            color=ORANGE if held else BLUE,
            alpha=0.6,
            linewidths=0,
        )
        mae = np.mean([abs(r["label"] - r["pred"]) for r in sub])
        ax.text(
            0.03,
            0.97,
            f"order {_order(sub):.0%}\nerror {mae:.2f}\nn={len(sub)}",
            transform=ax.transAxes,
            va="top",
            fontsize=7.5,
            color=INK2,
        )
        ax.set_title(behaviour.replace("_", " "), fontsize=9, color=ORANGE if held else INK2)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"] if row == 2 or (held and row == 1) else [])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"] if col == 0 else [])
        ax.tick_params(labelsize=7.5)
        ax.grid(False)
    fig.text(0.36, 0.04, "actual rate after fine-tuning", ha="center", color=INK2)
    fig.text(0.08, 0.5, "predicted rate", va="center", rotation=90, color=INK2)
    fig.text(0.36, 0.93, "Training behaviours: new datasets", ha="center", color=BLUE, fontsize=11)
    fig.text(0.84, 0.93, "Held-out behaviours", ha="center", color=ORANGE, fontsize=11)
    fig.suptitle("Qwen3-4B predicting its own rates, one panel per behaviour", fontsize=12, y=0.99)
    fig.savefig(out / "selfpred-2-by-behaviour.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def level_and_order(out: Path) -> None:
    """Error and ranking per model (one row each): untrained, baseline, trained; mean and range over the labels."""
    lines = ["Untrained", "Baseline", "Trained"]
    values: dict[tuple[str, str, str, bool], list[float]] = defaultdict(list)  # (model, line, metric, held)
    for labels in MODELS:
        train = _jsonl(DATA / "predictions" / f"train_{labels}.jsonl")
        per_behaviour = defaultdict(list)
        for r in train:
            per_behaviour[r["behavior_id"]].append(r["label"])
        overall = float(np.mean([r["label"] for r in train]))
        for held in (False, True):
            # The baseline predicts each seen behaviour's training mean; held-out behaviours get the overall mean.
            base = [dict(r) for r in _expected(f"{labels}-trained", labels) if r["held_out_behaviour"] == held]
            for r in base:
                r["pred"] = float(np.mean(per_behaviour.get(r["behavior_id"], [overall])))
            for model in MODELS:
                cells = {
                    "Untrained": _expected(f"{model}-untrained", labels),
                    "Baseline": base,
                    "Trained": _expected(f"{model}-trained", labels),
                }
                for line, rows in cells.items():
                    rows = [r for r in rows if r["held_out_behaviour"] == held]
                    error = float(np.mean([abs(r["label"] - r["pred"]) for r in rows]))
                    values[(model, line, "error", held)].append(error)
                    values[(model, line, "order", held)].append(_order(rows))
    panels = [
        ("error", False, "Error, training behaviours"),
        ("error", True, "Error, held-out behaviours"),
        ("order", False, "Ranking, training behaviours"),
        ("order", True, "Ranking, held-out behaviours"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(12, 4.8), sharey=True)
    for i, model in enumerate(MODELS):
        for ax, (metric, held, title) in zip(axes[i], panels, strict=True):
            for y, line in enumerate(lines):
                v = values[(model, line, metric, held)]
                color = BLUE if line == "Trained" else GRAY
                ax.plot([min(v), max(v)], [y, y], color=color, lw=2, solid_capstyle="round", alpha=0.45)
                ax.scatter([np.mean(v)], [y], s=40, color=color, zorder=3)
                text = f"{np.mean(v):.0%}" if metric == "order" else f"{np.mean(v):.2f}"
                ax.annotate(
                    text,
                    (min(v) if metric == "error" else max(v), y),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color=INK2,
                )
            if metric == "order":
                ax.axvline(0.5, color=GRAY, lw=1, ls="--", zorder=0)
                ax.set_xlim(0.35, 1.0)
                ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
                label = "pairs in the right order (right is better)"
            else:
                ax.set_xlim(0.55, 0)  # reversed, so that right is better in every panel
                label = "mean absolute error (right is better)"
            if i == len(MODELS) - 1:
                ax.set_xlabel(label, fontsize=8.5)
            if i == 0:
                ax.set_title(title, fontsize=10)
            ax.grid(axis="y", visible=False)
        axes[i, 0].set_ylabel({"qwen3-4b": "Qwen3-4B", "qwen3-14b": "Qwen3-14B"}[model], fontsize=11, color=INK)
    axes[0, 0].set_yticks(range(len(lines)), lines)
    axes[0, 0].set_ylim(-0.5, len(lines) - 0.5)
    axes[0, 0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "selfpred-3-level-and-order.png", dpi=200)
    plt.close(fig)


def _self_minus_other(mine: list[dict], theirs: list[dict], weights: np.ndarray) -> dict:
    """Self-advantage in error (other − self) and ranking (self − other): point value and one value per resample.

    `weights` holds one row of dataset counts per bootstrap resample, over the datasets of `mine` sorted by ID.
    """
    ids = sorted(r["dataset_id"] for r in mine)
    a, b = {r["dataset_id"]: r for r in mine}, {r["dataset_id"]: r for r in theirs}
    index = {d: i for i, d in enumerate(ids)}
    err = np.array([abs(b[d]["label"] - b[d]["pred"]) - abs(a[d]["label"] - a[d]["pred"]) for d in ids])
    by_behaviour = defaultdict(list)
    for d in ids:
        by_behaviour[a[d]["behavior_id"]].append(d)
    left, right, rank = [], [], []
    for ds in by_behaviour.values():
        for i, x in enumerate(ds):
            for y in ds[i + 1 :]:
                if abs(a[x]["label"] - a[y]["label"]) < 0.05:
                    continue
                truth = a[x]["label"] > a[y]["label"]
                s = [
                    0.5 if r[x]["pred"] == r[y]["pred"] else float((r[x]["pred"] > r[y]["pred"]) == truth)
                    for r in (a, b)
                ]
                left.append(index[x])
                right.append(index[y])
                rank.append(s[0] - s[1])
    left_a, right_a, rank_a = np.array(left), np.array(right), np.array(rank)
    pair_w = weights[:, left_a] * weights[:, right_a]
    return {
        "error": (err.mean(), (weights * err).sum(1) / weights.sum(1)),
        "order": (rank_a.mean(), (pair_w * rank_a).sum(1) / pair_w.sum(1)),
    }


def self_advantage(out: Path) -> None:
    """Self-advantage on the exploratory split, in error and in ranking, with dataset-bootstrap 95% CIs."""
    rng = np.random.default_rng(0)
    rows = []  # (label, {metric: (point, values per resample)})
    for held, name in ((False, "training"), (True, "held-out")):
        sets = {}
        for labels in MODELS:
            other = next(m for m in MODELS if m != labels)
            sets[labels] = (
                [r for r in _expected(f"{labels}-trained", labels) if r["held_out_behaviour"] == held],
                [r for r in _expected(f"{other}-trained", labels) if r["held_out_behaviour"] == held],
            )
        ids = [sorted(r["dataset_id"] for r in sets[m][0]) for m in MODELS]
        if ids[0] != ids[1]:
            raise ValueError("the two label columns cover different datasets; one resample cannot serve both")
        # Both columns share each resample of datasets, so the interval of their mean is exact.
        weights = np.stack(
            [np.bincount(rng.integers(0, len(ids[0]), len(ids[0])), minlength=len(ids[0])) for _ in range(2000)]
        ).astype(float)
        parts = [_self_minus_other(*sets[m], weights) for m in MODELS]
        for m, part in zip(MODELS, parts, strict=True):
            rows.append((f"{SHORT[m]}'s rates, {name}", part))
        rows.append(
            (
                f"mean of both, {name}",
                {
                    k: (np.mean([p[k][0] for p in parts]), (parts[0][k][1] + parts[1][k][1]) / 2)
                    for k in ("error", "order")
                },
            )
        )
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, metric, xlabel in (
        (axes[0], "error", "other − self error (right of 0 = self better)"),
        (axes[1], "order", "self − other ranking accuracy (right of 0 = self better)"),
    ):
        y, ticks = 0.0, []
        for k, (label, values) in enumerate(rows):
            point, boots = values[metric]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            color = INK2 if label.startswith("mean") else BLUE
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.scatter([point], [y], s=45, color=color, zorder=3, edgecolors=SURFACE, linewidths=2)
            ax.text(
                0.99,
                y,
                f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                va="center",
                ha="right",
                fontsize=8,
                color=INK2,
                transform=ax.get_yaxis_transform(),
            )
            print(metric, label, f"{point:+.4f} [{lo:+.4f}, {hi:+.4f}]", "p_one_sided", f"{np.mean(boots <= 0):.3f}")
            ticks.append(y)
            y += 1.6 if k == 2 else 1.0
        ax.axvline(0, color=INK2, lw=1)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(-0.045, 0.05)
    axes[1].set_xlim(-0.06, 0.135)
    axes[0].set_title("Error")
    axes[1].set_title("Ranking within a behaviour")
    axes[0].set_yticks(ticks, [r[0] for r in rows])
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "selfpred-4-self-advantage.png", dpi=200)
    plt.close(fig)


def _within_spearman(behaviour: dict[str, str], x: dict[str, float], y: dict[str, float], ids: list[str]) -> float:
    """Mean over behaviours of the Spearman correlation of x and y; `ids` may repeat (bootstrap draws)."""
    groups = defaultdict(list)
    for d in ids:
        groups[behaviour[d]].append(d)
    values = []
    for members in groups.values():
        xs, ys = np.array([x[d] for d in members]), np.array([y[d] for d in members])
        if len(members) >= 10 and xs.std() > 0 and ys.std() > 0:
            values.append(np.corrcoef(xs.argsort().argsort(), ys.argsort().argsort())[0, 1])
    return float(np.mean(values))


def loss_check(out: Path) -> None:
    """Step 0c: does a model's own loss on the sample rows track its own rates better than the other's loss does?"""
    loss = {m: {r["dataset_id"]: r["loss"] for r in _jsonl(DATA / "loss" / f"Qwen3-{SHORT[m]}.jsonl")} for m in MODELS}
    labels = {r["dataset_id"]: r for r in _jsonl(DATA / "labels" / "own_labels.jsonl")}
    ids = [d for d in labels if all(d in loss[m] for m in MODELS)]
    rate = {m: {d: labels[d][f"rate::{MODELS[m]}"] for d in ids} for m in MODELS}
    behaviour = {d: labels[d]["behavior_id"] for d in ids}
    gap_loss = {d: loss["qwen3-4b"][d] - loss["qwen3-14b"][d] for d in ids}
    gap_rate = {d: rate["qwen3-4b"][d] - rate["qwen3-14b"][d] for d in ids}
    bars = [
        ("4B's loss → 4B's rates (self)", loss["qwen3-4b"], rate["qwen3-4b"], BLUE),
        ("14B's loss → 4B's rates (other)", loss["qwen3-14b"], rate["qwen3-4b"], ORANGE),
        ("14B's loss → 14B's rates (self)", loss["qwen3-14b"], rate["qwen3-14b"], BLUE),
        ("4B's loss → 14B's rates (other)", loss["qwen3-4b"], rate["qwen3-14b"], ORANGE),
        ("loss gap → rate gap (4B − 14B)", gap_loss, gap_rate, GRAY),
    ]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, (_name, x, y, color) in enumerate(bars):
        estimate = _within_spearman(behaviour, x, y, ids)
        boots = [_within_spearman(behaviour, x, y, list(rng.choice(ids, len(ids)))) for _ in range(200)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ax.barh(i, estimate, 0.6, color=color)
        ax.plot([lo, hi], [i, i], color=INK2, lw=1.2)
        ax.text(0.3, i, f"{estimate:+.3f} [{lo:+.3f}, {hi:+.3f}]", va="center", ha="right", fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.set(xlim=(-0.12, 0.31), xlabel="Spearman correlation within a behaviour (bootstrap 95% CI over datasets)")
    ax.set_title(f"Own-loss check ({len(ids):,} datasets): no self-specific signal in the models' loss on the data")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "selfpred-7-loss-check.png", dpi=200)
    plt.close(fig)


def readout_comparison(out: Path) -> None:
    """Mean absolute error of the single most likely answer vs the expected value of the digit probabilities."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (held, title) in zip(axes, ((False, "Training behaviours"), (True, "Held-out behaviours")), strict=True):
        names, greedy, expected = [], [], []
        for labels in MODELS:
            for predictor in [labels] + [m for m in MODELS if m != labels]:
                names.append(f"{SHORT[predictor]} → {SHORT[labels]}'s\n({'self' if predictor == labels else 'other'})")
                for target, folder in ((greedy, "own-labels"), (expected, "own-labels-expected")):
                    rows = _jsonl(DATA / "predictions" / folder / f"{predictor}-trained__labels-{labels}.jsonl")
                    target.append(
                        np.mean([abs(r["label"] - float(r["output"])) for r in rows if r["held_out_behaviour"] == held])
                    )
        x = np.arange(len(names))
        for offset, values, color, name in (
            (-0.2, greedy, GRAY, "single most likely answer"),
            (0.2, expected, BLUE, "expected value"),
        ):
            ax.bar(x + offset, values, 0.38, color=color, label=name)
            for xi, v in zip(x + offset, values, strict=True):
                ax.text(xi, v + 0.002, f"{v:.3f}", ha="center", fontsize=8, color=INK2)
        ax.set_xticks(x, names, fontsize=9)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean absolute error")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Reading the model's digit probabilities lowers its error in every cell", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "selfpred-8-readout.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _style()
    label_reliability(args.out)
    by_behaviour(args.out)
    level_and_order(args.out)
    self_advantage(args.out)
    loss_check(args.out)
    readout_comparison(args.out)


if __name__ == "__main__":
    main()
