"""Generate publication figures from archived JSONs in paper_results/."""

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

RES = Path(__file__).resolve().parent
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 180,
    }
)

# Unified semantic palette across all figures
C_FWD = "#2b5c8f"
C_FWD_MID = "#4292c6"
C_FWD_LT = "#6baed6"
C_FWD_PALE = "#9ecae1"
C_LORA = "#d95f02"
C_TEAL = "#1b9e77"
C_GOLD = "#e6ab02"
C_BACK = "#7570b3"
C_CTRL = "#8c8c8c"
C_QWEN = "#2b5c8f"
C_QWEN_LT = "#6baed6"
C_LLAMA = "#e7298a"


def _err(val: float, ci: list[float]) -> tuple[float, float]:
    return max(0.0, val - ci[0]), max(0.0, ci[1] - val)


def fig1_hierarchy() -> None:
    d2a = json.load(open(RES / "level2_decile_2A.json"))["blocks"]
    d2b = json.load(open(RES / "level2_decile_2B.json"))["blocks"]
    d2b_c = json.load(open(RES / "level2_controls.json"))["controls"]["len_toks"]
    d2b_ood = json.load(open(RES / "level2_ood_dolly.json"))["targets"]["len_toks"]
    d2c = json.load(open(RES / "level2_mmlu.json"))["targets"]["p_true"]
    d3 = json.load(open(RES / "level3_lora_cos.json"))["blocks"]

    tasks = [
        "Choice Probability\nP(A | x)",
        "Reply Length\n(UltraFeedback)",
        "Reply Length\n(Unseen Dolly-15k)",
        "MMLU Answer\nProbability",
        "Fine-Tuning\nCosine Alignment",
    ]
    x = np.arange(len(tasks))
    w = 0.20

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 8.4))

    dir_vals = [
        d2a["direct_probe_95%"]["disc"],
        d2b["direct_probe_95%"]["disc"],
        None,
        d2c["direct_probe_95%"]["disc"],
        d3["whitebox_ridge_concat"]["disc"],
    ]
    meta_vals = [
        d2a["meta_probe_95%"]["disc"],
        d2b["meta_probe_95%"]["disc"],
        None,
        d2c["meta_probe_95%"]["disc"],
        None,
    ]
    lora_vals = [
        d2a["lora_decile_2x2"]["disc"],
        d2b["lora_decile_2x2"]["disc"],
        d2b_ood["self_vs_other_small"]["disc"],
        d2c["lora_2x2"]["disc"],
        d3["lora_decile_2x2"]["disc"],
    ]
    ext14_vals = [
        None,
        d2b_c["self_vs_qwen14b"]["disc"],
        d2b_ood["self_vs_qwen14b"]["disc"],
        d2c["lora_vs_qwen14b"]["disc"],
        None,
    ]

    series = [
        ("Direct Hidden-State Probe (95% Depth, Control)", dir_vals, C_FWD, -1.5 * w),
        ("Meta-Prompt Hidden-State Probe (95% Depth)", meta_vals, C_FWD_LT, -0.5 * w),
        ("Trained 2×2 LoRA (Self vs. Other)", lora_vals, C_LORA, 0.5 * w),
        ("Trained LoRA (Self vs. Qwen3-14B)", ext14_vals, C_TEAL, 1.5 * w),
    ]
    for label, vals, color, off in series:
        xs, ys, lo, hi = [], [], [], []
        for i, v in enumerate(vals):
            if v is None:
                continue
            xs.append(x[i] + off)
            ys.append(v["S"])
            e0, e1 = _err(v["S"], v["ci95"])
            lo.append(e0)
            hi.append(e1)
        ax1.bar(xs, ys, width=w * 0.92, color=color, label=label, edgecolor="white", linewidth=0.5, zorder=3)
        ax1.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.8, zorder=4)

    ax1.axhline(0, color="#333333", linewidth=0.9)
    ax1.axhspan(-0.05, 0.05, color="#eeeeee", alpha=0.7, zorder=1, label="Equivalence Band (±0.05)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=9.8)
    ax1.set_ylabel("Symmetric Self-Advantage\n(Higher = More Self-Access)")
    ax1.set_title("A. Symmetric Self-Advantage Across Tasks (Qwen3-4B vs. Llama-3.2-3B)", fontweight="bold")
    ax1.set_ylim(-0.09, 0.74)
    ax1.legend(frameon=True, loc="upper right")

    d3_sgd = json.load(open(RES / "level3_lora_sgd.json"))["blocks"]
    d3_loss = json.load(open(RES / "level3_lora_loss.json"))["blocks"]
    l3_labels = [
        "Forward\n4B vs. 14B\n(Adam)",
        "Forward\n4B vs. Llama\n(Cosine)",
        "2×2 LoRA\n4B vs. Llama\n(Cosine)",
        "2×2 LoRA\n4B vs. Llama\n(SGD)",
        "2×2 LoRA\n4B vs. Llama\n(Own Loss)",
        "Backward\n4B vs. 14B\n(Loss + Grad)",
        "Backward\n4B vs. Llama\n(Loss + Grad)",
    ]
    l3_s = [
        0.0003,
        0.0005,
        d3["lora_decile_2x2"]["disc"]["S"],
        d3_sgd["lora_decile_2x2"]["disc"]["S"],
        d3_loss["lora_decile_2x2"]["disc"]["S"],
        0.1208,
        0.1914,
    ]
    l3_ci = [
        [-0.0109, 0.0115],
        [-0.0076, 0.0095],
        d3["lora_decile_2x2"]["disc"]["ci95"],
        d3_sgd["lora_decile_2x2"]["disc"]["ci95"],
        d3_loss["lora_decile_2x2"]["disc"]["ci95"],
        [0.0983, 0.1437],
        [0.1645, 0.2194],
    ]
    colors_b = [C_FWD, C_FWD, C_LORA, C_LORA, C_LORA, C_BACK, C_BACK]
    xb = np.arange(len(l3_labels))
    lo_b = [_err(s, c)[0] for s, c in zip(l3_s, l3_ci)]
    hi_b = [_err(s, c)[1] for s, c in zip(l3_s, l3_ci)]
    ax2.bar(xb, l3_s, width=0.58, color=colors_b, edgecolor="white", zorder=3)
    ax2.errorbar(xb, l3_s, yerr=[lo_b, hi_b], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.8, zorder=4)
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.axhspan(-0.05, 0.05, color="#eeeeee", alpha=0.7, zorder=1)
    handles_b = [
        mpatches.Patch(facecolor=C_FWD, label="Forward Hidden-State Probe"),
        mpatches.Patch(facecolor=C_LORA, label="Trained 2×2 LoRA"),
        mpatches.Patch(facecolor=C_BACK, label="Backward Loss + Gradient Norm"),
        mpatches.Patch(facecolor="#eeeeee", edgecolor="#cccccc", label="Equivalence Band (±0.05)"),
    ]
    ax2.set_xticks(xb)
    ax2.set_xticklabels(l3_labels, fontsize=9.4)
    ax2.set_ylabel("Symmetric Self-Advantage\n(Higher = More Self-Access)")
    ax2.set_title("B. First-Order Fine-Tuning Alignment and Own Training Loss", fontweight="bold")
    ax2.set_ylim(-0.09, 0.27)
    ax2.legend(handles=handles_b, frameon=True, loc="upper left")

    fig.tight_layout(h_pad=2.2)
    fig.savefig(FIG / "fig1_three_level_hierarchy.png", bbox_inches="tight")
    fig.savefig(FIG / "fig1_three_level_hierarchy.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_level2b_proof() -> None:
    id_c = json.load(open(RES / "level2_controls.json"))["controls"]
    ood_c = json.load(open(RES / "level2_ood_dolly.json"))["targets"]
    sq = json.load(open(RES / "causal_steer_qwen3-4b.json"))
    sl = json.load(open(RES / "causal_steer_llama-3_2-3b-instruct.json"))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 8.2))

    groups = [
        "UltraFeedback\nTokens",
        "UltraFeedback\nCharacters",
        "UltraFeedback\nWords",
        "Dolly-15k\n(Unseen)\nTokens",
        "Dolly-15k\n(Unseen)\nCharacters",
        "Dolly-15k\n(Unseen)\nWords",
    ]
    srcs = [
        id_c["len_toks"], id_c["len_chars"], id_c["len_words"],
        ood_c["len_toks"], ood_c["len_chars"], ood_c["len_words"],
    ]
    x = np.arange(len(groups))
    w = 0.25
    for label, key, pset, color, off in (
        ("Trained 2×2 LoRA (Discordant Pairs)", "self_vs_other_small", "disc", C_LORA, -w),
        ("Trained LoRA vs. Qwen3-14B (Discordant Pairs)", "self_vs_qwen14b", "disc", C_TEAL, 0.0),
        ("Trained LoRA vs. Qwen3-14B (Concordant Control)", "self_vs_qwen14b", "conc", C_CTRL, w),
    ):
        ys = [s[key][pset]["S"] for s in srcs]
        lo = [_err(s[key][pset]["S"], s[key][pset]["ci95"])[0] for s in srcs]
        hi = [_err(s[key][pset]["S"], s[key][pset]["ci95"])[1] for s in srcs]
        ax1.bar(x + off, ys, width=w * 0.92, color=color, label=label, edgecolor="white", zorder=3)
        ax1.errorbar(x + off, ys, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.8, zorder=4)
    ax1.axhline(0, color="#333333", linewidth=0.9)
    ax1.axvline(2.5, color="#666666", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.8)
    ax1.set_ylabel("Symmetric Self-Advantage\n(Higher = More Self-Access)")
    ax1.set_title("A. Pre-Generation Reply-Length Self-Advantage Across Units and Datasets", fontweight="bold")
    ax1.set_ylim(-0.03, 0.24)
    ax1.legend(frameon=True, loc="upper left")

    dirs = [
        "Own Length\nDirection",
        "Orthogonal\nLength Dir.",
        "Other Model's\nLength Dir.",
        "Random\nVector 1",
        "Random\nVector 2",
        "Random\nVector 3",
    ]
    dkeys = ["v_self", "v_spec", "v_other", "v_rand0", "v_rand1", "v_rand2"]
    xb = np.arange(len(dirs))
    wb = 0.34
    for label, blob, color, off in (
        ("Qwen3-4B (75% Depth, Layer 26 of 36)", sq, C_QWEN, -wb / 2),
        ("Llama-3.2-3B (75% Depth, Layer 20 of 28)", sl, C_LLAMA, wb / 2),
    ):
        ys = [blob["meta_self_minus_cross"]["all_toks"][k]["self_minus_cross"] for k in dkeys]
        lo = [_err(blob["meta_self_minus_cross"]["all_toks"][k]["self_minus_cross"], blob["meta_self_minus_cross"]["all_toks"][k]["ci95"])[0] for k in dkeys]
        hi = [_err(blob["meta_self_minus_cross"]["all_toks"][k]["self_minus_cross"], blob["meta_self_minus_cross"]["all_toks"][k]["ci95"])[1] for k in dkeys]
        ax2.bar(xb + off, ys, width=wb * 0.92, color=color, label=label, edgecolor="white", zorder=3)
        ax2.errorbar(xb + off, ys, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.8, zorder=4)
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(dirs, fontsize=9.8)
    ax2.set_ylabel("Self Minus Cross Shift\n(Higher = More Self-Readout)")
    ax2.set_title("B. Frozen Adapter Shift Under 75%-Depth Steering (Strength ±0.25)", fontweight="bold")
    ax2.legend(frameon=True, loc="upper right")

    fig.tight_layout(h_pad=2.2)
    fig.savefig(FIG / "fig2_level2b_proof.png", bbox_inches="tight")
    fig.savefig(FIG / "fig2_level2b_proof.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_predictor_scaling() -> None:
    labels = [
        "Qwen3-4B\nUntrained",
        "Qwen3-4B\n1,228 Haiku",
        "Qwen3-4B\n3,788 Uncal.",
        "Qwen3-14B\nUntrained",
        "Qwen3-14B\n3,788 Uncal.",
        "Qwen3-14B\n3,788 Cal.\n(Submitted)",
        "Qwen3-32B\nUntrained",
        "Qwen3-32B\n3,788 Cal.",
    ]
    all_acc = [0.434, 0.7841, 0.8001, 0.6953, 0.8325, 0.8368, 0.7095, 0.8216]
    unseen_acc = [0.420, 0.7774, 0.7940, 0.7053, 0.8284, 0.8329, 0.7151, 0.8162]
    seen_acc = [0.584, 0.8598, 0.8690, 0.5950, 0.8734, 0.8756, 0.6533, 0.8760]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    ax.bar(x - w, all_acc, width=w * 0.92, color=C_FWD, label="All 777 Test Datasets (Single-Sample)", zorder=3)
    ax.bar(x, unseen_acc, width=w * 0.92, color=C_LORA, label="496 Unseen-Behavior Datasets", zorder=3)
    ax.bar(x + w, seen_acc, width=w * 0.92, color=C_TEAL, label="281 Seen-Behavior Datasets", zorder=3)
    ax.axhline(0.9285, color="#555555", linestyle="--", linewidth=1.2, label="Repeat-Run Ceiling (0.9285)")
    ax.axhline(0.5, color="#999999", linestyle=":", linewidth=1.0, label="Chance (0.50)")
    for i, v in enumerate(all_acc):
        ax.text(x[i] - w, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("Within-Behavior Ranking Accuracy\n(Higher = Better)")
    ax.set_ylim(0.0, 1.18)
    ax.set_title("Fine-Tuning Rate Predictor Ranking Accuracy Across Qwen3 Sizes (4B → 14B → 32B)", fontweight="bold")
    ax.legend(frameon=True, loc="upper left", ncol=2, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_predictor_scaling.png", bbox_inches="tight")
    fig.savefig(FIG / "fig3_predictor_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_scaling_curves() -> None:
    s2 = json.load(open(RES / "scaling_l2.json"))["sizes"]
    s3 = json.load(open(RES / "scaling_l3.json"))["sizes"]
    models = [
        ("Qwen/Qwen3-0.6B", 0.6),
        ("Qwen/Qwen3-1.7B", 1.7),
        ("Qwen/Qwen3-4B", 4.0),
        ("Qwen/Qwen3-8B", 8.0),
        ("Qwen/Qwen3-14B", 14.0),
        ("Qwen/Qwen3-32B", 32.0),
    ]
    xs = np.array([p for _, p in models])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 8.4))

    for label, key, color, marker, ls, jit in (
        ("Direct Hidden-State Probe (95% Depth)", "direct_probe_95", C_FWD, "s", "--", 0.94),
        ("Trained 2×2 LoRA (UltraFeedback Tokens)", "lora_uf_toks", C_LORA, "o", "-", 0.98),
        ("Trained 2×2 LoRA (Unseen Dolly-15k Tokens)", "lora_dl_toks", C_TEAL, "^", "-", 1.02),
        ("Trained 2×2 LoRA (UltraFeedback Characters)", "lora_uf_chars", C_GOLD, "d", ":", 1.06),
    ):
        ys = [s2[m][key]["S"] for m, _ in models]
        lo = [_err(s2[m][key]["S"], s2[m][key]["ci95"])[0] for m, _ in models]
        hi = [_err(s2[m][key]["S"], s2[m][key]["ci95"])[1] for m, _ in models]
        ax1.errorbar(xs * jit, ys, yerr=[lo, hi], label=label, color=color, marker=marker, linestyle=ls, linewidth=1.9, markersize=6.5, capsize=3, zorder=3)
    ax1.axhline(0, color="#333333", linewidth=0.9)
    ax1.set_xscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["0.6B", "1.7B", "4B", "8B", "14B", "32B"], fontsize=10.0)
    ax1.set_xlabel("Qwen3 Model Size (Paired Against Llama-3.2-3B)")
    ax1.set_ylabel("Symmetric Self-Advantage\n(Higher = More Self-Access)")
    ax1.set_title("A. Pre-Generation Reply-Length Self-Advantage Across Qwen3 Sizes (0.6B → 32B)", fontweight="bold")
    ax1.set_ylim(-0.04, 0.36)
    ax1.legend(frameon=True, loc="upper left", ncol=2, fontsize=8.8)

    for label, var, sec, color, marker, ls, jit in (
        ("Backward Loss + Gradient Norm (SGD)", "sgd", "loss_gnorm", C_BACK, "s", "-", 1.00),
        ("Forward Hidden-State Probe (Adam)", "adam", "concat", C_FWD, "o", "-", 0.95),
        ("Forward Hidden-State Probe (Cosine)", "cos", "concat", C_FWD_MID, "^", "--", 1.00),
        ("Forward Hidden-State Probe (SGD)", "sgd", "concat", C_FWD_PALE, "d", ":", 1.05),
    ):
        ys = [s3[m][var][sec]["disc"]["S"] for m, _ in models]
        lo = [_err(s3[m][var][sec]["disc"]["S"], s3[m][var][sec]["disc"]["ci95"])[0] for m, _ in models]
        hi = [_err(s3[m][var][sec]["disc"]["S"], s3[m][var][sec]["disc"]["ci95"])[1] for m, _ in models]
        ax2.errorbar(xs * jit, ys, yerr=[lo, hi], label=label, color=color, marker=marker, linestyle=ls, linewidth=1.9, markersize=6.5, capsize=3, zorder=3)
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.axhspan(-0.05, 0.05, color="#eeeeee", alpha=0.7, zorder=1, label="Equivalence Band (±0.05)")
    ax2.set_xscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["0.6B", "1.7B", "4B", "8B", "14B", "32B*"], fontsize=10.0)
    ax2.set_xlabel("Qwen3 Model Size (Paired Against Llama-3.2-3B; *32B Uses 609 Datasets)")
    ax2.set_ylabel("Symmetric Self-Advantage\n(Higher = More Self-Access)")
    ax2.set_title("B. First-Order Fine-Tuning Alignment Probes Across Qwen3 Sizes (0.6B → 32B)", fontweight="bold")
    ax2.set_ylim(-0.07, 0.49)
    ax2.legend(frameon=True, loc="upper left", ncol=2, fontsize=8.8)

    fig.tight_layout(h_pad=2.2)
    fig.savefig(FIG / "fig4_scaling_curves.png", bbox_inches="tight")
    fig.savefig(FIG / "fig4_scaling_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def fig5_causal_dose() -> None:
    dq = json.load(open(RES / "causal_dose_qwen3-4b.json"))
    dl = json.load(open(RES / "causal_dose_llama-3_2-3b-instruct.json"))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 8.2))

    for label, blob, dkey, color, marker in (
        ("Qwen3-4B, Own Length Direction (r = 0.996, +45.0 tokens)", dq, "v_self", C_QWEN, "o"),
        ("Qwen3-4B, Orthogonal Length Direction (r = 0.999, +32.1 tokens)", dq, "v_spec", C_QWEN_LT, "s"),
        ("Llama-3.2-3B, Orthogonal Length Direction (r = 0.939, +97.5 tokens)", dl, "v_spec", C_LLAMA, "^"),
    ):
        dr = blob["dose_response"][dkey]
        alphas = np.array(dr["alphas"])
        sc = np.array(dr["self_pred"]) - np.array(dr["cross_pred"])
        sc = sc - sc[2]
        ax1.plot(alphas, sc, marker=marker, color=color, linewidth=2.1, markersize=6.8, label=label, zorder=3)
    ax1.axhline(0, color="#333333", linewidth=0.9)
    ax1.axvline(0, color="#999999", linestyle=":", linewidth=0.9)
    ax1.set_xticks([-0.30, -0.15, 0.0, 0.15, 0.30])
    ax1.set_xlabel("75%-Depth Steering Strength (Fraction of Hidden-State Norm)")
    ax1.set_ylabel("Centered Self Minus Cross Shift\n(Higher = More Self-Readout)")
    ax1.set_title("A. Five-Point Activation Steering Dose-Response on Frozen Adapters", fontweight="bold")
    ax1.legend(frameon=True, loc="upper left")

    cats = [
        "Own Length\nDirection\n(±0.30)",
        "Orthogonal\nLength Dir.\n(±0.30)",
        "8 Random\nDirections\n(Mean ± SD)",
        "Explicit\nPrompt\nLength",
        "Misleading\nPrompt\n(Gaslight)",
    ]
    x = np.arange(len(cats))
    w = 0.34

    def _vals(blob):
        dr_s = blob["dose_response"]["v_self"]
        dr_p = blob["dose_response"]["v_spec"]
        ys = [
            dr_s["self_minus_cross_03"]["delta"],
            dr_p["self_minus_cross_03"]["delta"],
            dr_s["rand8_self_minus_cross_mean"],
            blob["prompt_explicit_control"]["self_minus_cross"]["delta"],
            blob["gaslight_control"]["self_minus_cross"]["delta"],
        ]
        lo = [
            _err(ys[0], dr_s["self_minus_cross_03"]["ci95"])[0],
            _err(ys[1], dr_p["self_minus_cross_03"]["ci95"])[0],
            dr_s["rand8_self_minus_cross_sd"],
            _err(ys[3], blob["prompt_explicit_control"]["self_minus_cross"]["ci95"])[0],
            _err(ys[4], blob["gaslight_control"]["self_minus_cross"]["ci95"])[0],
        ]
        hi = [
            _err(ys[0], dr_s["self_minus_cross_03"]["ci95"])[1],
            _err(ys[1], dr_p["self_minus_cross_03"]["ci95"])[1],
            dr_s["rand8_self_minus_cross_sd"],
            _err(ys[3], blob["prompt_explicit_control"]["self_minus_cross"]["ci95"])[1],
            _err(ys[4], blob["gaslight_control"]["self_minus_cross"]["ci95"])[1],
        ]
        return ys, lo, hi

    yq, loq, hiq = _vals(dq)
    yl, lol, hil = _vals(dl)
    ax2.bar(x - w / 2, yq, width=w * 0.92, color=C_QWEN, label="Qwen3-4B (75% Depth, Layer 26 of 36)", edgecolor="white", zorder=3)
    ax2.errorbar(x - w / 2, yq, yerr=[loq, hiq], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.8, zorder=4)
    ax2.bar(x + w / 2, yl, width=w * 0.92, color=C_LLAMA, label="Llama-3.2-3B (75% Depth, Layer 20 of 28)", edgecolor="white", zorder=3)
    ax2.errorbar(x + w / 2, yl, yerr=[lol, hil], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.8, zorder=4)
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.axvline(2.5, color="#666666", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.8)
    ax2.set_ylabel("Self Minus Cross Shift\n(Higher = More Self-Readout)")
    ax2.set_title("B. Steering Shift at Strength ±0.30 vs. Random Directions and Prompt Controls", fontweight="bold")
    ax2.legend(frameon=True, loc="upper left")

    fig.tight_layout(h_pad=2.2)
    fig.savefig(FIG / "fig5_causal_dose.png", bbox_inches="tight")
    fig.savefig(FIG / "fig5_causal_dose.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_hierarchy()
    fig2_level2b_proof()
    fig3_predictor_scaling()
    fig4_scaling_curves()
    fig5_causal_dose()
    print("Generated figures in", FIG)
