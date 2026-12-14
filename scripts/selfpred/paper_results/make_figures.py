"""Generate publication-quality figures from archived JSONs in paper_results/."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RES = Path(__file__).resolve().parent
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 180,
    }
)


def _err(val: float, ci: list[float]) -> tuple[float, float]:
    return max(0.0, val - ci[0]), max(0.0, ci[1] - val)


def fig1_hierarchy() -> None:
    d2a = json.load(open(RES / "level2_decile_2A.json"))["blocks"]
    d2b = json.load(open(RES / "level2_decile_2B.json"))["blocks"]
    d2b_c = json.load(open(RES / "level2_controls.json"))["controls"]["len_toks"]
    d2b_ood = json.load(open(RES / "level2_ood_dolly.json"))["targets"]["len_toks"]
    d2c = json.load(open(RES / "level2_mmlu.json"))["targets"]["p_true"]
    d3 = json.load(open(RES / "level3_lora_cos.json"))["blocks"]
    d3p = json.load(open(RES / "qwen4b_vs_llama3b_probes.json"))

    tasks = [
        "L2A: Choice Prob\nP(A | x)",
        "L2B: Resp Length\n(ID, UltraFeedback)",
        "L2B: Resp Length\n(OOD, Dolly-15k)",
        "L2C: MMLU\nCorrectness",
        "L3: Fine-Tuning\nGrad Alignment (cos)",
    ]
    x = np.arange(len(tasks))
    w = 0.22

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.8), gridspec_kw={"width_ratios": [1.50, 1.18]})

    # Panel A: Forward probe vs Meta probe vs Trained LoRA vs vs-14B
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
        ("Stage 1 direct-probe ceiling (95%, pos. ctrl)", dir_vals, "#2b5c8f", -1.5 * w),
        ("Stage 1 meta-probe ceiling (95%)", meta_vals, "#6baed6", -0.5 * w),
        ("Stage 2 LoRA 2x2 (self vs other)", lora_vals, "#d95f02", 0.5 * w),
        ("Stage 2 LoRA (self vs Qwen3-14B)", ext14_vals, "#1b9e77", 1.5 * w),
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
        ax1.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.5, zorder=4)

    ax1.axhline(0, color="#333333", linewidth=0.9)
    ax1.axhspan(-0.05, 0.05, color="#eeeeee", alpha=0.6, zorder=1, label="TOST +-0.05 band")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=8.8)
    ax1.set_ylabel("Privileged self-advantage S (discordant pairs)")
    ax1.set_title("A. Forward-State Accessibility Governs Introspection (Qwen3-4B vs Llama-3.2-3B)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(-0.08, 0.72)
    ax1.legend(frameon=True, fontsize=8, loc="upper right")

    # Panel B: Level-3 forward probes & trained LoRA (cos/sgd/loss) vs backward loss+gnorm
    d3_sgd = json.load(open(RES / "level3_lora_sgd.json"))["blocks"]
    d3_loss = json.load(open(RES / "level3_lora_loss.json"))["blocks"]
    l3_labels = [
        "Fwd Probe\n4B-14B\nadam",
        "Fwd Probe\n4B-Llama\ncos resid",
        "LoRA 2x2\n4B-Llama\ncos",
        "LoRA 2x2\n4B-Llama\nsgd",
        "LoRA 2x2\n4B-Llama\nown loss",
        "Backward\n4B-14B\nloss+gnorm",
        "Backward\n4B-Llama\nloss+gnorm",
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
    colors_b = ["#888888", "#888888", "#d95f02", "#d95f02", "#d95f02", "#7570b3", "#7570b3"]
    xb = np.arange(len(l3_labels))
    lo_b = [_err(s, c)[0] for s, c in zip(l3_s, l3_ci)]
    hi_b = [_err(s, c)[1] for s, c in zip(l3_s, l3_ci)]
    ax2.bar(xb, l3_s, width=0.62, color=colors_b, edgecolor="white", zorder=3)
    ax2.errorbar(xb, l3_s, yerr=[lo_b, hi_b], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.5, zorder=4)
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.axhspan(-0.05, 0.05, color="#eeeeee", alpha=0.6, zorder=1)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(l3_labels, fontsize=7.2)
    ax2.set_ylabel("Self-advantage S (discordant pairs)")
    ax2.set_title("B. Level 3 & Own-Surprisal: Forward Null vs Backward Signal", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(-0.09, 0.26)

    fig.tight_layout()
    fig.savefig(FIG / "fig1_three_level_hierarchy.png", bbox_inches="tight")
    fig.savefig(FIG / "fig1_three_level_hierarchy.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_level2b_proof() -> None:
    id_c = json.load(open(RES / "level2_controls.json"))["controls"]
    ood_c = json.load(open(RES / "level2_ood_dolly.json"))["targets"]
    sq = json.load(open(RES / "causal_steer_qwen3-4b.json"))
    sl = json.load(open(RES / "causal_steer_llama-3_2-3b-instruct.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: ID vs OOD across len_toks, len_chars, len_words
    groups = ["ID Tokens", "ID Chars", "ID Words", "OOD Tokens", "OOD Chars", "OOD Words"]
    srcs = [
        id_c["len_toks"], id_c["len_chars"], id_c["len_words"],
        ood_c["len_toks"], ood_c["len_chars"], ood_c["len_words"],
    ]
    x = np.arange(len(groups))
    w = 0.25
    for label, key, pset, color, off in (
        ("Self vs Other Small (disc)", "self_vs_other_small", "disc", "#d95f02", -w),
        ("Self vs Qwen3-14B (disc)", "self_vs_qwen14b", "disc", "#1b9e77", 0.0),
        ("Self vs Qwen3-14B (conc ctrl)", "self_vs_qwen14b", "conc", "#999999", w),
    ):
        ys = [s[key][pset]["S"] for s in srcs]
        lo = [_err(s[key][pset]["S"], s[key][pset]["ci95"])[0] for s in srcs]
        hi = [_err(s[key][pset]["S"], s[key][pset]["ci95"])[1] for s in srcs]
        ax1.bar(x + off, ys, width=w * 0.92, color=color, label=label, edgecolor="white", zorder=3)
        ax1.errorbar(x + off, ys, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5, zorder=4)
    ax1.axhline(0, color="#333333", linewidth=0.9)
    ax1.axvline(2.5, color="#666666", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.8)
    ax1.set_ylabel("Privileged self-advantage S")
    ax1.set_title("A. Level-2B Response Length: ID (UltraFeedback) and Zero-Shot OOD (Dolly-15k)", fontsize=10, fontweight="bold")
    ax1.set_ylim(-0.03, 0.22)
    ax1.legend(frameon=True, fontsize=8, loc="upper left")

    # Panel B: Causal steering self - cross readout shift (all_toks) for Qwen3-4B and Llama-3.2-3B
    dirs = ["v_self", "v_spec\n(orth.)", "v_other", "v_rand0", "v_rand1", "v_rand2"]
    dkeys = ["v_self", "v_spec", "v_other", "v_rand0", "v_rand1", "v_rand2"]
    xb = np.arange(len(dirs))
    wb = 0.36
    for label, blob, color, off in (
        ("Qwen3-4B (L26/36)", sq, "#2b5c8f", -wb / 2),
        ("Llama-3.2-3B (L20/28)", sl, "#e7298a", wb / 2),
    ):
        ys = [blob["meta_self_minus_cross"]["all_toks"][k]["self_minus_cross"] for k in dkeys]
        lo = [_err(blob["meta_self_minus_cross"]["all_toks"][k]["self_minus_cross"], blob["meta_self_minus_cross"]["all_toks"][k]["ci95"])[0] for k in dkeys]
        hi = [_err(blob["meta_self_minus_cross"]["all_toks"][k]["self_minus_cross"], blob["meta_self_minus_cross"]["all_toks"][k]["ci95"])[1] for k in dkeys]
        ax2.bar(xb + off, ys, width=wb * 0.92, color=color, label=label, edgecolor="white", zorder=3)
        ax2.errorbar(xb + off, ys, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5, zorder=4)
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(dirs, fontsize=8.5)
    ax2.set_ylabel("Frozen LoRA shift: Self minus Cross")
    ax2.set_title("B. 75%-Layer Causal Steering (No Retraining)", fontsize=10, fontweight="bold")
    ax2.legend(frameon=True, fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIG / "fig2_level2b_proof.png", bbox_inches="tight")
    fig.savefig(FIG / "fig2_level2b_proof.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_predictor_scaling() -> None:
    labels = [
        "4B\nUntrained",
        "4B\nOwn 1.2k",
        "4B\nexp9",
        "14B\nUntrained",
        "14B\nexp9",
        "14B\nexp9_cal",
        "32B\nUntrained",
        "32B\nexp9_cal",
    ]
    all_acc = [0.434, 0.7841, 0.8001, 0.6953, 0.8325, 0.8368, 0.7095, 0.8216]
    unseen_acc = [0.420, 0.7774, 0.7940, 0.7053, 0.8284, 0.8329, 0.7151, 0.8162]
    seen_acc = [0.584, 0.8598, 0.8690, 0.5950, 0.8734, 0.8756, 0.6533, 0.8760]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11.0, 4.5))
    ax.bar(x - w, all_acc, width=w * 0.92, color="#2b5c8f", label="All 777 test datasets (1-sample)", zorder=3)
    ax.bar(x, unseen_acc, width=w * 0.92, color="#d95f02", label="496 unseen-behaviour datasets", zorder=3)
    ax.bar(x + w, seen_acc, width=w * 0.92, color="#1b9e77", label="281 seen-behaviour datasets", zorder=3)
    ax.axhline(0.9285, color="#555555", linestyle="--", linewidth=1.1, label="1-seed Haiku oracle ceiling (0.9285)")
    ax.axhline(0.5, color="#999999", linestyle=":", linewidth=0.9, label="Chance (0.50)")
    for i, v in enumerate(all_acc):
        ax.text(x[i] - w, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylabel("Within-behaviour ranking accuracy")
    ax.set_ylim(0.35, 1.08)
    ax.set_title("Fine-Tuning Effect Predictor Scaling (4B -> 14B -> 32B) on 777 Held-Out Haiku Datasets", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8, loc="upper left", ncol=2)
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8))

    # Panel A: Level-2B across 0.6B -> 32B
    for label, key, color, marker, ls, jit in (
        ("Direct probe ceiling (95%)", "direct_probe_95", "#2b5c8f", "s", "--", 0.94),
        ("Trained LoRA 2x2 ID (len_toks)", "lora_uf_toks", "#d95f02", "o", "-", 0.98),
        ("Trained LoRA 2x2 OOD Dolly (len_toks)", "lora_dl_toks", "#1b9e77", "^", "-", 1.02),
        ("Trained LoRA 2x2 ID (len_chars)", "lora_uf_chars", "#e7298a", "d", ":", 1.06),
    ):
        ys = [s2[m][key]["S"] for m, _ in models]
        lo = [_err(s2[m][key]["S"], s2[m][key]["ci95"])[0] for m, _ in models]
        hi = [_err(s2[m][key]["S"], s2[m][key]["ci95"])[1] for m, _ in models]
        ax1.errorbar(xs * jit, ys, yerr=[lo, hi], label=label, color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=6, capsize=3, zorder=3)
    ax1.axhline(0, color="#333333", linewidth=0.9)
    ax1.set_xscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["0.6B", "1.7B", "4B", "8B", "14B", "32B"])
    ax1.set_xlabel("Qwen3 model size (paired vs Llama-3.2-3B-Instruct)")
    ax1.set_ylabel("Privileged self-advantage S (discordant pairs)")
    ax1.set_title("A. Level-2B Present-State Length: Positive Across 0.6B to 32B", fontsize=10.2, fontweight="bold")
    ax1.set_ylim(-0.04, 0.34)
    ax1.legend(frameon=True, fontsize=8, loc="upper left", ncol=2)

    # Panel B: Level-3 across 0.6B -> 32B
    for label, var, sec, color, marker, ls, jit in (
        ("Backward loss+gnorm (sgd)", "sgd", "loss_gnorm", "#7570b3", "s", "-", 1.00),
        ("Forward probe concat (adam)", "adam", "concat", "#2b5c8f", "o", "-", 0.95),
        ("Forward probe concat (cos)", "cos", "concat", "#d95f02", "^", "--", 1.00),
        ("Forward probe concat (sgd)", "sgd", "concat", "#1b9e77", "d", ":", 1.05),
    ):
        ys = [s3[m][var][sec]["disc"]["S"] for m, _ in models]
        lo = [_err(s3[m][var][sec]["disc"]["S"], s3[m][var][sec]["disc"]["ci95"])[0] for m, _ in models]
        hi = [_err(s3[m][var][sec]["disc"]["S"], s3[m][var][sec]["disc"]["ci95"])[1] for m, _ in models]
        ax2.errorbar(xs * jit, ys, yerr=[lo, hi], label=label, color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=6, capsize=3, zorder=3)
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.axhspan(-0.05, 0.05, color="#eeeeee", alpha=0.6, zorder=1, label="TOST +-0.05 band")
    ax2.set_xscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["0.6B", "1.7B", "4B", "8B", "14B", "32B*"])
    ax2.set_xlabel("Qwen3 model size (paired vs Llama-3.2-3B-Instruct; *32B N=609)")
    ax2.set_ylabel("Privileged self-advantage S (discordant pairs)")
    ax2.set_title("B. Level-3 Fine-Tuning Alignment: Forward Null vs Backward Signal", fontsize=10.2, fontweight="bold")
    ax2.set_ylim(-0.06, 0.42)
    ax2.legend(frameon=True, fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG / "fig4_scaling_curves.png", bbox_inches="tight")
    fig.savefig(FIG / "fig4_scaling_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def fig5_causal_dose() -> None:
    dq = json.load(open(RES / "causal_dose_qwen3-4b.json"))
    dl = json.load(open(RES / "causal_dose_llama-3_2-3b-instruct.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: 5-point dose-response (self - cross shift vs steering alpha)
    for label, blob, dkey, color, marker in (
        ("Qwen3-4B v_self (r=0.996, +45.0 toks)", dq, "v_self", "#2b5c8f", "o"),
        ("Qwen3-4B v_spec (r=0.999, +32.1 toks)", dq, "v_spec", "#6baed6", "s"),
        ("Llama-3.2-3B v_spec (r=0.939, +97.5 toks)", dl, "v_spec", "#e7298a", "^"),
    ):
        dr = blob["dose_response"][dkey]
        alphas = np.array(dr["alphas"])
        sc = np.array(dr["self_pred"]) - np.array(dr["cross_pred"])
        sc = sc - sc[2]  # center at alpha=0
        ax1.plot(alphas, sc, marker=marker, color=color, linewidth=2.0, markersize=6.5, label=label, zorder=3)
    ax1.axhline(0, color="#333333", linewidth=0.9)
    ax1.axvline(0, color="#999999", linestyle=":", linewidth=0.9)
    ax1.set_xticks([-0.30, -0.15, 0.0, 0.15, 0.30])
    ax1.set_xlabel("75%-layer steering strength alpha (fraction of ||h||)")
    ax1.set_ylabel("Centered frozen LoRA shift (Self minus Cross)")
    ax1.set_title("A. 5-Point Causal Steering Dose-Response (Frozen Adapters)", fontsize=10.2, fontweight="bold")
    ax1.legend(frameon=True, fontsize=8.2, loc="upper left")

    # Panel B: Steering vs 8 random vectors, explicit prompt control, and gaslight control
    cats = ["v_self\n(+-0.30)", "v_spec\n(+-0.30)", "8 Random\nVectors\n(mean +- SD)", "Explicit\nPrompt\nLength", "Gaslight\nControl"]
    x = np.arange(len(cats))
    w = 0.36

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
    ax2.bar(x - w / 2, yq, width=w * 0.92, color="#2b5c8f", label="Qwen3-4B (L26/36)", edgecolor="white", zorder=3)
    ax2.errorbar(x - w / 2, yq, yerr=[loq, hiq], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5, zorder=4)
    ax2.bar(x + w / 2, yl, width=w * 0.92, color="#e7298a", label="Llama-3.2-3B (L20/28)", edgecolor="white", zorder=3)
    ax2.errorbar(x + w / 2, yl, yerr=[lol, hil], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5, zorder=4)
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.axvline(2.5, color="#666666", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylabel("Frozen LoRA shift: Self minus Cross")
    ax2.set_title("B. Steering Specificity vs Random Vectors and Prompt Controls", fontsize=10.2, fontweight="bold")
    ax2.legend(frameon=True, fontsize=8.2, loc="upper left")

    fig.tight_layout()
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
