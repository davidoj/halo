import re, ast, sys
import matplotlib.pyplot as plt
SURFACE, INK2, GRID = "#fcfcfb", "#52514e", "#e4e3df"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "font.size": 10})
runs = [("qwen3-4b__labels-qwen3-4b", "4B on 4B's rates (self)", "#2a78d6", "-"),
        ("qwen3-14b__labels-qwen3-4b", "14B on 4B's rates (other)", "#2a78d6", "--"),
        ("qwen3-14b__labels-qwen3-14b", "14B on 14B's rates (self)", "#eb6834", "-"),
        ("qwen3-4b__labels-qwen3-14b", "4B on 14B's rates (other)", "#eb6834", "--")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for name, label, color, ls in runs:
    text = open(f"data/selfpred/logs/{name}.log").read().replace("\r", "\n")
    logs = [ast.literal_eval(m) for m in re.findall(r"\{'loss'[^}]*\}", text)]
    steps = [10 * (i + 1) for i in range(len(logs))]
    loss = [float(l["loss"]) for l in logs]; acc = [float(l["mean_token_accuracy"]) for l in logs]
    axes[0].plot(steps, loss, color=color, ls=ls, lw=2, marker="o", ms=4, label=label)
    axes[1].plot(steps, acc, color=color, ls=ls, lw=2, marker="o", ms=4, label=label)
    print(label, "final loss", loss[-1], "final token acc", acc[-1])
axes[0].set(yscale="log", xlabel="optimizer step (16 rows each; 77 steps = 1 epoch)", ylabel="training loss (log scale)",
            title="Training loss, logged every 10 steps")
axes[1].set(xlabel="optimizer step", ylabel="mean token accuracy on answer tokens", title="Training token accuracy")
for ax in axes: ax.axvline(77, color=GRID, lw=1.5)
axes[0].legend(fontsize=9)
fig.suptitle("Training curves of the models (Halo LoRA SFT, 1,228 rows, 2 epochs; no eval loss was logged)", fontsize=11)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=200)
