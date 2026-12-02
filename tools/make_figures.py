#!/usr/bin/env python3
"""Draw the README/report graphs from the saved results.  Run from the repo root:
  python tools/make_figures.py
"""
import json, re
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, INK, GRID = "#2a78d6", "#eb6834", "#52514e", "#e4e3df"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "font.size": 10,
                     "axes.axisbelow": True, "grid.color": GRID, "legend.frameon": False,
                     "figure.facecolor": "white", "savefig.dpi": 150})
out = Path("figures"); out.mkdir(exist_ok=True)


def save(fig, name):
    fig.tight_layout(); fig.savefig(out / name); plt.close(fig); print(out / name)


m = json.loads(Path("results/p1_metrics.json").read_text())
r = json.loads(Path("results/report.json").read_text())

# P1 training curve (validation)
log = np.array(re.findall(r"epoch (\d+): val acc ([\d.]+) macro-F1 ([\d.]+)",
                          Path("results/p1_train_log.txt").read_text()), float)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(log[:, 0], log[:, 1], c=BLUE, lw=2, marker="o", ms=4, label="accuracy")
ax.plot(log[:, 0], log[:, 2], c=ORANGE, lw=2, marker="s", ms=4, label="macro-F1")
ax.set(xlabel="epoch", ylabel="validation score", title="P1: validation scores during training")
ax.set_xticks(log[:, 0]); ax.grid(axis="y"); ax.legend()
save(fig, "p1_training.png")

# P1 per-class recall
order = np.argsort(m["recall"])
fig, ax = plt.subplots(figsize=(7, 3.6))
bars = ax.barh([m["classes"][i] for i in order], [m["recall"][i] for i in order], color=BLUE, height=0.7)
ax.bar_label(bars, fmt="%.3f", padding=3, color=INK)
ax.set(xlim=(0, 1.1), xlabel="test recall", title="P1: recall by defect class"); ax.grid(axis="x")
save(fig, "p1_recall.png")

# P1 confusion matrix, row-normalised
cm = np.array(m["cm"], float); n = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.6, 5.6))
im = ax.imshow(n, cmap=LinearSegmentedColormap.from_list("blue", ["#f5f9fe", BLUE, "#0d366b"]), vmin=0, vmax=1)
for i in range(len(n)):
    for j in range(len(n)):
        if n[i, j] >= 0.005:
            ax.text(j, i, f"{n[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if n[i, j] > 0.45 else "black")
ax.set_xticks(range(len(n)), m["classes"], rotation=45, ha="right"); ax.set_yticks(range(len(n)), m["classes"])
ax.set(xlabel="predicted", ylabel="true", title="P1: test confusion matrix (share of each true class)")
fig.colorbar(im, ax=ax, shrink=0.8)
save(fig, "p1_confusion.png")

# P2 models against chance
names = {"logreg": "Logistic\nregression", "random_forest": "Random\nforest", "grad_boost": "Gradient\nboosting"}
fig, axs = plt.subplots(1, 2, figsize=(8, 3.3))
for ax, key, title, chance, top in ((axs[0], "roc_auc", "ROC-AUC", 0.5, 1.0),
                                    (axs[1], "fail_recall_at_10pct_far", "Fail recall at 10% false alarms", 0.1, 0.25)):
    bars = ax.bar([names[k] for k in r["models"]], [v[key] for v in r["models"].values()], color=BLUE, width=0.6)
    ax.bar_label(bars, fmt="%.3f", padding=3, color=INK)
    ax.axhline(chance, c=INK, ls="--", lw=1, label=f"chance = {chance}"); ax.set(ylim=(0, top), title=title)
    ax.grid(axis="y"); ax.legend(loc="upper right")
fig.suptitle("P2: SECOM models on later lots")
save(fig, "p2_models.png")

# P2 SPC: share of fail vs pass lots flagged per sensor
s = r["spc"]["sensors"]; fails = r["test_fails"]; passes = r["n_test"] - fails
x = np.arange(len(s))
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(x - 0.2, [100 * v["flagged_fail_lots"] / fails for v in s.values()], 0.38, color=BLUE, label="fail lots")
ax.bar(x + 0.2, [100 * (v["flagged_lots"] - v["flagged_fail_lots"]) / passes for v in s.values()], 0.38, color=ORANGE, label="pass lots")
ax.set_xticks(x, list(s)); ax.set(ylabel="% flagged", xlabel="sensor", ylim=(0, 110), title="P2: SPC flags fail and pass lots at similar rates")
ax.grid(axis="y"); ax.legend(ncol=2, loc="upper left")
save(fig, "p2_spc_rates.png")
