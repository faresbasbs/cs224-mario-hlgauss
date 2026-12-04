"""Plot what one training target looks like as a distribution over the bins: two-hot vs HL-Gauss (σ/ς 0.25, 0.75).

    python plot_targets.py            # writes results/figures/targets_{ablation,sigma,all}.png

Used for the ablation and variation slides. Same range and bins as every run: 101 bins on [-60, 660].
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

plt.rcParams.update({"font.size": 12})

from hl_gauss import project
from projection_mock import bin_centers

V_MIN, V_MAX, M = -60.0, 660.0, 101
WIDTH = (V_MAX - V_MIN) / M
Y = 103.0                     # a typical target once Q has settled (mean Q ≈ 110)
OUT = Path("results/figures")
STYLE = {"two_hot": ("two-hot ablation", "#1baf7a"),
         0.25: ("HL-Gauss σ/ς = 0.25", "#eda100"),
         0.75: ("HL-Gauss σ/ς = 0.75 (ours)", "#2a78d6")}


def target(kind):
    y = torch.tensor([Y])
    if kind == "two_hot":
        return project(y, V_MIN, V_MAX, M, 0.0, mode="two_hot")[0]
    return project(y, V_MIN, V_MAX, M, kind * WIDTH, mode="hl_gauss")[0]


def plot(kinds, path):
    c = bin_centers(V_MIN, V_MAX, M).numpy()
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.8 * len(kinds), 3.6), sharey=True)
    for ax, k in zip(axes, kinds):
        p = target(k).numpy()
        label, colour = STYLE[k]
        ax.bar(c, p, width=WIDTH * 0.9, color=colour)
        ax.axvline(Y, color="#333333", lw=1, ls="--")
        ax.set_xlim(Y - 4.5 * WIDTH, Y + 4.5 * WIDTH)
        ax.set_title(f"{label}\n{(p > 0.01).sum()} bins get > 1%", fontsize=12)
        ax.set_xlabel("bin centre (return)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(f"target probability for y = {Y:g}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("wrote", path)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plot(["two_hot", 0.75], OUT / "targets_ablation.png")
    plot([0.25, 0.75], OUT / "targets_sigma.png")
    plot(["two_hot", 0.25, 0.75], OUT / "targets_all.png")
