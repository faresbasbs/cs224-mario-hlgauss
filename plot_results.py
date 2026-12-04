"""Report figures from the training logs and the evaluation CSV. Mean over seeds, band = min..max over seeds.

    python plot_results.py                                   # every run in runs/
    python plot_results.py --eval results/eval_final.csv     # also the per-stage evaluation bars

Writes results/fig_*.png. A run is any folder runs/<name>_seed<N>/ with eval.csv / train_metrics.csv
(train_baseline.py should write the same files). Needs matplotlib.
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Colour follows the run, never its rank, so every figure uses the same colour for the same method.
COLORS = {"hl_gauss": "#2a78d6", "baseline": "#eb6834", "two_hot": "#1baf7a", "sigma025": "#eda100",
          "two_hot_rep": "#1baf7a", "sigma025_rep": "#eda100", "hl_gauss_q0": "#7c4dcc", "baseline_rep": "#eb6834"}   # replications share their method's colour and
#                                                                  never share a figure with it (--skip)
EXTRA = ["#e87ba4", "#008300"]
LABELS = {"hl_gauss": "HL-Gauss (ours)", "baseline": "Huber DDQN (baseline)", "two_hot": "Two-hot (ablation)",
          "sigma025": "HL-Gauss, σ/ς = 0.25", "two_hot_rep": "Two-hot (ablation, replication)",
          "sigma025_rep": "HL-Gauss, σ/ς = 0.25 (replication)", "hl_gauss_q0": "HL-Gauss, Q starts ≈ 0",
          "baseline_rep": "Huber DDQN (baseline, replication)"}
ORDER = ["hl_gauss", "baseline", "two_hot", "sigma025", "two_hot_rep", "sigma025_rep", "hl_gauss_q0", "baseline_rep"]
INK, MUTED, GRID = "#2b2b29", "#6b6a64", "#e4e3de"


def style(ax, title, ylabel, xlabel="environment steps (millions)"):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_runs(root: Path, filename: str):
    """{name: {seed: rows}} for every runs/<name>_seed<N>/<filename>."""
    runs = defaultdict(dict)
    for f in sorted(root.glob(f"*_seed*/{filename}")):
        m = re.fullmatch(r"(.+)_seed(\d+)", f.parent.name)
        if m and m.group(1) != "smoke":
            rows = read_csv(f)
            if rows:
                runs[m.group(1)][int(m.group(2))] = rows
    return dict(sorted(runs.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else 99))


def color(name, names):
    return COLORS.get(name) or EXTRA[[n for n in names if n not in COLORS].index(name) % len(EXTRA)]


def curve(runs, column, smooth):
    """Common steps, mean and min/max over seeds of a column, smoothed by a trailing window."""
    series = []
    for rows in runs.values():
        y = np.array([float(r[column]) for r in rows])
        if smooth > 1:
            y = np.array([y[max(0, i - smooth + 1):i + 1].mean() for i in range(len(y))])
        series.append((np.array([int(r["step"]) for r in rows]), y))
    n = min(len(s[0]) for s in series)
    steps, ys = series[0][0][:n], np.stack([s[1][:n] for s in series])
    return steps / 1e6, ys.mean(0), ys.min(0), ys.max(0), len(series)


def line_figure(runs, column, title, ylabel, out, smooth=1, ax=None, max_step=None):
    """One line per run (mean over seeds, band = min..max). With ax, draw there and leave saving to the caller."""
    if not runs:
        return
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    names, ends = list(runs), []
    for name, seeds in runs.items():
        if not all(column in rows[0] and len(rows) >= 3 for rows in seeds.values()):
            continue   # a run that has only just started
        x, mean, lo, hi, n = curve(seeds, column, smooth)
        if max_step:
            keep = x <= max_step / 1e6
            x, mean, lo, hi = x[keep], mean[keep], lo[keep], hi[keep]
        c = color(name, names)
        ax.fill_between(x, lo, hi, color=c, alpha=0.15, linewidth=0)
        ax.plot(x, mean, color=c, linewidth=2, label=f"{LABELS.get(name, name)} (n={n})")
        ends.append((mean[-1], x[-1], LABELS.get(name, name).split(" (")[0]))
    # Direct end labels only where they don't collide; the legend always names every line.
    lo, hi = ax.get_ylim()
    placed = []
    for y, xe, text in sorted(ends):
        if all(abs(y - p) > 0.05 * (hi - lo) for p in placed):
            ax.annotate(text, (xe, y), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
            placed.append(y)
    style(ax, title, ylabel)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    if own:
        fig.tight_layout()
        fig.savefig(out)
        plt.close(fig)
        print("wrote", out)


def q0_figure(ev, tr, out, smooth):
    """The Q ≈ 0 variation: its starting Q (first 500k steps) and its learning curve, vs. HL-Gauss and the baseline."""
    names = ("hl_gauss", "hl_gauss_q0", "baseline")
    if "hl_gauss_q0" not in ev:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=150)
    line_figure({k: tr[k] for k in names if k in tr}, "q_mean", "Mean predicted Q, first 500k steps", "Q", None,
                ax=axes[0], max_step=500_000)
    line_figure({k: ev[k] for k in names if k in ev}, "stages_cleared", "Stages cleared in a game from 1-1",
                "stages cleared", None, smooth, ax=axes[1])
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def eval_bars(eval_csv, out):
    rows = read_csv(eval_csv)
    names = sorted({r["run"] for r in rows}, key=lambda n: ORDER.index(n) if n in ORDER else 99)
    splits = [s for s in ("seen", "held-out") if any(r["split"] == s for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), dpi=150)
    for ax, (metric, ylabel) in zip(axes, (("completed", "stages completed (fraction)"),
                                           ("max_x", "x-distance per stage"))):
        width = 0.8 / len(names)
        for i, name in enumerate(names):
            c = color(name, names)
            for j, split in enumerate(splits):
                per_seed = defaultdict(list)
                for r in rows:
                    if r["run"] == name and r["split"] == split:
                        per_seed[r["seed"]].append(float(r[metric]))
                vals = [np.mean(v) for v in per_seed.values()]
                xpos = j + (i - (len(names) - 1) / 2) * width
                ax.bar(xpos, np.mean(vals), width * 0.9, color=c, label=LABELS.get(name, name) if j == 0 else None)
                ax.scatter([xpos] * len(vals), vals, s=12, color=INK, zorder=3, linewidths=0)
        ax.set_xticks(range(len(splits)), [f"{s} stages" for s in splits])
        style(ax, ylabel, "", xlabel="")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Greedy policy, one game per stage; bar = mean over seeds, dots = seeds",
                 fontsize=9, color=MUTED, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--eval", default=None, help="CSV written by evaluate.py")
    p.add_argument("--out", default="results")
    p.add_argument("--smooth", type=int, default=5, help="trailing window, in evaluations / log rows")
    p.add_argument("--skip", nargs="*", default=["two_hot_rep", "sigma025_rep", "hl_gauss_q0", "baseline_rep"],
                   help="run names left out of the main curves (the Q ≈ 0 run gets its own figure)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.runs)

    ev, tr = load_runs(root, "eval.csv"), load_runs(root, "train_metrics.csv")
    q0_figure(ev, tr, out / "fig_q0.png", args.smooth)
    ev, tr = ({k: v for k, v in d.items() if k not in args.skip} for d in (ev, tr))
    line_figure(ev, "stages_cleared", "Stages cleared in a game from 1-1 (in-training evaluation)",
                "stages cleared", out / "fig_stages_cleared.png", args.smooth)
    line_figure(tr, "q_mean", "Mean predicted Q of the actions taken", "Q", out / "fig_q_mean.png")
    line_figure(tr, "target_mean", "Mean TD target y", "y", out / "fig_target_mean.png")
    line_figure({k: v for k, v in tr.items() if k != "baseline"}, "entropy",
                "Entropy of the predicted value distribution", "nats", out / "fig_entropy.png")
    if args.eval:
        eval_bars(args.eval, out / "fig_eval_stages.png")


if __name__ == "__main__":
    main()
