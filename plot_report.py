"""Learning curves, held-out results and a summary table for the report. Owner: Alqaseem.

    python plot_report.py                                   # reads results/training/ and results/heldout_eval.csv
    python plot_report.py --runs results/training --heldout results/heldout_eval.csv results/heldout_2-1.csv --out results/figures

Reads every run folder runs/<name>_seed<N>/ (train_metrics.csv, eval.csv), groups the seeds of each <name>, and
writes into --out:
- eval_curves.png: stages cleared and furthest x during training (eval game every 50k steps)
- train_metrics.png: loss, q_mean, target_mean, entropy, clip_frac every 10k steps
- heldout.png: held-out stage results (from eval_heldout.py), one dot per seed
- summary.csv: final training performance and held-out results per run, mean and std over seeds

Curves: the line is the mean over seeds, the band the min to max over seeds (with 3 seeds a std band says
little). Eval games are deterministic single games, so they are noisy: --smooth averages over a window of evals.
Runs with fewer than 2 seeds are drawn without a band. Missing metrics (the baseline has no entropy or
clip_frac) are skipped.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Fixed color per method, so a method has the same color in every figure. Validated categorical order.
COLORS = {"hl_gauss": "#2a78d6", "baseline": "#eb6834", "baseline_rep": "#eb6834", "two_hot": "#1baf7a",
          "two_hot_rep": "#1baf7a", "sigma025": "#eda100", "sigma025_rep": "#eda100"}   # same as plot_results.py
EXTRA = ["#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LABELS = {"baseline": "Huber DDQN (baseline)", "hl_gauss": "HL-Gauss (method)", "two_hot": "Two-hot (ablation)",
          "sigma025": "HL-Gauss, σ/ς = 0.25", "two_hot_rep": "Two-hot (replication)",
          "sigma025_rep": "HL-Gauss, σ/ς = 0.25 (replication)", "baseline_rep": "Huber DDQN (baseline, replication)"}
ORDER = list(COLORS)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
TRAIN_METRICS = [("loss", "Training loss*"), ("q_mean", "Mean Q (taken actions)"),
                 ("target_mean", "Mean TD target y"), ("entropy", "Predicted entropy (nats)"),
                 ("clip_frac", "Fraction of targets clipped")]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="results/training", help="folder with <name>_seed<N>/ run folders")
    p.add_argument("--skip", nargs="*", default=["two_hot_rep", "sigma025_rep", "baseline_rep", "hl_gauss_q0"],
                   help="runs left out (replications; the Q ≈ 0 variation has its own figure)")
    p.add_argument("--heldout", nargs="+", default=["results/heldout_eval.csv", "results/heldout_2-1.csv"],
                   help="eval_heldout.py output files (ours, and Marwan's baseline and two-hot)")
    p.add_argument("--out", default="results/figures")
    p.add_argument("--smooth", type=int, default=3, help="rolling window, in eval games, for the eval curves")
    p.add_argument("--last", type=int, default=5, help="final performance = mean of the last N eval games")
    return p.parse_args()


def load_runs(root: Path) -> dict:
    """{name: {seed: {"train": DataFrame | None, "eval": DataFrame | None}}}"""
    runs = {}
    for folder in sorted(root.glob("*_seed*")):
        m = re.fullmatch(r"(.+)_seed(\d+)", folder.name)
        if not m or not folder.is_dir():
            continue
        data = {}
        for kind, file in (("train", "train_metrics.csv"), ("eval", "eval.csv")):
            path = folder / file
            df = pd.read_csv(path) if path.exists() else None
            data[kind] = df if df is not None and len(df) else None
        runs.setdefault(m.group(1), {})[int(m.group(2))] = data
    return dict(sorted(runs.items(), key=lambda kv: (ORDER.index(kv[0]) if kv[0] in ORDER else 99, kv[0])))


def color_of(name: str, names: list) -> str:
    if name in COLORS:
        return COLORS[name]
    others = [n for n in names if n not in COLORS]
    return EXTRA[others.index(name) % len(EXTRA)]


def style(ax, title: str, xlabel: str = "Environment steps (millions)"):
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")


def seed_curves(seeds: dict, kind: str, column: str, smooth: int = 1) -> pd.DataFrame | None:
    """One column per seed, indexed by step; rows where any seed is missing are dropped."""
    cols = {}
    for seed, data in seeds.items():
        df = data[kind]
        if df is None or column not in df:
            continue
        s = df.set_index("step")[column].astype(float)
        cols[seed] = s.rolling(smooth, min_periods=1).mean() if smooth > 1 else s
    return pd.DataFrame(cols).dropna() if cols else None


def draw_band(ax, curves: pd.DataFrame, color: str, label: str):
    x = curves.index.to_numpy() / 1e6
    mean = curves.mean(axis=1).to_numpy()
    if curves.shape[1] > 1:
        ax.fill_between(x, curves.min(axis=1), curves.max(axis=1), color=color, alpha=0.15, linewidth=0)
    ax.plot(x, mean, color=color, linewidth=2, label=f"{label}, n={curves.shape[1]}")
    return x[-1], mean[-1]


def direct_labels(ax, ends: list):
    """Label each line at its right end; nudge labels apart so they do not overlap."""
    if not ends:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.06
    placed = []
    for x, y, text in sorted(ends, key=lambda e: e[1]):
        while any(abs(y - p) < gap for p in placed):
            y += gap
        placed.append(y)
        ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)


def plot_eval_curves(runs: dict, out: Path, smooth: int):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    panels = [("stages_cleared", "Stages cleared per eval game (from 1-1, 3 lives)"),
              ("max_x", "Furthest x in the last stage reached")]
    for ax, (column, title) in zip(axes, panels):
        ends = []
        for name, seeds in runs.items():
            curves = seed_curves(seeds, "eval", column, smooth)
            if curves is not None and len(curves):
                x, y = draw_band(ax, curves, color_of(name, list(runs)), LABELS.get(name, name))
                ends.append((x, y, LABELS.get(name, name).split(" (")[0]))
        style(ax, title)
        direct_labels(ax, ends)
        ax.margins(x=0.02)
        ax.set_xlim(right=ax.get_xlim()[1] * 1.18)   # room for the end labels
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Training progress: mean over seeds, band = min–max, rolling mean of {smooth} eval games",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.savefig(out / "eval_curves.png", dpi=200)
    plt.close(fig)


def plot_train_metrics(runs: dict, out: Path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    axes = axes.ravel()
    for ax, (column, title) in zip(axes, TRAIN_METRICS):
        for name, seeds in runs.items():
            curves = seed_curves(seeds, "train", column)
            if curves is not None and len(curves):
                draw_band(ax, curves, color_of(name, list(runs)), LABELS.get(name, name))
        style(ax, title)
    axes[-1].axis("off")
    handles, labels = axes[2].get_legend_handles_labels()
    axes[-1].legend(handles, labels, frameon=False, fontsize=9, loc="center left")
    axes[-1].text(0, 0.1, "*Huber loss (baseline) and cross-entropy (classification)\n"
                          "are on different scales: compare trends, not values.",
                  transform=axes[-1].transAxes, fontsize=8, color=TEXT2)
    fig.suptitle("Training diagnostics, logged every 10k steps (mean over seeds, band = min–max)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.savefig(out / "train_metrics.png", dpi=200)
    plt.close(fig)


def plot_heldout(df: pd.DataFrame, out: Path, names: list):
    greedy = df[df["episode"] == 0]
    noisy = df[df["episode"] > 0]
    order = sorted(df["run"].unique(), key=lambda n: (ORDER.index(n) if n in ORDER else 99, n))
    level = df["level"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), constrained_layout=True)
    rng = np.random.default_rng(0)
    for ax, (data, title) in zip(axes, [(greedy, "Greedy policy: furthest x (one game per seed)"),
                                         (noisy, "ε = 0.05: furthest x (all games, all seeds)")]):
        for i, name in enumerate(order):
            values = data.loc[data["run"] == name, "max_x"].to_numpy(float)
            if not len(values):
                continue
            color = color_of(name, names)
            jitter = rng.uniform(-0.12, 0.12, len(values))
            ax.scatter(np.full(len(values), i) + jitter, values, s=40, color=color, edgecolor="white",
                       linewidth=1.5, zorder=3)
            ax.hlines(values.mean(), i - 0.28, i + 0.28, color=TEXT, linewidth=2, zorder=4)
            done = data.loc[data["run"] == name, "completed"].mean()
            ax.annotate(f"mean {values.mean():.0f}\ncleared {done:.0%}", (i + 0.32, values.mean()),
                        va="center", fontsize=8, color=TEXT, zorder=2,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.6, pad=1))
        ax.set_xticks(range(len(order)), [LABELS.get(n, n).replace(" (", "\n(") for n in order], fontsize=8)
        ax.set_xlim(-0.5, len(order) - 0.2)
        style(ax, title, xlabel="")
    axes[0].set_ylabel(f"Furthest x on {level}", fontsize=9, color=TEXT2)
    fig.suptitle(f"Held-out stage {level} (never trained on): dots = games, bar = mean",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.savefig(out / "heldout.png", dpi=200)
    plt.close(fig)


def summary_table(runs: dict, heldout: pd.DataFrame | None, last: int) -> pd.DataFrame:
    rows = []
    for name, seeds in runs.items():
        per_seed = {}
        for seed, data in seeds.items():
            ev = data["eval"]
            if ev is not None:
                tail = ev.tail(last)
                per_seed[seed] = (tail["stages_cleared"].mean(), tail["max_x"].mean(), int(ev["step"].max()))
        if not per_seed:
            continue
        stages, max_x, steps = (np.array(v) for v in zip(*per_seed.values()))
        row = {"run": name, "seeds": len(per_seed), "last_step_min": steps.min(),
               f"final_stages_cleared_mean": stages.mean(), "final_stages_cleared_std": stages.std(ddof=0),
               "final_max_x_mean": max_x.mean(), "final_max_x_std": max_x.std(ddof=0)}
        if heldout is not None:
            h = heldout[heldout["run"] == name]
            g, n = h[h["episode"] == 0], h[h["episode"] > 0]
            row.update({"heldout_greedy_max_x_mean": g["max_x"].mean(), "heldout_greedy_max_x_std": g["max_x"].std(ddof=0),
                        "heldout_greedy_cleared": g["completed"].mean(),
                        "heldout_noisy_max_x_mean": n["max_x"].mean(), "heldout_noisy_cleared": n["completed"].mean()})
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {k: v for k, v in load_runs(Path(args.runs)).items() if k not in args.skip}
    files = [f for f in args.heldout if Path(f).exists()]
    heldout = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None
    if heldout is not None:
        heldout["run"] = heldout["run"].astype(str)
    if not runs and heldout is None:
        raise SystemExit(f"nothing to plot: no {args.runs}/<name>_seed<N>/ folders and no {args.heldout}")

    for name, seeds in runs.items():
        steps = {s: int(d["eval"]["step"].max()) if d["eval"] is not None else 0 for s, d in seeds.items()}
        print(f"{name}: seeds {sorted(seeds)}, last eval step per seed {steps}")
    if runs:
        plot_eval_curves(runs, out, args.smooth)
        plot_train_metrics(runs, out)
    if heldout is not None:
        plot_heldout(heldout, out, list(runs) or list(heldout["run"].unique()))
    table = summary_table(runs, heldout, args.last)
    if len(table):
        table.to_csv(out / "summary.csv", index=False)
        print("\n" + table.to_string(index=False))
    print(f"\nSaved figures to {out.resolve()}")


if __name__ == "__main__":
    main()
