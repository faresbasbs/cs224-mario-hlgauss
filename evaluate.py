"""Evaluate checkpoints stage by stage: completion and x-distance on every stage, seen and held out.

Each game starts at one stage and ends at its flag or at the first death (make_env(one_stage=True), without the
training-only reward shaping). The policy is greedy, so a game is deterministic; --episodes N --epsilon 0.05 plays
N games with 5% random actions instead, to measure robustness.

Training always starts at 1-1 and no training run got past world 1, so world 1 counts as "seen" and worlds 2-8
as "held-out" (override with --heldout).

    python evaluate.py runs/hl_gauss_seed*/final.pt runs/two_hot_seed*/final.pt --out results/eval_final.csv
    python evaluate.py runs/hl_gauss_seed0/final.pt --levels 1-1 2-1            # quick check
"""
import argparse
import csv
import glob
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

import agent as agent_lib
from mario_env import NUM_STAGES, StageTracker, make_env, seed_everything

ALL_STAGES = [f"{s // 4 + 1}-{s % 4 + 1}" for s in range(NUM_STAGES)]
MAX_STEPS = 6_000   # a stage's clock runs out well before this; guards against a stuck emulator


def run_name(path: Path) -> tuple[str, int]:
    """runs/<name>_seed<N>/<file>.pt -> (name, N)."""
    m = re.fullmatch(r"(.+)_seed(\d+)", path.parent.name)
    return (m.group(1), int(m.group(2))) if m else (path.parent.name, -1)


def play_stage(policy, actions, stage: str, epsilon: float, rng: random.Random) -> dict:
    env = make_env(start=stage, one_stage=True, actions=actions, shaped=False)
    try:
        obs, info = env.reset()
        policy.reset()
        tracker, steps, done = StageTracker(info), 0, False
        while not done and steps < MAX_STEPS:
            action = int(policy.act(np.asarray(obs)))
            if epsilon and rng.random() < epsilon:
                action = rng.randrange(len(actions))
                policy.prev_action = action   # the network sees the action that was really taken
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            tracker.update(info)
            steps += 1
        return {"completed": int(tracker.cleared > 0), "max_x": tracker.max_x, "steps": steps}
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+", help="checkpoint paths or globs")
    p.add_argument("--levels", nargs="+", default=ALL_STAGES)
    p.add_argument("--heldout", nargs="+", default=[s for s in ALL_STAGES if not s.startswith("1-")])
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--epsilon", type=float, default=0.0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/eval.csv")
    args = p.parse_args()

    paths = sorted({Path(f) for c in args.checkpoints for f in (glob.glob(c) or [c])})
    missing = [str(f) for f in paths if not f.exists()]
    if missing:
        sys.exit(f"missing checkpoints: {missing}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fields = ["run", "seed", "checkpoint", "level", "split", "episode", "completed", "max_x", "steps"]
    rows = []
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for path in paths:
            run, seed = run_name(path)
            policy = agent_lib.load_policy(path, device=args.device)
            seed_everything(0)
            rng = random.Random(0)
            for level in args.levels:
                for ep in range(args.episodes):
                    with torch.no_grad():
                        r = play_stage(policy, policy.actions, level, args.epsilon, rng)
                    row = dict(run=run, seed=seed, checkpoint=path.name, level=level,
                               split="held-out" if level in args.heldout else "seen", episode=ep, **r)
                    w.writerow(row)
                    f.flush()
                    rows.append(row)
            mine = [r for r in rows if r["run"] == run and r["seed"] == seed]
            print(f"{run} seed{seed} {path.name}: " + "  ".join(
                f"{s}: done {np.mean([r['completed'] for r in mine if r['split'] == s]):.2f} "
                f"x {np.mean([r['max_x'] for r in mine if r['split'] == s]):.0f}"
                for s in ("seen", "held-out") if any(r["split"] == s for r in mine)), flush=True)

    print(f"\nwrote {args.out}\n\nmean over seeds (std across seeds):")
    for run in sorted({r["run"] for r in rows}):
        for split in ("seen", "held-out"):
            per_seed = {}
            for r in rows:
                if r["run"] == run and r["split"] == split:
                    per_seed.setdefault(r["seed"], []).append(r)
            if not per_seed:
                continue
            done = [np.mean([r["completed"] for r in v]) for v in per_seed.values()]
            x = [np.mean([r["max_x"] for r in v]) for v in per_seed.values()]
            print(f"  {run:<12} {split:<8} completion {np.mean(done):.3f} ± {np.std(done):.3f}   "
                  f"x-distance {np.mean(x):7.1f} ± {np.std(x):6.1f}   (n={len(per_seed)} seeds)")


if __name__ == "__main__":
    main()
