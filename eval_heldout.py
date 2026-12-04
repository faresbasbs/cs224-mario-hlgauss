"""Held-out evaluation. Owner: Alqaseem.

Plays every given checkpoint on one stage that no agent trained on, and writes one CSV row per episode.

    python eval_heldout.py runs/*/final.pt                         # default: stage 2-1
    python eval_heldout.py runs/*/final.pt --level 2-1 --noisy-episodes 10 --out results/heldout_eval.csv

Protocol (the same for every run):
- The episode starts at the held-out stage with 3 lives, the same rules as verify.py, and ends when the stage is
  cleared or at game over. Rewards are not used, so the training-only shaping and stall kill are off
  (shaped=False). One life would be too strict: the starter's pretrained.pt dies at the first Goomba of 1-1 on
  its first life and only gets through on a later one, yet verify.py counts 2 stages cleared.
- Episode 0 is greedy. The game is deterministic, so a greedy agent always plays the same episode; one is enough.
- Episodes 1..K act randomly with probability --epsilon (default 0.05, the end-of-training epsilon). They show
  whether the greedy result is robust or a lucky single path. The random actions are seeded, so reruns match.
- Metrics: completed (cleared the stage), max_x (furthest x position in the stage, over all lives), lives_lost,
  steps.

Run names come from the checkpoint's folder, runs/<name>_seed<N>/final.pt. The script also reads that folder's
eval.csv and warns if training evaluation games ever reached the held-out stage: then it is no longer held out.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # same as verify.py: evaluate on the CPU

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import torch

import agent
from mario_env import StageTracker, current_life, make_env, parse_stage, seed_everything

MAX_STEPS = 5_000   # safety cap; the in-game timer kills a stuck Mario long before this


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+", help="checkpoint files, e.g. runs/*/final.pt")
    p.add_argument("--level", default="2-1", help="held-out stage (default 2-1: no training run got past 1-3)")
    p.add_argument("--noisy-episodes", type=int, default=10, help="extra episodes with random actions")
    p.add_argument("--epsilon", type=float, default=0.05, help="random-action probability in noisy episodes")
    p.add_argument("--out", default="results/heldout_eval.csv")
    return p.parse_args()


def run_name(path: Path) -> tuple[str, str]:
    """runs/hl_gauss_seed0/final.pt -> ('hl_gauss', '0'); other layouts -> (folder or file name, '')."""
    folder = path.parent.name
    m = re.fullmatch(r"(.+)_seed(\d+)", folder)
    if m:
        return m.group(1), m.group(2)
    return (folder if folder not in ("", ".") else path.stem), ""


def reached_in_training(path: Path, level: str) -> bool:
    """True if any training evaluation game (eval.csv next to the checkpoint) got to `level` or beyond."""
    eval_csv = path.parent / "eval.csv"
    if not eval_csv.exists():
        return False
    world, stage = parse_stage(level)
    held_out = (world - 1) * 4 + stage - 1
    with open(eval_csv, newline="") as f:
        for row in csv.DictReader(f):
            w, s = parse_stage(row["last_stage"])
            if (w - 1) * 4 + s - 1 >= held_out:
                return True
    return False


def play_episode(policy, env, epsilon: float, rng: np.random.Generator) -> dict:
    obs, info = env.reset()
    policy.reset()
    tracker = StageTracker(info)
    steps, done, lives_lost = 0, False, 0
    while not done and tracker.cleared == 0 and steps < MAX_STEPS:
        life_before = current_life(env)
        if epsilon > 0 and rng.random() < epsilon:
            action = int(rng.integers(len(policy.actions)))
            policy.prev_action = action   # the network gets the previous action as input
        else:
            action = int(policy.act(np.asarray(obs)))
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        tracker.update(info)
        life_after = current_life(env)
        if life_after != life_before and (life_after == 255 or life_after < life_before):
            lives_lost += 1   # same life-loss test as the training loop
        steps += 1
    return {"completed": int(tracker.cleared > 0), "max_x": tracker.max_x, "lives_lost": lives_lost, "steps": steps}


def main():
    args = parse_args()
    seed_everything(0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ("run", "seed", "checkpoint", "level", "episode", "epsilon", "completed", "max_x", "lives_lost", "steps")
    summary = {}

    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for ckpt in map(Path, args.checkpoints):
            name, seed = run_name(ckpt)
            if reached_in_training(ckpt, args.level):
                print(f"WARNING: {ckpt}: training evaluation games reached {args.level}; it is not held out")
            policy = agent.load_policy(ckpt)
            env = make_env(start=args.level, one_stage=False, actions=policy.actions, shaped=False)
            rng = np.random.default_rng(int(seed) if seed else 0)
            try:
                for episode in range(1 + args.noisy_episodes):
                    eps = 0.0 if episode == 0 else args.epsilon
                    with torch.no_grad():
                        r = play_episode(policy, env, eps, rng)
                    writer.writerow({"run": name, "seed": seed, "checkpoint": ckpt.as_posix(), "level": args.level,
                                     "episode": episode, "epsilon": eps, **r})
                    f.flush()
                    summary.setdefault(name, []).append((episode, r))
                    tag = "greedy" if episode == 0 else f"eps={eps}"
                    print(f"{name} seed={seed or '-'} ep={episode} ({tag}): completed={r['completed']} "
                          f"max_x={r['max_x']} lives_lost={r['lives_lost']} steps={r['steps']}", flush=True)
            finally:
                env.close()

    print(f"\nSaved {out}\n\nSummary on {args.level} (all seeds of each run pooled):")
    print(f"{'run':<20} {'greedy completed':>17} {'greedy max_x':>13} {'noisy completed':>16} {'noisy max_x':>12}")
    for name, rows in summary.items():
        greedy = [r for e, r in rows if e == 0]
        noisy = [r for e, r in rows if e > 0] or [{"completed": float("nan"), "max_x": float("nan")}]
        print(f"{name:<20} {np.mean([r['completed'] for r in greedy]):>17.2f} "
              f"{np.mean([r['max_x'] for r in greedy]):>13.0f} {np.mean([r['completed'] for r in noisy]):>16.2f} "
              f"{np.mean([r['max_x'] for r in noisy]):>12.0f}")


if __name__ == "__main__":
    main()
