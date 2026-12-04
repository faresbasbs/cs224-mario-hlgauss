"""Train the full method (HL-Gauss classification DDQN). Owner: Fares.

Same loop as train.py; only the agent differs. Every hyperparameter shared with the baseline must stay identical
to Marwan's baseline run (CONTRACT.md, section 3). Command-line flags cover the seeds, the ablation and the
variations, so teammates do not need to edit this file:

    python train_hlgauss.py --seed 0                          # full method
    python train_hlgauss.py --seed 0 --projection two_hot     # ablation (Abdulaziz)
    python train_hlgauss.py --seed 0 --sigma-ratio 0.25       # variation (Almothana)
    python train_hlgauss.py --seed 0 --init-q 0 --name hl_gauss_q0   # Q starts near 0 instead of ~300
    python train_hlgauss.py --seed 0 --projection two_hot --steps 20000   # smoke test before Day 3

Outputs in runs/<name>_seed<seed>/: train_metrics.csv, eval.csv, step_XXXXXXX.pt, final.pt
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from agent import ACTIONS, GreedyPolicy, save_policy
from hlgauss_ddqn import HLGaussConfig, HLGaussDDQNAgent
from mario_env import DEVICE, current_life, make_env, play_game, seed_everything

# Shared with the baseline: keep identical to Marwan's run (from scratch, so eps_start = 1.0).
BASE = dict(gamma=0.9, lr=2.5e-4, batch_size=32, buffer_capacity=30_000, min_buffer_size=5_000, learn_every=1,
            sync_every=2_000, eps_start=1.0, eps_end=0.05, eps_decay=0.99999, grad_clip=10.0)
START = "1-1"
ONE_STAGE = False
EVAL_EVERY = 50_000
SNAPSHOT_EVERY = 50_000
LOG_EVERY = 10_000


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=2_000_000)   # frozen budget (CONTRACT.md, section 3)
    p.add_argument("--projection", default="hl_gauss", choices=["hl_gauss", "two_hot"])
    p.add_argument("--num-bins", type=int, default=101)
    p.add_argument("--v-min", type=float, default=-60.0)      # TBD: from Almothana's return measurement
    p.add_argument("--v-max", type=float, default=660.0)      # TBD (CONTRACT.md, section 4)
    p.add_argument("--sigma-ratio", type=float, default=0.75)
    p.add_argument("--init-q", type=float, default=None,
                   help="start the untrained net's Q near this value (e.g. 0) instead of the range's middle")
    p.add_argument("--name", default=None, help="run name; default: the projection mode")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    cfg = HLGaussConfig(**BASE, num_bins=args.num_bins, v_min=args.v_min, v_max=args.v_max,
                        sigma_ratio=args.sigma_ratio, projection=args.projection, init_q=args.init_q,
                        device=DEVICE)
    out = Path("runs") / f"{args.name or args.projection}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    agent, actions = HLGaussDDQNAgent((4, 64, 84), len(ACTIONS), cfg), ACTIONS
    env = make_env(start=START, one_stage=ONE_STAGE, actions=actions)
    obs, info = env.reset()
    state, prev_action = np.asarray(obs), 0

    keys = ("loss", "q_mean", "target_mean", "entropy", "clip_frac")
    sums, n = dict.fromkeys(keys, 0.0), 0
    with open(out / "train_metrics.csv", "w", newline="") as f_train, open(out / "eval.csv", "w", newline="") as f_eval:
        w_train, w_eval = csv.writer(f_train), csv.writer(f_eval)
        w_train.writerow(("step", "epsilon") + keys)
        w_eval.writerow(("step", "stages_cleared", "last_stage", "max_x", "game_steps"))

        for step in range(1, args.steps + 1):
            action = agent.select_action(state, prev_action, step=step)
            life_before = current_life(env)
            obs, reward, terminated, truncated, info = env.step(action)
            next_state = np.asarray(obs)
            life_after = current_life(env)
            # A lost life is stored as terminal: the lives are not in the observation.
            life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
            agent.store(state, prev_action, action, reward, next_state, terminated or life_lost)
            state, prev_action = next_state, action

            if step % cfg.learn_every == 0:
                m = agent.learn()
                if m is not None:
                    for k in keys:
                        sums[k] += m[k]
                    n += 1
            if terminated or truncated:
                obs, info = env.reset()
                state, prev_action = np.asarray(obs), 0

            if step % LOG_EVERY == 0 and n:
                w_train.writerow([step, agent.epsilon(step)] + [sums[k] / n for k in keys])
                f_train.flush()
                print(f"[step {step:>7}] " + " ".join(f"{k}={sums[k] / n:.4g}" for k in keys), flush=True)
                sums, n = dict.fromkeys(keys, 0.0), 0
            if step % EVAL_EVERY == 0:
                with torch.no_grad():
                    e = play_game(GreedyPolicy(agent, actions), actions)
                w_eval.writerow([step, e["stages_cleared"], e["last_stage"], e["max_x"], e["steps"]])
                f_eval.flush()
                print(f"[eval {step:>7}] stages_cleared={e['stages_cleared']} last_stage={e['last_stage']} "
                      f"max_x={e['max_x']}", flush=True)
            if step % SNAPSHOT_EVERY == 0:
                save_policy(agent, out / f"step_{step:07d}.pt", actions)

    env.close()
    save_policy(agent, out / "final.pt", actions)
    print("Saved", (out / "final.pt").resolve())


if __name__ == "__main__":
    main()
