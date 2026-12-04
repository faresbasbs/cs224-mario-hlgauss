"""Train the baseline (starter Double DQN with the Huber loss, ddqn.py). Owner: Marwan.

Same loop as train_hlgauss.py; only the agent differs. The shared hyperparameters and the start, evaluation, snapshot
and logging settings are imported from train_hlgauss.py, so the two cannot drift apart (CONTRACT.md, section 3).
Training starts from random weights with epsilon = 1.0 (train.py, the course starter, continues from pretrained.pt).

    python train_baseline.py --seed 0

Outputs in runs/<name>_seed<seed>/: train_metrics.csv, eval.csv, step_XXXXXXX.pt, final.pt
The CSV columns are those of train_hlgauss.py. `entropy` and `clip_frac` do not exist for regression and are logged
as nan. `loss` is the Huber loss here and cross-entropy there, so the two losses are not comparable.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from agent import ACTIONS, GreedyPolicy, save_policy
from ddqn import AgentConfig, DDQNAgent
from mario_env import DEVICE, current_life, make_env, play_game, seed_everything
from train_hlgauss import BASE, EVAL_EVERY, LOG_EVERY, ONE_STAGE, SNAPSHOT_EVERY, START


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=2_000_000)   # frozen budget (CONTRACT.md, section 3)
    p.add_argument("--name", default="huber", help="run name")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    cfg = AgentConfig(**BASE, device=DEVICE)
    out = Path("runs") / f"{args.name}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    agent, actions = DDQNAgent((4, 64, 84), len(ACTIONS), cfg), ACTIONS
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
                        sums[k] += m.get(k, float("nan"))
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
