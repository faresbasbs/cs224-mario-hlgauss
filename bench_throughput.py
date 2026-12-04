"""Training throughput benchmark, used to size the step budget (docs/compute_budget.md). Owner: Marwan.

Runs the training loop of train_hlgauss.py (environment step, lost life stored as terminal, store, one update per
step) for the Huber baseline and for the classification agent, and reports steps/second in the learning phase
only: the first min_buffer_size steps, which make no updates, are not timed. Epsilon is pinned at eps_end (0.05),
so almost every step also runs a forward pass to pick the action, as late in training. The result is therefore a
conservative estimate. Evaluation games and checkpoints are not included.

    python bench_throughput.py                    # each agent alone, one after the other
    python bench_throughput.py --parallel 12      # 12 runs at once (half baseline, half classification)
"""
import argparse
import json
import os
import subprocess
import sys
import time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parallel", type=int, default=1, help="runs at the same time (default 1: each agent alone)")
    p.add_argument("--steps", type=int, default=10_000, help="timed learning steps per run, after the warm-up")
    p.add_argument("--budget", type=int, default=2_000_000, help="steps per run, for the hours estimate")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--agent", choices=["huber", "two_hot"], default="huber", help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int, default=0, help=argparse.SUPPRESS)
    return p.parse_args()


def worker(args) -> None:
    """One benchmark run; prints a JSON line. Imports are local so the parent process never touches CUDA."""
    import numpy as np
    import torch

    from agent import ACTIONS
    from ddqn import AgentConfig, DDQNAgent
    from hlgauss_ddqn import HLGaussConfig, HLGaussDDQNAgent
    from mario_env import DEVICE, current_life, make_env, seed_everything
    from train_hlgauss import BASE

    if "OMP_NUM_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    seed_everything(args.seed)
    cfg = dict(BASE, eps_start=BASE["eps_end"], device=DEVICE)  # epsilon constant at its final value
    if args.agent == "huber":
        agent = DDQNAgent((4, 64, 84), len(ACTIONS), AgentConfig(**cfg))
    else:
        # Two-hot, because hl_gauss.py wasn't merged when the budget was set. The network and the loss are the same
        # as with HL-Gauss, whose projection only adds a few elementwise operations per update.
        agent = HLGaussDDQNAgent((4, 64, 84), len(ACTIONS), HLGaussConfig(**cfg, projection="two_hot"))
    sync = torch.cuda.synchronize if DEVICE == "cuda" else (lambda: None)

    env = make_env(start="1-1", one_stage=False, actions=ACTIONS)
    obs, info = env.reset()
    state, prev_action = np.asarray(obs), 0
    warmup = BASE["min_buffer_size"]
    for step in range(1, warmup + args.steps + 1):
        if step == warmup + 1:
            sync()
            start = time.perf_counter()
        action = agent.select_action(state, prev_action, step=step)
        life_before = current_life(env)
        obs, reward, terminated, truncated, info = env.step(action)
        next_state = np.asarray(obs)
        life_after = current_life(env)
        life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
        agent.store(state, prev_action, action, reward, next_state, terminated or life_lost)
        state, prev_action = next_state, action
        agent.learn()
        if terminated or truncated:
            obs, info = env.reset()
            state, prev_action = np.asarray(obs), 0
    sync()
    seconds = time.perf_counter() - start
    env.close()
    print(json.dumps({"agent": args.agent, "device": DEVICE, "steps_per_second": args.steps / seconds}), flush=True)


def main() -> None:
    args = parse_args()
    if args.worker:
        return worker(args)

    n = args.parallel
    threads = max(1, (os.cpu_count() or 1) // n)  # split the CPU threads between runs, as local/run_seeds.sh does
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    if n == 1:
        groups = [[("huber", 0)], [("two_hot", 0)]]                     # each agent alone
    else:
        groups = [[(("huber", "two_hot")[i % 2], i) for i in range(n)]]  # all at once

    results = []
    for group in groups:
        procs = [(agent, subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--worker", "--agent", agent, "--steps", str(args.steps),
             "--seed", str(seed)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            for agent, seed in group]
        for agent, proc in procs:
            out, err = proc.communicate()
            lines = [line for line in out.splitlines() if line.startswith("{")]
            if proc.returncode or not lines:
                sys.exit(f"The {agent} run failed:\n{err[-3000:]}")
            results.append(json.loads(lines[-1]))

    print(f"device={results[0]['device']} parallel={n} threads_per_run={threads} timed_steps_per_run={args.steps}")
    for agent in ("huber", "two_hot"):
        sps = [r["steps_per_second"] for r in results if r["agent"] == agent]
        print(f"  {agent:<8} runs={len(sps):<3} steps/s per run: mean {sum(sps) / len(sps):.0f} "
              f"(min {min(sps):.0f}, max {max(sps):.0f})")
    if n > 1:
        print(f"  total steps/s: {sum(r['steps_per_second'] for r in results):.0f}")
    slowest = min(r["steps_per_second"] for r in results)
    print(f"Hours for {args.budget:,} steps per run at this concurrency, slowest run, without evaluation games: "
          f"{args.budget / slowest / 3600:.1f}")


if __name__ == "__main__":
    main()
