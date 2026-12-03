"""Measure Mario's discounted returns to choose the value range [v_min, v_max]. Owner: Almothana.

We play the training environment (same settings as train_hlgauss.py) and compute, for every step, the
discounted return that the Q-network has to predict:

    G_t = r_t + 0.9 * G_{t+1}        (G_t = r_t if the step ends a life or the episode)

Two ways of playing:
    random      every action random: like the start of training (epsilon = 1)
    pretrained  pretrained.pt with 5% random actions: like the end of training (epsilon = 0.05)

Run (CPU is enough, about 5 minutes):  python measure_returns.py | tee results/value_range.txt
"""
import numpy as np

from agent import load_agent
from mario_env import current_life, make_env, seed_everything

GAMMA = 0.9
STEPS = 100_000            # steps per way of playing
V_MIN, V_MAX = -60, 660    # the range we check


def play(agent, actions, epsilon):
    """Play STEPS steps, then finish the current life. Returns each step's reward and whether it ended a life."""
    env = make_env(start="1-1", actions=actions)  # as in training: start at 1-1, shaped reward, play on
    obs, info = env.reset()
    prev_action = 0
    rewards, ends = [], []
    while len(rewards) < STEPS or not ends[-1]:
        if np.random.rand() < epsilon:
            action = np.random.randint(len(actions))
        else:
            action = agent.select_action(np.asarray(obs), prev_action, step=0, exploit_only=True)
        life_before = current_life(env)
        obs, reward, terminated, truncated, info = env.step(action)
        life_after = current_life(env)
        # Same rule as the training scripts: a lost life counts as the end.
        life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
        rewards.append(reward)
        ends.append(terminated or truncated or life_lost)
        prev_action = action
        if terminated or truncated:
            obs, info = env.reset()
            prev_action = 0
    env.close()
    return np.array(rewards), np.array(ends)


def discounted_returns(rewards, ends):
    """Go backwards: G_t = r_t + GAMMA * G_{t+1}, restarting from 0 after every end."""
    returns = np.zeros(len(rewards))
    g = 0.0
    for t in reversed(range(len(rewards))):
        if ends[t]:
            g = 0.0
        g = rewards[t] + GAMMA * g
        returns[t] = g
    return returns


def main():
    seed_everything(0)
    agent, actions = load_agent("pretrained.pt")  # random play uses the same 7 actions
    for name, epsilon in [("random", 1.0), ("pretrained", 0.05)]:
        rewards, ends = play(agent, actions, epsilon)
        returns = discounted_returns(rewards, ends)
        flags = rewards >= 400  # steps that cleared a stage (+500 bonus)
        print(f"{name} ({len(rewards)} steps, {flags.sum()} stages cleared)")
        print(f"  reward per step, without flags: {rewards[~flags].min():.0f} to {rewards[~flags].max():.0f}")
        print(f"  reward on flag steps:           {rewards[flags].min():.0f} to {rewards[flags].max():.0f}"
              if flags.any() else "  reward on flag steps:           (no flags)")
        print(f"  returns: min {returns.min():.1f}, median {np.median(returns):.1f}, max {returns.max():.1f}")
        print(f"  returns above 140: {np.mean(returns > 140):.1%}")
        print(f"  returns outside [{V_MIN}, {V_MAX}]: {np.mean((returns < V_MIN) | (returns > V_MAX)):.1%}")


if __name__ == "__main__":
    main()
