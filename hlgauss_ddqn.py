"""Core method: Double DQN trained by classification (Farebrother et al., ICML 2024, "Stop Regressing").

Owner: Fares. See CONTRACT.md for the equations and the interface with the projection component.

The Q-network outputs, for every action, logits over `num_bins` value bins on [v_min, v_max]:
    p(i | s, a) = softmax(logits(s, a))_i,   Q(s, a) = sum_i p(i | s, a) * c_i      (c_i = bin centres)
The scalar Double DQN target y is computed exactly as in the baseline, turned into a target distribution
p_hat = project(y) (HL-Gauss, or two-hot for the ablation), and the loss is the cross-entropy
    L = - sum_i p_hat_i * log p(i | s, a).

Check it with:  python hlgauss_ddqn.py   (runs the sanity checks at the bottom of this file)
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ddqn import AgentConfig, DDQNAgent, MarioQNet, ReplayBuffer
from projection_mock import bin_centers


# ---------------------------------------------------------------------------
# Projection loading
#
# Abdulaziz's `hl_gauss.project` (modes "hl_gauss" and "two_hot") is used as soon as hl_gauss.py exists.
# Until then, `projection_mock.project` (two_hot only) stands in for it. Both have the signature in CONTRACT.md.
# ---------------------------------------------------------------------------

def load_projection(mode: str):
    try:
        from hl_gauss import project
        return project
    except ImportError:
        if mode != "two_hot":
            raise ImportError(f"projection={mode!r} needs hl_gauss.py (Abdulaziz's component), which is not "
                              "integrated yet; use projection='two_hot' with the mock until Day 3.") from None
        from projection_mock import project
        return project


# ---------------------------------------------------------------------------
# Categorical Q-network
#
# Same CNN trunk, previous-action one-hot input and 512-unit hidden layer as the baseline `MarioQNet`
# (the builders are reused, so the architectures cannot drift apart). Only the last layer differs:
# 512 -> action_dim * num_bins logits instead of 512 -> action_dim values.
# ---------------------------------------------------------------------------

class CategoricalBranch(nn.Module):
    """One network: CNN features + one-hot previous action -> logits of shape (B, action_dim, num_bins)."""

    def __init__(self, cnn: nn.Module, head: nn.Module, action_dim: int, num_bins: int):
        super().__init__()
        self.cnn, self.head = cnn, head
        self.action_dim, self.num_bins = action_dim, num_bins

    def forward(self, x: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        prev = F.one_hot(prev_action, self.action_dim).to(x.dtype)
        logits = self.head(torch.cat([self.cnn(x), prev], dim=1))
        return logits.view(-1, self.action_dim, self.num_bins)


class CategoricalQNet(nn.Module):
    def __init__(self, input_dim: tuple[int, int, int], action_dim: int, num_bins: int,
                 v_min: float, v_max: float):
        super().__init__()
        c, h, w = input_dim
        assert (h, w) == (64, 84), f"Expected spatial size 64x84, got {h}x{w}"
        if not v_min < v_max:
            raise ValueError("v_min must be smaller than v_max")
        self.action_dim, self.num_bins = action_dim, num_bins
        # Not saved in checkpoints (persistent=False): it is rebuilt from v_min, v_max, num_bins in the config.
        self.register_buffer("centers", bin_centers(v_min, v_max, num_bins), persistent=False)

        self.online = self._build_branch(input_dim)
        self.target = self._build_branch(input_dim)
        self.target.load_state_dict(self.online.state_dict())
        for p in self.target.parameters():
            p.requires_grad = False

    def _build_branch(self, input_dim: tuple[int, int, int]) -> CategoricalBranch:
        cnn = MarioQNet._build_cnn(self, input_dim[0])
        with torch.no_grad():
            n_features = cnn(torch.zeros(1, *input_dim)).shape[1]
        head = MarioQNet._build_head(self, n_features + self.action_dim, self.action_dim * self.num_bins)
        return CategoricalBranch(cnn, head, self.action_dim, self.num_bins)

    def logits(self, x: torch.Tensor, prev_action: torch.Tensor, model: str = "online") -> torch.Tensor:
        if model == "online":
            return self.online(x, prev_action)
        if model == "target":
            return self.target(x, prev_action)
        raise ValueError(f"Unknown model={model}")

    def forward(self, x: torch.Tensor, prev_action: torch.Tensor, model: str = "online") -> torch.Tensor:
        """Expected Q-values (B, action_dim), so greedy selection and the DDQN target work as in the baseline."""
        probs = self.logits(x, prev_action, model).softmax(dim=-1)
        return (probs * self.centers).sum(dim=-1)


# ---------------------------------------------------------------------------
# Agent
#
# Same public API as `DDQNAgent` (select_action, store, learn, sync_target, epsilon); only the network and the
# update change. `td_target` is inherited unchanged: it calls `self.net(...)`, which returns expected Q-values,
# so it computes y = r + gamma * (1 - d) * Q_target(s', argmax_a Q_online(s', a)).
# ---------------------------------------------------------------------------

@dataclass
class HLGaussConfig(AgentConfig):
    num_bins: int = 101
    v_min: float = -60.0       # placeholder from the reward-code bound (CONTRACT.md, section 4); freeze after measuring
    v_max: float = 660.0       # placeholder
    sigma_ratio: float = 0.75  # sigma = sigma_ratio * bin width (paper default; the variation knob)
    projection: str = "hl_gauss"  # "hl_gauss" (method) | "two_hot" (ablation)
    # None: default initialisation, so an untrained net predicts ~uniform bins and Q starts at the range's middle
    # (~300 for [-60, 660]). A number: the output bias starts at log p̂(init_q), so Q starts near that value.
    init_q: float | None = None


class HLGaussDDQNAgent(DDQNAgent):
    def __init__(self, state_dim: tuple[int, int, int], action_dim: int, cfg: HLGaussConfig):
        # DDQNAgent.__init__ is not called: it would build the regression network.
        self.state_dim, self.action_dim, self.cfg = state_dim, action_dim, cfg
        self.net = CategoricalQNet(state_dim, action_dim, cfg.num_bins, cfg.v_min, cfg.v_max).to(cfg.device)
        self.buffer = ReplayBuffer(cfg.buffer_capacity, cfg.device)
        self.optimizer = torch.optim.Adam(self.net.online.parameters(), lr=cfg.lr)
        self.num_updates = 0
        self.sigma = cfg.sigma_ratio * (cfg.v_max - cfg.v_min) / cfg.num_bins
        self._project = None  # loaded on the first update, so evaluation never needs the projection module
        if cfg.init_q is not None:
            self.init_output_bias(cfg.init_q)

    @torch.no_grad()
    def init_output_bias(self, value: float) -> None:
        """Start every action's prediction at the HL-Gauss target of `value`, so the initial Q is about `value`
        instead of the middle of the range. Only the last layer's bias changes; the weights keep their
        default initialisation, so the logits still depend on the state."""
        p = self.project(torch.tensor([float(value)], device=self.cfg.device))[0]
        last = self.net.online.head[-1]
        last.bias.copy_(torch.log(p.clamp_min(1e-6)).repeat(self.action_dim))
        self.net.target.load_state_dict(self.net.online.state_dict())

    def project(self, y: torch.Tensor) -> torch.Tensor:
        if self._project is None:
            self._project = load_projection(self.cfg.projection)
        c = self.cfg
        return self._project(y, c.v_min, c.v_max, c.num_bins, self.sigma, c.projection)

    def learn(self) -> dict[str, float] | None:
        if len(self.buffer) < max(self.cfg.min_buffer_size, self.cfg.batch_size):
            return None

        state, prev_action, action, reward, next_state, done = self.buffer.sample(self.cfg.batch_size,
                                                                                  device=self.cfg.device)
        y = self.td_target(reward, next_state, action, done)          # (B,) scalar DDQN target, no grad
        target_probs = self.project(y)                                 # (B, m)

        logits = self.net.logits(state, prev_action, model="online")   # (B, A, m)
        logits_a = logits[torch.arange(len(action), device=logits.device), action]  # (B, m)
        log_p = F.log_softmax(logits_a, dim=-1)
        loss = -(target_probs * log_p).sum(dim=-1).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.online.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

        self.num_updates += 1
        if self.num_updates % self.cfg.sync_every == 0:
            self.sync_target()

        with torch.no_grad():
            p = log_p.exp()
            q_taken = (p * self.net.centers).sum(dim=-1)
            entropy = -(p * log_p).sum(dim=-1)
            clipped = ((y < self.cfg.v_min) | (y > self.cfg.v_max)).float()
            metrics = torch.stack((loss.detach(), q_taken.mean(), y.mean(), entropy.mean(), clipped.mean()))
        return dict(zip(("loss", "q_mean", "target_mean", "entropy", "clip_frac"), metrics.cpu().tolist()))


# ---------------------------------------------------------------------------
# Sanity checks:  python hlgauss_ddqn.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    from mario_env import COURSE_MOVEMENT as TRAIN_ACTIONS
    from mario_env import seed_everything
    from projection_mock import project as two_hot

    seed_everything(42)
    A, M, V_MIN, V_MAX = len(TRAIN_ACTIONS), 51, -10.0, 40.0

    # 1. Network: shapes, Q = expectation over the bins, Q inside [v_min, v_max], frozen target
    net = CategoricalQNet((4, 64, 84), A, M, V_MIN, V_MAX)
    x = torch.randint(0, 256, (8, 4, 64, 84), dtype=torch.uint8)
    prev = torch.arange(8) % A
    with torch.no_grad():
        logits, q = net.logits(x, prev), net(x, prev)
    assert logits.shape == (8, A, M), f"Expected (8, {A}, {M}), got {tuple(logits.shape)}"
    assert q.shape == (8, A), f"Expected (8, {A}), got {tuple(q.shape)}"
    assert torch.allclose(q, (logits.softmax(-1) * bin_centers(V_MIN, V_MAX, M)).sum(-1), atol=1e-5)
    assert (q >= V_MIN).all() and (q <= V_MAX).all(), "An expectation over the bins must lie in [v_min, v_max]"
    assert all(not p.requires_grad for p in net.target.parameters()), "Target network should be frozen."
    base = MarioQNet((4, 64, 84), A)
    trunk = lambda m: [tuple(p.shape) for p in m.online.cnn.parameters()]
    assert trunk(net) == trunk(base), "The CNN trunk must match the baseline"
    print("CategoricalQNet sanity check passed.")

    # 2. Mock projection (two-hot): rows sum to 1, mean equals y inside the range, edges and outliers are safe
    centers = bin_centers(V_MIN, V_MAX, M)
    y = torch.tensor([centers[0].item(), centers[7].item(), 3.3, 17.77, centers[-1].item(), -1e3, 1e3])
    p = two_hot(y, V_MIN, V_MAX, M)
    assert p.shape == (7, M) and torch.isfinite(p).all() and (p >= 0).all()
    assert torch.allclose(p.sum(-1), torch.ones(7)), "Every target distribution must sum to 1"
    assert torch.allclose((p * centers).sum(-1)[:5], y[:5], atol=1e-4), "Two-hot must preserve the mean"
    assert torch.isclose(p[1, 7], torch.tensor(1.0), atol=1e-4), "A target on a bin centre must put its mass there"
    assert p[5, 0] == 1.0 and p[6, -1] == 1.0, "Out-of-range targets must go to the edge bins"
    print("Two-hot mock projection sanity check passed.")

    # 3. Agent: greedy action = argmax of expected Q; learn() returns finite metrics; loss decreases on fixed data
    cfg = HLGaussConfig(num_bins=M, v_min=V_MIN, v_max=V_MAX, projection="two_hot", min_buffer_size=32,
                        sync_every=10**9, device="cpu")
    agent = HLGaussDDQNAgent((4, 64, 84), A, cfg)
    state = np.random.randint(0, 256, (4, 64, 84), dtype=np.uint8)
    for prev_a in range(A):
        greedy = agent.select_action(state, prev_a, step=0, exploit_only=True)
        with torch.no_grad():
            q = agent.net(torch.as_tensor(state).unsqueeze(0), torch.tensor([prev_a]))
        assert type(greedy) is int and greedy == int(q.argmax(1).item())
    for i in range(cfg.batch_size):
        agent.store(np.random.randint(0, 256, (4, 64, 84), dtype=np.uint8), i % A, (i + 1) % A,
                    float(i % 7), np.random.randint(0, 256, (4, 64, 84), dtype=np.uint8), i % 5 == 0)
    first = agent.learn()
    assert first is not None and all(np.isfinite(v) for v in first.values()), f"Non-finite metrics: {first}"
    assert first["clip_frac"] == 0.0, "Rewards 0..6 with gamma 0.9 stay inside [-10, 40]"
    losses = [agent.learn()["loss"] for _ in range(150)]
    assert np.mean(losses[-10:]) < first["loss"], f"Loss should decrease on fixed data: {first['loss']} -> {losses[-10:]}"
    print("HLGaussDDQNAgent sanity check passed.")

    # 4. Checkpoint round trip through agent.py (what verify.py uses)
    from agent import load_agent, load_policy, save_policy
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ckpt.pt"
        save_policy(agent, path)
        loaded, _ = load_agent(path)
        # Compare by name: run as a script, this file is `__main__`, while agent.py imports it as `hlgauss_ddqn`.
        assert type(loaded).__name__ == "HLGaussDDQNAgent" and loaded.cfg.num_bins == M
        with torch.no_grad():
            s, pa = torch.as_tensor(state).unsqueeze(0), torch.tensor([3])
            assert torch.allclose(loaded.net(s, pa), agent.net(s, pa), atol=1e-5)
        policy = load_policy(path)
        policy.reset()
        assert 0 <= policy.act(state) < A
    print("Checkpoint round trip passed.")

    # 5. init_q: an untrained net starts near init_q instead of the middle of the range
    cfg0 = HLGaussConfig(num_bins=M, v_min=V_MIN, v_max=V_MAX, projection="two_hot", init_q=0.0, device="cpu")
    agent0 = HLGaussDDQNAgent((4, 64, 84), A, cfg0)
    with torch.no_grad():
        q0, qt = agent0.net(x, prev), agent0.net(x, prev, model="target")
    mid = (V_MIN + V_MAX) / 2
    assert q0.abs().mean() < 0.25 * abs(mid), f"init_q=0 should start near 0, got {q0.mean():.2f} (middle {mid})"
    assert torch.allclose(q0, qt), "Target must start equal to the online network"
    print(f"init_q check passed (mean initial Q {q0.mean():.2f} vs {net(x, prev).mean():.2f} without it).")
