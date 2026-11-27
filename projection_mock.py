"""Placeholder for Abdulaziz's projection component (see CONTRACT.md, section 2).

Implements only mode="two_hot", so the core can be built and tested before HL-Gauss is ready.
On Day 3 the core switches to `hl_gauss.project`, which has the same signature.
"""
import torch


def bin_centers(v_min: float, v_max: float, num_bins: int, device=None) -> torch.Tensor:
    """Centres c_i = v_min + (i + 0.5) * width of num_bins equal-width bins over [v_min, v_max]."""
    width = (v_max - v_min) / num_bins
    return v_min + (torch.arange(num_bins, dtype=torch.float32, device=device) + 0.5) * width


@torch.no_grad()
def project(y: torch.Tensor, v_min: float, v_max: float, num_bins: int, sigma: float = 0.0,
            mode: str = "two_hot") -> torch.Tensor:
    """Two-hot projection of scalar targets y (B,) onto the bins -> (B, num_bins); each row sums to 1."""
    if mode != "two_hot":
        raise NotImplementedError(f"projection_mock implements only two_hot, got mode={mode!r}")
    y = y.float()
    width = (v_max - v_min) / num_bins
    first_center = v_min + 0.5 * width
    pos = ((y - first_center) / width).clamp(0, num_bins - 1)  # fractional index into the centres
    lo = pos.floor().long().clamp(max=num_bins - 1)
    hi = (lo + 1).clamp(max=num_bins - 1)
    frac = pos - lo.float()  # 0 when y sits exactly on a centre (and at the top edge)
    probs = torch.zeros(y.shape[0], num_bins, device=y.device)
    probs.scatter_add_(1, lo.unsqueeze(1), (1.0 - frac).unsqueeze(1))
    probs.scatter_add_(1, hi.unsqueeze(1), frac.unsqueeze(1))
    return probs
