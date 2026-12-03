"""Projection component: scalar TD targets -> target distributions over the value bins.

Owner: Abdulaziz. Interface and equations: CONTRACT.md, sections 1 and 2.

    mode="hl_gauss"  the paper's method (Eq. 3.3): mass of N(y, sigma^2) in each bin, renormalised to [v_min, v_max]
    mode="two_hot"   the ablation (Eq. 3.2): mass split between the two centres around y, so sum(p * c) = y

Targets outside [v_min, v_max] are clipped first, so their mass goes to the edge bins instead of becoming NaN.
"""
import torch

from projection_mock import bin_centers

MODES = ("hl_gauss", "two_hot")


@torch.no_grad()
def project(y: torch.Tensor, v_min: float, v_max: float, num_bins: int, sigma: float,
            mode: str = "hl_gauss") -> torch.Tensor:
    """y (B,) -> (B, num_bins) float32 on y's device; every row sums to 1. sigma is ignored by two_hot."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if num_bins < 2 or not v_max > v_min:
        raise ValueError(f"need num_bins >= 2 and v_max > v_min, got {num_bins}, [{v_min}, {v_max}]")
    y = y.detach().float().reshape(-1)
    centers = bin_centers(v_min, v_max, num_bins, device=y.device)
    width = (v_max - v_min) / num_bins
    if mode == "two_hot":
        return _two_hot(y, centers, width)
    if not sigma > 0:
        raise ValueError(f"hl_gauss needs sigma > 0, got {sigma}")
    return _hl_gauss(y.clamp(v_min, v_max), centers, width, sigma)


def _hl_gauss(y, centers, width, sigma):
    edges = torch.cat([centers - width / 2, centers[-1:] + width / 2])  # z_0 = v_min ... z_m = v_max
    cdf = torch.special.ndtr((edges - y.unsqueeze(1)) / sigma)  # (B, m + 1)
    mass = cdf[:, 1:] - cdf[:, :-1]
    return mass / (cdf[:, -1:] - cdf[:, :1])


def _two_hot(y, centers, width):
    m = centers.numel()
    pos = ((y - centers[0]) / width).clamp(0, m - 1)  # fractional index; clipping y to [c_0, c_{m-1}]
    lo = pos.floor().long().clamp(max=m - 2)
    frac = (pos - lo).unsqueeze(1)
    probs = torch.zeros(y.numel(), m, device=y.device)
    probs.scatter_(1, lo.unsqueeze(1), 1 - frac)
    probs.scatter_(1, lo.unsqueeze(1) + 1, frac)
    return probs


# ---------------------------------------------------------------------------
# Synthetic tests:  python hl_gauss.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from projection_mock import project as mock_two_hot

    V_MIN, V_MAX, M = -60.0, 660.0, 101  # frozen settings (CONTRACT.md, section 3)
    WIDTH = (V_MAX - V_MIN) / M
    SIGMA = 0.75 * WIDTH
    c = bin_centers(V_MIN, V_MAX, M)

    def check_rows(p, b, m=M):
        assert p.shape == (b, m) and p.dtype == torch.float32, f"bad shape/dtype {tuple(p.shape)} {p.dtype}"
        assert torch.isfinite(p).all() and (p >= 0).all(), "probabilities must be finite and >= 0"
        assert torch.allclose(p.sum(1), torch.ones(b, device=p.device), atol=1e-5), "rows must sum to 1"

    inside = torch.tensor([-37.3, 0.0, 12.34, 99.9, 250.0, 333.3, 512.0, 640.0])
    on_centre = c[[3, 50, 97]]
    edges = torch.tensor([V_MIN, V_MAX])
    outside = torch.tensor([-1e6, -61.0, 661.0, 1e6])
    y_all = torch.cat([inside, on_centre, edges, outside])

    # 1. Both modes: shape, dtype, finite, rows sum to 1, for every kind of input
    for mode in MODES:
        check_rows(project(y_all, V_MIN, V_MAX, M, SIGMA, mode), len(y_all))
    print("Shapes, finiteness and row sums passed.")

    # 2. Two-hot: identical to the mock the core was built against; mean is exact inside [c_0, c_{m-1}]
    for y in (y_all, torch.linspace(-100, 700, 5001)):
        assert torch.allclose(project(y, V_MIN, V_MAX, M, SIGMA, "two_hot"), mock_two_hot(y, V_MIN, V_MAX, M), atol=1e-6)
    p = project(inside, V_MIN, V_MAX, M, SIGMA, "two_hot")
    assert torch.allclose(p @ c, inside, atol=1e-3), "two-hot must preserve the mean"
    assert ((p > 0).sum(1) <= 2).all(), "two-hot puts mass on at most two bins"
    p = project(on_centre, V_MIN, V_MAX, M, SIGMA, "two_hot")
    assert torch.allclose(p[torch.arange(3), [3, 50, 97]], torch.ones(3), atol=1e-4), "y on a centre -> one-hot"
    p = project(torch.cat([edges, outside]), V_MIN, V_MAX, M, SIGMA, "two_hot")
    assert (p[[0, 2, 3], 0] == 1).all() and (p[[1, 4, 5], -1] == 1).all(), "edges/outside -> edge bins"
    print("Two-hot passed (matches projection_mock).")

    # 3. HL-Gauss: y on a centre peaks there and is symmetric; mean is close to y away from the edges
    p = project(on_centre, V_MIN, V_MAX, M, SIGMA)
    for row, k in enumerate([3, 50, 97]):
        assert p[row].argmax() == k, "y on a centre must put the most mass on that bin"
        assert torch.allclose(p[row, k - 3:k], p[row, k + 1:k + 4].flip(0), atol=1e-5), "must be symmetric"
    away = torch.tensor([0.0, 12.34, 99.9, 250.0, 333.3, 512.0])
    p = project(away, V_MIN, V_MAX, M, SIGMA)
    assert torch.allclose(p @ c, away, atol=0.05), f"HL-Gauss mean should be ~y: {p @ c} vs {away}"
    assert (p.topk(6, dim=1).values.sum(1) > 0.99).all(), "sigma/width = 0.75 keeps the mass on about 6 bins"
    print("HL-Gauss centre, symmetry and mean passed.")

    # 4. HL-Gauss at the edges and outside: clipped to the edge, so outliers equal the edge itself, no NaN
    p = project(torch.cat([edges, outside]), V_MIN, V_MAX, M, SIGMA)
    assert p[0].argmax() == 0 and p[1].argmax() == M - 1, "v_min / v_max peak in the edge bins"
    assert torch.allclose(p[[2, 3]], p[[0, 0]]) and torch.allclose(p[[4, 5]], p[[1, 1]]), "outliers = clipped edge"
    raw = torch.special.ndtr((torch.linspace(V_MIN, V_MAX, M + 1) - 1e6) / SIGMA)
    assert torch.isnan((raw[1:] - raw[:-1]) / (raw[-1] - raw[0])).all(), "without clipping the paper's formula is NaN"
    print("HL-Gauss edges and outliers passed.")

    # 5. Other settings: narrow sigma approaches two-hot's bin choice, sigma is ignored by two_hot, no gradient
    p = project(on_centre, V_MIN, V_MAX, M, 1e-3 * WIDTH)
    assert torch.allclose(p[torch.arange(3), [3, 50, 97]], torch.ones(3), atol=1e-4)
    assert torch.equal(project(inside, V_MIN, V_MAX, M, 0.0, "two_hot"), project(inside, V_MIN, V_MAX, M, 9.9, "two_hot"))
    y = inside.clone().requires_grad_()
    assert not project(y, V_MIN, V_MAX, M, SIGMA).requires_grad
    check_rows(project(torch.tensor([3.3]), -10.0, 40.0, 51, 0.75 * 50 / 51), 1, 51)  # the core's test settings
    for bad in (dict(mode="c51"), dict(sigma=0.0)):
        try:
            project(inside, V_MIN, V_MAX, M, **{"sigma": SIGMA, **bad})
            raise AssertionError(f"should reject {bad}")
        except ValueError:
            pass
    print("Settings, gradients and argument checks passed.")

    # 6. A batch on the GPU: same device out, same values as on the CPU
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
    if device is None:
        print("No GPU found, skipped the GPU batch test.")
    else:
        y = torch.empty(4096).uniform_(-200, 800)
        for mode in MODES:
            p = project(y.to(device), V_MIN, V_MAX, M, SIGMA, mode)
            assert p.device.type == device
            check_rows(p, len(y))
            assert torch.allclose(p.cpu(), project(y, V_MIN, V_MAX, M, SIGMA, mode), atol=1e-5)
        print(f"GPU batch ({device}) passed.")

    print("All hl_gauss.py tests passed.")
