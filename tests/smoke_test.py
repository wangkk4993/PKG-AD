"""Minimal method-flow smoke test; no external data are required."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import make_windows
from src.surrogate import Scenario, build_surrogate_pairs
from src.prior import construct_prior
from src.model import PKGAD, prior_weighted_reconstruction_loss


def main():
    rng = np.random.default_rng(1)
    T, D = 512, 8
    x = np.clip(
        np.cumsum(rng.normal(0, 0.01, size=(T, D)), axis=0) + 0.5,
        0,
        1,
    ).astype(np.float32)

    scenarios = [
        Scenario("bias", "constant_bias", 100, 100, (0, 1), 0.12),
        Scenario("drift", "gradual_drift", 220, 100, (2, 3), 0.15),
        Scenario("fdi", "structured_false_data", 360, 100, (4, 5, 6), 0.10),
    ]

    pairs = build_surrogate_pairs(x, scenarios)
    result = construct_prior(x, pairs, [f"v{i}" for i in range(D)], window_length=64)

    assert len(result.prior) == D
    allowed = np.array([0.1, 0.4, 0.8, 1.2, 1.6])
    assert np.all(np.isclose(result.prior[:, None], allowed[None, :]).any(axis=1))
    assert np.all(result.prior > 0)

    model = PKGAD(D, result.prior)
    windows, _ = make_windows(x, 64)
    xb = torch.from_numpy(windows[:4])
    recon, omegas = model(xb)

    assert recon.shape == xb.shape
    loss = prior_weighted_reconstruction_loss(xb, recon, model.base_prior)
    assert loss.shape == (4,)
    assert len(omegas) == 2 and omegas[0].numel() == 4
    print("PKG-AD smoke test passed")


if __name__ == "__main__":
    main()
