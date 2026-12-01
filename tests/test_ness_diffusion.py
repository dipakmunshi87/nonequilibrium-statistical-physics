# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from neqbayes.diffusion import GaussianMixture, annealed_langevin_sample, geometric_noise_schedule
from neqbayes.ness import driven_ring_steady_state
from neqbayes.potentials import TiltedPeriodic


def test_entropy_production_nonnegative_and_monotone() -> None:
    rates = []
    for tilt in [0.0, 1.0, 2.0, 3.0]:
        ss = driven_ring_steady_state(TiltedPeriodic(1.0, tilt, 1.0), kT=0.5)
        assert ss.entropy_production_rate >= -1e-12
        rates.append(ss.entropy_production_rate)
    assert rates[0] == pytest.approx(0.0, abs=1e-9)  # equilibrium: no entropy production
    assert all(np.diff(rates) > 0)  # drive harder -> produce more entropy


def test_mean_velocity_matches_current() -> None:
    pot = TiltedPeriodic(1.0, 2.0, 1.0)
    ss = driven_ring_steady_state(pot, kT=0.5)
    assert ss.mean_velocity == pytest.approx(ss.current * pot.length)


def test_mixture_score_matches_finite_difference() -> None:
    mix = GaussianMixture(means=np.array([[-1.0, 0.0], [1.0, 0.5]]), weights=np.array([0.4, 0.6]), std=0.2)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 2))
    sigma = 0.3

    def log_p(pts: np.ndarray) -> np.ndarray:
        var = mix.std**2 + sigma**2
        diff = pts[:, None, :] - mix.means[None, :, :]
        sq = np.sum(diff**2, axis=2)
        comp = mix.weights[None, :] * np.exp(-0.5 * sq / var) / (2 * np.pi * var)
        return np.log(comp.sum(axis=1))

    eps = 1e-5
    grad = np.zeros_like(x)
    for d in range(2):
        bump = np.zeros_like(x)
        bump[:, d] = eps
        grad[:, d] = (log_p(x + bump) - log_p(x - bump)) / (2 * eps)
    np.testing.assert_allclose(mix.score(x, sigma), grad, atol=1e-4)


def test_annealed_langevin_recovers_modes() -> None:
    means = np.array([[-1.5, -1.0], [1.5, -1.0], [0.0, 1.6]])
    mix = GaussianMixture(means=means, weights=np.ones(3) / 3, std=0.12)
    sig = geometric_noise_schedule(2.0, 0.08, 12)
    gen = annealed_langevin_sample(
        mix, sigmas=sig, n_samples=2000, steps_per_level=40, step_scale=2e-3, rng=np.random.default_rng(0)
    )
    dist = np.linalg.norm(gen[:, None, :] - means[None, :, :], axis=2)
    assert np.mean(dist.min(axis=1) < 0.4) > 0.9  # most samples near a mode
    assert np.all(np.bincount(dist.argmin(axis=1), minlength=3) > 100)  # all modes covered


def test_mixture_weight_validation() -> None:
    with pytest.raises(ValueError):
        GaussianMixture(means=np.array([[0.0]]), weights=np.array([0.7]), std=0.1)
