# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""Score-based diffusion as a nonequilibrium process (the ML link).

A diffusion generative model is literally a finite-time nonequilibrium process:
a forward noising that raises entropy until the data is pure static, and a
reverse process driven by the *score* ``∇ log p_σ`` that recreates structure.
Here the data is a Gaussian mixture, whose noised score is analytic, so the
whole mechanism is visible with no neural network — the "diffusion model drawing
a face" example, stripped to its physics.

Primer chapters: 2 (a diffusion model drawing a face), 15 (fluctuation theorems /
learned annealing), 16 (Langevin and Fokker–Planck).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

Array: TypeAlias = npt.NDArray[np.float64]

__all__ = ["GaussianMixture", "annealed_langevin_sample", "geometric_noise_schedule"]


@dataclass(frozen=True)
class GaussianMixture:
    """An isotropic Gaussian mixture in ``d`` dimensions — the "data".

    Parameters
    ----------
    means:
        Component means, shape ``(n_components, d)``.
    weights:
        Mixture weights (summing to one), shape ``(n_components,)``.
    std:
        The common isotropic component standard deviation.
    """

    means: Array
    weights: Array
    std: float = 0.1

    def __post_init__(self) -> None:
        means = np.atleast_2d(np.asarray(self.means, dtype=float))
        weights = np.asarray(self.weights, dtype=float)
        if weights.shape[0] != means.shape[0]:
            raise ValueError("weights and means must have the same number of components")
        if not np.isclose(weights.sum(), 1.0):
            raise ValueError("weights must sum to one")
        if self.std <= 0.0:
            raise ValueError("std must be positive")
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "weights", weights)

    @property
    def dim(self) -> int:
        """The data dimensionality ``d``."""
        return self.means.shape[1]

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        """Draw ``n`` samples from the mixture, shape ``(n, d)``."""
        comp = rng.choice(self.means.shape[0], size=n, p=self.weights)
        return self.means[comp] + self.std * rng.standard_normal((n, self.dim))

    def score(self, x: Array, sigma: float) -> Array:
        """The score ``∇ₓ log p_σ(x)`` of the mixture smoothed by noise ``σ``.

        At noise level ``σ`` each component has variance ``std² + σ²``; the
        score is the responsibility-weighted pull toward the component means.

        Parameters
        ----------
        x:
            Query points, shape ``(n, d)``.
        sigma:
            The noise level.

        Returns
        -------
        numpy.ndarray
            The score at each point, shape ``(n, d)``.
        """
        x = np.atleast_2d(x)
        var = self.std**2 + sigma**2
        diff = x[:, None, :] - self.means[None, :, :]  # (n, k, d)
        sq = np.sum(diff**2, axis=2)  # (n, k)
        log_resp = np.log(self.weights)[None, :] - 0.5 * sq / var
        log_resp -= log_resp.max(axis=1, keepdims=True)
        resp = np.exp(log_resp)
        resp /= resp.sum(axis=1, keepdims=True)  # (n, k)
        return np.sum(resp[:, :, None] * (-diff) / var, axis=1)  # (n, d)


def geometric_noise_schedule(sigma_max: float, sigma_min: float, levels: int) -> Array:
    """A geometric sequence of noise levels from ``sigma_max`` down to ``sigma_min``."""
    if not (sigma_max > sigma_min > 0.0):
        raise ValueError("require sigma_max > sigma_min > 0")
    return np.geomspace(sigma_max, sigma_min, levels)


def annealed_langevin_sample(
    mixture: GaussianMixture,
    *,
    sigmas: Array,
    n_samples: int,
    steps_per_level: int,
    step_scale: float,
    rng: np.random.Generator,
) -> Array:
    """Generate samples by annealed Langevin dynamics on the analytic score.

    Starting from broad noise, run Langevin steps with the score at each noise
    level while annealing ``σ`` downward (Song & Ermon's sampler) — the reverse,
    structure-creating half of a diffusion model.

    Parameters
    ----------
    mixture:
        The data distribution whose score drives the dynamics.
    sigmas:
        Decreasing noise levels (e.g. from :func:`geometric_noise_schedule`).
    n_samples:
        Number of samples to generate.
    steps_per_level:
        Langevin steps at each noise level.
    step_scale:
        Base step size; the per-level step is ``step_scale · (σ/σ_min)²``.
    rng:
        A NumPy random generator, passed explicitly for reproducibility.

    Returns
    -------
    numpy.ndarray
        Generated samples, shape ``(n_samples, d)``.
    """
    sigmas = np.asarray(sigmas, dtype=float)
    x = sigmas[0] * rng.standard_normal((n_samples, mixture.dim))
    sigma_min = sigmas[-1]
    for sigma in sigmas:
        eps = step_scale * (sigma / sigma_min) ** 2
        for _ in range(steps_per_level):
            x = x + 0.5 * eps * mixture.score(x, sigma) + np.sqrt(eps) * rng.standard_normal(x.shape)
    return x
