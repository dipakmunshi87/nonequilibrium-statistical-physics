# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""Overdamped Langevin dynamics (Euler–Maruyama).

Integrates ``dx = −U'(x) dt + sqrt(2 kT) dW`` (unit friction). At equilibrium
the stationary density is the Boltzmann distribution ``p(x) ∝ e^{−U(x)/kT}``;
on a tilted ring the same dynamics instead settle into a nonequilibrium steady
state with a persistent current.

Primer chapters: 11 (equilibrium), 12 (states vs trajectories), 16 (Langevin and
Fokker–Planck).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from .potentials import Potential

Array: TypeAlias = npt.NDArray[np.float64]

__all__ = ["OverdampedLangevin", "LangevinResult"]


@dataclass(frozen=True, slots=True)
class LangevinResult:
    """Output of a Langevin run.

    Attributes
    ----------
    samples:
        Recorded positions (wrapped into the domain if one was given), shape
        ``(n_walkers, n_samples)`` or ``(n_samples,)`` for a single walker.
    displacement:
        Net *unwrapped* displacement of each walker (for current estimation).
    elapsed_time:
        Total integrated time ``n_steps · dt``.
    """

    samples: Array
    displacement: Array
    elapsed_time: float


@dataclass(frozen=True)
class OverdampedLangevin:
    """An overdamped Langevin integrator at temperature ``kT`` with step ``dt``.

    Parameters
    ----------
    kT:
        Thermal energy (sets the noise amplitude ``sqrt(2 kT dt)``).
    dt:
        Integration time step.

    Raises
    ------
    ValueError
        If ``kT`` or ``dt`` is not positive.
    """

    kT: float = 1.0
    dt: float = 1e-3

    def __post_init__(self) -> None:
        if self.kT <= 0.0 or self.dt <= 0.0:
            raise ValueError("kT and dt must be positive")

    def simulate(
        self,
        potential: Potential,
        x0: Array | float,
        *,
        n_steps: int,
        rng: np.random.Generator,
        domain: tuple[float, float] | None = None,
        burn_in: int = 0,
        thin: int = 1,
    ) -> LangevinResult:
        """Integrate the Langevin equation from initial positions ``x0``.

        Parameters
        ----------
        potential:
            The landscape supplying the force ``−U'(x)``.
        x0:
            Initial position(s); a scalar or a 1-D array of walkers.
        n_steps:
            Number of Euler–Maruyama steps.
        rng:
            A NumPy random generator, passed explicitly for reproducibility.
        domain:
            Optional ``(lo, hi)`` periodic box; positions are wrapped into it
            while the unwrapped displacement is tracked for current estimation.
        burn_in:
            Steps to discard before recording samples.
        thin:
            Record one sample every ``thin`` steps after burn-in.

        Returns
        -------
        LangevinResult
            Recorded samples, net displacement and elapsed time.
        """
        x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
        noise_scale = np.sqrt(2.0 * self.kT * self.dt)
        displacement = np.zeros_like(x)
        recorded: list[Array] = []

        for step in range(n_steps):
            increment = potential.force(x) * self.dt + noise_scale * rng.standard_normal(x.shape)
            x = x + increment
            displacement += increment
            if domain is not None:
                x = domain[0] + np.mod(x - domain[0], domain[1] - domain[0])
            if step >= burn_in and (step - burn_in) % thin == 0:
                recorded.append(x.copy())

        samples = np.stack(recorded, axis=-1) if recorded else np.empty((x.size, 0))
        if np.ndim(x0) == 0:
            samples = samples.reshape(-1)
            displacement = displacement.reshape(())
        return LangevinResult(samples=samples, displacement=displacement, elapsed_time=n_steps * self.dt)
