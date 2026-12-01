# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""Fokker–Planck tools: the equilibrium Boltzmann density and the exact
stationary state of a driven ring.

The Fokker–Planck equation is the deterministic evolution of the probability
density that the Langevin trajectories sample. Its stationary solution is the
exact reference the stochastic simulations are checked against — the role the
dense matrix plays in the field-theory package.

Primer chapters: 11 (equilibrium), 14 (entropy production), 16 (Langevin and
Fokker–Planck).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from .potentials import Potential, TiltedPeriodic

Array: TypeAlias = npt.NDArray[np.float64]

__all__ = ["boltzmann_density", "RingFokkerPlanck", "RingStationaryState"]


def boltzmann_density(potential: Potential, x: Array, kT: float) -> Array:
    """The normalised equilibrium density ``p(x) ∝ e^{−U(x)/kT}`` on a grid.

    Parameters
    ----------
    potential:
        The energy landscape.
    x:
        Grid points (assumed uniformly spaced) at which to evaluate the density.
    kT:
        Thermal energy.

    Returns
    -------
    numpy.ndarray
        The density at ``x``, normalised to unit integral by the trapezoidal rule.
    """
    u = potential.energy(x)
    w = np.exp(-(u - u.min()) / kT)
    dx = float(x[1] - x[0])
    return w / (w.sum() * dx)


@dataclass(frozen=True, slots=True)
class RingStationaryState:
    """The stationary state of a driven ring.

    Attributes
    ----------
    x:
        Grid points on the ring.
    density:
        Stationary probability density (unit integral).
    current:
        The constant stationary probability current ``J`` (signed).
    """

    x: Array
    density: Array
    current: float


class RingFokkerPlanck:
    """Exact (discretised) stationary state of an overdamped particle on a ring.

    Builds the flux-conservative Fokker–Planck generator on a periodic grid and
    solves for its stationary density and the constant probability current. For
    a tilted periodic potential the current is non-zero — a nonequilibrium
    steady state that cannot occur in equilibrium.

    Parameters
    ----------
    potential:
        A periodic potential on the ring (e.g. :class:`~neqbayes.potentials.TiltedPeriodic`).
    n_grid:
        Number of grid points around the ring.
    kT:
        Thermal energy.
    """

    def __init__(self, potential: TiltedPeriodic, n_grid: int, kT: float) -> None:
        if n_grid < 8:
            raise ValueError("n_grid must be at least 8")
        if kT <= 0.0:
            raise ValueError("kT must be positive")
        self.potential = potential
        self.n_grid = n_grid
        self.kT = kT
        self.dx = potential.length / n_grid
        self.x: Array = np.arange(n_grid, dtype=float) * self.dx

    def solve(self) -> RingStationaryState:
        """Return the stationary density and current."""
        n, dx, kT = self.n_grid, self.dx, self.kT
        force = self.potential.force(self.x)
        f_mid = 0.5 * (force + np.roll(force, -1))  # force at midpoint i+1/2
        a = f_mid / 2.0 + kT / dx  # coefficient of p_i in J_{i+1/2}
        b = f_mid / 2.0 - kT / dx  # coefficient of p_{i+1} in J_{i+1/2}

        # Stationarity: J_{i+1/2} - J_{i-1/2} = 0 -> periodic tridiagonal system.
        matrix = np.zeros((n, n))
        for i in range(n):
            matrix[i, (i - 1) % n] += -a[(i - 1) % n]
            matrix[i, i] += a[i] - b[(i - 1) % n]
            matrix[i, (i + 1) % n] += b[i]

        # Stationary density is the right null vector (smallest singular value).
        _, _, vh = np.linalg.svd(matrix)
        density = vh[-1]
        density = np.abs(density)
        density /= density.sum() * dx

        current = float(np.mean(a * density + b * np.roll(density, -1)))
        return RingStationaryState(x=self.x, density=density, current=current)
