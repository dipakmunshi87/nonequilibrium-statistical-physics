# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""Nonequilibrium steady states and entropy production.

A constant non-conservative force on a ring drives a persistent probability
current — a steady state that is *not* equilibrium: detailed balance is broken
and entropy is produced at a constant rate. This is the mechanism behind
"SGD is a nonequilibrium steady state" and "breaking detailed balance to mix
faster" in the notes.

Primer chapters: 4 (SGD as a nonequilibrium steady state), 5 (breaking detailed
balance), 14 (entropy production and the second law).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from .fokker_planck import RingFokkerPlanck
from .potentials import TiltedPeriodic

Array: TypeAlias = npt.NDArray[np.float64]

__all__ = ["SteadyState", "driven_ring_steady_state"]


@dataclass(frozen=True, slots=True)
class SteadyState:
    """Summary of a nonequilibrium steady state on a ring.

    Attributes
    ----------
    current:
        The stationary probability current ``J`` (zero only at equilibrium).
    mean_velocity:
        The mean drift speed ``⟨ẋ⟩ = J · L``.
    entropy_production_rate:
        The steady-state entropy production rate ``σ = tilt · ⟨ẋ⟩ / kT ≥ 0``,
        zero if and only if detailed balance holds (``tilt = 0``).
    density:
        The stationary density on the ring grid.
    x:
        The ring grid.
    """

    current: float
    mean_velocity: float
    entropy_production_rate: float
    density: Array
    x: Array


def driven_ring_steady_state(potential: TiltedPeriodic, *, kT: float, n_grid: int = 256) -> SteadyState:
    """Exact steady state of an overdamped particle on a tilted ring.

    Parameters
    ----------
    potential:
        The tilted periodic potential (the ``tilt`` is the driving force).
    kT:
        Thermal energy.
    n_grid:
        Fokker–Planck grid resolution.

    Returns
    -------
    SteadyState
        Current, mean velocity, entropy production rate and stationary density.
    """
    state = RingFokkerPlanck(potential, n_grid, kT).solve()
    mean_velocity = state.current * potential.length
    entropy_rate = potential.tilt * mean_velocity / kT
    return SteadyState(
        current=state.current,
        mean_velocity=mean_velocity,
        entropy_production_rate=entropy_rate,
        density=state.density,
        x=state.x,
    )
