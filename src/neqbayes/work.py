# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""Nonequilibrium work, the Jarzynski equality and the Crooks theorem.

Drive a control parameter ``λ`` through a protocol and measure the work done on
each stochastic trajectory. Even arbitrarily far from equilibrium, the
*fluctuations* of that work recover an equilibrium free-energy difference:

    Jarzynski:   ⟨e^{−W/kT}⟩ = e^{−ΔF/kT}
    Crooks:      P_F(W) / P_R(−W) = e^{(W − ΔF)/kT}

In the inference dictionary this is exactly annealed importance sampling /
estimating an evidence by slow dragging (primer chapter 3); the free energy is
the (log) partition function.

Primer chapters: 3 (estimating an evidence by slow dragging), 13 (work, heat and
the first law), 15 (fluctuation theorems).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

Array: TypeAlias = npt.NDArray[np.float64]

__all__ = [
    "ControlledPotential",
    "DraggedHarmonic",
    "BreathingHarmonic",
    "pull",
    "jarzynski_free_energy",
    "CrooksResult",
    "crooks_experiment",
]


class ControlledPotential(ABC):
    """A potential ``U(x; λ)`` with an externally controlled parameter ``λ``."""

    @abstractmethod
    def energy(self, x: Array, lam: float) -> Array:
        """Energy ``U(x; λ)``."""

    @abstractmethod
    def gradient_x(self, x: Array, lam: float) -> Array:
        """Spatial gradient ``∂U/∂x`` at fixed ``λ``."""

    @abstractmethod
    def equilibrium_sample(self, lam: float, kT: float, size: int, rng: np.random.Generator) -> Array:
        """Draw equilibrium samples at fixed ``λ`` (the protocol's start state)."""

    @abstractmethod
    def free_energy(self, lam: float, kT: float) -> float:
        """The exact free energy ``F(λ)`` (for validating the estimators)."""

    def delta_free_energy(self, lam0: float, lam1: float, kT: float) -> float:
        """The exact free-energy difference ``F(λ1) − F(λ0)``."""
        return self.free_energy(lam1, kT) - self.free_energy(lam0, kT)


@dataclass(frozen=True)
class DraggedHarmonic(ControlledPotential):
    """A harmonic trap of fixed stiffness dragged by its centre ``λ``.

    ``U(x; λ) = ½ k (x − λ)²``. Translating the trap leaves the free energy
    unchanged, so ``ΔF = 0`` for any drag — a clean zero-reference for Jarzynski.
    """

    stiffness: float = 1.0

    def energy(self, x: Array, lam: float) -> Array:
        return 0.5 * self.stiffness * (x - lam) ** 2

    def gradient_x(self, x: Array, lam: float) -> Array:
        return self.stiffness * (x - lam)

    def equilibrium_sample(self, lam: float, kT: float, size: int, rng: np.random.Generator) -> Array:
        return lam + np.sqrt(kT / self.stiffness) * rng.standard_normal(size)

    def free_energy(self, lam: float, kT: float) -> float:
        return float(-0.5 * kT * np.log(2.0 * np.pi * kT / self.stiffness))


@dataclass(frozen=True)
class BreathingHarmonic(ControlledPotential):
    """A harmonic trap whose stiffness ``λ`` is changed in place.

    ``U(x; λ) = ½ λ x²``. Stiffening the trap compresses the distribution and
    does net work, with the exact ``F(λ) = −½ kT ln(2π kT / λ)``.
    """

    def energy(self, x: Array, lam: float) -> Array:
        return 0.5 * lam * x**2

    def gradient_x(self, x: Array, lam: float) -> Array:
        return lam * x

    def equilibrium_sample(self, lam: float, kT: float, size: int, rng: np.random.Generator) -> Array:
        return np.sqrt(kT / lam) * rng.standard_normal(size)

    def free_energy(self, lam: float, kT: float) -> float:
        return float(-0.5 * kT * np.log(2.0 * np.pi * kT / lam))


def pull(
    potential: ControlledPotential,
    schedule: Array,
    *,
    kT: float,
    dt: float,
    n_realizations: int,
    rng: np.random.Generator,
) -> Array:
    """Run many driven trajectories and return the work done on each.

    The system starts in equilibrium at ``schedule[0]``. At each step the work
    increment is the energy change from advancing ``λ`` at fixed ``x``; the
    position is then evolved by one overdamped Langevin step at the new ``λ``.

    Parameters
    ----------
    potential:
        The controlled potential ``U(x; λ)``.
    schedule:
        The protocol ``λ`` values, shape ``(n_steps + 1,)``.
    kT, dt:
        Thermal energy and Langevin time step.
    n_realizations:
        Number of independent trajectories (work samples).
    rng:
        A NumPy random generator, passed explicitly for reproducibility.

    Returns
    -------
    numpy.ndarray
        The work ``W`` for each realization, shape ``(n_realizations,)``.
    """
    schedule = np.asarray(schedule, dtype=float)
    x = potential.equilibrium_sample(float(schedule[0]), kT, n_realizations, rng)
    work = np.zeros(n_realizations)
    noise_scale = np.sqrt(2.0 * kT * dt)
    for lam_old, lam_new in zip(schedule[:-1], schedule[1:]):
        work += potential.energy(x, lam_new) - potential.energy(x, lam_old)  # protocol step at fixed x
        force = -potential.gradient_x(x, lam_new)
        x = x + force * dt + noise_scale * rng.standard_normal(n_realizations)  # relax at new lambda
    return work


def jarzynski_free_energy(work: Array, kT: float) -> float:
    """Jarzynski estimate ``ΔF = −kT · log ⟨e^{−W/kT}⟩`` (log-sum-exp stable)."""
    work = np.asarray(work, dtype=float)
    a = -work / kT
    return -kT * float(np.log(np.mean(np.exp(a - a.max()))) + a.max())


@dataclass(frozen=True, slots=True)
class CrooksResult:
    """Forward and reverse work samples for a Crooks experiment.

    Attributes
    ----------
    forward_work, reverse_work:
        Work samples for the forward and time-reversed protocols.
    delta_f_forward:
        Jarzynski ``ΔF`` from the forward run.
    delta_f_reverse:
        Jarzynski estimate from the reverse run (estimates ``−ΔF``), negated so
        it is comparable to ``delta_f_forward``.
    """

    forward_work: Array
    reverse_work: Array
    delta_f_forward: float
    delta_f_reverse: float


def crooks_experiment(
    potential: ControlledPotential,
    schedule: Array,
    *,
    kT: float,
    dt: float,
    n_realizations: int,
    rng: np.random.Generator,
) -> CrooksResult:
    """Run the forward and time-reversed protocols for a Crooks comparison.

    The forward and reverse work distributions satisfy
    ``P_F(W) / P_R(−W) = e^{(W − ΔF)/kT}`` and therefore cross at ``W = ΔF``.
    """
    schedule = np.asarray(schedule, dtype=float)
    forward = pull(potential, schedule, kT=kT, dt=dt, n_realizations=n_realizations, rng=rng)
    reverse = pull(potential, schedule[::-1], kT=kT, dt=dt, n_realizations=n_realizations, rng=rng)
    return CrooksResult(
        forward_work=forward,
        reverse_work=reverse,
        delta_f_forward=jarzynski_free_energy(forward, kT),
        delta_f_reverse=-jarzynski_free_energy(reverse, kT),
    )
