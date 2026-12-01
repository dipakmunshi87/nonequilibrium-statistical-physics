# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""Potential energy landscapes and their forces.

A :class:`Potential` supplies the energy ``U(x)`` and the force ``−U'(x)`` that
drive the overdamped Langevin dynamics. These are the building blocks for the
equilibrium (Boltzmann) and nonequilibrium (driven, tilted) examples in the
notes.

Primer chapters: 11 (the equilibrium picture), 16 (Langevin and Fokker–Planck).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

Array: TypeAlias = npt.NDArray[np.float64]

__all__ = ["Potential", "Harmonic", "DoubleWell", "TiltedPeriodic"]


class Potential(ABC):
    """A one-dimensional potential energy landscape ``U(x)``."""

    @abstractmethod
    def energy(self, x: Array | float) -> Array:
        """Potential energy ``U(x)``."""

    @abstractmethod
    def gradient(self, x: Array | float) -> Array:
        """Gradient ``U'(x) = dU/dx``."""

    def force(self, x: Array | float) -> Array:
        """The mechanical force ``−U'(x)``."""
        return -self.gradient(x)


@dataclass(frozen=True)
class Harmonic(Potential):
    """A harmonic trap ``U(x) = ½ k (x − center)²``.

    Parameters
    ----------
    center:
        The location of the minimum.
    stiffness:
        The spring constant ``k > 0``.
    """

    center: float = 0.0
    stiffness: float = 1.0

    def __post_init__(self) -> None:
        if self.stiffness <= 0.0:
            raise ValueError("stiffness must be positive")

    def energy(self, x: Array | float) -> Array:
        x = np.asarray(x, dtype=float)
        return 0.5 * self.stiffness * (x - self.center) ** 2

    def gradient(self, x: Array | float) -> Array:
        x = np.asarray(x, dtype=float)
        return self.stiffness * (x - self.center)


@dataclass(frozen=True)
class DoubleWell(Potential):
    r"""A symmetric double well ``U(x) = barrier · (x²/a² − 1)²``.

    Two minima at ``x = ±a`` separated by a barrier of height ``barrier`` at the
    origin — the canonical bistable landscape for barrier crossing and
    metastability.

    Parameters
    ----------
    barrier:
        The barrier height at ``x = 0``.
    well:
        The half-separation ``a`` of the two minima.
    """

    barrier: float = 1.0
    well: float = 1.0

    def __post_init__(self) -> None:
        if self.barrier <= 0.0 or self.well <= 0.0:
            raise ValueError("barrier and well must be positive")

    def energy(self, x: Array | float) -> Array:
        x = np.asarray(x, dtype=float)
        return self.barrier * (x**2 / self.well**2 - 1.0) ** 2

    def gradient(self, x: Array | float) -> Array:
        x = np.asarray(x, dtype=float)
        return self.barrier * 2.0 * (x**2 / self.well**2 - 1.0) * (2.0 * x / self.well**2)


@dataclass(frozen=True)
class TiltedPeriodic(Potential):
    r"""A tilted periodic ("washboard") potential on a ring of length ``L``.

    ``U(x) = amplitude · cos(2πx/L) − tilt · x``. On the ring the ``−tilt·x``
    term acts as a constant non-conservative force ``tilt`` that cannot be
    removed by any single-valued potential, so it drives a persistent current:
    the archetypal nonequilibrium steady state.

    Parameters
    ----------
    amplitude:
        The height of the periodic corrugation.
    tilt:
        The constant driving force (zero recovers equilibrium).
    length:
        The circumference ``L`` of the ring.

    Primer chapters: 4 (SGD as a nonequilibrium steady state), 5 (breaking
    detailed balance), 14 (entropy production).
    """

    amplitude: float = 1.0
    tilt: float = 0.0
    length: float = 1.0

    def __post_init__(self) -> None:
        if self.length <= 0.0:
            raise ValueError("length must be positive")

    @property
    def wavenumber(self) -> float:
        """The fundamental wavenumber ``2π/L``."""
        return 2.0 * np.pi / self.length

    def energy(self, x: Array | float) -> Array:
        x = np.asarray(x, dtype=float)
        return self.amplitude * np.cos(self.wavenumber * x) - self.tilt * x

    def gradient(self, x: Array | float) -> Array:
        x = np.asarray(x, dtype=float)
        return -self.amplitude * self.wavenumber * np.sin(self.wavenumber * x) - self.tilt
