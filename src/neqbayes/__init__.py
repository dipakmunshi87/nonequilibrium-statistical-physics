# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""neqbayes — nonequilibrium statistical physics and its links to Bayesian
statistics and machine learning.

Code companion to the notes *Nonequilibrium statistical physics and its links to
Bayesian statistics and machine learning (Part 0)*. It provides the physics the
notes build on: overdamped Langevin dynamics and the Fokker–Planck equation, the
Jarzynski and Crooks fluctuation theorems (= estimating an evidence by slow
dragging), nonequilibrium steady states with entropy production (= SGD / broken
detailed balance), and score-based diffusion (the generative-model link).

Quick start
-----------
>>> import numpy as np
>>> from neqbayes import BreathingHarmonic, pull, jarzynski_free_energy
>>> pot = BreathingHarmonic()
>>> round(pot.delta_free_energy(1.0, 4.0, 1.0), 3)   # exact free-energy change
0.693
>>> work = pull(pot, np.linspace(1.0, 4.0, 200), kT=1.0, dt=3e-3,
...             n_realizations=20000, rng=np.random.default_rng(0))
>>> bool(abs(jarzynski_free_energy(work, 1.0) - 0.693) < 0.1)   # Jarzynski recovers it
True
"""

from __future__ import annotations

from .diffusion import GaussianMixture, annealed_langevin_sample, geometric_noise_schedule
from .fokker_planck import RingFokkerPlanck, boltzmann_density
from .langevin import OverdampedLangevin
from .ness import driven_ring_steady_state
from .potentials import DoubleWell, Harmonic, Potential, TiltedPeriodic
from .work import (
    BreathingHarmonic,
    ControlledPotential,
    CrooksResult,
    DraggedHarmonic,
    crooks_experiment,
    jarzynski_free_energy,
    pull,
)

__version__ = "0.1.0"

__all__ = [
    "Potential",
    "Harmonic",
    "DoubleWell",
    "TiltedPeriodic",
    "OverdampedLangevin",
    "boltzmann_density",
    "RingFokkerPlanck",
    "driven_ring_steady_state",
    "ControlledPotential",
    "DraggedHarmonic",
    "BreathingHarmonic",
    "pull",
    "jarzynski_free_energy",
    "crooks_experiment",
    "CrooksResult",
    "GaussianMixture",
    "geometric_noise_schedule",
    "annealed_langevin_sample",
    "__version__",
]
