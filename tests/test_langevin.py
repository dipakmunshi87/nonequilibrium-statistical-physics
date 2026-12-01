# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from neqbayes.fokker_planck import boltzmann_density
from neqbayes.langevin import OverdampedLangevin
from neqbayes.potentials import DoubleWell, Harmonic


def test_harmonic_equilibrium_variance() -> None:
    # Boltzmann variance of a harmonic trap is kT / k.
    kT, k = 1.0, 2.0
    lang = OverdampedLangevin(kT=kT, dt=1e-3)
    rng = np.random.default_rng(0)
    res = lang.simulate(Harmonic(stiffness=k), np.zeros(400), n_steps=5000, rng=rng, burn_in=1000, thin=5)
    assert res.samples.var() == pytest.approx(kT / k, rel=0.1)
    assert res.samples.mean() == pytest.approx(0.0, abs=0.05)


def test_double_well_histogram_matches_boltzmann() -> None:
    kT = 1.0
    pot = DoubleWell(barrier=2.0, well=1.0)
    lang = OverdampedLangevin(kT=kT, dt=2e-3)
    rng = np.random.default_rng(1)
    res = lang.simulate(pot, rng.standard_normal(300), n_steps=4000, rng=rng, burn_in=1000, thin=5)
    edges = np.linspace(-2.2, 2.2, 60)
    hist, _ = np.histogram(res.samples.ravel(), bins=edges, density=True)
    centers = 0.5 * (edges[1:] + edges[:-1])
    bz = boltzmann_density(pot, centers, kT)
    assert np.max(np.abs(hist - bz)) < 0.1


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        OverdampedLangevin(kT=-1.0)
    with pytest.raises(ValueError):
        OverdampedLangevin(dt=0.0)
