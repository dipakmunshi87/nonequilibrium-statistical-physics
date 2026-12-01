# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from neqbayes.fokker_planck import RingFokkerPlanck, boltzmann_density
from neqbayes.langevin import OverdampedLangevin
from neqbayes.potentials import Harmonic, TiltedPeriodic


def test_boltzmann_density_normalised() -> None:
    x = np.linspace(-4, 4, 400)
    p = boltzmann_density(Harmonic(stiffness=1.0), x, kT=1.0)
    assert np.sum(p) * (x[1] - x[0]) == pytest.approx(1.0, rel=1e-3)


def test_ring_density_normalised_and_positive() -> None:
    state = RingFokkerPlanck(TiltedPeriodic(1.0, 2.0, 1.0), n_grid=200, kT=0.5).solve()
    dx = state.x[1] - state.x[0]
    assert np.all(state.density > 0)
    assert state.density.sum() * dx == pytest.approx(1.0, rel=1e-6)


def test_zero_tilt_has_no_current() -> None:
    state = RingFokkerPlanck(TiltedPeriodic(1.0, 0.0, 1.0), n_grid=200, kT=0.5).solve()
    # The null-space current is numerically zero; the floor is loose enough to be
    # robust across LAPACK backends (OpenBLAS / Accelerate / MKL).
    assert abs(state.current) < 1e-6


def test_current_sign_follows_tilt() -> None:
    pos = RingFokkerPlanck(TiltedPeriodic(1.0, 2.0, 1.0), n_grid=200, kT=0.5).solve()
    neg = RingFokkerPlanck(TiltedPeriodic(1.0, -2.0, 1.0), n_grid=200, kT=0.5).solve()
    assert pos.current > 0 and neg.current < 0
    assert pos.current == pytest.approx(-neg.current, rel=1e-4)  # mirror symmetry (SVD-tolerant)


def test_fokker_planck_current_matches_langevin() -> None:
    pot = TiltedPeriodic(1.0, 2.0, 1.0)
    kT = 0.5
    fp = RingFokkerPlanck(pot, n_grid=256, kT=kT).solve()
    lang = OverdampedLangevin(kT=kT, dt=1e-3)
    rng = np.random.default_rng(3)
    res = lang.simulate(pot, np.zeros(400), n_steps=20000, rng=rng, domain=(0.0, 1.0), burn_in=2000)
    current_lang = (res.displacement.mean() / res.elapsed_time) / pot.length
    assert current_lang == pytest.approx(fp.current, rel=0.1)
