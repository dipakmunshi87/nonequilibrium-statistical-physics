# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from neqbayes.work import BreathingHarmonic, DraggedHarmonic, crooks_experiment, jarzynski_free_energy, pull


def test_jarzynski_recovers_free_energy_breathing() -> None:
    kT = 1.0
    pot = BreathingHarmonic()
    schedule = np.linspace(1.0, 4.0, 300)
    rng = np.random.default_rng(0)
    work = pull(pot, schedule, kT=kT, dt=3e-3, n_realizations=40000, rng=rng)
    assert jarzynski_free_energy(work, kT) == pytest.approx(pot.delta_free_energy(1.0, 4.0, kT), abs=0.05)


def test_dragged_trap_zero_free_energy() -> None:
    kT = 1.0
    pot = DraggedHarmonic(stiffness=4.0)
    schedule = np.linspace(0.0, 1.0, 200)  # gentle drag
    rng = np.random.default_rng(1)
    work = pull(pot, schedule, kT=kT, dt=4e-3, n_realizations=40000, rng=rng)
    assert jarzynski_free_energy(work, kT) == pytest.approx(0.0, abs=0.05)
    assert work.mean() >= -1e-9  # second law: <W> >= DeltaF = 0


def test_second_law_dissipation() -> None:
    kT = 1.0
    pot = BreathingHarmonic()
    schedule = np.linspace(1.0, 4.0, 150)
    rng = np.random.default_rng(2)
    work = pull(pot, schedule, kT=kT, dt=3e-3, n_realizations=20000, rng=rng)
    assert work.mean() >= pot.delta_free_energy(1.0, 4.0, kT) - 1e-6


def test_crooks_forward_reverse_consistent() -> None:
    kT = 1.0
    pot = BreathingHarmonic()
    schedule = np.linspace(1.0, 3.0, 250)
    res = crooks_experiment(pot, schedule, kT=kT, dt=3e-3, n_realizations=30000, rng=np.random.default_rng(4))
    true = pot.delta_free_energy(1.0, 3.0, kT)
    assert res.delta_f_forward == pytest.approx(true, abs=0.05)
    assert res.delta_f_reverse == pytest.approx(true, abs=0.05)
