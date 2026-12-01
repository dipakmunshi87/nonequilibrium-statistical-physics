# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from neqbayes.potentials import DoubleWell, Harmonic, TiltedPeriodic


@pytest.mark.parametrize(
    "pot",
    [Harmonic(center=0.3, stiffness=2.0), DoubleWell(barrier=2.0, well=1.1), TiltedPeriodic(1.0, 1.5, 2.0)],
)
def test_gradient_matches_finite_difference(pot) -> None:
    x = np.linspace(-1.5, 1.5, 11)
    eps = 1e-6
    fd = (pot.energy(x + eps) - pot.energy(x - eps)) / (2 * eps)
    np.testing.assert_allclose(pot.gradient(x), fd, atol=1e-4)


def test_force_is_negative_gradient() -> None:
    pot = DoubleWell()
    x = np.linspace(-2, 2, 7)
    np.testing.assert_allclose(pot.force(x), -pot.gradient(x))


def test_double_well_minima() -> None:
    pot = DoubleWell(barrier=1.0, well=1.0)
    np.testing.assert_allclose(pot.gradient(np.array([-1.0, 0.0, 1.0])), [0.0, 0.0, 0.0], atol=1e-12)
    assert pot.energy(0.0) > pot.energy(1.0)  # barrier above the wells


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        Harmonic(stiffness=0.0)
    with pytest.raises(ValueError):
        DoubleWell(barrier=-1.0)
    with pytest.raises(ValueError):
        TiltedPeriodic(length=0.0)
