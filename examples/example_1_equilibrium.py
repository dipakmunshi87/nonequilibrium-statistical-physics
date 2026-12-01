# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""Example 1 (easy) — equilibrium: Langevin sampling a double well.

Primer chapters: 11 (the equilibrium picture), 16 (Langevin and Fokker–Planck).

Overdamped Langevin dynamics in a bistable potential relaxes to the Boltzmann
distribution e^{-U/kT}. Run:

    python examples/example_1_equilibrium.py --plot equilibrium.png
"""

from __future__ import annotations

import argparse

import numpy as np

from neqbayes import DoubleWell, OverdampedLangevin, boltzmann_density


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plot")
    args = p.parse_args()

    kT = 1.0
    pot = DoubleWell(barrier=2.0, well=1.0)
    rng = np.random.default_rng(0)
    res = OverdampedLangevin(kT=kT, dt=2e-3).simulate(
        pot, rng.standard_normal(400), n_steps=5000, rng=rng, burn_in=1000, thin=5
    )
    samples = res.samples.ravel()
    centers = np.linspace(-2.2, 2.2, 200)
    bz = boltzmann_density(pot, centers, kT)
    print(f"{samples.size} samples; sample var = {samples.var():.3f}")

    if args.plot:
        from neqbayes.plotting import plot_equilibrium

        plot_equilibrium(samples, centers, bz).savefig(args.plot, dpi=130)
        print("wrote", args.plot)


if __name__ == "__main__":
    main()
