# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""Example 3 (medium-hard) — nonequilibrium steady state on a driven ring.

Primer chapters: 4 (SGD as a nonequilibrium steady state), 5 (breaking detailed
balance), 14 (entropy production and the second law).

A constant force on a ring drives a persistent current — detailed balance is
broken and entropy is produced at a constant rate. The exact Fokker–Planck
steady state is cross-checked against a Langevin simulation. Run:

    python examples/example_3_ness.py --plot entropy.png
"""

from __future__ import annotations

import argparse

import numpy as np

from neqbayes import OverdampedLangevin, TiltedPeriodic, driven_ring_steady_state


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plot")
    args = p.parse_args()

    kT = 0.5
    # Cross-check FP vs Langevin at one drive.
    pot = TiltedPeriodic(amplitude=1.0, tilt=2.0, length=1.0)
    ss = driven_ring_steady_state(pot, kT=kT)
    rng = np.random.default_rng(0)
    res = OverdampedLangevin(kT=kT, dt=1e-3).simulate(
        pot, np.zeros(400), n_steps=20000, rng=rng, domain=(0.0, 1.0), burn_in=2000
    )
    j_lang = (res.displacement.mean() / res.elapsed_time) / pot.length
    print(f"Fokker–Planck current J = {ss.current:+.4f}")
    print(f"Langevin current      J = {j_lang:+.4f}")
    print(f"entropy production    σ = {ss.entropy_production_rate:.4f}  (≥ 0; zero at equilibrium)")

    # Scan the drive for the plot.
    tilts = np.linspace(0.0, 4.0, 17)
    states = [driven_ring_steady_state(TiltedPeriodic(1.0, float(t), 1.0), kT=kT) for t in tilts]
    currents = np.array([s.current for s in states])
    rates = np.array([s.entropy_production_rate for s in states])

    if args.plot:
        from neqbayes.plotting import plot_entropy_production

        plot_entropy_production(tilts, currents, rates).savefig(args.plot, dpi=130)
        print("wrote", args.plot)


if __name__ == "__main__":
    main()
