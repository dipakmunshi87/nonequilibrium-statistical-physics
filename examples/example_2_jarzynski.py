# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""Example 2 (medium) — Jarzynski & Crooks: free energy from nonequilibrium work.

Primer chapters: 3 (estimating an evidence by slow dragging), 13 (work and the
first law), 15 (fluctuation theorems).

Drive a harmonic trap's stiffness and measure the work on each trajectory; the
Jarzynski equality recovers the exact free-energy difference from the
exponential average, and the Crooks theorem has the forward and reverse work
distributions cross at ΔF. Run:

    python examples/example_2_jarzynski.py --plot crooks.png
"""

from __future__ import annotations

import argparse

import numpy as np

from neqbayes import BreathingHarmonic, crooks_experiment


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=30000)
    p.add_argument("--plot")
    args = p.parse_args()

    kT = 1.0
    pot = BreathingHarmonic()
    schedule = np.linspace(1.0, 4.0, 300)
    res = crooks_experiment(
        pot, schedule, kT=kT, dt=3e-3, n_realizations=args.samples, rng=np.random.default_rng(0)
    )
    true = pot.delta_free_energy(1.0, 4.0, kT)
    print(f"exact ΔF                = {true:.3f}")
    print(f"Jarzynski (forward)  ΔF = {res.delta_f_forward:.3f}")
    print(f"Jarzynski (reverse)  ΔF = {res.delta_f_reverse:.3f}")
    print(f"mean dissipated work    = {res.forward_work.mean() - true:.3f}  (second law: ≥ 0)")

    if args.plot:
        from neqbayes.plotting import plot_crooks

        plot_crooks(res.forward_work, res.reverse_work, true, kT).savefig(args.plot, dpi=130)
        print("wrote", args.plot)


if __name__ == "__main__":
    main()
