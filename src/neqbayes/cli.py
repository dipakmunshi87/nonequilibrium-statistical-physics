# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""Command-line demos.

neqbayes-demo crooks   --plot crooks.png
neqbayes-demo ness     --plot entropy.png
neqbayes-demo diffusion --plot diffusion.png
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from .diffusion import GaussianMixture, annealed_langevin_sample, geometric_noise_schedule
from .ness import driven_ring_steady_state
from .potentials import TiltedPeriodic
from .work import BreathingHarmonic, crooks_experiment

LOGGER = logging.getLogger("neqbayes")


def _crooks(args: argparse.Namespace) -> None:
    pot = BreathingHarmonic()
    schedule = np.linspace(1.0, 4.0, 300)
    rng = np.random.default_rng(args.seed)
    res = crooks_experiment(pot, schedule, kT=1.0, dt=3e-3, n_realizations=args.samples, rng=rng)
    true = pot.delta_free_energy(1.0, 4.0, 1.0)
    LOGGER.info("Jarzynski (forward) ΔF = %.3f", res.delta_f_forward)
    LOGGER.info("Jarzynski (reverse) ΔF = %.3f", res.delta_f_reverse)
    LOGGER.info("exact ΔF              = %.3f", true)
    LOGGER.info("second law: <W_fwd> = %.3f ≥ ΔF", res.forward_work.mean())
    if args.plot:
        from .plotting import plot_crooks

        plot_crooks(res.forward_work, res.reverse_work, true, 1.0).savefig(args.plot, dpi=130)
        LOGGER.info("wrote %s", args.plot)


def _ness(args: argparse.Namespace) -> None:
    tilts = np.linspace(0.0, 4.0, 17)
    currents, rates = [], []
    for tilt in tilts:
        ss = driven_ring_steady_state(TiltedPeriodic(1.0, float(tilt), 1.0), kT=0.5, n_grid=256)
        currents.append(ss.current)
        rates.append(ss.entropy_production_rate)
        LOGGER.info("tilt=%.2f  J=%+.4f  σ=%.4f", tilt, ss.current, ss.entropy_production_rate)
    if args.plot:
        from .plotting import plot_entropy_production

        plot_entropy_production(tilts, np.array(currents), np.array(rates)).savefig(args.plot, dpi=130)
        LOGGER.info("wrote %s", args.plot)


def _diffusion(args: argparse.Namespace) -> None:
    means = np.array([[-1.5, -1.0], [1.5, -1.0], [0.0, 1.6]])
    mix = GaussianMixture(means=means, weights=np.ones(3) / 3, std=0.12)
    rng = np.random.default_rng(args.seed)
    sig = geometric_noise_schedule(2.0, 0.08, 12)
    gen = annealed_langevin_sample(
        mix, sigmas=sig, n_samples=args.samples, steps_per_level=40, step_scale=2e-3, rng=rng
    )
    data = mix.sample(args.samples, rng)
    LOGGER.info("generated %d samples from a %d-mode mixture", args.samples, means.shape[0])
    if args.plot:
        from .plotting import plot_diffusion

        plot_diffusion(data, gen).savefig(args.plot, dpi=130)
        LOGGER.info("wrote %s", args.plot)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("demo", choices=["crooks", "ness", "diffusion"])
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", metavar="PATH")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    {"crooks": _crooks, "ness": _ness, "diffusion": _diffusion}[args.demo](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
