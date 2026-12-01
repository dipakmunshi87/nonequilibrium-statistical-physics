# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of neqbayes. See the LICENSE file for the full GPL-3.0 text.
"""Example 4 (hard) — score-based diffusion as a nonequilibrium process.

Primer chapters: 2 (a diffusion model drawing a face), 15 (learned annealing),
16 (Langevin and Fokker–Planck).

Forward noising destroys structure (entropy up); the reverse process, driven by
the analytic score of the noised data, recreates it. With a Gaussian-mixture
"data" distribution the score is exact, so the generative mechanism is visible
with no neural network. Run:

    python examples/example_4_diffusion.py --plot diffusion.png
"""

from __future__ import annotations

import argparse

import numpy as np

from neqbayes import GaussianMixture, annealed_langevin_sample, geometric_noise_schedule


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=3000)
    p.add_argument("--plot")
    args = p.parse_args()

    means = np.array([[-1.5, -1.0], [1.5, -1.0], [0.0, 1.6]])
    mix = GaussianMixture(means=means, weights=np.ones(3) / 3, std=0.12)
    rng = np.random.default_rng(0)
    sigmas = geometric_noise_schedule(2.0, 0.08, 12)
    generated = annealed_langevin_sample(
        mix, sigmas=sigmas, n_samples=args.samples, steps_per_level=40, step_scale=2e-3, rng=rng
    )
    data = mix.sample(args.samples, rng)
    dist = np.linalg.norm(generated[:, None, :] - means[None, :, :], axis=2)
    print(f"fraction of generated samples within 0.4 of a mode: {np.mean(dist.min(1) < 0.4):.2f}")
    print(f"per-mode counts: {np.bincount(dist.argmin(1), minlength=3)}")

    if args.plot:
        from neqbayes.plotting import plot_diffusion

        plot_diffusion(data, generated).savefig(args.plot, dpi=130)
        print("wrote", args.plot)


if __name__ == "__main__":
    main()
