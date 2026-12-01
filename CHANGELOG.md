# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] - 2026-12-01

### Added
- `potentials` — harmonic, double-well and tilted-periodic (ring) landscapes.
- `langevin` — overdamped Langevin (Euler–Maruyama) integrator with periodic
  boundaries and displacement tracking.
- `fokker_planck` — the Boltzmann density and the exact stationary state of a
  driven ring (density + current).
- `work` — driven protocols, the Jarzynski free-energy estimator and a Crooks
  forward/reverse experiment.
- `ness` — driven-ring steady state with current, mean velocity and entropy
  production rate.
- `diffusion` — Gaussian-mixture data with an analytic noised score and an
  annealed-Langevin sampler (score-based diffusion).
- Plotting helpers, a CLI (`neqbayes-demo`), four graded examples, a full
  test-suite cross-checked against exact references, and CI (lint + type-check +
  tests + build) on Linux/macOS for Python 3.10–3.13.
