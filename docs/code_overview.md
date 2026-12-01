# Code overview & dependencies

Every source file, what it provides, and what it depends on.

## Dependencies at a glance

| Purpose | Packages | Python |
|---|---|---|
| **Runtime (required)** | `numpy >= 1.23` | `>= 3.10` |
| **Plotting (optional)** | `matplotlib >= 3.6` | — |
| **Tests** | `pytest >= 7.0`, `pytest-cov >= 4.0` | — |
| **Dev / quality** | `ruff >= 0.5`, `mypy >= 1.8`, `pre-commit >= 3.5` | — |

```bash
pip install -e .            # numpy only — the full physics works
pip install -e ".[plot]"    # + matplotlib for the figures
pip install -e ".[dev]"     # + ruff, mypy, pytest, pre-commit
```

The numerical core needs **only NumPy**; `matplotlib` is imported lazily inside
`plotting.py`, so importing `neqbayes` never requires it.

## Package layout

```
src/neqbayes/
    __init__.py       public API and version
    potentials.py     energy landscapes (harmonic, double-well, tilted ring)
    langevin.py       overdamped Langevin (Euler–Maruyama) integrator
    fokker_planck.py  Boltzmann density + exact driven-ring stationary state
    work.py           driven protocols, Jarzynski & Crooks
    ness.py           nonequilibrium steady state + entropy production
    diffusion.py      Gaussian-mixture score + annealed-Langevin sampler
    plotting.py       physics figures (lazy matplotlib)
    cli.py            `neqbayes-demo` entry point
```

## Module by module

- **`potentials.py`** — the `Potential` base class (energy, gradient, force) and
  three landscapes. `TiltedPeriodic` carries the non-conservative drive that
  makes a ring nonequilibrium. *Chapters 11, 16.*
- **`langevin.py`** — `OverdampedLangevin` integrates `dx = −U'(x) dt +
  sqrt(2kT) dW`, with optional periodic wrapping and displacement tracking for
  currents. *Chapters 11, 12, 16.*
- **`fokker_planck.py`** — `boltzmann_density` (the equilibrium reference) and
  `RingFokkerPlanck`, which builds the flux-conservative generator on a periodic
  grid and solves for the exact stationary density and current. This is the
  exact reference the Langevin runs are checked against. *Chapters 11, 14, 16.*
- **`work.py`** — `ControlledPotential` (`DraggedHarmonic`, `BreathingHarmonic`),
  `pull` (work along a protocol), `jarzynski_free_energy`, and
  `crooks_experiment`. The fluctuation theorems recover an equilibrium free
  energy (a log partition function / evidence) from nonequilibrium work.
  *Chapters 3, 13, 15.*
- **`ness.py`** — `driven_ring_steady_state` returns the current, mean velocity
  and entropy production rate of a tilted ring: non-zero only away from
  equilibrium. *Chapters 4, 5, 14.*
- **`diffusion.py`** — `GaussianMixture` with an analytic noised `score`, and
  `annealed_langevin_sample`: score-based generation, the diffusion-model link.
  *Chapters 2, 16.*
- **`plotting.py` / `cli.py`** — figures and a command-line demo; matplotlib is
  optional and lazily imported.

## Internal dependency graph

```
potentials ──► langevin
          └──► fokker_planck ──► ness
work        (self-contained controlled potentials)
diffusion   (self-contained)
plotting / cli ──► (everything)
```

## Tests

| test file | validates |
|---|---|
| `test_potentials.py` | gradients vs finite difference; minima; validation |
| `test_langevin.py` | harmonic variance `kT/k`; double-well histogram vs Boltzmann |
| `test_fokker_planck.py` | ring density normalised; zero-tilt → zero current; FP current vs Langevin |
| `test_work.py` | Jarzynski recovers ΔF; dragged trap ΔF≈0; second law |
| `test_ness_diffusion.py` | entropy production ≥ 0 and monotone; score vs finite difference; modes recovered |
