# neqbayes

[![CI](https://github.com/dipakmunshi87/nonequilibrium-statistical-physics/actions/workflows/ci.yml/badge.svg)](https://github.com/dipakmunshi87/nonequilibrium-statistical-physics/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org)
[![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)

**Nonequilibrium statistical physics, and its links to Bayesian statistics and
machine learning.** This is the code companion to the notes *Nonequilibrium
statistical physics and its links to Bayesian statistics and machine learning
(Part 0)* ([read the deck](https://dipakmunshi87.github.io/nonequilibrium-statistical-physics-share.html)).

Equilibrium tells you the distribution a system *rests* in; the interesting
physics — and most of modern inference and ML — is about *processes*. `neqbayes`
implements that process layer: overdamped Langevin dynamics and the
Fokker–Planck equation, the Jarzynski and Crooks fluctuation theorems,
nonequilibrium steady states with entropy production, and score-based diffusion.
Pure NumPy, fully tested, CI-checked, with every physical result cross-validated
against an exact reference.

| nonequilibrium physics | ↔ | inference / ML | in code |
|---|---|---|---|
| Langevin dynamics | ↔ | Langevin MCMC / SGLD | `OverdampedLangevin` |
| Boltzmann weight `e^{−U/kT}` | ↔ | posterior | `boltzmann_density` |
| Jarzynski: work → free energy | ↔ | annealed importance sampling → evidence | `jarzynski_free_energy` |
| Crooks fluctuation theorem | ↔ | Bayes-factor symmetry | `crooks_experiment` |
| nonequilibrium steady state | ↔ | SGD / broken detailed balance | `driven_ring_steady_state` |
| entropy production | ↔ | the arrow of time | `SteadyState.entropy_production_rate` |
| score-based diffusion | ↔ | generative models | `annealed_langevin_sample` |

## Install

```bash
pip install -e ".[plot]"        # runtime + plotting
pip install -e ".[dev]"         # + ruff, mypy, pytest, pre-commit
```

Runtime needs only **NumPy**; `matplotlib` is an optional extra for the plots.

## 60-second tour

```python
import numpy as np
from neqbayes import BreathingHarmonic, pull, jarzynski_free_energy

pot = BreathingHarmonic()                         # U(x; λ) = ½ λ x², stiffness λ
schedule = np.linspace(1.0, 4.0, 300)             # stiffen the trap
work = pull(pot, schedule, kT=1.0, dt=3e-3, n_realizations=20000,
            rng=np.random.default_rng(0))
print(jarzynski_free_energy(work, 1.0),           # ≈ 0.693 ...
      pot.delta_free_energy(1.0, 4.0, 1.0))       # = exact ΔF, from nonequilibrium work
```

## Examples (easy → hard)

| # | file | primer ch. | what it shows |
|---|------|-----------|---------------|
| 1 | [`examples/example_1_equilibrium.py`](examples/example_1_equilibrium.py) | 11, 16 | Langevin relaxes to Boltzmann in a double well |
| 2 | [`examples/example_2_jarzynski.py`](examples/example_2_jarzynski.py) | 3, 13, 15 | Jarzynski & Crooks: free energy from work |
| 3 | [`examples/example_3_ness.py`](examples/example_3_ness.py) | 4, 5, 14 | driven-ring steady state, current & entropy production |
| 4 | [`examples/example_4_diffusion.py`](examples/example_4_diffusion.py) | 2, 16 | score-based diffusion recreates a distribution |

```bash
python examples/example_2_jarzynski.py --plot crooks.png
python examples/example_3_ness.py --plot entropy.png
python examples/example_4_diffusion.py --plot diffusion.png
# or the console script:
neqbayes-demo crooks --plot crooks.png
```

## Testing & quality

```bash
pytest                      # unit tests (physics cross-checked against exact references)
pytest --doctest-modules src/neqbayes
ruff check src tests && mypy
```

Every physical claim is tested: Jarzynski/Crooks recover the exact ΔF, the
Langevin histogram matches Boltzmann, the Fokker–Planck current matches the
Langevin current, entropy production is non-negative and zero only at
equilibrium, and the diffusion score matches a finite-difference of `log p`. CI
runs the suite on Linux and macOS across Python 3.10–3.13.

## How to cite

If you use this software in published work, please cite the accompanying notes
*Nonequilibrium statistical physics and its links to Bayesian statistics and
machine learning* (D. Munshi) and this repository — see [`CITATION.cff`](CITATION.cff).

## Acknowledgements

This software and the accompanying notes were developed while the author was
supported by a research grant at **Imperial College London**. Many of the
examples were developed and tested on the Imperial College London HPC facility.

## License

Copyright (c) 2026 Dipak Munshi. Released under the **GNU General Public License
v3.0 or later (GPL-3.0-or-later)** — see [`LICENSE`](LICENSE). The author (Dipak
Munshi) retains the copyright; others may use, modify and redistribute the
software, but any distributed derivative work must also be licensed under the
GPL and provide its source (copyleft).
