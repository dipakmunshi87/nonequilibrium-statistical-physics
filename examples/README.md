# Examples

Graded easy → hard. Each script takes `--plot PATH` to save a figure.

| # | script | primer ch. | concept |
|---|--------|-----------|---------|
| 1 | `example_1_equilibrium.py` | 11, 16 | Langevin dynamics relax to the Boltzmann distribution |
| 2 | `example_2_jarzynski.py` | 3, 13, 15 | Jarzynski & Crooks: equilibrium free energy from nonequilibrium work |
| 3 | `example_3_ness.py` | 4, 5, 14 | a driven ring: persistent current, broken detailed balance, entropy production |
| 4 | `example_4_diffusion.py` | 2, 16 | score-based diffusion recreates a distribution from noise |

"Primer ch." refers to chapters of *Nonequilibrium statistical physics and its
links to Bayesian statistics and machine learning (Part 0)*.

## Gallery

**Jarzynski & Crooks** — forward/reverse work distributions cross at ΔF:

![Crooks](../docs/figures/crooks.png)

**Driven ring** — current and entropy production rise with the drive:

![entropy production](../docs/figures/entropy_production.png)

**Score-based diffusion** — reverse diffusion recreates the data:

![diffusion](../docs/figures/diffusion.png)
