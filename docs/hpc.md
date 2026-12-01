# Running on HPC and on a laptop

`neqbayes` is pure NumPy. The costly parts are Monte-Carlo over trajectories
(Langevin, Jarzynski/Crooks, diffusion), which are **embarrassingly parallel in
the random seed** — split the realizations across array-job tasks and pool the
results. The Fokker–Planck solve is a single small dense linear-algebra call.

Many of the examples were developed and tested on the **Imperial College London
HPC facility**.

## Parallelism

There is no MPI layer. Two easy routes to scale:

- **NumPy vectorisation** (built in): `pull(...)` and `OverdampedLangevin.simulate(...)`
  already propagate thousands of walkers at once as array operations, which your
  BLAS threads across cores. Set the thread count to your allocation:
  ```bash
  export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
  export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
  ```
- **SLURM array jobs** for very large Monte-Carlo: run the same script with a
  different `--seed` per `$SLURM_ARRAY_TASK_ID`, then average the per-task
  estimates. Because Jarzynski/Crooks are averages over independent
  trajectories, this is exact.

## Reproducibility

All randomness flows through an explicit `numpy.random.default_rng(seed)`; pass a
seed and results are reproducible on the same NumPy build.

## Example SLURM array job

```bash
#!/bin/bash
#SBATCH --job-name=neqbayes-jarzynski
#SBATCH --array=0-31
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python examples/example_2_jarzynski.py --samples 100000 --seed $SLURM_ARRAY_TASK_ID
```
