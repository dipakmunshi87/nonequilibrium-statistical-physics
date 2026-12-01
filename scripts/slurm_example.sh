#!/bin/bash
#SBATCH --job-name=neqbayes-jarzynski
#SBATCH --array=0-31
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=neqbayes_%A_%a.out
# -----------------------------------------------------------------------------
# Example SLURM *array* job for large Monte-Carlo Jarzynski estimation.
#
# Each array task runs the same experiment with a different seed; the free-energy
# estimate is an average over independent trajectories, so pooling the tasks is
# exact. There is no MPI step — the parallelism is in the random seed.
# -----------------------------------------------------------------------------
set -euo pipefail

module purge
# module load python/3.12          # adjust to your cluster

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

source ~/venvs/neqbayes/bin/activate   # python -m venv; pip install -e ".[plot]"

srun python examples/example_2_jarzynski.py --samples 100000 --seed "${SLURM_ARRAY_TASK_ID:-0}"

echo "task ${SLURM_ARRAY_TASK_ID:-0} done on $(hostname)"
