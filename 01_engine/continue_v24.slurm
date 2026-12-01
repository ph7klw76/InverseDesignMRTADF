#!/bin/bash -l
#SBATCH --job-name=mr_v24_continue
#SBATCH --partition=cpu-epyc-genoa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --mem=32G
#SBATCH --time=2-23:59:59
#SBATCH --qos=long
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -eu
cd "${SLURM_SUBMIT_DIR:?Submit from the prepared design workspace}"
: "${CONDA_PREFIX:?Activate the chemistry environment before submission}"
: "${XTB4STDAHOME:?Set the path to the captured production xtb4stda directory}"
export JAVA_HOME="${JAVA_HOME:-$CONDA_PREFIX}"
export PATH="$JAVA_HOME/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_STACKSIZE=4G SLURM_CPU_BIND=none
ulimit -s unlimited
exec "$CONDA_PREFIX/bin/python" run_archived.py
