#!/bin/bash
#SBATCH --job-name=ecgrs_cpu
#SBATCH --partition=main-cpu
#SBATCH --qos=research
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=hpc/logs/%x_%j.out
#
# Reusable CPU job for the substrate analyses (they run on the cached 1024-d embeddings - CPU only,
# no GPU). Science-bearing results run HERE, not on the login node.
#   sbatch code/hpc/run_cpu.slurm substrate/develop.py
set -e
cd "$HOME/projects/ecg-readable-substrate/code"
export ENV_NAME="${ENV_NAME:-ecgrs_cpu_env}"    # analyses need no torch -> small env, extracts in seconds
source hpc/env_stage.sh          # stage the venv to /local, set PYTHONPATH + PY=/usr/bin/python3
source hpc/scratch.sh            # per-job /local/<jobid> scratch: TMPDIR off NFS + mandatory cleanup trap
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export MIMIC_ECG_ZIP="${MIMIC_ECG_ZIP:-$HOME/data/mimic-ecg/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip}"
SCRIPT="${1:?usage: sbatch run_cpu.slurm <path/to/script.py> [args...]}"
echo "##### RUN $SCRIPT ${*:2} on $(hostname) #####"; date
"$PY" -u "$SCRIPT" "${@:2}"
RC=$?; date; echo "exit code: $RC"
