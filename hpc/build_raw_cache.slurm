#!/bin/bash
#SBATCH --job-name=ecgrs_rawcache
#SBATCH --partition=main-cpu
#SBATCH --qos=research
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=hpc/logs/%x_%A_%a.out
# Parallel raw-trace caching (CPU env - no torch, stages in seconds). The reads are the cost, so we
# fan them out over array tasks. Usage: sbatch --array=0-7 build_raw_cache.slurm <mimic|code15> 8
set -e
cd "$HOME/projects/ecg-readable-substrate/code"
export ENV_NAME=ecgrs_cpu_env
source hpc/env_stage.sh
source hpc/scratch.sh            # per-job /local/<jobid> scratch: TMPDIR off NFS + mandatory cleanup trap
export PYTHONUNBUFFERED=1
export MIMIC_ECG_ZIP="${MIMIC_ECG_ZIP:-$HOME/data/mimic-ecg/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip}"
DS="${1:?usage: sbatch --array=0-N build_raw_cache.slurm <mimic|code15> <nshards>}"
N="${2:?nshards}"
echo "##### RAW CACHE $DS shard ${SLURM_ARRAY_TASK_ID:-0}/$N on $(hostname) #####"; date
"$PY" -u embed/build_raw_cache.py --dataset "$DS" --shard "${SLURM_ARRAY_TASK_ID:-0}" --nshards "$N"
RC=$?; date; echo "exit code: $RC"
