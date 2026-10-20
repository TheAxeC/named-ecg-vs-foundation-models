#!/bin/bash
#SBATCH --job-name=ecgrs_gpu
#SBATCH --partition=main-gpu
#SBATCH --qos=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=hpc/logs/%x_%j.out
#
# Reusable GPU job for the heavy extraction steps (ECGFounder embeddings from raw waveforms). The
# checkpoint is pre-staged in the HF cache on the login node (compute nodes have no internet), so
# scripts run with --offline. Science-bearing extraction runs HERE, not on the login node.
#   sbatch code/hpc/run_gpu.slurm embed/extract_code15.py --target 65000 --offline
set -e
cd "$HOME/projects/ecg-readable-substrate/code"
source hpc/env_stage.sh          # stage the venv to /local, set PYTHONPATH + PY=/usr/bin/python3
# Pure-python addons not in the packed env (einops, needed by the ST-MEM ViT). Tiny, so NFS import is fine
# (the slow-NFS/pip-wedge problem is torch-scale packages, not one small pure-python module).
[ -d "$HOME/envs/py_addons" ] && export PYTHONPATH="$HOME/envs/py_addons:$PYTHONPATH"
source hpc/scratch.sh            # per-job /local/<jobid> scratch: TMPDIR off NFS + mandatory cleanup trap
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes have no internet; checkpoints pre-staged on the login node (transformers also needs its own offline flag or it stalls reaching the hub)
export MIMIC_ECG_ZIP="${MIMIC_ECG_ZIP:-$HOME/data/mimic-ecg/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip}"
SCRIPT="${1:?usage: sbatch run_gpu.slurm <path/to/script.py> [args...]}"
echo "##### GPU RUN $SCRIPT ${*:2} on $(hostname) #####"; date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1
"$PY" -u "$SCRIPT" "${@:2}"
RC=$?; date; echo "exit code: $RC"
