#!/bin/bash
#SBATCH --job-name=ecgrs_ecgfm_gpu
#SBATCH --partition=main-gpu
#SBATCH --qos=research
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=hpc/logs/%x_%j.out
#
# ECG-FM (fairseq_signals wav2vec2) embedding extraction. The env is torch 1.13.1+cu117, which supports
# A100 (sm_80) but NOT lovelace (sm_89) / hopper (sm_90) -> we MUST land on an ampere GPU, hence
# --gres=gpu:ampere:1 (main-gpu ampere nodes = ctit086,089-094). Checkpoint pre-staged in ~/models
# (compute nodes have no internet). Science-bearing extraction runs HERE, not on the login node.
#   sbatch code/hpc/run_ecgfm_gpu.slurm embed/extract_fm.py --fm ecg_fm --dataset both --offline
set -e
cd "$HOME/projects/ecg-readable-substrate/code"
export ENV_NAME=ecgrs_ecgfm_env PYVER=3.10
source hpc/env_stage.sh          # stage ecgrs_ecgfm_env to /local, set PYTHONPATH + PY=/usr/bin/python3
source hpc/scratch.sh            # per-job /local/<jobid> scratch: TMPDIR off NFS + mandatory cleanup trap
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SCRIPT="${1:?usage: sbatch run_ecgfm_gpu.slurm <path/to/script.py> [args...]}"
echo "##### ECG-FM GPU RUN $SCRIPT ${*:2} on $(hostname) ($($PY --version 2>&1)) #####"; date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1
"$PY" -u "$SCRIPT" "${@:2}"
RC=$?; date; echo "exit code: $RC"
