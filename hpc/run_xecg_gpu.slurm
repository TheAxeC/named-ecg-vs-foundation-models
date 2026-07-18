#!/bin/bash
#SBATCH --job-name=ecgrs_xecg_gpu
#SBATCH --partition=main-gpu
#SBATCH --qos=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/%x_%j.out
# xECG needs python 3.13 (xlstm 2.0.4 + mlstm_kernels require >=3.11); the cluster system python is 3.10,
# so we use the anaconda3/2025.06 module python (3.13) as the interpreter over the /local-staged
# ecgrs_xecg_env (built with that same python). sLSTM uses JIT Triton kernels on the GPU.
set -e
source /etc/profile.d/modules.sh 2>/dev/null || true
module load anaconda3/2025.06
module load nvidia/cuda-12.4        # xlstm's slstm cuda_init.py needs CUDA_HOME at IMPORT (even with the vanilla backend); this sets it
cd "$HOME/projects/ecg-readable-substrate/code"
export ENV_NAME=ecgrs_xecg_env PYVER=3.13
export PY="$(command -v python)"        # anaconda 2025.06 python 3.13 (overrides env_stage default)
source hpc/env_stage.sh                  # stage ecgrs_xecg_env to /local, set PYTHONPATH (py3.13)
source hpc/scratch.sh                     # per-job /local/<jobid> scratch: TMPDIR off NFS + mandatory cleanup trap
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SCRIPT="${1:?usage: sbatch run_xecg_gpu.slurm <path/to/script.py> [args...]}"
echo "##### xECG GPU RUN $SCRIPT ${*:2} on $(hostname) ($($PY --version 2>&1)) #####"; date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1
"$PY" -u "$SCRIPT" "${@:2}"
RC=$?; date; echo "exit code: $RC"
