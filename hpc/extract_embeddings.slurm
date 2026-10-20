#!/bin/bash
#SBATCH --job-name=ecgrs_embed
#SBATCH --partition=main-gpu
#SBATCH --qos=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/%x_%j.out
#
# ECGFounder embedding extraction as a PROPER GPU SLURM job (not a login-node process).
# Arg 1 = dataset (ptbxl | mimic | both). Submit via code/hpc/run_all.sh (from the code/ dir).
# QOS: research-deadline is this cluster's high-priority research QOS (verified via `sacctmgr show qos`);
#      valid QOS here: normal|research|research-deadline|students|students-deadline|guest-*. Swap if needed.
set -e
source /etc/profile.d/modules.sh 2>/dev/null || true   # some compute nodes don't init modules in batch shells
module load anaconda3/2024.02
# Reuse an existing env that already has torch+wfdb+huggingface_hub (default: hccnet, verified to have
# all deps) - fast. Override with $ECGRS_ENV; hpc/env_build.sh builds a dedicated ~/envs/ecgreadable.
source activate "${ECGRS_ENV:-$HOME/envs/hccnet}"
cd "$HOME/projects/ecg-readable-substrate/code"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export HF_HUB_OFFLINE=1        # compute nodes have NO internet; the checkpoint is pre-staged by run_all.sh on the login node
# Cluster data locations. PTB-XL is at the default ~/data/ptb-xl (csv + records100; the extractor
# upsamples 100->500 for ECGFounder). The MIMIC zip lives in its dataset's folder, ~/data/mimic-ecg/,
# which the config also searches first. $HOME-based, overridable, no hardcoded user path.
export MIMIC_ECG_ZIP="${MIMIC_ECG_ZIP:-$HOME/data/mimic-ecg/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip}"
DATASET="${1:-ptbxl}"
echo "##### GPU #####"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
echo "##### EXTRACT $DATASET (ECGFounder 1024-d) #####"; date
python -u -m embed.extract --dataset "$DATASET" --fs 500 --device cuda --offline
RC=$?; date; echo "exit code: $RC"
ls -la "${ECG_EMB_DIR:-$HOME/data/ecg-readable-substrate/emb}"/ 2>&1
echo "##### DONE #####"
