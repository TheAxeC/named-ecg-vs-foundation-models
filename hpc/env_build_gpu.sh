#!/bin/bash
# Build the stock GPU FM-extraction env (ecgrs_env, torch + CUDA) on the LOGIN node /tmp - the sanctioned
# pattern (internet + node-local disk; NEVER on NFS, NEVER on a compute node). This env extracts the four
# encoders that load cleanly on stock torch: ECGFounder, HuBERT-ECG, ECG-JEPA, and ST-MEM. (xECG and ECG-FM
# each need a DEDICATED env: env_build_xecg.sh and env_build_ecgfm.sh.) torch is the default PyPI CUDA build,
# which matches the cluster GPU driver. einops is needed by the vendored ST-MEM ViT (embed/vendor/st_mem/)
# and is ALSO shipped as the pure-python addon ~/envs/py_addons that run_gpu.slurm prepends to PYTHONPATH.
# Pack the renamed venv so env_stage.sh finds $ENV_NAME/lib/python3.10/site-packages.
#   bash code/hpc/env_build_gpu.sh
set -e
ENV_NAME=ecgrs_env
BUILD=/tmp/$USER/${ENV_NAME}_build
PYBIN=/usr/bin/python3
echo "##### GPU ENV BUILD on $(hostname) $(date) #####"; $PYBIN --version
rm -rf "$BUILD"; mkdir -p "$BUILD"; cd "$BUILD"
$PYBIN -m venv venv; source venv/bin/activate
python -m pip install --no-cache-dir -U pip setuptools wheel
echo "[build $(date +%T)] torch (default PyPI CUDA build; matches the cluster driver)..."
python -m pip install --no-cache-dir torch
echo "[build $(date +%T)] transformers / safetensors / einops + base deps..."
python -m pip install --no-cache-dir transformers safetensors huggingface_hub einops "numpy>=1.24,<3" "scipy>=1.10" "pandas>=2.0" "scikit-learn>=1.3" "wfdb>=4.1" h5py
echo "[build $(date +%T)] verifying imports..."
python - <<'PY'
import torch, transformers, safetensors, einops, numpy, scipy
print("gpu env OK | torch", torch.__version__, "| built with cuda", torch.version.cuda, "| transformers", transformers.__version__, "| einops", einops.__version__)
PY
echo "[build $(date +%T)] packing (~2-3 GB, a minute or two)..."
mv venv "$ENV_NAME"; mkdir -p "$HOME/envs"
tar czf "$HOME/envs/$ENV_NAME.tar.gz" -C "$BUILD" "$ENV_NAME"
ls -la "$HOME/envs/$ENV_NAME.tar.gz"
echo "##### GPU ENV BUILD DONE $(date) #####"
