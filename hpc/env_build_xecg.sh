#!/bin/bash
# Build the xECG env (ecgrs_xecg_env) on the LOGIN node /tmp - the sanctioned pattern (internet + node-local
# disk; NEVER on NFS, NEVER on a compute node). xECG needs xlstm / mlstm_kernels, which require python >= 3.11,
# so this env uses the anaconda3/2025.06 module python (3.13), NOT the system python3.10. The xECG checkpoint
# was trained with the CUDA sLSTM backend; at inference we run the vanilla (pure-torch) sLSTM backend
# (fm_zoo._xecg_load transposes the recurrent kernels), so no nvcc/GPU-kernel compile is needed here.
# Pack the renamed venv so env_stage.sh (invoked with PYVER=3.13) finds $ENV_NAME/lib/python3.13/site-packages.
#   bash code/hpc/env_build_xecg.sh
set -e
ENV_NAME=ecgrs_xecg_env
BUILD=/tmp/$USER/${ENV_NAME}_build
source /etc/profile.d/modules.sh 2>/dev/null || true
module load anaconda3/2025.06
PYBIN=$(command -v python3.13 || command -v python3)
echo "##### xECG ENV BUILD on $(hostname) $(date) #####"; $PYBIN --version
rm -rf "$BUILD"; mkdir -p "$BUILD"; cd "$BUILD"
$PYBIN -m venv venv; source venv/bin/activate
python -m pip install --no-cache-dir -U pip setuptools wheel
echo "[build $(date +%T)] torch (default PyPI CUDA build)..."
python -m pip install --no-cache-dir torch
echo "[build $(date +%T)] xlstm / mlstm_kernels / timm (versions the xECG checkpoint expects)..."
python -m pip install --no-cache-dir "xlstm==2.0.3" "mlstm_kernels==2.0.4" "timm==1.0.15" safetensors huggingface_hub "numpy>=1.24,<3" "scipy>=1.10"
echo "[build $(date +%T)] verifying imports..."
python - <<'PY'
import torch, xlstm, timm, safetensors, numpy
print("xecg env OK | py", __import__("sys").version.split()[0], "| torch", torch.__version__, "| xlstm", getattr(xlstm, "__version__", "n/a"), "| timm", timm.__version__)
PY
echo "[build $(date +%T)] packing..."
mv venv "$ENV_NAME"; mkdir -p "$HOME/envs"
tar czf "$HOME/envs/$ENV_NAME.tar.gz" -C "$BUILD" "$ENV_NAME"
ls -la "$HOME/envs/$ENV_NAME.tar.gz"
echo "##### xECG ENV BUILD DONE $(date) #####"
