#!/bin/bash
# Build the CPU analysis env (ecgrs_cpu_env, NO torch) on the LOGIN node /tmp - the sanctioned pattern
# (internet + node-local disk; NEVER on NFS, NEVER on a compute node). This env runs every CPU analysis:
# paper.py, contrasts.py, win_transfer.py, complementarity.py, the named-feature banks (rich/morph), and the
# neurokit CODE-15 interval delineation. No torch, so it stages to /local in seconds via env_stage.sh.
# Pack the renamed venv so env_stage.sh finds $ENV_NAME/lib/python3.10/site-packages.
#   bash code/hpc/env_build_cpu.sh
set -e
ENV_NAME=ecgrs_cpu_env
BUILD=/tmp/$USER/${ENV_NAME}_build
PYBIN=/usr/bin/python3
echo "##### CPU ENV BUILD on $(hostname) $(date) #####"; $PYBIN --version
rm -rf "$BUILD"; mkdir -p "$BUILD"; cd "$BUILD"
$PYBIN -m venv venv; source venv/bin/activate
python -m pip install --no-cache-dir -U pip setuptools wheel
echo "[build $(date +%T)] analysis deps (no torch)..."
python -m pip install --no-cache-dir "numpy>=1.24,<3" "scipy>=1.10" "pandas>=2.0" "scikit-learn>=1.3" "wfdb>=4.1" h5py neurokit2 "matplotlib>=3.7"
echo "[build $(date +%T)] verifying imports..."
python - <<'PY'
import numpy, scipy, pandas, sklearn, wfdb, h5py, neurokit2, matplotlib
print("cpu env OK | numpy", numpy.__version__, "| scipy", scipy.__version__, "| sklearn", sklearn.__version__, "| neurokit2", neurokit2.__version__, "| matplotlib", matplotlib.__version__)
PY
echo "[build $(date +%T)] packing..."
mv venv "$ENV_NAME"; mkdir -p "$HOME/envs"
tar czf "$HOME/envs/$ENV_NAME.tar.gz" -C "$BUILD" "$ENV_NAME"
ls -la "$HOME/envs/$ENV_NAME.tar.gz"
echo "##### CPU ENV BUILD DONE $(date) #####"
