#!/bin/bash
# Build the ECG-FM env on the LOGIN node /tmp (internet + node-local disk = the sanctioned pattern; NOT on NFS,
# NOT on a compute node). fairseq_signals (Jwoo5) is torch-sensitive; the known-good combo (from the working
# mystic-cbk/ecg-fm-api deployment) is python 3.9/3.10 + torch 1.13.1 + transformers 4.21.0 + numpy<2.
# torch 1.13.1+cu117 supports A100 (sm_80) but NOT H100 (sm_90) -> pin the extraction job to an A100 node.
# Non-editable install so the package (incl. the compiled data_utils_fast ext) lands in site-packages and packs
# self-contained. Pack the renamed venv so env_stage.sh finds $ENV_NAME/lib/python3.10/site-packages.
set -e
ENV_NAME=ecgrs_ecgfm_env
BUILD=/tmp/$USER/ecgfm_build
PYBIN=/usr/bin/python3
echo "##### ECG-FM ENV BUILD on $(hostname) $(date) #####"
$PYBIN --version
rm -rf "$BUILD"; mkdir -p "$BUILD"; cd "$BUILD"
$PYBIN -m venv venv
source venv/bin/activate
python --version
python -m pip install --no-cache-dir -U pip setuptools wheel
echo "[build $(date +%T)] numpy<2 + cython..."
python -m pip install --no-cache-dir "numpy<2" "cython"
echo "[build $(date +%T)] torch 1.13.1+cu117 (A100 sm_80)..."
python -m pip install --no-cache-dir torch==1.13.1+cu117 torchaudio==0.13.1 --index-url https://download.pytorch.org/whl/cu117
echo "[build $(date +%T)] fairseq_signals deps..."
python -m pip install --no-cache-dir "transformers==4.21.0" hydra-core omegaconf scipy scikit-learn wfdb h5py pandas soundfile editdistance bitarray sacrebleu tqdm regex cffi
echo "[build $(date +%T)] clone + install fairseq_signals (Jwoo5)..."
git clone --depth 1 https://github.com/Jwoo5/fairseq-signals "$BUILD/fairseq-signals"
cd "$BUILD/fairseq-signals"
unset CUDA_HOME   # skip the optional CUDA C++ exts (we only need the pure-C++ Cython data_utils_fast); GPU is via torch
python setup.py build_ext --inplace
python -m pip install --no-build-isolation --no-cache-dir ./
echo "[build $(date +%T)] verifying imports..."
cd "$BUILD"
python - <<'PY'
import torch, numpy, transformers
print("torch", torch.__version__, "numpy", numpy.__version__, "transformers", transformers.__version__)
import fairseq_signals
from fairseq_signals.data import data_utils_fast   # the compiled Cython ext
print("fairseq_signals OK, data_utils_fast ext OK")
# locate build_model_from_checkpoint
import importlib, pkgutil, inspect
found = []
for m in ["fairseq_signals.utils.checkpoint_utils", "fairseq_signals.utils.store", "fairseq_signals.utils", "fairseq_signals.models"]:
    try:
        mod = importlib.import_module(m)
        if hasattr(mod, "build_model_from_checkpoint"):
            found.append(m + ".build_model_from_checkpoint")
    except Exception as e:
        pass
print("build_model_from_checkpoint locations:", found)
PY
echo "[build $(date +%T)] packing..."
cd "$BUILD"
mv venv "$ENV_NAME"
mkdir -p "$HOME/envs"
tar czf "$HOME/envs/$ENV_NAME.tar.gz" -C "$BUILD" "$ENV_NAME"
ls -la "$HOME/envs/$ENV_NAME.tar.gz"
echo "##### ECG-FM ENV BUILD DONE $(date) #####"
