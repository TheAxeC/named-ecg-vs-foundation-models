# Source this in every SLURM job to get a fast, working Python env.
# Why: this cluster's home is on NFS (slow, DOCUMENTED on the HPC wiki); conda/venv-on-NFS gives
# ~10-min torch imports and wedged pip. The sanctioned fix is the node-local /local scratch:
# ship the env as ONE tarball (built on /tmp, packed to ~), extract to /local, run the SYSTEM
# python3 with PYTHONPATH at the extracted site-packages (relocation-proof; the venv's own
# bin/python has a non-relocatable shebang, so we do NOT use it).
# Two envs, sized per job type (set ENV_NAME before sourcing):
#   ecgrs_cpu_env  (~0.3 GB, no torch)  - analyses on cached npz; extracts in seconds.  <- run_cpu default
#   ecgrs_env      (~2.8 GB, torch+cu13) - FM embedding extraction on GPU; first extract ~8-20 min/node.
# Extract is one-time per node (guarded by flock; cached via a per-env .ready so array tasks share it).
set -euo pipefail
ENV_NAME="${ENV_NAME:-ecgrs_env}"
PYVER="${PYVER:-3.10}"                # 3.10 = system python (default envs); 3.13 = ecgrs_xecg_env (anaconda module python)
ENV_TARBALL="${ENV_TARBALL:-$HOME/envs/$ENV_NAME.tar.gz}"
STAGE="${STAGE:-/local/$USER/ecg-readable-substrate}"
mkdir -p "$STAGE"
exec 9>"$STAGE/$ENV_NAME.lock"
flock 9
if [ ! -f "$STAGE/$ENV_NAME.ready" ] || [ "$ENV_TARBALL" -nt "$STAGE/$ENV_NAME.ready" ]; then
  echo "[env_stage $(date +%T)] extracting $ENV_NAME to $STAGE (one-time per node)..."
  rm -rf "$STAGE/$ENV_NAME"
  tar xzf "$ENV_TARBALL" -C "$STAGE"
  touch "$STAGE/$ENV_NAME.ready"
  echo "[env_stage $(date +%T)] $ENV_NAME staged."
else
  touch "$STAGE/$ENV_NAME.ready"   # keep fresh so the 90-day /local cleaner doesn't remove it
  echo "[env_stage $(date +%T)] reusing cached $ENV_NAME at $STAGE."
fi
flock -u 9
export PYTHONPATH="$STAGE/$ENV_NAME/lib/python$PYVER/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export PY="${PY:-/usr/bin/python3}"    # caller may override (e.g. the anaconda module python for the py3.13 env)
