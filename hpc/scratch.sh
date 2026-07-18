# Per-job node-local scratch on /local/<jobid>. Source this in every SLURM job, right after env_stage.sh.
# Why: the compute nodes carry dual-NVMe local storage installed for exactly this, and it is far faster than
# the NFS home. The cluster admin asked us to work there and copy results back to home at the end of the job
# (Laanstra, 2026-07-15), and the wiki's advanced.sbatch is the reference pattern:
#   https://hpc.wiki.utwente.nl/slurm:sbatch
# IMPORTANT: SLURM's epilog on this cluster is a NO-OP (verified: /etc/slurm/epilog just exits 0). Nothing
# creates /local/<jobid> and nothing removes it, so the mkdir and the cleanup trap below are BOTH mandatory -
# without the trap we leave multi-GB litter on every node we touch.
#
# What lands here vs on home in THIS pipeline (read the HPC guide section 2a before changing this):
#   - TMPDIR is redirected here, so any library temp file (numpy/h5py/zipfile scratch) stays off NFS.
#   - The compact npz caches (raw traces, FM embeddings, feature banks, intervals) are the reproducibility
#     record and cross job/node boundaries (an array task writes a shard, a later merge job on another node
#     reads it), so they stay on the shared NFS home. That is a shared-filesystem constraint, not a violation:
#     home is the persistent store, /local is where a job does its working scratch.
#   - The raw archives (the 36 GB MIMIC zip, the CODE-15 HDF5 parts) are read IN PLACE, never staged: a shard
#     pulls only ~1.7k records out of them, so copying the archive to /local would ADD NFS traffic, not cut it
#     (HPC guide 2a, "What NOT to stage"). Stage compact caches you read end to end; read big archives in place.
#
# Provides: $SCRATCH (the job's private dir), stage_in <src> [name], stage_out <src> <dst_dir>.
# Array jobs: $SLURM_JOB_ID is unique per array TASK, so each task gets its own dir and cleans up after itself
# ($SLURM_ARRAY_JOB_ID is the shared id - never use it for the scratch path or tasks delete each other's data).
#
# The env staging (env_stage.sh) deliberately does NOT live here: it is a read-only software cache, reused
# across jobs on a node via flock + a .ready marker, and re-extracting a ~3 GB tarball per job would ADD tens
# of GB of NFS reads - the opposite of what the admin asked for. Data intermediates go on /local/<jobid>.

SCRATCH="/local/${SLURM_JOB_ID:-$$}"

cleanup_node() {
  cd "${SLURM_SUBMIT_DIR:-/}" 2>/dev/null || cd /
  if [ -d "$SCRATCH" ]; then
    echo "[scratch $(date +%T)] removing $SCRATCH ($(du -sh "$SCRATCH" 2>/dev/null | cut -f1))"
    rm -rf "$SCRATCH"
  fi
}
trap cleanup_node EXIT SIGINT SIGTERM

mkdir -p "$SCRATCH"
export TMPDIR="$SCRATCH"          # any library temp file (numpy, h5py, tar, zip) lands on local NVMe, not NFS
echo "[scratch $(date +%T)] $SCRATCH on $(hostname) ($(df -h /local 2>/dev/null | tail -1 | awk '{print $4}') free)"

# stage_in <src> [dstname] -> echoes the scratch path. Copies an input from home to local NVMe ONCE. Use ONLY
# for a compact cache you then read multiple times; do NOT use it for the raw archives (see the header note).
stage_in() {
  local src="$1" name="${2:-$(basename "$1")}"
  local dst="$SCRATCH/$name"
  if [ ! -f "$dst" ]; then
    echo "[scratch $(date +%T)] staging in $(basename "$src") ($(du -h "$src" 2>/dev/null | cut -f1))..." >&2
    cp "$src" "$dst"
  fi
  echo "$dst"
}

# stage_out <src> <dst_dir> - copy a produced artifact back to home (the last step of the job).
stage_out() {
  local src="$1" dst_dir="$2"
  mkdir -p "$dst_dir"
  cp "$src" "$dst_dir/"
  echo "[scratch $(date +%T)] staged out $(basename "$src") -> $dst_dir"
}
