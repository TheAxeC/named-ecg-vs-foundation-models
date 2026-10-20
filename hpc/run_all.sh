#!/bin/bash
# ============================================================================================
# ONE command to reproduce every headline number from RAW inputs on the UTwente HPC.
# Submits a SLURM dependency graph and returns in seconds; the graph runs unattended.
#
#     bash code/hpc/run_all.sh
#
# It regenerates, in dependency order (nothing is assumed pre-built):
#   base ECGFounder caches  ->  raw float16 trace caches  ->  5 FM embeddings
#   ->  named feature banks (intervals / rich / morphology)  ->  the GB-named-vs-FM table
#       + per-patient certificates (substrate/paper.py)
#
# CANONICAL MODEL = gradient-boosted (age + intervals + rich(165) + morph-descriptors(60)) named features.
# The old 60-d "battery" cache is DROPPED: it was an orphan with no builder, and it is redundant with
# rich_features (verify_nobattery.py: dropping it costs <=0.001 AUROC and GB-named still beats every clean FM).
# So this pipeline reads NO un-buildable intermediate. The MIMIC analysis subset is self-selected
# deterministically inside build_raw_cache.py (seed 0), so no pre-existing cache is needed.
#
# NOTE: numbers regenerate WITHIN SEED NOISE of the development run (the 14000-record MIMIC subset is
# re-derived deterministically rather than reused), which is the point - they become raw-reproducible.
# ============================================================================================
set -e
cd "$(dirname "$0")/.."                 # -> code/  (slurm --output paths are relative to here)
mkdir -p hpc/logs

fail(){ echo "MISSING PREREQUISITE: $1"; echo "  FIX: $2"; exit 1; }

# ---- external prerequisites that cannot be shipped (checked loudly up front) ----
# (1) Packed envs (built ONCE on the login-node /tmp with internet, then packed to ~/envs):
for e in ecgrs_cpu_env ecgrs_env ecgrs_xecg_env ecgrs_ecgfm_env; do
  [ -f "$HOME/envs/$e.tar.gz" ] || fail "env ~/envs/$e.tar.gz" \
    "build on the login node: bash code/hpc/env_build_cpu.sh / env_build_gpu.sh / env_build_xecg.sh / env_build_ecgfm.sh"
done
# (2) Model checkpoints in ~/models (download on the login node; compute nodes are offline):
MDL="$HOME/models/ecg-readable-substrate"
[ -f "$MDL/ecgjepa_multiblock_epoch100.pth" ] || fail "ECG-JEPA checkpoint" \
  "download multiblock_epoch100.pth from the ECG-JEPA release (gdown) locally and rsync to $MDL/"
[ -f "$MDL/mimic_iv_ecg_physionet_pretrained.pt" ] || fail "ECG-FM checkpoint" \
  "curl -L https://huggingface.co/wanglab/ecg-fm/resolve/main/mimic_iv_ecg_physionet_pretrained.pt -o $MDL/mimic_iv_ecg_physionet_pretrained.pt"
[ -f "$MDL/st_mem_vit_base_encoder.pth" ] || fail "ST-MEM encoder checkpoint" \
  "gdown 1E7J-A1HqWa2f08T6Sfk5uWk-_CFJhOYQ -O st_mem_vit_base_encoder.pth locally (vuno/ST-MEM release), then rsync to $MDL/"
# ECGFounder / HuBERT / xECG load from the HF cache -> pre-stage once on the login node:
#   python -c "from huggingface_hub import hf_hub_download as d; \
#     d('PKUDigitalHealth/ECGFounder','12_lead_ECGFounder.pth'); \
#     d('Edoardo-BS/hubert-ecg-base','model.safetensors'); \
#     d('riccardolunelli/xECG_base_model_v1','model.safetensors')"
# (3) Raw, credentialed data:
[ -f "$HOME/data/mimic-ecg/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip" ] \
  || fail "MIMIC-IV-ECG matched-subset zip" "obtain from PhysioNet -> ~/data/mimic-ecg/ (see code/README Data)"
[ -d "$HOME/data/code15" ]        || fail "CODE-15 HDF5 traces + exams.csv" "obtain CODE-15 -> ~/data/code15/ (see code/README Data)"
[ -d "$HOME/data/mimic-iv/hosp" ] || fail "MIMIC-IV hosp module (patients/admissions)" "obtain from PhysioNet -> ~/data/mimic-iv/hosp/"

echo "[run_all] prerequisites present; submitting the DAG..."
sub(){ sbatch --parsable "$@"; }

# ---- Stage 1: base ECGFounder caches (GPU) ----------------------------------------------------
#   mimic_ecgfounder_500hz.npz : 20k ECGFounder embeddings + machine_measurements intervals + labels
#   code15_ecgfounder_500hz.npz: 65k ECGFounder embeddings + age + death labels + dx (defines the CODE-15 subset)
B1=$(sub hpc/run_gpu.slurm embed/extract.py        --dataset mimic --mimic-n 20000 --offline)
B2=$(sub hpc/run_gpu.slurm embed/extract_code15.py --target 65000 --offline)

# ---- Stage 2: CODE-15 intervals (CPU array; neurokit dwt is slow+variable, so shard across 8 + merge) -------
I2A=$(sub --dependency=afterok:$B2 --array=0-7 --time=03:00:00 hpc/run_cpu.slurm embed/extract_code15_intervals.py --nshards 8)
I2=$(sub --dependency=afterok:$I2A --time=00:20:00 hpc/run_cpu.slurm embed/extract_code15_intervals.py --nshards 8 --merge)

# ---- Stage 3: raw float16 trace caches (CPU job arrays) + merge --------------------------------
#   mimic self-selects a deterministic 14000-record subset from build_table (build_raw_cache.py, seed 0).
RM=$(sub --dependency=afterok:$B1 --array=0-7 hpc/build_raw_cache.slurm mimic 8)
RC=$(sub --dependency=afterok:$B2 --array=0-7 hpc/build_raw_cache.slurm code15 8)
MM=$(sub --dependency=afterok:$RM hpc/run_cpu.slurm embed/merge_raw_cache.py --dataset mimic  --nshards 8)
MC=$(sub --dependency=afterok:$RC hpc/run_cpu.slurm embed/merge_raw_cache.py --dataset code15 --nshards 8)

# ---- Stage 4: 5 FM embeddings (GPU), read-once from the raw caches -----------------------------
# Four FMs share the stock GPU env (ecgrs_env; ST-MEM is a plain ViT, needs einops in the env); xECG and
# ECG-FM each need a DEDICATED env, so they get their own slurm wrappers - do NOT run them on run_gpu.slurm
# (xECG needs xlstm/py3.13; ECG-FM needs fairseq).
FMDEPS=""
for fm in ecgfounder hubert_ecg ecg_jepa st_mem; do
  J=$(sub --dependency=afterok:$MM:$MC hpc/run_gpu.slurm embed/extract_fm.py --fm $fm --dataset both --offline)
  FMDEPS="$FMDEPS:$J"
done
XE=$(sub --dependency=afterok:$MM:$MC hpc/run_xecg_gpu.slurm embed/extract_fm.py --fm xecg  --dataset both --offline)
EF=$(sub --dependency=afterok:$MM:$MC hpc/run_ecgfm_gpu.slurm embed/extract_fm.py --fm ecg_fm --dataset both --offline)

# ---- Stage 5: named feature banks (CPU), read-once from the raw caches -------------------------
RH=$(sub --dependency=afterok:$MM:$MC hpc/run_cpu.slurm substrate/rich_features.py  --dataset both)
MP=$(sub --dependency=afterok:$MM:$MC hpc/run_cpu.slurm substrate/morph_features.py --dataset both)

# ---- Stage 6: analysis - regenerate every manuscript number from the caches --------------------
#   paper.py         : Table 1 (GB-named vs 6 FMs) + demographic baselines + calibration/AUPRC + TOST + Table 2 certificate
#   contrasts.py     : the two scoping contrasts (nonlinearity, age/waveform) on the canonical bank
#   win_transfer.py  : Table 3 cross-cohort transportability (train-A-test-B, both directions)
#   complementarity.py: per-encoder ensemble increment + rank agreement
DEP="--dependency=afterok:$EF:$XE:$RH:$MP:$I2$FMDEPS"
#   Each analysis also writes code/results/<name>.json (machine-readable, the single source of truth the
#   figures read - no hardcoded literals). paper.py -> results/paper.json, contrasts.py -> results/contrasts.json, etc.
PAPER=$(sub $DEP --time=05:00:00 hpc/run_cpu.slurm substrate/paper.py)
CONTR=$(sub $DEP --time=02:00:00 hpc/run_cpu.slurm substrate/contrasts.py)
XFER=$(sub  $DEP --time=01:30:00 hpc/run_cpu.slurm substrate/win_transfer.py)
COMP=$(sub  $DEP --time=03:00:00 hpc/run_cpu.slurm substrate/complementarity.py)

# ---- Stage 7: regenerate the manuscript figures from the committed results (needs paper.json + contrasts.json) ----
#   Writes code/figures/*.pdf. It does NOT write into manuscript/ - copy the produced PDFs into manuscript/figs/
#   as the one documented human step (see code/README.md "Figures").
FIG=$(sub --dependency=afterok:$PAPER:$CONTR --time=00:15:00 hpc/run_cpu.slurm figures/make_figures.py)

echo "[run_all] submitted the full dependency graph."
echo "  watch:   squeue -u $USER"
echo "  results: hpc/logs/ecgrs_cpu_${PAPER}.out (Table 1 + baselines + calibration + TOST + Table 2)"
echo "           hpc/logs/ecgrs_cpu_${CONTR}.out (contrasts)  ${XFER}.out (Table 3 transfer)  ${COMP}.out (complementarity)"
echo "  figures: hpc/logs/ecgrs_cpu_${FIG}.out -> code/figures/{fig_forest,fig_schematic}.pdf"
echo "           then copy those two PDFs into manuscript/figs/ (documented human step; scripts never write there)."
echo "  ECG-FM env stage is slow (~40 min first time on a node); the graph is unattended."
