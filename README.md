# code/: You Don't Need the Black Box

Public deposit root (self-contained, paths relative to `code/`, no `../` refs). Maps code to the manuscript's tables and claims.

This code reproduces the paper "You Don't Need the Black Box: Named ECG Features Rival Foundation Models for Mortality Prediction" (IEEE JBHI). The claim: a gradient-boosted model on ~231 named ECG features rivals six open ECG foundation models (ECGFounder, HuBERT-ECG, ECG-JEPA, xECG, ECG-FM, ST-MEM) for one-year all-cause mortality on MIMIC-IV-ECG and external CODE-15 (8 wins / 4 ties / 0 losses head-to-head), transports better across cohorts, and carries a per-patient provable sufficient-reason certificate.

## One command reproduces every number

`hpc/run_all.sh` rebuilds every reported number, table, and figure from the RAW archives, in dependency order, as a single SLURM job graph. It assumes nothing is pre-built; it fails loudly at the top if a shipping-impossible prerequisite (credentialed data, a packed env, an encoder checkpoint) is missing, with the exact acquisition command.

```bash
# from the UTwente login node (never run compute over ssh; run_all.sh only SUBMITS jobs and exits)
bash code/hpc/run_all.sh
squeue -u $USER                 # watch; logs land in code/hpc/logs/
```

Dependency graph it submits:
```
base ECGFounder caches (GPU)  ->  CODE-15 intervals (CPU array, neurokit, sharded 8x)
raw float16 trace caches (CPU arrays)  ->  6 FM embeddings (GPU, read-once-embed-many)
named feature banks: rich spectral/HRV + morphology descriptors (CPU)
   ->  Stage 6 analysis: paper.py + contrasts.py + win_transfer.py + complementarity.py
   ->  Stage 7 figures: figures/make_figures.py (reads results/*.json -> figures/*.pdf)
```

The four Stage-6 scripts emit every manuscript number to `hpc/logs/` AND to `results/<name>.json` (machine-readable). Stage 7 regenerates the figures from that json (see Figures below).

## Prerequisites (shipping-impossible; obtain these, the script checks for them)

Credentialed / large data (out of tree):
- MIMIC-IV-ECG matched-subset zip at `~/data/mimic-ecg/` (PhysioNet DUA).
- CODE-15 HDF5 traces + `exams.csv` at `~/data/code15/`.
- MIMIC-IV hosp module (`patients`, `admissions`) at `~/data/mimic-iv/hosp/` (for the one-year mortality label).

Packed environments at `~/envs/*.tar.gz`, built ONCE on the login-node `/tmp` with internet (never on NFS; NFS conda/venv wedges pip and gives ~10-min torch imports), packed to one tarball, then extracted to node-local `/local` per job by `hpc/env_stage.sh`:
- `ecgrs_cpu_env` (no torch): the CPU analyses (`paper.py`, `contrasts.py`, `win_transfer.py`, `complementarity.py`, named-feature banks). Deps = `requirements.txt` minus torch (numpy/scipy/scikit-learn/pandas/wfdb/h5py/neurokit2).
- `ecgrs_env` (torch + CUDA): stock GPU FM extraction (ECGFounder, HuBERT-ECG, ECG-JEPA, ST-MEM). Deps = `requirements.txt` (torch + transformers + safetensors + `einops`). `einops` (needed by the vendored ST-MEM ViT) also ships as a pure-python addon at `~/envs/py_addons`, prepended to `PYTHONPATH` by `hpc/run_gpu.slurm`.
- `ecgrs_xecg_env` (py3.13, xlstm/mlstm_kernels/timm): xECG only. Run via `hpc/run_xecg_gpu.slurm`.
- `ecgrs_ecgfm_env` (torch 1.13.1 + cu117, fairseq_signals): ECG-FM only. Built by `hpc/env_build_ecgfm.sh`; run via `hpc/run_ecgfm_gpu.slurm` (`--gres=gpu:ampere:1`; cu117 targets A100/A40, not sm_89/90).

Build scripts (one per env, all in `hpc/`, each building on the login-node `/tmp` and packing to `~/envs/<name>.tar.gz`): `env_build_cpu.sh`, `env_build_gpu.sh`, `env_build_xecg.sh`, `env_build_ecgfm.sh`. All four have been verified to build importable envs from scratch on the login node, and the versions they install match the deployed envs (`torch 2.13.0+cu130`, `transformers 5.13.1`, `einops 0.8.2`, `xlstm 2.0.3`, `timm 1.0.15`, `neurokit2 0.2.13`). The verification builds an import-checked env; it does not re-run the full pipeline on the freshly-built envs, so a strict clean-room reproduction would rebuild the envs and re-run `run_all.sh`.

Encoder checkpoints in `~/models/ecg-readable-substrate/` (download on the login node; compute nodes are offline):
- ECG-JEPA: `ecgjepa_multiblock_epoch100.pth` (gdown from the ECG-JEPA release).
- ECG-FM: `mimic_iv_ecg_physionet_pretrained.pt` (HF `wanglab/ecg-fm`).
- ST-MEM: `st_mem_vit_base_encoder.pth` (gdown from vuno/ST-MEM; vendored encoder in `embed/vendor/st_mem/`).
- ECGFounder / HuBERT-ECG / xECG: load from the HF cache; pre-stage once on the login node (`hf_hub_download` for `PKUDigitalHealth/ECGFounder`, `Edoardo-BS/hubert-ecg-base`, `riccardolunelli/xECG_base_model_v1`).

## Files that matter

| File | Purpose | Produces |
|------|---------|----------|
| `hpc/run_all.sh` | ONE command: submit the full RAW-to-tables SLURM DAG, exit | the whole pipeline |
| `embed/extract.py` / `embed/extract_code15.py` | base ECGFounder caches + labels + age + intervals; define the cohorts | `{mimic,code15}_ecgfounder_500hz.npz` |
| `embed/build_raw_cache.py` + `merge_raw_cache.py` | compact float16 raw-trace caches (read-once-embed-many) | `raw_{mimic,code15}.npz` |
| `embed/fm_zoo.py` | FM registry: one `load/prep/forward` plugin per encoder (ECGFounder, HuBERT-ECG, ECG-JEPA, xECG, ECG-FM, ST-MEM) | - |
| `embed/extract_fm.py` | FM-agnostic extractor: any registered FM over the raw caches | `{mimic,code15}_<fm>_emb.npz` |
| `embed/extract_code15_intervals.py` | neurokit delineation -> CODE-15 intervals (sharded + per-record timeout) | `code15_intervals.npz` |
| `substrate/rich_features.py` / `morph_features.py` | named spectral/HRV + morphology feature banks | `rich_{ds}.npz`, `morph_{ds}.npz` |
| `substrate/paper.py` | Table I (GB-named vs 6 FMs) + demographic baselines + calibration/AUPRC + TOST/Bonferroni + Table II certificate | stdout/logs + `results/paper.json` |
| `substrate/contrasts.py` | the scoping contrasts on the canonical bank: nonlinearity + age/waveform (supersedes `nonlin_fair.py`) | stdout/logs + `results/contrasts.json` |
| `substrate/win_transfer.py` | Table III cross-cohort transportability (train-A-test-B, both directions) | stdout/logs + `results/win_transfer.json` |
| `substrate/complementarity.py` | per-encoder ensemble increment + Spearman rank agreement | stdout/logs + `results/complementarity.json` |
| `substrate/results_io.py` | shared json emitter/loader for the Stage-6 scripts and figures (one source of truth, `code/results/`) | - |
| `figures/fig_forest.py` | forest plot of the 12 head-to-head deltas; reads `results/paper.json` | `figures/fig_forest.pdf` |
| `figures/fig_schematic.py` | 3-panel contrasts schematic; reads `results/contrasts.json` + `results/paper.json` | `figures/fig_schematic.pdf` |
| `figures/make_figures.py` | Stage-7 runner: regenerate every figure from the results json | `figures/*.pdf` |

## Result-to-claim map

- `substrate/paper.py` -> Table I (7 wins / 5 ties / 0 losses; MIMIC GB-named 0.773, CODE-15 0.811), the age-only baseline (ECG-specific increment +0.062 / +0.105 over age), calibration (slope ~1.0) + AUPRC, TOST equivalence + Bonferroni, and Table II (median-1 sufficient-reason certificate, coverage 0.96, age in 100% of certificates; age-excluded model 0.741).
- `substrate/win_transfer.py` -> Table III: the named model beats a leakage-clean ECGFounder in both directions; ECG-FM's within-cohort competitiveness collapses under transfer.
- `substrate/contrasts.py` -> the three scoping contrasts: probe nonlinearity (named beats ECG-FM +0.025 / +0.050 under equal boosted modeling), age (waveform features 0.781 exceed age alone 0.749), pretraining overlap.
- `substrate/complementarity.py` -> a leakage-clean FM adds only a small complementary increment (+0.013 external, ~0 internal); strong FMs +0.006 to +0.020, rank agreement 0.61 to 0.81.

## Figures

The manuscript figures are generated by `code/figures/` from the machine-readable Stage-6 results, so they can never drift from the tables:

- `substrate/paper.py` and `substrate/contrasts.py` (etc.) write `code/results/<name>.json` alongside their stdout - the numbers, computed, not transcribed.
- `figures/fig_forest.py` reads `results/paper.json`; `figures/fig_schematic.py` reads `results/contrasts.json` + `results/paper.json`. Each writes its PDF into `code/figures/`. `figures/make_figures.py` runs both (Stage 7 of `run_all.sh`).
- `results/` and `figures/*.pdf` are generated output (`.depositignore`'d), regenerated from raw by `run_all.sh`; the figure scripts themselves are part of the deposit.

Everything stays inside `code/` (no `../`). The one manual step, because a script must never write into `manuscript/`: after a run regenerates the PDFs, copy them into the manuscript so it stays self-contained. Run this from the project root (no `../`):

```bash
python3 code/figures/make_figures.py                                   # -> code/figures/*.pdf  (or via run_all.sh on the cluster)
cp code/figures/fig_forest.pdf code/figures/fig_schematic.pdf manuscript/figs/
```

## Cluster notes

- Everything that computes goes through `sbatch` onto a compute node; login/head nodes are only for submitting, `squeue`/`sacct`, and file ops. Never run a training/inference/analysis script interactively over ssh.
- QOS is `--qos=research` (the account's only allowed QOS; 100 submitted / 8 running jobs per user). Modules need a login shell.
- Compute nodes are offline -> checkpoints are pre-staged on the login node and jobs run `--offline`.
- Node-local scratch (`hpc/scratch.sh`): every job sources it right after `env_stage.sh`, so `TMPDIR` points at per-job `/local/<jobid>` NVMe (library temp off NFS) and a cleanup trap removes that dir on exit. This is the admin-requested pattern (Laanstra, 2026-07-15). The compact npz caches stay on the NFS home because they cross job/node boundaries (an array task writes a shard, a later merge job on another node reads it) - home is the persistent store, `/local` is the working scratch. The raw archives (36 GB MIMIC zip, CODE-15 HDF5) are read in place, never staged: a shard pulls only ~1.7k records out, so copying them to `/local` would add NFS traffic rather than cut it. The extracted venv is a separate read-only software cache at `/local/$USER/` (reused across jobs), not a per-job intermediate.

## Dead-end / superseded code (kept runnable, not on the flagship path)

- `tier0/gate.py`, `tier0/gate2.py`: the federated cross-site transport NO-GO record (dead-end, kept runnable per the dead-end-code rule; not part of the paper). `gate.py` also yields the reusable dense mortality ceiling (AUROC 0.740).
- `substrate/nonlin_fair.py`, `develop.py`, `reform*.py`, `feature_select.py`, `cert_small.py`, etc.: the Direction-B "certified readable substrate" arc that seeded this paper (the certificate + named-feature parity came from it). Superseded by the benchmark pipeline above; `nonlin_fair.py` specifically is replaced by `contrasts.py` (it used a different feature bank and was not in `run_all.sh`).
- Generated `results/` / `figures/` are excluded from the public deposit via `.depositignore`; embedding caches live out of tree at `$ECG_EMB_DIR` (default `~/data/ecg-readable-substrate/emb/`).

License: MIT (`LICENSE`).
