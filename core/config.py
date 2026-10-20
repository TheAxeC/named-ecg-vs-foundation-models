"""Canonical signal config + machine-independent path resolution.

Every path resolves from $HOME / env vars, never a hardcoded user path, so another
account reproduces identically. Raw data and caches live OUTSIDE the repo tree.
"""
from __future__ import annotations
import os
from pathlib import Path

# -- canonical ECG representation shared across silos --------------------------
CANONICAL_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
N_LEADS = 12
SECONDS = 10
FS_DEFAULT = 500                 # Hz; both PTB-XL records500 and MIMIC-IV-ECG are 500 Hz / 10 s
COHORT_SEED = 0                  # deterministic cohort sampling

# -- shared binary task --------------------------------------------------------
# AF (atrial fibrillation) vs SR (sinus rhythm), concurrent identification from the 12-lead ECG.
TASK = "af_vs_sr"

MIMIC_ZIP_NAME = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip"
MIMIC_INNER = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0"   # top dir inside the zip


def _home() -> Path:
    return Path(os.environ.get("HOME", str(Path.home())))


def data_root() -> Path:
    """Where raw datasets live. Override with $FED_DATA (default ~/data)."""
    return Path(os.environ.get("FED_DATA", _home() / "data"))


def ptbxl_dir() -> Path:
    """PTB-XL raw root (holds ptbxl_database.csv, scp_statements.csv, records500/, records100/)."""
    return Path(os.environ.get("PTBXL_DIR", data_root() / "ptb-xl"))


def mimic_zip() -> Path:
    """The MIMIC-IV-ECG matched-subset zip. Override with $MIMIC_ECG_ZIP; else search common spots.

    data_root()/mimic-ecg, the dataset's own folder, is the canonical location and is searched first.
    """
    env = os.environ.get("MIMIC_ECG_ZIP")
    if env:
        return Path(env)
    for cand in (data_root() / "mimic-ecg" / MIMIC_ZIP_NAME,
                 _home() / "downloads" / MIMIC_ZIP_NAME,
                 _home() / "Downloads" / MIMIC_ZIP_NAME,
                 data_root() / MIMIC_ZIP_NAME):
        if cand.exists():
            return cand
    return data_root() / "mimic-ecg" / MIMIC_ZIP_NAME   # canonical default (for the loud error message)


def cache_dir() -> Path:
    """Where built .npz caches go (out of the repo tree). Override with $FED_FAITHFUL_CACHE."""
    d = Path(os.environ.get("FED_FAITHFUL_CACHE", data_root() / "fed-faithful-ecg-cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_path(silo: str, fs: int = FS_DEFAULT) -> Path:
    """Canonical cache filename for a silo at a sampling rate, e.g. ptbxl_af_vs_sr_500hz.npz."""
    return cache_dir() / f"{silo}_{TASK}_{fs}hz.npz"
