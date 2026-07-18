"""CODE-15 loader for the external-mortality validation arm.

CODE-15 (Ribeiro et al.) ships 18 HDF5 part files, each with `tracings` (N, 4096, 12) float32 in mV at
400 Hz (~10.24 s, some records zero-padded) and `exam_id` (N,). Labels + follow-up are in exams.csv
(death boolean, timey = years to death/censoring, plus dx labels 1dAVb/RBBB/LBBB/SB/ST/AF).

This returns waveforms in the SAME representation as the MIMIC/PTB-XL loaders - (n_samples, 12) float32,
mV, CANONICAL_LEADS order, resampled to 500 Hz, cropped/padded to 10 s (5000 samples) - so the ECGFounder
extractor and the waveform battery run unchanged. Lead order is VERIFIED by Einthoven's law downstream
(embed/verify_code15.py); do not trust the assumed order without that check passing.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.signal import resample_poly

from .config import CANONICAL_LEADS

# CODE-15 documented native lead order (verified via Einthoven in verify_code15.py before use)
CODE15_LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
NATIVE_FS = 400
TARGET_FS = 500
TARGET_LEN = TARGET_FS * 10                       # 5000 samples = 10 s, matches MIMIC


def code15_root() -> Path:
    return Path(os.path.expanduser("~/data/code15"))


def build_exam_index(root: Path | None = None, cache: bool = True) -> dict:
    """Map exam_id -> (part_filename, row) by scanning each part's exam_id dataset (cheap; no tracings)."""
    root = Path(root or code15_root())
    idx_cache = root / "exam_index.npz"
    if cache and idx_cache.exists():
        z = np.load(idx_cache, allow_pickle=True)
        return {int(e): (str(p), int(r)) for e, p, r in zip(z["exam"], z["part"], z["row"])}
    exam, part, row = [], [], []
    for f in sorted(root.glob("exams_part*.hdf5")):
        with h5py.File(f, "r") as h:
            ids = h["exam_id"][:]
        for r, e in enumerate(ids):
            if int(e) == 0:                        # pad / sentinel row
                continue
            exam.append(int(e)); part.append(f.name); row.append(r)
    if cache:
        np.savez(idx_cache, exam=np.array(exam), part=np.array(part), row=np.array(row))
    return {e: (p, r) for e, p, r in zip(exam, part, row)}


def _to_canonical(sig: np.ndarray) -> np.ndarray:
    """Reorder columns from CODE15_LEAD_ORDER to CANONICAL_LEADS."""
    pos = {l: i for i, l in enumerate(CODE15_LEAD_ORDER)}
    return sig[:, [pos[l] for l in CANONICAL_LEADS]]


def _crop_pad(sig: np.ndarray, n: int) -> np.ndarray:
    """Center-crop or symmetric zero-pad the time axis to exactly n samples."""
    t = sig.shape[0]
    if t == n:
        return sig
    if t > n:
        s = (t - n) // 2
        return sig[s:s + n]
    pad = n - t
    return np.pad(sig, ((pad // 2, pad - pad // 2), (0, 0)))


def trace_from_raw(raw: np.ndarray, fs_out: int = TARGET_FS) -> np.ndarray:
    """Transform one raw (4096, 12) native-order 400 Hz trace to (n, 12) canonical, resampled, 10 s.
    Factored out so a batched extractor can read rows from an already-open HDF5 file (no per-record reopen).
    """
    sig = _to_canonical(np.asarray(raw, dtype=np.float32))
    if fs_out != NATIVE_FS:
        g = np.gcd(fs_out, NATIVE_FS)
        sig = resample_poly(sig, fs_out // g, NATIVE_FS // g, axis=0).astype(np.float32)
    return _crop_pad(sig, TARGET_LEN * fs_out // TARGET_FS)


def read_code15_trace(exam_id: int, index: dict, root: Path | None = None,
                      fs_out: int = TARGET_FS) -> np.ndarray:
    """One ECG as (TARGET_LEN, 12) float32, mV, CANONICAL order, 500 Hz, 10 s."""
    root = Path(root or code15_root())
    part, r = index[int(exam_id)]
    with h5py.File(root / part, "r") as h:
        raw = np.asarray(h["tracings"][r], dtype=np.float32)     # (4096, 12) native order, 400 Hz
    return trace_from_raw(raw, fs_out)


def build_code15_labels(root: Path | None = None, horizon: float = 1.0) -> pd.DataFrame:
    """1-year (horizon) all-cause mortality cohort, analogous to the MIMIC outcome.

    y = 1 if death within `horizon` years; y = 0 if known alive past `horizon` (timey >= horizon);
    EXCLUDE unlabeled death (no linkage) and survivors censored before `horizon` (unknown status).
    Keeps dx labels for the diagnostic-generality arm.
    """
    root = Path(root or code15_root())
    ex = pd.read_csv(root / "exams.csv")
    ex = ex[ex["death"].notna()].copy()
    ex["death"] = ex["death"].astype(bool)
    died_by = ex["death"] & (ex["timey"] <= horizon)
    alive_past = ex["timey"] >= horizon
    keep = died_by | alive_past                              # drop early-censored survivors
    ex = ex[keep].copy()
    ex["y"] = died_by[keep].astype(np.int8)
    dx = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
    return ex[["exam_id", "age", "is_male", "y", "timey", "trace_file", *dx]].reset_index(drop=True)
