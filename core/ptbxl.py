"""Build the PTB-XL silo cache (AF vs SR) from the RAW PTB-XL download.

Silo 1: PTB-XL (Physikalisch-Technische Bundesanstalt, Germany). One real institution.
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from . import config as C
from .labels import ptbxl_label
from .wfdb_io import read_ptbxl


PTBXL_N_RECORDS = 21799          # full PTB-XL 1.0.3 record count

def _download_msg(d) -> str:
    return (
        "PTB-XL is OPEN access (no login). Obtain the FULL dataset with:\n"
        f"  mkdir -p {d} && cd {d}\n"
        "  wget -c https://physionet.org/static/published-projects/ptb-xl/"
        "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip\n"
        "  unzip -q ptb-xl-*.zip && mv ptb-xl-*/* . \n"
        "(or set $PTBXL_DIR to a complete copy). Needs ptbxl_database.csv + records500/.\n")


def _require_raw(fs: int, allow_partial: bool):
    d = C.ptbxl_dir()
    rec_dir = "records500" if fs >= 500 else "records100"
    if not (d / "ptbxl_database.csv").exists() or not (d / rec_dir).exists():
        sys.exit("\nPREREQUISITE MISSING: raw PTB-XL not found at " + str(d) + "\n" + _download_msg(d))
    n_have = sum(1 for _ in (d / rec_dir).glob("*/*.hea"))
    if n_have < PTBXL_N_RECORDS and not allow_partial:
        sys.exit(
            f"\nPARTIAL PTB-XL: {rec_dir} has {n_have}/{PTBXL_N_RECORDS} records at {d}.\n"
            "A partial download is NOT reproducible (a hand-built cohort over a stale fetch is exactly the "
            "trap that bit bttn-incident-af). Do ONE of:\n"
            "  1. Download the full dataset:\n     " + _download_msg(d).replace("\n", "\n     ") + "\n"
            "  2. For LOCAL PIPELINE VALIDATION ONLY, rerun with --allow-partial (the cache is stamped "
            "partial=True and must never back a reported number).\n")
    return d, rec_dir, n_have


def _available_stems(d, rec_dir):
    return {str(p.relative_to(d).with_suffix("")) for p in (d / rec_dir).glob("*/*.hea")}


def build_cache(fs: int = C.FS_DEFAULT, max_per_class: "int | None" = None,
                neg_ratio: float = 1.0, smoke: bool = False, allow_partial: bool = False,
                verbose: bool = True) -> dict:
    d, rec_dir, n_have = _require_raw(fs, allow_partial)
    partial = n_have < PTBXL_N_RECORDS
    fname_col = "filename_hr" if fs >= 500 else "filename_lr"
    df = pd.read_csv(d / "ptbxl_database.csv", low_memory=False)
    df["y"] = df["scp_codes"].map(ptbxl_label)
    df = df[df["y"].isin([0, 1])].copy()
    if partial:                                             # keep only rows whose waveform is on disk
        avail = _available_stems(d, rec_dir)
        df = df[df[fname_col].isin(avail)].copy()
        print(f"  [ptbxl] WARNING partial download: cohort restricted to {len(df)} on-disk records; "
              f"cache stamped partial=True (NOT reproducible).", file=sys.stderr)

    rng = np.random.default_rng(C.COHORT_SEED)
    cap = 40 if smoke else max_per_class
    pos = df[df.y == 1]
    neg = df[df.y == 0]
    if cap is not None:
        pos = pos.sample(min(len(pos), cap), random_state=C.COHORT_SEED)
    n_neg = min(len(neg), int(round(len(pos) * neg_ratio)))
    neg = neg.sample(n_neg, random_state=C.COHORT_SEED)
    cohort = pd.concat([pos, neg]).sample(frac=1.0, random_state=C.COHORT_SEED).reset_index(drop=True)

    n_samp = fs * C.SECONDS                                      # preallocate to halve peak memory
    X = np.empty((len(cohort), n_samp, C.N_LEADS), np.float32)
    y, patient, ecg_id, dropped, count = [], [], [], 0, 0
    for i, row in enumerate(cohort.itertuples(index=False)):
        fname = getattr(row, fname_col)
        try:
            sig = read_ptbxl(str(d / fname), fs)
            if sig.shape != (n_samp, C.N_LEADS):
                raise ValueError(f"unexpected shape {sig.shape}")
        except Exception as e:                                   # skip unreadable records, count them
            dropped += 1
            if verbose and dropped <= 3:
                print(f"  [ptbxl] skip {fname}: {e}", file=sys.stderr)
            continue
        X[count] = sig; count += 1
        y.append(int(row.y)); patient.append(int(row.patient_id)); ecg_id.append(int(row.ecg_id))
        if verbose and (i + 1) % 500 == 0:
            print(f"  [ptbxl] {i + 1}/{len(cohort)}")
    X = X[:count]
    out = C.cache_path("ptbxl", fs)
    np.savez_compressed(out, X=X, y=np.array(y, np.int8),
                        patient=np.array(patient, np.int64), record_id=np.array(ecg_id, np.int64),
                        leads=np.array(C.CANONICAL_LEADS), fs=fs, partial=partial)
    summary = dict(silo="ptbxl", path=str(out), n=len(y), n_pos=int(sum(y)),
                   n_neg=int(len(y) - sum(y)), dropped=dropped, shape=tuple(X.shape), partial=partial)
    if verbose:
        print(f"  [ptbxl] wrote {out.name}: {summary}")
    return summary
