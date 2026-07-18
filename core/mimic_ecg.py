"""Build the MIMIC-IV-ECG silo cache (AF vs SR) from the RAW matched-subset zip (no extraction).

Silo 2: MIMIC-IV-ECG (Beth Israel Deaconess, Boston). A genuinely different institution and
population from PTB-XL, so the two caches are REAL cross-institution silos, not one dataset sliced.
"""
from __future__ import annotations
import io, sys, zipfile
import numpy as np
import pandas as pd
from . import config as C
from .labels import mimic_label
from .wfdb_io import read_mimic_from_zip, _parse_hea

_REPORT_COLS = [f"report_{i}" for i in range(18)]


def _require_zip() -> zipfile.ZipFile:
    z = C.mimic_zip()
    if not z.exists():
        sys.exit(
            "\nPREREQUISITE MISSING: MIMIC-IV-ECG zip not found at " + str(z) + "\n"
            "MIMIC-IV-ECG is CREDENTIALED (PhysioNet DUA + ~/.netrc). Obtain it with:\n"
            "  wget -c --user <physionet-user> --ask-password \\\n"
            "    https://physionet.org/static/published-projects/mimic-iv-ecg/"
            + C.MIMIC_ZIP_NAME + "\n"
            "  # verify: unzip -t " + C.MIMIC_ZIP_NAME + "\n"
            "(or set $MIMIC_ECG_ZIP to the downloaded zip). Do NOT extract; the loader reads it in place.\n")
    return zipfile.ZipFile(z)


def _read_csv_from_zip(zf, name, **kw):
    kw.setdefault("low_memory", False)
    return pd.read_csv(io.BytesIO(zf.read(f"{C.MIMIC_INNER}/{name}")), **kw)


def _verify_reader(zf, base_path, fs):
    """Correctness self-check: compare the direct-from-zip read against wfdb on one record."""
    import tempfile, os, wfdb
    from .wfdb_io import _reorder
    with tempfile.TemporaryDirectory() as td:
        for ext in (".hea", ".dat"):
            data = zf.read(f"{C.MIMIC_INNER}/{base_path}{ext}")
            open(os.path.join(td, base_path.split("/")[-1] + ext), "wb").write(data)
        rec = wfdb.rdrecord(os.path.join(td, base_path.split("/")[-1]))
        ref = _reorder(np.asarray(rec.p_signal, np.float32), list(rec.sig_name))
    mine = read_mimic_from_zip(zf, base_path, fs)
    ok = np.allclose(mine, ref, atol=1e-4)
    print(f"  [mimic] reader self-check vs wfdb on {base_path.split('/')[-1]}: "
          f"{'MATCH' if ok else 'MISMATCH'} (max abs diff {np.abs(mine - ref).max():.2e})")
    return ok


def build_cache(fs: int = C.FS_DEFAULT, max_per_class: "int | None" = None,
                neg_ratio: float = 1.0, smoke: bool = False, verbose: bool = True) -> dict:
    zf = _require_zip()
    if verbose:
        print("  [mimic] reading machine_measurements.csv + record_list.csv from zip ...")
    mm = _read_csv_from_zip(zf, "machine_measurements.csv",
                            usecols=["subject_id", "study_id"] + _REPORT_COLS)
    mm["y"] = mm[_REPORT_COLS].values.tolist()
    mm["y"] = mm["y"].map(mimic_label)
    mm = mm[mm["y"].isin([0, 1])][["subject_id", "study_id", "y"]]
    rl = _read_csv_from_zip(zf, "record_list.csv", usecols=["subject_id", "study_id", "path"])
    df = mm.merge(rl, on=["subject_id", "study_id"], how="inner")

    rng = np.random.default_rng(C.COHORT_SEED)
    cap = 40 if smoke else max_per_class
    pos = df[df.y == 1]
    neg = df[df.y == 0]
    if cap is not None:
        pos = pos.sample(min(len(pos), cap), random_state=C.COHORT_SEED)
    n_neg = min(len(neg), int(round(len(pos) * neg_ratio)))
    neg = neg.sample(n_neg, random_state=C.COHORT_SEED)
    cohort = pd.concat([pos, neg]).sample(frac=1.0, random_state=C.COHORT_SEED).reset_index(drop=True)

    if smoke and len(cohort):
        _verify_reader(zf, cohort.iloc[0]["path"], fs)

    n_samp = fs * C.SECONDS                                     # preallocate to halve peak memory
    X = np.empty((len(cohort), n_samp, C.N_LEADS), np.float32)
    y, patient, study, dropped, count = [], [], [], 0, 0
    for i, row in enumerate(cohort.itertuples(index=False)):
        try:
            sig = read_mimic_from_zip(zf, row.path, fs)
            if sig.shape != (n_samp, C.N_LEADS):
                raise ValueError(f"unexpected shape {sig.shape}")
        except Exception as e:
            dropped += 1
            if verbose and dropped <= 3:
                print(f"  [mimic] skip {row.path}: {e}", file=sys.stderr)
            continue
        X[count] = sig; count += 1
        y.append(int(row.y)); patient.append(int(row.subject_id)); study.append(int(row.study_id))
        if verbose and (i + 1) % 500 == 0:
            print(f"  [mimic] {i + 1}/{len(cohort)}")
    X = X[:count]
    out = C.cache_path("mimic", fs)
    np.savez_compressed(out, X=X, y=np.array(y, np.int8),
                        patient=np.array(patient, np.int64), record_id=np.array(study, np.int64),
                        leads=np.array(C.CANONICAL_LEADS), fs=fs, partial=False)
    summary = dict(silo="mimic", path=str(out), n=len(y), n_pos=int(sum(y)),
                   n_neg=int(len(y) - sum(y)), dropped=dropped, shape=tuple(X.shape), partial=False)
    if verbose:
        print(f"  [mimic] wrote {out.name}: {summary}")
    return summary
