"""Read 12-lead ECGs to a common representation: (n_samples, 12) float32 in mV, canonical lead order.

PTB-XL records live on disk (read via wfdb). MIMIC-IV-ECG records live inside the 34 GB zip and are
read DIRECTLY from the archive (no extraction) by parsing the WFDB format-16 header + .dat.
"""
from __future__ import annotations
import numpy as np
from .config import CANONICAL_LEADS, N_LEADS


def _reorder(sig: np.ndarray, sig_name: list[str]) -> np.ndarray:
    """Reorder columns to CANONICAL_LEADS. Order AND casing vary across records
    (PTB-XL writes 'AVR', MIMIC writes 'aVR'), so match case-insensitively."""
    idx = {name.upper(): i for i, name in enumerate(sig_name)}
    try:
        cols = [idx[lead.upper()] for lead in CANONICAL_LEADS]
    except KeyError as e:
        raise ValueError(f"missing lead {e} in record with leads {sig_name}")
    return sig[:, cols]


def _resample(sig: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return sig
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(fs_in, fs_out)
    return resample_poly(sig, fs_out // g, fs_in // g, axis=0)


# -- PTB-XL (on disk, via wfdb) -----------------------------------------------
def read_ptbxl(record_path: str, fs_out: int) -> np.ndarray:
    """record_path = absolute path to the WFDB record (no extension). Returns (n_samples, 12) mV."""
    import wfdb
    rec = wfdb.rdrecord(record_path)
    sig = _reorder(np.asarray(rec.p_signal, dtype=np.float32), list(rec.sig_name))
    return _resample(sig, int(rec.fs), fs_out).astype(np.float32)


# -- MIMIC-IV-ECG (from the zip, no extraction) -------------------------------
def _parse_hea(hea_text: str):
    """Parse a WFDB format-16 header. Returns (n_sig, fs, n_samp, [(gain, baseline, name), ...])."""
    lines = [ln for ln in hea_text.splitlines() if ln and not ln.startswith("#")]
    parts = lines[0].split()
    n_sig, fs, n_samp = int(parts[1]), int(float(parts[2])), int(parts[3])
    sigs = []
    for ln in lines[1:1 + n_sig]:
        p = ln.split()
        # p: <file> <fmt> <gain(baseline)/units> <adcres> <adczero> <initval> <checksum> <blocksize> <name>
        gainfield = p[2]
        gain = float(gainfield.split("(")[0].split("/")[0])
        baseline = 0
        if "(" in gainfield and ")" in gainfield:
            baseline = int(gainfield.split("(")[1].split(")")[0])
        name = p[-1]
        sigs.append((gain, baseline, name))
    return n_sig, fs, n_samp, sigs


def read_mimic_from_zip(zf, base_path: str, fs_out: int) -> np.ndarray:
    """base_path = 'files/pXXXX/pSUBJECT/sSTUDY/STUDY' inside the inner dir. Returns (n_samples, 12) mV."""
    from .config import MIMIC_INNER
    stem = f"{MIMIC_INNER}/{base_path}"
    n_sig, fs, n_samp, sigs = _parse_hea(zf.read(stem + ".hea").decode())
    raw = np.frombuffer(zf.read(stem + ".dat"), dtype="<i2").reshape(n_samp, n_sig)
    gains = np.array([g for g, _, _ in sigs], dtype=np.float32)
    baselines = np.array([b for _, b, _ in sigs], dtype=np.float32)
    phys = (raw.astype(np.float32) - baselines) / gains          # -> mV
    sig = _reorder(phys, [name for _, _, name in sigs])
    return _resample(sig, fs, fs_out).astype(np.float32)
