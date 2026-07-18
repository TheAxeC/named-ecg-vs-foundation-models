"""Verify the CODE-15 loader before committing to the expensive FM extraction:
  (1) LEAD ORDER via Einthoven's law - II = I + III and aVR = -(I+II)/2 must hold on real records;
      a wrong order would silently corrupt per-lead features (aVR_hf etc.) and the whole external arm.
  (2) 1-year mortality label distribution (n, prevalence) - is the cohort usable.
  (3) battery smoke - the waveform feature extractor runs on CODE-15 traces and returns finite values.

Read-only, small (a few records). Run:  sbatch code/hpc/run_cpu.slurm embed/verify_code15.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "substrate"))
from core.code15_io import build_exam_index, read_code15_trace, build_code15_labels, TARGET_LEN
from core.config import CANONICAL_LEADS
from residual_localize import feat


def einthoven_check(sig):
    """sig: (n, 12) canonical. Returns correlations that should be ~1 if lead order is right."""
    c = {l: i for i, l in enumerate(CANONICAL_LEADS)}
    I, II, III, aVR = sig[:, c["I"]], sig[:, c["II"]], sig[:, c["III"]], sig[:, c["aVR"]]
    def r(a, b):
        a, b = a - a.mean(), b - b.mean()
        d = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9
        return float((a * b).sum() / d)
    return r(II, I + III), r(aVR, -(I + II) / 2)


def main():
    print("building exam index (scan exam_id datasets)...", flush=True)
    index = build_exam_index()
    print(f"  indexed {len(index)} exams\n")

    lab = build_code15_labels(horizon=1.0)
    print("=== (2) 1-year mortality cohort ===")
    print(f"  labeled+uncensored n = {len(lab)}; deaths within 1 yr = {int(lab['y'].sum())} "
          f"(prevalence {lab['y'].mean():.4f})")
    for dxn in ["AF", "RBBB", "LBBB", "SB", "ST", "1dAVb"]:
        print(f"    dx {dxn:6s} positives {int(lab[dxn].sum())}")

    print("\n=== (1) lead-order check (Einthoven; corr should be ~1.0) ===")
    ids = lab["exam_id"].to_numpy()[:8]
    r_ein, r_avr = [], []
    for e in ids:
        sig = read_code15_trace(e, index)
        a, b = einthoven_check(sig)
        r_ein.append(a); r_avr.append(b)
    print(f"  II vs I+III      mean corr {np.mean(r_ein):+.3f}  (per-record {[f'{x:+.2f}' for x in r_ein]})")
    print(f"  aVR vs -(I+II)/2 mean corr {np.mean(r_avr):+.3f}")
    ok_leads = np.mean(r_ein) > 0.95 and np.mean(r_avr) > 0.95
    print(f"  LEAD ORDER {'VERIFIED' if ok_leads else 'WRONG -> fix CODE15_LEAD_ORDER before extraction'}")

    print("\n=== (3) battery smoke on CODE-15 traces ===")
    sig = read_code15_trace(ids[0], index)
    print(f"  trace shape {sig.shape} (expect ({TARGET_LEN}, 12)); range [{sig.min():.2f}, {sig.max():.2f}] mV")
    fe, names = feat(sig)
    print(f"  battery: {len(fe)} features, finite fraction {np.mean(np.isfinite(fe)):.3f}")
    print(f"\nVERDICT: CODE-15 loader {'READY for FM extraction + battery' if ok_leads and np.mean(np.isfinite(fe)) > 0.9 else 'NOT ready - fix flagged issue'}")


if __name__ == "__main__":
    main()
