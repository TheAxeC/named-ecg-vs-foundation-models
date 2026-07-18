"""Scope the CODE-15 HDF5 format before writing the loader (the external-mortality arm depends on reading
these traces correctly). Prints dataset keys, shapes, dtypes, sampling clues, and value ranges for one
part file, plus how exam_id aligns to exams.csv. Read-only, tiny. Run:
  sbatch code/hpc/run_cpu.slurm embed/inspect_code15.py
"""
from __future__ import annotations
import os
import numpy as np
import h5py
import pandas as pd

ROOT = os.path.expanduser("~/data/code15")


def main():
    f = os.path.join(ROOT, "exams_part0.hdf5")
    print(f"=== {f} ===")
    with h5py.File(f, "r") as h:
        print("keys:", list(h.keys()))
        for k in h.keys():
            d = h[k]
            print(f"  {k}: shape {d.shape} dtype {d.dtype}")
        # peek the trace tensor: which axis is leads (12) vs time
        tk = "tracings" if "tracings" in h else [k for k in h.keys() if h[k].ndim == 3][0]
        t = h[tk]
        print(f"\ntrace key '{tk}' shape {t.shape}")
        sample = t[0]
        print(f"  one record shape {sample.shape}, min {np.nanmin(sample):.4f}, max {np.nanmax(sample):.4f}")
        # zero-padding pattern (CODE-15 pads short records) - count all-zero columns/rows
        if sample.ndim == 2:
            ax_time = int(np.argmax(sample.shape))          # longer axis = time
            ax_lead = 1 - ax_time
            leads = sample.shape[ax_lead]
            print(f"  inferred: {leads} leads on axis {ax_lead}, {sample.shape[ax_time]} samples on axis {ax_time}")
            nonzero_frac = np.mean(np.any(sample != 0, axis=ax_lead))
            print(f"  non-zero time fraction (padding check): {nonzero_frac:.3f}")
        idk = [k for k in h.keys() if h[k].ndim == 1]
        if idk:
            ids = h[idk[0]][:10]
            print(f"\nid key '{idk[0]}' first 10: {ids}")

    ex = pd.read_csv(os.path.join(ROOT, "exams.csv"))
    print(f"\nexams.csv: {len(ex)} rows; death {ex['death'].sum()} ({ex['death'].mean():.3f}); "
          f"timey range [{ex['timey'].min():.2f}, {ex['timey'].max():.2f}] median {ex['timey'].median():.2f}")
    print("trace_file distribution (records per part):")
    print(ex["trace_file"].value_counts().sort_index().to_string())
    # death-with-followup sanity: among deaths, timey should be time-to-death
    d = ex[ex["death"]]
    print(f"\namong {len(d)} deaths: timey median {d['timey'].median():.2f} yr; "
          f"deaths within 1 yr: {(d['timey'] <= 1).sum()}")


if __name__ == "__main__":
    main()
