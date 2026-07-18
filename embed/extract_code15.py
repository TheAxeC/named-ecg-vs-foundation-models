"""CODE-15 external-cohort extraction: ECGFounder embeddings + the interpretable waveform battery, in one
pass (each trace read once), for the external-mortality + diagnostic-generality arms.

Selection (deterministic, seed-fixed): ALL 1-yr mortality positives + ALL dx positives (AF/RBBB/LBBB/
SB/ST/1dAVb) + a random block of the remainder, to a target N. Enriches positives so the external AUROC
and certificate coverage are tightly estimated; AUROC is prevalence-invariant, and the manifest keeps y +
timey + dx + demographics so any prevalence can be reconstructed. Reads per part file (rows grouped) to
avoid 60k HDF5 reopens.

ECGFounder contract mirrored from embed/extract.py: 12 x 5000 @ 500 Hz, global z-score, Net1D features.

Outputs $ECG_EMB_DIR/code15_ecgfounder_500hz.npz: emb (N,1024), battery (N,60), battery_names,
exam_id, y, timey, age, is_male, dx (N,6), dx_names.
Run (cluster GPU): sbatch code/hpc/run_gpu ... OR python -u -m embed.extract_code15 --device cuda --target 65000 --offline
"""
from __future__ import annotations
import argparse, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import h5py
import torch

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "substrate"))
from core import config as C                                              # noqa: E402
from core.code15_io import build_exam_index, build_code15_labels, trace_from_raw, code15_root  # noqa: E402
from embed.extract import load_ecgfounder, _prep, emb_dir                 # noqa: E402
from residual_localize import feat                                        # noqa: E402
DX = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]


def select(target: int, seed: int = 0):
    lab = build_code15_labels(horizon=1.0)
    pos = lab["y"].to_numpy() == 1
    dxpos = lab[DX].to_numpy().any(axis=1)
    must = pos | dxpos
    rng = np.random.default_rng(seed)
    rest = np.where(~must)[0]
    n_fill = max(0, target - int(must.sum()))
    fill = rng.choice(rest, min(n_fill, len(rest)), replace=False)
    sel = np.sort(np.concatenate([np.where(must)[0], fill]))
    return lab.iloc[sel].reset_index(drop=True)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--target", type=int, default=65000)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke cap")
    a = ap.parse_args()
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(os.cpu_count() or 4)
    root = code15_root()
    index = build_exam_index()
    lab = select(a.target)
    if a.limit:
        lab = lab.head(a.limit)
    print(f"device={dev}  selected {len(lab)} exams (y=1: {int(lab['y'].sum())}, prevalence {lab['y'].mean():.4f})", flush=True)

    # group selected rows by part file
    by_part = defaultdict(list)
    exam_ids = lab["exam_id"].to_numpy()
    for i, e in enumerate(exam_ids):
        part, r = index[int(e)]
        by_part[part].append((r, i))                                     # (row in file, index in lab)

    model = load_ecgfounder(offline=a.offline).to(dev).eval()
    N = len(lab)
    emb = np.zeros((N, 1024), np.float32)
    bat = np.full((N, 60), np.nan, np.float32)
    bnames = None
    buf, bidx, done, t0 = [], [], 0, time.time()

    def flush():
        nonlocal buf, bidx
        if not buf:
            return
        xb = torch.tensor(np.stack(buf)).to(dev)
        _, fe = model(xb)
        emb[bidx] = fe.cpu().numpy()
        buf, bidx = [], []

    for part in sorted(by_part):
        rows = sorted(by_part[part])                                     # sorted by row for sequential HDF5 read
        with h5py.File(root / part, "r") as h:
            tr = h["tracings"]
            for r, i in rows:
                sig = trace_from_raw(tr[r])                              # (5000,12) canonical 500 Hz
                fv, bnames = feat(sig)
                bat[i] = fv
                buf.append(_prep(sig)); bidx.append(i)
                if len(buf) >= a.batch:
                    flush(); done += a.batch
                    if (done // a.batch) % 20 == 0:
                        print(f"  {done}/{N}  ({done/max(1e-9,time.time()-t0):.1f} rec/s)", flush=True)
        flush()
    flush()
    print(f"  done {N} in {time.time()-t0:.0f}s", flush=True)

    med = np.where(np.isfinite(np.nanmedian(np.where(np.isfinite(bat), bat, np.nan), 0)),
                   np.nanmedian(np.where(np.isfinite(bat), bat, np.nan), 0), 0.0)
    bad = ~np.isfinite(bat); bat[bad] = np.take(med, np.where(bad)[1])
    out = emb_dir() / "code15_ecgfounder_500hz.npz"
    np.savez_compressed(out, emb=emb, battery=bat, battery_names=np.array(bnames),
                        exam_id=exam_ids.astype(np.int64), y=lab["y"].to_numpy().astype(np.int8),
                        timey=lab["timey"].to_numpy().astype(np.float32),
                        age=lab["age"].to_numpy().astype(np.float32),
                        is_male=lab["is_male"].to_numpy().astype(bool),
                        dx=lab[DX].to_numpy().astype(np.int8), dx_names=np.array(DX))
    print(f"WROTE {out}  emb{emb.shape} battery{bat.shape}", flush=True)


if __name__ == "__main__":
    main()
