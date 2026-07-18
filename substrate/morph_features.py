"""NAME-THE-EDGE push 2: beat-aligned MEDIAN-BEAT MORPHOLOGY features - the QRS/T waveform SHAPE a waveform
model (ECG-FM) sees directly, which the spectral/HRV/amplitude rich bank (rich_features.py) deliberately
lacked. For each record: detect R-peaks (lead II), align every beat in a [-0.2 s, +0.4 s] window, take the
per-lead MEDIAN beat, and use the downsampled median-beat curve itself as named features ("signal amplitude
at cardiac-cycle phase t in lead L" - fully interpretable morphology). Plus a few named descriptors
(per-lead QT proxy, QRS width, ST level, T amplitude/symmetry). If ECG-FM's residual edge is in beat
morphology, these close it; if not, hand-crafted features cannot.

Output morph_<ds>.npz: F (n, D) float32, names (D,), id (n,). Aligned to the raw cache order.
CPU (reads raw_<ds>.npz). Run: sbatch --time=03:00:00 code/hpc/run_cpu.slurm substrate/morph_features.py --dataset both
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))


def emb_dir():                                                         # torch-free
    return Path(os.path.expanduser(os.environ.get("ECG_EMB_DIR", "~/data/ecg-readable-substrate/emb")))


FS = 500
PRE, POST = int(0.20 * FS), int(0.40 * FS)                            # beat window [-0.2 s, +0.4 s] = 300 samples
DS = 6                                                                 # downsample the median beat by 6 -> 50 samples/lead
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
IDNAME = {"mimic": "study_id", "code15": "exam_id"}
_bp = butter(3, [0.5, 40], btype="band", fs=FS)
_qrs = butter(3, [5, 18], btype="band", fs=FS)
_NSAMP = (PRE + POST) // DS                                            # 50 morphology samples per lead


def _feat_names():
    n = []
    for L in LEADS:
        n += [f"{L}_beat_t{t}" for t in range(_NSAMP)]                 # median-beat amplitude at phase t
    for L in LEADS:
        n += [f"{L}_qrs_width", f"{L}_st_level", f"{L}_t_amp", f"{L}_t_sym", f"{L}_qt"]
    return np.array(n)


def _rpeaks(lead2):
    q = filtfilt(_qrs[0], _qrs[1], lead2) ** 2
    pk, _ = find_peaks(q, distance=int(0.4 * FS), height=np.mean(q) + np.std(q))
    return pk


def morph(sig):
    x = sig[:, :12].astype(np.float64)
    T = x.shape[0]
    try:
        xb = filtfilt(_bp[0], _bp[1], x, axis=0)
        pk = _rpeaks(xb[:, 1])
        pk = pk[(pk >= PRE) & (pk < T - POST)]
    except Exception:
        pk = np.array([], int); xb = x
    med = np.zeros((PRE + POST, 12))
    if len(pk) >= 1:
        beats = np.stack([xb[r - PRE:r + POST] for r in pk], 0)       # (nbeat, 300, 12)
        med = np.median(beats, 0)                                     # (300, 12) median beat per lead
    curve = med[::DS][:_NSAMP]                                        # (50, 12) downsampled morphology
    feats = [curve[:, j] for j in range(12)]                          # per-lead morphology curve
    desc = []
    r0 = PRE // DS                                                    # R-peak index in the downsampled curve
    for j in range(12):
        c = curve[:, j]
        # QRS width: samples around R exceeding 20% of |R| amplitude
        ramp = abs(c[r0]) + 1e-6
        width = float((np.abs(c) > 0.2 * ramp).sum()) / _NSAMP
        st = float(c[min(r0 + int(0.08 * FS / DS), _NSAMP - 1)])      # ST level ~80 ms after R
        twin = c[min(r0 + int(0.15 * FS / DS), _NSAMP - 1):]          # T-wave region
        tamp = float(twin[np.argmax(np.abs(twin))]) if len(twin) else 0.0
        tsym = float(np.mean(twin[:len(twin) // 2]) - np.mean(twin[len(twin) // 2:])) if len(twin) > 1 else 0.0
        qt = float(len(twin)) / _NSAMP                                # crude QT proxy (R-to-T-end fraction)
        desc += [width, st, tamp, tsym, qt]
    return np.concatenate([np.concatenate(feats), np.array(desc)]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mimic", "code15", "both"], default="both")
    a = ap.parse_args()
    names = _feat_names()
    for ds in (["mimic", "code15"] if a.dataset == "both" else [a.dataset]):
        z = np.load(emb_dir() / f"raw_{ds}.npz")
        traces, ids = z["traces"], z["ids"]
        n = len(traces); F = np.zeros((n, len(names)), np.float32); t0 = time.time()
        for k in range(n):
            F[k] = morph(traces[k].astype(np.float32))
            if k % 5000 == 0:
                print(f"  {ds}: {k}/{n} ({k/max(1e-9,time.time()-t0):.0f} rec/s)", flush=True)
        assert F.shape[1] == len(names)
        out = emb_dir() / f"morph_{ds}.npz"
        np.savez_compressed(out, F=F, names=names, **{IDNAME[ds]: ids.astype(np.int64)})
        print(f"WROTE {out}  F{F.shape}  ({len(names)} named morph features, {np.isfinite(F).mean():.3f} finite)", flush=True)


if __name__ == "__main__":
    main()
