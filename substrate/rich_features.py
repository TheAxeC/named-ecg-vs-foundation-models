"""NAME-THE-EDGE step 1: build a RICH bank of interpretable, physiologically-named waveform features from
the raw traces, computed IDENTICALLY on both cohorts. The question: does a richer nameable feature set close
ECG-FM's clean +0.028 edge over the current named+age on CODE-15? If yes, the edge was nameable (you don't
need the black box); if no, it is genuinely un-nameable. Every feature here has a physiological name.

Bank (per 10 s, 12-lead, 500 Hz trace):
  - fine spectral band-powers (5 bands x 12 leads): the ECG frequency content by lead
  - spectral entropy + dominant frequency (12 + 12): spectral shape / flatness by lead
  - amplitude stats RMS / peak-to-peak / kurtosis / skew (4 x 12): waveform energy + shape by lead
  - HRV from lead-II R-peaks (mean RR, SDNN, RMSSD, pNN50, mean HR, RR range): rate variability
  - QRS-window amplitude + T-window amplitude (2 x 12): per-lead depolarization / repolarization size
  - frontal-plane QRS axis + lead I / aVF net deflection: the electrical axis

Output rich_<ds>.npz: F (n, D) float32, names (D,), id (n,). Aligned to the raw cache order.
CPU (reads raw_<ds>.npz). Run: sbatch code/hpc/run_cpu.slurm substrate/rich_features.py --dataset both
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np
from scipy.signal import welch, find_peaks, butter, filtfilt

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))


def emb_dir():                                                         # torch-free (embed.extract imports torch)
    return Path(os.path.expanduser(os.environ.get("ECG_EMB_DIR", "~/data/ecg-readable-substrate/emb")))


FS = 500
BANDS = [(0.5, 4), (4, 8), (8, 15), (15, 25), (25, 40)]               # P/T, QRS-low, QRS-mid, QRS-high, muscle
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
IDNAME = {"mimic": "study_id", "code15": "exam_id"}
_bp = butter(3, [0.5, 40], btype="band", fs=FS)


def _feat_names():
    n = []
    for L in LEADS:
        for lo, hi in BANDS:
            n.append(f"{L}_bp{lo}-{hi}")
    n += [f"{L}_spent" for L in LEADS] + [f"{L}_domf" for L in LEADS]
    for stat in ["rms", "ptp", "kurt", "skew"]:
        n += [f"{L}_{stat}" for L in LEADS]
    n += ["hrv_meanRR", "hrv_SDNN", "hrv_RMSSD", "hrv_pNN50", "hrv_meanHR", "hrv_RRrange"]
    n += [f"{L}_qrsamp" for L in LEADS] + [f"{L}_tamp" for L in LEADS]
    n += ["qrs_axis", "leadI_net", "aVF_net"]
    return np.array(n)


def _spec_entropy(p):
    p = p / (p.sum() + 1e-12)
    return float(-(p * np.log(p + 1e-12)).sum())


def rich(sig):
    x = sig[:, :12].astype(np.float64)                                # (T, 12)
    T = x.shape[0]
    out = []
    f, P = welch(x, fs=FS, nperseg=min(1024, T), axis=0)              # (F, 12)
    for j in range(12):
        for lo, hi in BANDS:
            out.append(P[(f >= lo) & (f < hi), j].sum())
    out += [_spec_entropy(P[:, j]) for j in range(12)]
    out += [float(f[np.argmax(P[:, j])]) for j in range(12)]
    mu = x.mean(0)
    out += list(np.sqrt((x ** 2).mean(0)))                            # RMS
    out += list(x.max(0) - x.min(0))                                  # ptp
    sd = x.std(0) + 1e-8
    out += list((((x - mu) / sd) ** 4).mean(0))                       # kurtosis
    out += list((((x - mu) / sd) ** 3).mean(0))                       # skew
    # HRV from lead II R-peaks
    try:
        ii = filtfilt(_bp[0], _bp[1], x[:, 1])
        pk, _ = find_peaks(ii, distance=int(0.4 * FS), height=np.std(ii))
        rr = np.diff(pk) / FS * 1000.0                                # ms
        rr = rr[(rr > 300) & (rr < 2000)]
    except Exception:
        rr = np.array([])
    if len(rr) >= 3:
        dr = np.diff(rr)
        out += [rr.mean(), rr.std(), np.sqrt((dr ** 2).mean()),
                float((np.abs(dr) > 50).mean()), 60000.0 / rr.mean(), rr.max() - rr.min()]
        rpk = pk
    else:
        out += [800.0, 0.0, 0.0, 0.0, 75.0, 0.0]
        rpk = np.array([int(0.5 * T)])
    # per-lead QRS-window (+-50 ms around mean R) + T-window (150-400 ms after R) amplitude
    w = int(0.05 * FS); ts, te = int(0.15 * FS), int(0.40 * FS)
    qa, ta = [], []
    for j in range(12):
        qv, tv = [], []
        for r in rpk:
            a, b = max(0, r - w), min(T, r + w)
            qv.append(x[a:b, j].max() - x[a:b, j].min())
            if r + te < T:
                tv.append(x[r + ts:r + te, j].max() - x[r + ts:r + te, j].min())
        qa.append(np.mean(qv) if qv else 0.0)
        ta.append(np.mean(tv) if tv else 0.0)
    out += qa + ta
    # frontal QRS axis from net deflection of I (0) and aVF (5)
    net_I = float(x[:, 0].sum()); net_aVF = float(x[:, 5].sum())
    out += [float(np.degrees(np.arctan2(net_aVF, net_I))), net_I, net_aVF]
    return np.array(out, dtype=np.float32)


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
            F[k] = rich(traces[k].astype(np.float32))
            if k % 5000 == 0:
                print(f"  {ds}: {k}/{n} ({k/max(1e-9,time.time()-t0):.0f} rec/s)", flush=True)
        assert F.shape[1] == len(names)
        out = emb_dir() / f"rich_{ds}.npz"
        np.savez_compressed(out, F=F, names=names, **{IDNAME[ds]: ids.astype(np.int64)})
        print(f"WROTE {out}  F{F.shape}  ({len(names)} named features, {np.isfinite(F).mean():.3f} finite)", flush=True)


if __name__ == "__main__":
    main()
