"""Residual-localization de-risk for option (b): is the FM's un-nameable ~10-pt edge CONCENTRATED
(-> a nameable biomarker, flagship path) or DIFFUSE (-> a mirage)?

Decisive test: can an EXPANDED battery of interpretable waveform features (per-lead frequency-band
power + RMS + kurtosis, delineation-free) - features BEYOND the 9 standard intervals - close the gap
between the standard readout (~0.61) and the FM embedding (~0.72)? And which leads/bands carry it?

- If intervals+battery closes most of the gap AND a few interpretable features dominate -> the extra
  signal is characterizable and localized (flagship-live: we can name it).
- If the battery barely moves the gap -> the FM's edge is beyond hand-crafted interpretable features
  (diffuse / genuinely un-nameable -> (b) is a mirage; fall back to (a)/(c)).

Reads raw MIMIC waveforms from the zip for a subset; CPU only.
Run via SLURM:  sbatch code/hpc/run_cpu.slurm substrate/residual_localize.py
"""
from __future__ import annotations
import io, os, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from gate import build_table                                             # noqa: E402
from core.config import MIMIC_INNER, mimic_zip, CANONICAL_LEADS          # noqa: E402
from core.wfdb_io import read_mimic_from_zip                             # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
N, SEED = 7000, 0
BANDS = [(0.5, 5, "lf"), (5, 15, "mf"), (15, 40, "hf")]


def feat(sig):
    out, names = [], []
    for li, ln in enumerate(CANONICAL_LEADS):
        x = sig[:, li].astype(np.float64)
        f, P = welch(x, fs=500, nperseg=512)
        for lo, hi, bn in BANDS:
            out.append(np.log(P[(f >= lo) & (f < hi)].sum() + 1e-12)); names.append(f"{ln}_{bn}")
        out.append(np.log(np.sqrt((x ** 2).mean()) + 1e-9)); names.append(f"{ln}_rms")
        out.append(float(kurtosis(x))); names.append(f"{ln}_kurt")
    return np.array(out, np.float32), names


def auc(Ftr, ytr, Fte, yte):
    sc = StandardScaler().fit(Ftr)
    return roc_auc_score(yte, LogisticRegression(max_iter=3000).fit(sc.transform(Ftr), ytr).predict_proba(sc.transform(Fte))[:, 1])


def main():
    df, X = build_table()
    y = df["y"].to_numpy().astype(np.float32)
    npz = np.load(EMB, allow_pickle=False)
    iv = npz["intervals"][df["row"].to_numpy()].astype(np.float64)
    iv = np.where(np.isnan(iv), np.nanmedian(iv, 0), iv)
    zf = zipfile.ZipFile(mimic_zip())
    rl = pd.read_csv(io.BytesIO(zf.read(f"{MIMIC_INNER}/record_list.csv")), usecols=["study_id", "path"])
    df = df.merge(rl, on="study_id", how="left")
    paths = df["path"].to_numpy()

    cache = Path(EMB).parent / f"residual_battery_{N}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); B, ok, names = z["B"], z["ok"], list(z["names"])
        print(f"loaded cached battery {cache.name}")
    else:
        B, ok, names = [], [], None
        for i in range(min(N, len(df))):
            try:
                fe, names = feat(read_mimic_from_zip(zf, paths[i], 500))
                B.append(fe); ok.append(i)
            except Exception:
                pass
            if i % 1000 == 0:
                print(f"  waveform features {i}/{min(N, len(df))}", flush=True)
        B, ok = np.stack(B), np.array(ok)
        np.savez(cache, B=B, ok=ok, names=np.array(names))
    # sanitize: flat leads -> NaN kurtosis etc; impute non-finite with column median
    B = B.astype(np.float64)
    med = np.nanmedian(np.where(np.isfinite(B), B, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(B)
    B[bad] = np.take(med, np.where(bad)[1])
    Xfm, ivk, yk = X[ok], iv[ok], y[ok]
    print(f"battery: {B.shape[1]} features over {len(ok)} ECGs; mortality {yk.mean():.3f}")

    rng = np.random.default_rng(SEED); p = rng.permutation(len(ok)); nte = len(ok) // 5
    te, tr = p[:nte], p[nte:]
    a_iv = auc(ivk[tr], yk[tr], ivk[te], yk[te])
    a_b = auc(B[tr], yk[tr], B[te], yk[te])
    a_ib = auc(np.hstack([ivk, B])[tr], yk[tr], np.hstack([ivk, B])[te], yk[te])
    a_fm = auc(Xfm[tr], yk[tr], Xfm[te], yk[te])
    gap = a_fm - a_iv
    closed = (a_ib - a_iv) / gap if gap > 1e-6 else float("nan")
    print(f"\nintervals-only {a_iv:.3f} | battery-only {a_b:.3f} | intervals+battery {a_ib:.3f} | FM {a_fm:.3f}")
    print(f"FM-vs-intervals gap {gap:+.3f}; interpretable battery closes {closed*100:.0f}% of it")

    sc = StandardScaler().fit(B[tr])
    w = np.abs(LogisticRegression(max_iter=3000).fit(sc.transform(B[tr]), yk[tr]).coef_.squeeze(0))
    top = np.argsort(-w)[:12]
    print("\nlocalization - top interpretable features carrying the residual signal:")
    for j in top:
        print(f"  {names[j]:10s} |w| {w[j]:.3f}")
    conc = w[top[:5]].sum() / w.sum()
    print(f"\ntop-5 features carry {conc*100:.0f}% of the battery's weight mass "
          f"({'CONCENTRATED -> flagship path live' if conc > 0.35 and closed > 0.4 else 'diffuse/weak -> (b) is a mirage'})")


if __name__ == "__main__":
    main()
