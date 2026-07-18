"""Test the two recording-quality caveats head-on (Axel, 2026-07-08):
  (a) V1_lf tracks baseline wander (rho +0.86) and was not residualized;
  (b) recording quality ALONE predicts mortality (0.634) - a real confound.

Decisive test: compute the FULL 12-lead quality battery (flatline / saturation / >40 Hz muscle noise /
baseline wander per lead = 48 proxies), residualize EVERY named feature AND every FM-embedding dim on it
(y-independent -> no label leakage), and re-run the honest kurtosis-free train-only selection + certificate
on the quality-residualized features. Compare named-residual vs FM-residual (both now capture only the
quality-INDEPENDENT part of mortality). If a small named model still matches the FM after this, the
certificate is provably over quality-independent physiology -> airtight; and V1_lf's baseline-wander
component is gone by construction.

Reads raw waveforms (CPU, ~1 h; caches the quality battery). Run ALONE.
Run:  sbatch --time=02:30:00 code/hpc/run_cpu.slurm substrate/quality_residualize.py
"""
from __future__ import annotations
import io, os, sys, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from gate import build_table                                             # noqa: E402
from develop import cert_full                                           # noqa: E402
from core.config import MIMIC_INNER, mimic_zip, CANONICAL_LEADS          # noqa: E402
from core.wfdb_io import read_mimic_from_zip                             # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
CACHE = os.path.expanduser("~/data/ecg-readable-substrate/emb/battery_random_14000.npz")
M = 14000
NAMES = ["rr", "p_on", "p_end", "qrs_on", "qrs_end", "t_end", "p_ax", "qrs_ax", "t_ax"] + \
        [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
K, OUTER = 7, 6


def quality_all(sig):
    out = []
    for li in range(12):
        x = sig[:, li].astype(np.float64)
        dx = np.abs(np.diff(x)); rng = np.max(np.abs(x)) + 1e-9
        f, P = welch(x, fs=500, nperseg=512)
        out += [float(np.mean(dx < 1e-4)), float(np.mean(np.abs(x) > 0.99 * rng)),
                float(np.log(P[f > 40].sum() + 1e-12)), float(np.log(P[f < 0.5].sum() + 1e-12))]
    return out


def resid(F, Q):
    """Residualize each column of F on Q (y-independent, global -> no label leakage)."""
    Qs = StandardScaler().fit_transform(Q)
    return F - LinearRegression().fit(Qs, F).predict(Qs)


def cv_auc(F, y):
    sc = StandardScaler().fit(F)
    return roc_auc_score(y, cross_val_predict(LogisticRegression(max_iter=1500), sc.transform(F), y, cv=3, method="predict_proba")[:, 1])


def hold(F, y, s):
    rs = np.random.default_rng(s); p = rs.permutation(len(y)); nte = len(y) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr])
    return roc_auc_score(y[te], LogisticRegression(max_iter=1500).fit(sc.transform(F[tr]), y[tr]).predict_proba(sc.transform(F[te]))[:, 1])


def fwd(Rtr, ytr, cols, k):
    ch, rem = [], list(cols)
    while len(ch) < k:
        bj, ba = None, -1
        for j in rem:
            a = cv_auc(Rtr[:, ch + [j]], ytr)
            if a > ba:
                ba, bj = a, j
        ch.append(bj); rem.remove(bj)
    return ch


def main():
    df, X = build_table()
    y = df["y"].to_numpy().astype(np.float32)
    npz = np.load(EMB, allow_pickle=False)
    iv = npz["intervals"][df["row"].to_numpy()].astype(np.float64)
    iv = np.where(np.isnan(iv), np.nanmedian(iv, 0), iv)
    z = np.load(CACHE); B, ok = z["B"].astype(np.float64), z["ok"]
    med = np.where(np.isfinite(np.nanmedian(np.where(np.isfinite(B), B, np.nan), 0)),
                   np.nanmedian(np.where(np.isfinite(B), B, np.nan), 0), 0.0)
    bad = ~np.isfinite(B); B[bad] = np.take(med, np.where(bad)[1])

    zf = zipfile.ZipFile(mimic_zip())
    rl = pd.read_csv(io.BytesIO(zf.read(f"{MIMIC_INNER}/record_list.csv")), usecols=["study_id", "path"])
    df = df.merge(rl, on="study_id", how="left"); paths = df["path"].to_numpy()
    qcache = Path(EMB).parent / f"quality_all12_{M}.npz"
    if qcache.exists():
        zq = np.load(qcache); Q, qok = zq["Q"], zq["ok"]
        print(f"loaded {qcache.name}")
    else:
        Q, qok = [], []
        for c, i in enumerate(ok):
            try:
                Q.append(quality_all(read_mimic_from_zip(zf, paths[i], 500))); qok.append(i)
            except Exception:
                Q.append([np.nan] * 48); qok.append(i)
            if c % 1000 == 0:
                print(f"  quality {c}/{len(ok)}", flush=True)
        Q, qok = np.array(Q, np.float64), np.array(qok)
        np.savez(qcache, Q=Q, ok=qok)
    Qm = np.where(np.isfinite(np.nanmedian(np.where(np.isfinite(Q), Q, np.nan), 0)),
                  np.nanmedian(np.where(np.isfinite(Q), Q, np.nan), 0), 0.0)
    qb = ~np.isfinite(Q); Q[qb] = np.take(Qm, np.where(qb)[1])
    assert np.array_equal(qok, ok)

    R = np.hstack([iv[ok], B]); yk = y[ok]; Xk = X[ok]
    Rr = resid(R, Q); Xr = resid(Xk, Q)                                   # quality-residualized features + FM
    clean = [j for j in range(R.shape[1]) if not NAMES[j].endswith("_kurt")]
    print(f"\nrandom 14k: {len(ok)} ECGs, mortality {yk.mean():.3f}; residualized on {Q.shape[1]}-dim quality battery\n")

    print("=== baselines (5 seeds) ===")
    for nm, F in [("quality-only", Q), ("FM raw", Xk), ("FM | quality (resid)", Xr),
                  ("full-battery raw", R), ("full-battery | quality (resid)", Rr)]:
        a = [hold(F, yk, s) for s in range(5)]
        print(f"  {nm:32s} {np.mean(a):.3f} +/- {np.std(a):.3f}")
    fm_r = np.mean([hold(Xr, yk, s) for s in range(5)])

    print(f"\n=== kurtosis-free small model on QUALITY-RESIDUALIZED features (train-only select, {OUTER} seeds) ===")
    small, picks = [], Counter()
    for s in range(OUTER):
        rs = np.random.default_rng(s); p = rs.permutation(len(yk)); nte = len(yk) // 5
        te, tr = p[:nte], p[nte:]
        feats = fwd(Rr[tr], yk[tr], clean, K)
        for j in feats:
            picks[j] += 1
        sc = StandardScaler().fit(Rr[np.ix_(tr, feats)])
        small.append(roc_auc_score(yk[te], LogisticRegression(max_iter=1500).fit(sc.transform(Rr[np.ix_(tr, feats)]), yk[tr]).predict_proba(sc.transform(Rr[np.ix_(te, feats)]))[:, 1]))
    small = np.array(small)
    print(f"  kurtfree-resid {small.mean():.3f} +/- {small.std():.3f}  vs FM-resid {fm_r:.3f}  (gap {small.mean()-fm_r:+.3f})")
    print("  stability (picked / %d): " % OUTER + ", ".join(f"{NAMES[j]}:{c}" for j, c in picks.most_common()))
    print(f"  V1_lf selected in {picks.get(NAMES.index('V1_lf'), 0)}/{OUTER} (was in the raw consensus)")

    consensus = [j for j, _ in picks.most_common(K)]
    F = Rr[:, consensus]
    rng = np.random.default_rng(0); p = rng.permutation(len(yk)); nte = len(yk) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr])
    clf = LogisticRegression(max_iter=1500).fit(sc.transform(F[tr]), yk[tr])
    sizes, covs, frac = cert_full(sc.transform(F[te]), sc.transform(F[tr]), clf.coef_.squeeze(0), float(clf.intercept_[0]), n_anchor=len(consensus))
    print(f"\n=== certificate on the QUALITY-INDEPENDENT readable model ===")
    print(f"  features: {', '.join(NAMES[j] for j in consensus)}")
    print(f"  certificate size {sizes.mean():.2f}/{len(consensus)} (median {np.median(sizes):.0f}); coverage {covs.mean():.3f}; named 1.000")
    ok_par = small.mean() >= fm_r - 0.015
    print(f"\nVERDICT: after full quality-residualization, the small named model {'MATCHES the FM on quality-independent mortality -> certificate is over quality-independent physiology (AIRTIGHT; V1_lf confound removed)' if ok_par else 'falls short -> the parity leaned on recording-quality; disclose honestly'}")


if __name__ == "__main__":
    main()
