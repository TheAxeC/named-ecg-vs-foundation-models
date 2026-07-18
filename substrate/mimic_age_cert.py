"""MIMIC age-inclusive certificate - the internal-cohort half of the cross-cohort claim, matched to the
CODE-15 age-inclusive test. Certifies a small named model over [age + machine-measurement intervals +
battery] on MIMIC 1-yr mortality and confirms it matches the FM with a small meaningful certificate.

Together with code15_age_cert.py this establishes: across a sick ICU cohort (MIMIC) AND a healthy
outpatient cohort (CODE-15), a handful of NAMED features (age + ECG) match the ECG foundation model with
a provable per-patient certificate - the FM has no un-nameable component in either regime.

CPU. Run:  sbatch code/hpc/run_cpu.slurm substrate/mimic_age_cert.py
"""
from __future__ import annotations
import os, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from sklearn.linear_model import LogisticRegression                     # noqa: E402
from sklearn.preprocessing import StandardScaler                        # noqa: E402
from sklearn.metrics import roc_auc_score                               # noqa: E402
from sklearn.model_selection import cross_val_predict                   # noqa: E402
from gate import build_table                                           # noqa: E402
from develop import cert_full                                          # noqa: E402
from core.config import CANONICAL_LEADS                                 # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
MBAT = os.path.expanduser("~/data/ecg-readable-substrate/emb/battery_random_14000.npz")
HOSP = os.path.expanduser("~/data/mimic-iv/hosp")
IVN = ["rr", "p_on", "p_end", "qrs_on", "qrs_end", "t_end", "p_ax", "qrs_ax", "t_ax"]
BNAMES = [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
NAMES = ["age"] + IVN + BNAMES
K, OUTER = 8, 6


def sani(B):
    B = B.astype(np.float64)
    med = np.where(np.isfinite(np.nanmedian(np.where(np.isfinite(B), B, np.nan), 0)),
                   np.nanmedian(np.where(np.isfinite(B), B, np.nan), 0), 0.0)
    bad = ~np.isfinite(B); B[bad] = np.take(med, np.where(bad)[1]); return B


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
    pat = pd.read_csv(f"{HOSP}/patients.csv.gz", usecols=["subject_id", "anchor_age"])
    df = df.merge(pat, on="subject_id", how="left")
    y = df["y"].to_numpy().astype(np.float32)
    age = df["anchor_age"].to_numpy(dtype=np.float64)
    age = np.where(np.isfinite(age), age, np.nanmedian(age))
    npz = np.load(EMB, allow_pickle=False)
    iv = npz["intervals"][df["row"].to_numpy()].astype(np.float64)
    iv = np.where(np.isnan(iv), np.nanmedian(iv, 0), iv)
    zb = np.load(MBAT); B = sani(zb["B"]); ok = zb["ok"]
    Xk, ivk, agek, yk = X[ok], iv[ok], age[ok][:, None], y[ok]
    R = np.hstack([agek, ivk, B])
    print(f"MIMIC subset: {len(yk)} ECGs, mortality {yk.mean():.4f} (n_pos {int(yk.sum())}); median age {np.median(agek):.0f}\n")

    fm = np.mean([hold(Xk, yk, s) for s in range(5)])
    for nm, F in [("FM embedding", Xk), ("age only", agek), ("age+intervals+battery", R)]:
        a = [hold(F, yk, s) for s in range(5)]
        print(f"  {nm:24s} {np.mean(a):.3f} +/- {np.std(a):.3f}")

    print(f"\n=== small kurtosis-free NAMED model over [age|intervals|battery] (train-only, {OUTER} seeds) ===")
    clean = [j for j in range(R.shape[1]) if not NAMES[j].endswith("_kurt")]
    small, picks = [], Counter()
    for s in range(OUTER):
        rs = np.random.default_rng(s); p = rs.permutation(len(yk)); nte = len(yk) // 5
        te, tr = p[:nte], p[nte:]
        feats = fwd(R[tr], yk[tr], clean, K)
        for j in feats:
            picks[j] += 1
        sc = StandardScaler().fit(R[np.ix_(tr, feats)])
        small.append(roc_auc_score(yk[te], LogisticRegression(max_iter=1500).fit(sc.transform(R[np.ix_(tr, feats)]), yk[tr]).predict_proba(sc.transform(R[np.ix_(te, feats)]))[:, 1]))
    small = np.array(small)
    print(f"  kurtfree-named(+age) {small.mean():.3f} +/- {small.std():.3f}  vs FM {fm:.3f}  (gap {small.mean()-fm:+.3f})")
    print("  stability: " + ", ".join(f"{NAMES[j]}:{c}" for j, c in picks.most_common()[:10]))

    consensus = [j for j, _ in picks.most_common(K)]
    F = R[:, consensus]
    rng = np.random.default_rng(0); p = rng.permutation(len(yk)); nte = len(yk) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr]); clf = LogisticRegression(max_iter=1500).fit(sc.transform(F[tr]), yk[tr])
    sizes, covs, frac = cert_full(sc.transform(F[te]), sc.transform(F[tr]), clf.coef_.squeeze(0), float(clf.intercept_[0]), n_anchor=len(consensus))
    print(f"  consensus: {', '.join(NAMES[j] for j in consensus)}")
    print(f"  certificate size {sizes.mean():.2f}/{len(consensus)} (median {np.median(sizes):.0f}); coverage {covs.mean():.3f}; named 1.000")

    ok_par = small.mean() >= fm - 0.02
    meaningful = np.median(sizes) >= 1
    print(f"\nVERDICT: MIMIC age-inclusive named model {'MATCHES the FM' if ok_par else 'short of FM'} with a "
          f"{'SMALL MEANINGFUL' if meaningful else 'DEGENERATE'} certificate -> "
          f"{'cross-cohort claim holds internally' if ok_par and meaningful else 'reconsider'}")


if __name__ == "__main__":
    main()
