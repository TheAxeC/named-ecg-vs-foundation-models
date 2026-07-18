"""CODE-15 EXTERNAL validation - the make-or-break generalization test for the flagship ceiling.

Does the finding ("a small set of named waveform features matches an ECG foundation model, with a small
provable per-patient certificate") replicate on a genuinely external cohort (CODE-15: Brazilian outpatient,
1.25% natural mortality vs MIMIC 12.9%, different device/population)?

CODE-15 has no machine-measurement intervals, so the named model here is BATTERY-only (60 waveform
features). Two tests:
  INTERNAL  - on CODE-15: FM vs battery vs a small kurtosis-free battery subset (train-only selection) +
              certificate; also age / age+ECG for context (age is a strong outpatient mortality driver).
  TRANSFER  - train on MIMIC, test on CODE-15: does a MIMIC-trained battery model carry as well as the
              MIMIC-trained FM head (both ECGFounder-space / same feat()), i.e. is the named model no
              more brittle to distribution shift than the black box.

CPU (cached embeddings + battery). Run:  sbatch code/hpc/run_cpu.slurm substrate/code15_external.py
"""
from __future__ import annotations
import os, sys
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from gate import build_table                                             # noqa: E402
from develop import cert_full                                           # noqa: E402
from core.config import CANONICAL_LEADS                                  # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
MBAT = os.path.expanduser("~/data/ecg-readable-substrate/emb/battery_random_14000.npz")
C15 = os.path.expanduser("~/data/ecg-readable-substrate/emb/code15_ecgfounder_500hz.npz")
BNAMES = [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
K, OUTER = 7, 6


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


def fwd(Btr, ytr, k):
    ch, rem = [], [j for j in range(Btr.shape[1]) if not BNAMES[j].endswith("_kurt")]
    while len(ch) < k:
        bj, ba = None, -1
        for j in rem:
            a = cv_auc(Btr[:, ch + [j]], ytr)
            if a > ba:
                ba, bj = a, j
        ch.append(bj); rem.remove(bj)
    return ch


def transfer(Ftr, ytr, Fte, yte):
    """Train on cohort A, test on cohort B; per-cohort z-score (recalibrated normalization across shift)."""
    m = LogisticRegression(max_iter=1500).fit(StandardScaler().fit_transform(Ftr), ytr)
    return roc_auc_score(yte, m.predict_proba(StandardScaler().fit_transform(Fte))[:, 1])


def main():
    z = np.load(C15, allow_pickle=True)
    Xc, Bc, yc, age = z["emb"].astype(np.float64), sani(z["battery"]), z["y"].astype(np.float32), z["age"].astype(np.float64)
    print(f"CODE-15: {len(yc)} ECGs, mortality {yc.mean():.4f} (n_pos {int(yc.sum())})\n")

    print("=== INTERNAL CODE-15 (5 seeds) ===")
    for nm, F in [("FM embedding", Xc), ("battery (60)", Bc), ("age", age[:, None]), ("age + battery", np.hstack([age[:, None], Bc]))]:
        a = [hold(F, yc, s) for s in range(5)]
        print(f"  {nm:20s} {np.mean(a):.3f} +/- {np.std(a):.3f}")
    fm = np.mean([hold(Xc, yc, s) for s in range(5)])

    print(f"\n=== small kurtosis-free BATTERY model on CODE-15 (train-only select, {OUTER} seeds) ===")
    small, picks = [], Counter()
    for s in range(OUTER):
        rs = np.random.default_rng(s); p = rs.permutation(len(yc)); nte = len(yc) // 5
        te, tr = p[:nte], p[nte:]
        feats = fwd(Bc[tr], yc[tr], K)
        for j in feats:
            picks[j] += 1
        sc = StandardScaler().fit(Bc[np.ix_(tr, feats)])
        small.append(roc_auc_score(yc[te], LogisticRegression(max_iter=1500).fit(sc.transform(Bc[np.ix_(tr, feats)]), yc[tr]).predict_proba(sc.transform(Bc[np.ix_(te, feats)]))[:, 1]))
    small = np.array(small)
    print(f"  kurtfree-battery {small.mean():.3f} +/- {small.std():.3f}  vs FM {fm:.3f}  (gap {small.mean()-fm:+.3f})")
    print("  stability: " + ", ".join(f"{BNAMES[j]}:{c}" for j, c in picks.most_common()[:10]))

    consensus = [j for j, _ in picks.most_common(K)]
    F = Bc[:, consensus]
    rng = np.random.default_rng(0); p = rng.permutation(len(yc)); nte = len(yc) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr])
    clf = LogisticRegression(max_iter=1500).fit(sc.transform(F[tr]), yc[tr])
    sizes, covs, frac = cert_full(sc.transform(F[te]), sc.transform(F[tr]), clf.coef_.squeeze(0), float(clf.intercept_[0]), n_anchor=len(consensus))
    print(f"  consensus: {', '.join(BNAMES[j] for j in consensus)}")
    print(f"  certificate size {sizes.mean():.2f}/{K} (median {np.median(sizes):.0f}); coverage {covs.mean():.3f}; named 1.000")

    # TRANSFER: train on MIMIC, test on CODE-15
    print("\n=== TRANSFER (train MIMIC -> test CODE-15) ===")
    df, Xm = build_table(); ym = df["y"].to_numpy().astype(np.float32)
    zb = np.load(MBAT); Bm = sani(zb["B"]); ok = zb["ok"]
    Xm_ok, ym_ok = Xm[ok], ym[ok]
    a_fm = transfer(Xm_ok, ym_ok, Xc, yc)
    a_bat = transfer(Bm, ym_ok, Bc, yc)
    a_sub = transfer(Bm[:, consensus], ym_ok, Bc[:, consensus], yc)
    print(f"  FM head          MIMIC->CODE15  {a_fm:.3f}")
    print(f"  battery (60)     MIMIC->CODE15  {a_bat:.3f}")
    print(f"  battery subset   MIMIC->CODE15  {a_sub:.3f}  (the CODE-15 consensus features)")

    rep = small.mean() >= fm - 0.02
    print(f"\nVERDICT: on CODE-15 (external), a small named battery model {'REPLICATES FM parity -> generalization holds, flagship ceiling in reach' if rep else 'falls short of the FM -> parity is MIMIC-specific, report honestly'}; "
          f"transfer named vs FM: {a_bat:.3f} vs {a_fm:.3f}")


if __name__ == "__main__":
    main()
