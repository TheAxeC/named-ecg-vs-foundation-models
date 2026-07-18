"""The FAIR CODE-15 external test: now that CODE-15 is delineated (intervals recovered), does a small named
model INCLUDING the interval/timing features - the ones that carried the MIMIC parity - match the FM on
external mortality? The battery-only first pass (0.670 vs FM 0.756) was crippled by missing intervals.

Loads the 45k embeddings/battery + the delineated interval subset (aligned by `sel`), and reports:
  FM | intervals-only | battery-only | intervals+battery | age+intervals+battery | small kurtfree named model
+ certificate on the small named model. VERDICT = does named(intervals+battery) reach FM parity externally.

CPU. Run:  sbatch code/hpc/run_cpu.slurm substrate/code15_external_fair.py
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
from develop import cert_full                                           # noqa: E402
from core.config import CANONICAL_LEADS                                  # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb")
INAMES = ["rr", "pr", "p_dur", "qrs_dur", "qt"]
BNAMES = [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
NAMES = INAMES + BNAMES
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
    z = np.load(Path(EMB) / "code15_ecgfounder_500hz.npz", allow_pickle=True)
    zi = np.load(Path(EMB) / "code15_intervals.npz", allow_pickle=True)
    sel = zi["sel"]
    Xc = z["emb"][sel].astype(np.float64)
    Bc = sani(z["battery"][sel])
    iv = sani(zi["intervals"])
    age = z["age"][sel].astype(np.float64)[:, None]
    yc = zi["y"].astype(np.float32)
    R = np.hstack([iv, Bc])
    print(f"CODE-15 delineated subset: {len(yc)} ECGs, mortality {yc.mean():.4f} (n_pos {int(yc.sum())})")
    print(f"interval medians: " + ", ".join(f"{n}={np.median(iv[:,k]):.0f}" for k, n in enumerate(INAMES)) + "\n")

    print("=== INTERNAL CODE-15, FAIR (5 seeds) ===")
    fm = np.mean([hold(Xc, yc, s) for s in range(5)])
    for nm, F in [("FM embedding", Xc), ("intervals only", iv), ("battery only", Bc),
                  ("intervals+battery", R), ("age+intervals+battery", np.hstack([age, R]))]:
        a = [hold(F, yc, s) for s in range(5)]
        print(f"  {nm:24s} {np.mean(a):.3f} +/- {np.std(a):.3f}")

    print(f"\n=== small kurtosis-free NAMED model (intervals+battery, train-only, {OUTER} seeds) ===")
    clean = [j for j in range(R.shape[1]) if not NAMES[j].endswith("_kurt")]
    small, picks = [], Counter()
    for s in range(OUTER):
        rs = np.random.default_rng(s); p = rs.permutation(len(yc)); nte = len(yc) // 5
        te, tr = p[:nte], p[nte:]
        feats = fwd(R[tr], yc[tr], clean, K)
        for j in feats:
            picks[j] += 1
        sc = StandardScaler().fit(R[np.ix_(tr, feats)])
        small.append(roc_auc_score(yc[te], LogisticRegression(max_iter=1500).fit(sc.transform(R[np.ix_(tr, feats)]), yc[tr]).predict_proba(sc.transform(R[np.ix_(te, feats)]))[:, 1]))
    small = np.array(small)
    print(f"  kurtfree-named {small.mean():.3f} +/- {small.std():.3f}  vs FM {fm:.3f}  (gap {small.mean()-fm:+.3f})")
    print("  stability: " + ", ".join(f"{NAMES[j]}:{c}" for j, c in picks.most_common()[:10]))

    consensus = [j for j, _ in picks.most_common(K)]
    F = R[:, consensus]
    rng = np.random.default_rng(0); p = rng.permutation(len(yc)); nte = len(yc) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr]); clf = LogisticRegression(max_iter=1500).fit(sc.transform(F[tr]), yc[tr])
    sizes, covs, frac = cert_full(sc.transform(F[te]), sc.transform(F[tr]), clf.coef_.squeeze(0), float(clf.intercept_[0]), n_anchor=len(consensus))
    print(f"  consensus: {', '.join(NAMES[j] for j in consensus)}")
    print(f"  certificate size {sizes.mean():.2f}/{K} (median {np.median(sizes):.0f}); coverage {covs.mean():.3f}; named 1.000")

    rep = small.mean() >= fm - 0.02
    print(f"\nVERDICT: with intervals restored, the small named model {'REPLICATES FM parity on CODE-15 (external) -> generalization holds, flagship ceiling in reach' if rep else 'still falls short of the FM -> parity is MIMIC-specific; report honestly (no spin)'}")


if __name__ == "__main__":
    main()
