"""The decisive test for a SMALL readable certificate at parity: is there a HANDFUL of named
interpretable features that reaches the FM's AUROC? If yes, the certificate over them is necessarily
tiny -> readable-certified-at-parity REVIVES (small + named + provable). If you need ~30 features,
the mortality signal is confirmed diffuse and no small readable reason exists.

Greedy forward selection over the 69 named features (intervals + waveform battery), 3-fold CV AUROC,
multi-seed. Reports the AUROC-vs-k curve, the smallest k reaching parity with the FM, and certifies
the chosen small model (certificate size, coverage, named-fraction = 1.0 by construction).

Uses the cached random-14k battery. Run:  sbatch code/hpc/run_cpu.slurm substrate/feature_select.py
"""
from __future__ import annotations
import os, sys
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
CACHE = os.path.expanduser("~/data/ecg-readable-substrate/emb/battery_random_14000.npz")
NAMES = ["rr", "p_on", "p_end", "qrs_on", "qrs_end", "t_end", "p_ax", "qrs_ax", "t_ax"] + \
        [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
KMAX = 15


def cv_auc(F, y):
    sc = StandardScaler().fit(F)
    return roc_auc_score(y, cross_val_predict(LogisticRegression(max_iter=2000), sc.transform(F), y,
                                              cv=3, method="predict_proba")[:, 1])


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
    R = np.hstack([iv[ok], B]); yk = y[ok]
    fm = cv_auc(X[ok], yk)
    print(f"random 14k: {len(ok)} ECGs, mortality {yk.mean():.3f}; FM ceiling (3-fold CV) {fm:.3f}\n")

    # greedy forward selection on CV AUROC
    chosen, remaining, curve = [], list(range(R.shape[1])), []
    while len(chosen) < KMAX and remaining:
        best_j, best_a = None, -1
        for j in remaining:
            a = cv_auc(R[:, chosen + [j]], yk)
            if a > best_a:
                best_a, best_j = a, j
        chosen.append(best_j); remaining.remove(best_j); curve.append(best_a)
        print(f"  k={len(chosen):2d}  +{NAMES[best_j]:10s}  CV AUROC {best_a:.3f}  "
              f"({'>= parity' if best_a >= fm - 0.005 else f'{best_a-fm:+.3f} vs FM'})")

    par = next((i + 1 for i, a in enumerate(curve) if a >= fm - 0.005), None)
    print(f"\nsmallest k reaching FM parity (within 0.005): {par if par else '>%d' % KMAX}")
    k = par if par else int(np.argmax(curve)) + 1
    feats = chosen[:k]
    print(f"chosen readable model: k={k} features = {', '.join(NAMES[j] for j in feats)}")

    # certify the small model (multi-seed AUROC + certificate)
    aucs = []
    for s in range(5):
        rs = np.random.default_rng(s); p = rs.permutation(len(yk)); nte = len(yk) // 5
        te, tr = p[:nte], p[nte:]
        sc = StandardScaler().fit(R[np.ix_(tr, feats)])
        Rtr, Rte = sc.transform(R[np.ix_(tr, feats)]), sc.transform(R[np.ix_(te, feats)])
        aucs.append(roc_auc_score(yk[te], LogisticRegression(max_iter=2000).fit(Rtr, yk[tr]).predict_proba(Rte)[:, 1]))
    rng = np.random.default_rng(0); p = rng.permutation(len(yk)); nte = len(yk) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(R[np.ix_(tr, feats)])
    Rtr, Rte = sc.transform(R[np.ix_(tr, feats)]), sc.transform(R[np.ix_(te, feats)])
    clf = LogisticRegression(max_iter=2000).fit(Rtr, yk[tr])
    sizes, covs, frac = cert_full(Rte, Rtr, clf.coef_.squeeze(0), float(clf.intercept_[0]), n_anchor=k)
    print(f"\n=== small readable model (k={k}) ===")
    print(f"  AUROC {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}  vs FM {fm:.3f}")
    print(f"  certificate size {sizes.mean():.1f}/{k} named features (median {np.median(sizes):.0f}); coverage {covs.mean():.3f}; named 1.000")
    small = k <= 10 and np.mean(aucs) >= fm - 0.01 and sizes.mean() <= 6
    print(f"VERDICT: {'SMALL readable certificate at PARITY -> readable-certified-at-parity REVIVES' if small else 'no small readable model at parity -> mortality signal DIFFUSE, salvage is the thin interpretable-rivals-FM parity'}")


if __name__ == "__main__":
    main()
