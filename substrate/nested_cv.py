"""Clean nested-CV headline number: the k=7 parity result from feature_select.py selected features using
the full cohort (test-visible), so 0.707 is mildly optimistic. Here the forward selection runs on the
TRAIN split only, per outer seed, and is scored on the held-out TEST - zero test-set leakage into the
feature choice. This is the honest number for the abstract.

Also reports feature-selection STABILITY (how often each feature is picked across outer seeds) and the FM
held-out AUROC on the SAME splits for a matched comparison.

Uses the cached random-14k battery. Run:  sbatch --time=00:45:00 code/hpc/run_cpu.slurm substrate/nested_cv.py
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
from core.config import CANONICAL_LEADS                                  # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
CACHE = os.path.expanduser("~/data/ecg-readable-substrate/emb/battery_random_14000.npz")
NAMES = ["rr", "p_on", "p_end", "qrs_on", "qrs_end", "t_end", "p_ax", "qrs_ax", "t_ax"] + \
        [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
K, OUTER = 7, 10


def cv_auc(F, y):
    sc = StandardScaler().fit(F)
    return roc_auc_score(y, cross_val_predict(LogisticRegression(max_iter=1500), sc.transform(F), y, cv=3, method="predict_proba")[:, 1])


def forward_select(Rtr, ytr, k):
    chosen, remaining = [], list(range(Rtr.shape[1]))
    while len(chosen) < k:
        best_j, best_a = None, -1
        for j in remaining:
            a = cv_auc(Rtr[:, chosen + [j]], ytr)
            if a > best_a:
                best_a, best_j = a, j
        chosen.append(best_j); remaining.remove(best_j)
    return chosen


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
    R = np.hstack([iv[ok], B]); yk = y[ok]; Xk = X[ok]
    print(f"random 14k: {len(ok)} ECGs, mortality {yk.mean():.3f}; select {K} features on TRAIN only, {OUTER} outer seeds\n")

    small, fm, picks = [], [], Counter()
    for s in range(OUTER):
        rs = np.random.default_rng(s); p = rs.permutation(len(yk)); nte = len(yk) // 5
        te, tr = p[:nte], p[nte:]
        feats = forward_select(R[tr], yk[tr], K)
        for j in feats:
            picks[j] += 1
        scF = StandardScaler().fit(R[np.ix_(tr, feats)])
        a = roc_auc_score(yk[te], LogisticRegression(max_iter=1500).fit(scF.transform(R[np.ix_(tr, feats)]), yk[tr]).predict_proba(scF.transform(R[np.ix_(te, feats)]))[:, 1])
        scX = StandardScaler().fit(Xk[tr])
        afm = roc_auc_score(yk[te], LogisticRegression(max_iter=1500).fit(scX.transform(Xk[tr]), yk[tr]).predict_proba(scX.transform(Xk[te]))[:, 1])
        small.append(a); fm.append(afm)
        print(f"  seed {s}: small-{K} {a:.3f} | FM {afm:.3f} | picked {', '.join(NAMES[j] for j in feats)}", flush=True)

    small, fm = np.array(small), np.array(fm)
    print(f"\n=== HONEST held-out (train-only selection, {OUTER} seeds) ===")
    print(f"  small-{K} readable  {small.mean():.3f} +/- {small.std():.3f}")
    print(f"  FM embedding        {fm.mean():.3f} +/- {fm.std():.3f}")
    print(f"  gap small - FM      {(small-fm).mean():+.3f} +/- {(small-fm).std():.3f}")
    print("\nfeature-selection stability (times picked / %d):" % OUTER)
    for j, c in picks.most_common():
        print(f"  {NAMES[j]:10s} {c}")
    par = (small - fm).mean() >= -0.015
    print(f"\nVERDICT: {'clean number HOLDS at parity (within 0.015 of FM) -> headline solid' if par else 'clean number drops below parity -> selection optimism was inflating it'}")


if __name__ == "__main__":
    main()
