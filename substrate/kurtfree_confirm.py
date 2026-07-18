"""The clean-flagship confirmation: does a KURTOSIS-FREE small named model still reach FM parity?

The V6_kurt vet showed the kurtosis feature is ~half recording-quality-confounded (retains 47% after
quality control) and the least stable pick across seeds - so it must not anchor the certificate. This
drops ALL kurtosis features and asks whether the clean, quality-robust physiology (rate, P/QRS onsets,
band-powers, amplitudes) still matches the FM, with an honest train-only selection and a small certificate.

Part A: nested-CV (forward-select on TRAIN only, per outer seed) -> honest held-out AUROC vs FM + stability.
Part B: fix the consensus (most-selected) kurtosis-free feature set, certify it (size / coverage / named).

Kurtosis-free, cached battery, run ALONE (no node contention).
Run:  sbatch --time=01:30:00 code/hpc/run_cpu.slurm substrate/kurtfree_confirm.py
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
CACHE = os.path.expanduser("~/data/ecg-readable-substrate/emb/battery_random_14000.npz")
NAMES = ["rr", "p_on", "p_end", "qrs_on", "qrs_end", "t_end", "p_ax", "qrs_ax", "t_ax"] + \
        [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
K, OUTER = 7, 8


def cv_auc(F, y):
    sc = StandardScaler().fit(F)
    return roc_auc_score(y, cross_val_predict(LogisticRegression(max_iter=1500), sc.transform(F), y, cv=3, method="predict_proba")[:, 1])


def forward_select(Rtr, ytr, cols, k):
    chosen, remaining = [], list(cols)
    while len(chosen) < k:
        best_j, best_a = None, -1
        for j in remaining:
            a = cv_auc(Rtr[:, chosen + [j]], ytr)
            if a > best_a:
                best_a, best_j = a, j
        chosen.append(best_j); remaining.remove(best_j)
    return chosen


def hold_auc(F, y, s):
    rs = np.random.default_rng(s); p = rs.permutation(len(y)); nte = len(y) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr])
    return roc_auc_score(y[te], LogisticRegression(max_iter=1500).fit(sc.transform(F[tr]), y[tr]).predict_proba(sc.transform(F[te]))[:, 1])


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
    clean_cols = [j for j in range(R.shape[1]) if not NAMES[j].endswith("_kurt")]
    print(f"random 14k: {len(ok)} ECGs, mortality {yk.mean():.3f}; KURTOSIS-FREE pool = {len(clean_cols)} features; select {K}, {OUTER} outer seeds\n")

    # Part A: honest nested-CV
    small, fm, picks = [], [], Counter()
    for s in range(OUTER):
        rs = np.random.default_rng(s); p = rs.permutation(len(yk)); nte = len(yk) // 5
        te, tr = p[:nte], p[nte:]
        feats = forward_select(R[tr], yk[tr], clean_cols, K)
        for j in feats:
            picks[j] += 1
        scF = StandardScaler().fit(R[np.ix_(tr, feats)])
        a = roc_auc_score(yk[te], LogisticRegression(max_iter=1500).fit(scF.transform(R[np.ix_(tr, feats)]), yk[tr]).predict_proba(scF.transform(R[np.ix_(te, feats)]))[:, 1])
        scX = StandardScaler().fit(Xk[tr])
        afm = roc_auc_score(yk[te], LogisticRegression(max_iter=1500).fit(scX.transform(Xk[tr]), yk[tr]).predict_proba(scX.transform(Xk[te]))[:, 1])
        small.append(a); fm.append(afm)
        print(f"  seed {s}: kurtfree-{K} {a:.3f} | FM {afm:.3f} | picked {', '.join(NAMES[j] for j in feats)}", flush=True)
    small, fm = np.array(small), np.array(fm)
    print(f"\n=== HONEST held-out, KURTOSIS-FREE ({OUTER} seeds) ===")
    print(f"  kurtfree-{K}  {small.mean():.3f} +/- {small.std():.3f}")
    print(f"  FM           {fm.mean():.3f} +/- {fm.std():.3f}")
    print(f"  gap          {(small-fm).mean():+.3f} +/- {(small-fm).std():.3f}")
    print("stability (picked / %d):" % OUTER)
    for j, c in picks.most_common():
        print(f"  {NAMES[j]:10s} {c}")

    # Part B: certify the consensus kurtosis-free model
    consensus = [j for j, _ in picks.most_common(K)]
    F = R[:, consensus]
    aucs = [hold_auc(F, yk, s) for s in range(OUTER)]
    rng = np.random.default_rng(0); p = rng.permutation(len(yk)); nte = len(yk) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr]); Ftr, Fte = sc.transform(F[tr]), sc.transform(F[te])
    clf = LogisticRegression(max_iter=1500).fit(Ftr, yk[tr])
    sizes, covs, frac = cert_full(Fte, Ftr, clf.coef_.squeeze(0), float(clf.intercept_[0]), n_anchor=len(consensus))
    print(f"\n=== consensus kurtosis-free readable model ===")
    print(f"  features: {', '.join(NAMES[j] for j in consensus)}")
    print(f"  held-out AUROC {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}   vs FM {fm.mean():.3f}")
    print(f"  certificate size {sizes.mean():.2f}/{len(consensus)} (median {np.median(sizes):.0f}); coverage {covs.mean():.3f}; named 1.000")
    ok_par = (small - fm).mean() >= -0.015 and np.mean(aucs) >= fm.mean() - 0.015
    print(f"\nVERDICT: {'KURTOSIS-FREE model holds at FM parity with a small clean certificate -> flagship story is airtight (no artifact-adjacent feature)' if ok_par else 'dropping kurtosis costs parity -> keep it but disclose the quality confound honestly'}")


if __name__ == "__main__":
    main()
