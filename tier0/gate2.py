"""Tier-0.5: is the worst-silo transport gap (a) STABLE and (b) a REMOVABLE device shortcut vs case-mix?

Decides whether the physiology-anchored federated method PREMISE holds:
- Stability: pooled AUROC over 5 CV seeds; per-silo held-out AUROC with bootstrap 95% CIs.
- Device decodability: can cart_id be decoded from the embedding at all (is a shortcut even present).
- Projection proof-of-concept: remove the between-silo mean-shift subspace (device directions) and
  re-measure the worst-silo gap. If the gap SHRINKS while pooled holds -> the gap is a removable
  covariate/device shortcut (physiology-anchored invariance is the right tool -> GO). If it persists
  -> case-mix, which physiology-anchoring will NOT fix (-> fall back to direction B).
  NOTE: the projection uses all silos' means (incl. held-out) -> it is an OPTIMISTIC upper bound on
  what any harmonization can remove; if even this does not close the gap, it is definitely case-mix.

Run:  ~/envs/hccnet/bin/python code/tier0/gate2.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate import build_table, make_silos, pooled_cv_auroc, loso                # noqa: E402
from sklearn.linear_model import LogisticRegression                            # noqa: E402
from sklearn.preprocessing import StandardScaler                               # noqa: E402
from sklearn.metrics import roc_auc_score, accuracy_score                      # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict         # noqa: E402

RNG = np.random.default_rng(0)


def boot_ci(y, p, n=1000):
    idx, aucs = np.arange(len(y)), []
    for _ in range(n):
        b = RNG.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) == 2:
            aucs.append(roc_auc_score(y[b], p[b]))
    return np.percentile(aucs, [2.5, 97.5])


def worst_silo(X, y, silo):
    valid = [r for r in loso(X, y, silo) if not np.isnan(r[3])]
    return min(r[3] for r in valid)


def device_dirs(Xs, silo, r):
    mu = Xs.mean(0)
    M = np.stack([Xs[(silo == s).to_numpy()].mean(0) - mu for s in silo.unique() if s != "__other__"])
    Vt = np.linalg.svd(M, full_matrices=False)[2]
    return Vt[:r]


def main():
    df, X = build_table()
    y = df["y"].to_numpy()
    silo = make_silos(df, "cart_id")

    # (1) stability
    seeds = []
    for s in range(5):
        skf, a = StratifiedKFold(5, shuffle=True, random_state=s), []
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
            a.append(roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1]))
        seeds.append(np.mean(a))
    print(f"[stability] pooled AUROC over 5 seeds: {np.mean(seeds):.3f} +/- {np.std(seeds):.3f}")
    print("[stability] per-silo held-out AUROC (bootstrap 95% CI):")
    for s in sorted(x for x in silo.unique() if x != "__other__"):
        te = (silo == s).to_numpy(); tr = ~te
        if y[te].sum() < 10 or (y[te] == 0).sum() < 10:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        p = clf.predict_proba(sc.transform(X[te]))[:, 1]
        lo, hi = boot_ci(y[te], p)
        print(f"   cart {str(s)[:12]:12s} n={te.sum():5d}  AUROC {roc_auc_score(y[te], p):.3f} [{lo:.3f}, {hi:.3f}]")

    # (2) device decodability
    lab = pd.Categorical(silo).codes
    pred = cross_val_predict(LogisticRegression(max_iter=1000), StandardScaler().fit_transform(X), lab, cv=3)
    print(f"\n[shortcut] cart_id decodable from embedding: acc {accuracy_score(lab, pred):.3f} "
          f"(chance {1 / len(np.unique(lab)):.3f}) -> device signal {'PRESENT' if accuracy_score(lab, pred) > 2 / len(np.unique(lab)) else 'weak'}")

    # (3) projection proof-of-concept
    Xs = StandardScaler().fit_transform(X)
    base_p, base_w = pooled_cv_auroc(Xs, y), worst_silo(Xs, y, silo)
    print(f"\n[shortcut] no projection:        pooled {base_p:.3f}  worst-silo {base_w:.3f}  gap {base_p - base_w:+.3f}")
    for r in [5, 10, 20]:
        Xp = Xs - (Xs @ device_dirs(Xs, silo, r).T) @ device_dirs(Xs, silo, r)
        pp, wp = pooled_cv_auroc(Xp, y), worst_silo(Xp, y, silo)
        print(f"[shortcut] remove top-{r:2d} device dirs: pooled {pp:.3f}  worst-silo {wp:.3f}  gap {pp - wp:+.3f}")
    print("\nRead: if 'gap' shrinks as device dirs are removed while pooled holds -> removable device "
          "shortcut (method premise GO). If gap persists -> case-mix (physiology-anchor won't help -> B).")


if __name__ == "__main__":
    main()
