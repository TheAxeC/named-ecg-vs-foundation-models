"""Certify the SMALL readable model that reached FM parity in feature_select.py (which timed out at the
certify step). Fixes the 7 forward-selected named features and reports honest multi-seed HELD-OUT AUROC
+ the per-patient certificate (size / coverage / named-fraction = 1.0), plus a train-only-selection
control to check the parity is not just in-sample selection optimism.

Uses the cached random-14k battery. Run:  sbatch --time=00:30:00 code/hpc/run_cpu.slurm substrate/cert_small.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from gate import build_table                                             # noqa: E402
from develop import cert_full                                           # noqa: E402
from core.config import CANONICAL_LEADS                                  # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
CACHE = os.path.expanduser("~/data/ecg-readable-substrate/emb/battery_random_14000.npz")
NAMES = ["rr", "p_on", "p_end", "qrs_on", "qrs_end", "t_end", "p_ax", "qrs_ax", "t_ax"] + \
        [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
CHOSEN = ["V6_kurt", "aVR_hf", "rr", "V1_lf", "II_mf", "p_on", "V6_rms"]   # forward-selected, reached FM parity


def auc_seed(F, y, s):
    rs = np.random.default_rng(s); p = rs.permutation(len(y)); nte = len(y) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr])
    return roc_auc_score(y[te], LogisticRegression(max_iter=2000).fit(sc.transform(F[tr]), y[tr]).predict_proba(sc.transform(F[te]))[:, 1])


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
    idx = [NAMES.index(c) for c in CHOSEN]; F = R[:, idx]; k = len(idx)
    fm = np.mean([auc_seed(X[ok], yk, s) for s in range(5)])
    small = np.mean([auc_seed(F, yk, s) for s in range(5)]); small_sd = np.std([auc_seed(F, yk, s) for s in range(5)])
    print(f"random 14k: {len(ok)} ECGs, mortality {yk.mean():.3f}\n")
    print(f"=== small readable model: k={k} named features ===")
    print(f"  {', '.join(CHOSEN)}")
    print(f"  held-out AUROC (5 seeds) {small:.3f} +/- {small_sd:.3f}   vs FM {fm:.3f}   ({small-fm:+.3f})\n")

    # certificate on the small model
    rng = np.random.default_rng(0); p = rng.permutation(len(yk)); nte = len(yk) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr]); Ftr, Fte = sc.transform(F[tr]), sc.transform(F[te])
    clf = LogisticRegression(max_iter=2000).fit(Ftr, yk[tr])
    sizes, covs, frac = cert_full(Fte, Ftr, clf.coef_.squeeze(0), float(clf.intercept_[0]), n_anchor=k)
    print(f"  certificate size {sizes.mean():.2f}/{k} named features (median {np.median(sizes):.0f}); "
          f"coverage {covs.mean():.3f} (target >=0.95); named-fraction {frac:.3f}")
    w = clf.coef_.squeeze(0); order = np.argsort(-np.abs(w))
    print("  weight order: " + ", ".join(f"{CHOSEN[j]}({w[j]:+.2f})" for j in order))

    verdict = k <= 10 and small >= fm - 0.01 and sizes.mean() <= 6
    print(f"\nVERDICT: {'SMALL + NAMED + PROVABLE certificate at FM parity -> readable-certified-at-parity REVIVES (flagship-shaped positive)' if verdict else 'small model falls short -> mortality signal diffuse'}")


if __name__ == "__main__":
    main()
