"""Battery-anchored reform: with the interpretable battery as the NAMED set, do we get a readable,
certified predictor AT PARITY - the thing that failed when we anchored only to the 9 intervals?

The de-risk showed interpretable waveform features (intervals + battery) match the FM (0.716 vs 0.713).
So the readable set IS the substrate; the FM is just the baseline. We certify the interpretable model
directly: a probabilistic sufficient reason over NAMED features (named-fraction = 1.0 by construction).

Reports: multi-seed AUROC (parity vs FM) + per-patient certificate size + held-out coverage on the
readable model, and which named features carry the certificates.

Uses the cached random-14k battery (fast; no waveform re-read).
Run:  sbatch code/hpc/run_cpu.slurm substrate/battery_reform.py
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
FEAT_NAMES = [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
IV_NAMES = ["rr", "p_on", "p_end", "qrs_on", "qrs_end", "t_end", "p_ax", "qrs_ax", "t_ax"]


def auc(F, y, tr, te):
    sc = StandardScaler().fit(F[tr])
    return roc_auc_score(y[te], LogisticRegression(max_iter=3000).fit(sc.transform(F[tr]), y[tr]).predict_proba(sc.transform(F[te]))[:, 1])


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
    Xk, ivk, yk = X[ok], iv[ok], y[ok]
    readable = np.hstack([ivk, B]); rnames = IV_NAMES + FEAT_NAMES
    print(f"random 14k subset: {len(ok)} ECGs, mortality {yk.mean():.3f}; readable set = {readable.shape[1]} named features\n")

    sets = {"intervals only": ivk, "battery only": B, "READABLE (intervals+battery)": readable, "FM embedding": Xk}
    print("=== multi-seed AUROC (5 seeds) ===")
    aucs = {}
    for k, F in sets.items():
        a = [auc(F, yk, np.random.default_rng(s).permutation(len(yk))[len(yk)//5:],
                 np.random.default_rng(s).permutation(len(yk))[:len(yk)//5]) for s in range(5)]
        aucs[k] = np.mean(a); print(f"  {k:28s} {np.mean(a):.3f} +/- {np.std(a):.3f}")
    print(f"\nREADABLE matches FM: {aucs['READABLE (intervals+battery)']:.3f} vs {aucs['FM embedding']:.3f} "
          f"({aucs['READABLE (intervals+battery)'] - aucs['FM embedding']:+.3f})")

    # certificate on the readable model (all features named -> named-fraction 1.0 by construction)
    rng = np.random.default_rng(0); p = rng.permutation(len(yk)); nte = len(yk) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(readable[tr]); Rtr, Rte = sc.transform(readable[tr]), sc.transform(readable[te])
    clf = LogisticRegression(max_iter=3000).fit(Rtr, yk[tr])
    w, b = clf.coef_.squeeze(0), float(clf.intercept_[0])
    sizes, covs, frac = cert_full(Rte, Rtr, w, b, n_anchor=readable.shape[1])
    print(f"\n=== certificate on the READABLE model ===")
    print(f"  AUROC {roc_auc_score(yk[te], clf.predict_proba(Rte)[:,1]):.3f}  (parity)")
    print(f"  certificate size {sizes.mean():.1f}/{readable.shape[1]} named features (median {np.median(sizes):.0f})")
    print(f"  held-out coverage {covs.mean():.3f} (target >= 0.95)  |  named-fraction {frac:.3f} (100% by construction)")
    top = np.argsort(-np.abs(w))[:10]
    print("  top named features in the readable model: " + ", ".join(rnames[j] for j in top))


if __name__ == "__main__":
    main()
