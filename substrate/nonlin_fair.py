"""FAIRNESS CONTROL for the Part-1 positive (concept_discovery.py): GB-named beat a LINEAR-probe ECG-FM on
both cohorts. Airtight version gives the FM a NONLINEAR probe too. Compare, both cohorts, 5-fold OOF + paired
patient-bootstrap:
  GB-named        : HistGradientBoosting on the full named bank [age+current-named+rich(165)+morph(660)]
  GB-fm           : HistGradientBoosting on the 768-d ECG-FM embedding
  GB-named+fm     : HistGradientBoosting on [named bank ++ ECG-FM embedding]
Decisive: GB-named - GB-fm gap. If >= 0 (CI includes/above 0), the best transparent model >= the best FM probe
(airtight 'you don't need the black box'). And GB-named+fm - GB-named: does the FM add ANYTHING beyond named
features under equal (nonlinear) modelling? If ~0, the FM is redundant given named features.

CPU (cached npz). Run: sbatch --time=03:00:00 code/hpc/run_cpu.slurm substrate/nonlin_fair.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from cert_riskstrat import mimic, code15                              # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb")
B = 2000


def sani(A):
    A = A.astype(np.float64)
    med = np.nanmedian(np.where(np.isfinite(A), A, np.nan), 0); med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(A); A[bad] = np.take(med, np.where(bad)[1]); return A


def load(ds):
    loader = mimic if ds == "mimic" else code15
    R, y = loader()[:2]
    rF = np.load(f"{EMB}/rich_{ds}.npz", allow_pickle=True)["F"]
    mF = np.load(f"{EMB}/morph_{ds}.npz", allow_pickle=True)["F"]
    if ds == "code15":
        sel = np.load(f"{EMB}/code15_intervals.npz", allow_pickle=True)["sel"]
        rF, mF = rF[sel], mF[sel]
        emb = np.load(f"{EMB}/code15_ecg_fm_emb.npz")["emb"][sel].astype(np.float64)
    else:
        emb = np.load(f"{EMB}/mimic_ecg_fm_emb.npz")["emb"].astype(np.float64)
    named = np.hstack([R, sani(rF), sani(mF)])
    return named, emb, y


def gb(F, y):
    return cross_val_predict(HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                             l2_regularization=1.0, early_stopping=True, random_state=0),
                             sani(F), y, cv=5, method="predict_proba")[:, 1]


def boot_gap(pa, pb, y, rng):
    n = len(y); idx = [b for b in (rng.choice(n, n, replace=True) for _ in range(B)) if len(np.unique(y[b])) == 2]
    g = np.array([roc_auc_score(y[b], pa[b]) - roc_auc_score(y[b], pb[b]) for b in idx])
    return roc_auc_score(y, pa) - roc_auc_score(y, pb), np.percentile(g, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    for ds in ["code15", "mimic"]:
        named, emb, y = load(ds)
        p_named, p_fm, p_both = gb(named, y), gb(emb, y), gb(np.hstack([named, emb]), y)
        print(f"\n=== {ds}: {len(y)} ECGs, prev {y.mean():.3f} (all HistGradientBoosting, OOF) ===")
        print(f"  GB-named {roc_auc_score(y, p_named):.3f} | GB-fm {roc_auc_score(y, p_fm):.3f} | GB-named+fm {roc_auc_score(y, p_both):.3f}")
        g1, c1 = boot_gap(p_named, p_fm, y, rng)
        g2, c2 = boot_gap(p_both, p_named, y, rng)
        v1 = "named >= FM (airtight)" if c1[1] >= 0 else "FM still beats named"
        v2 = "FM adds signal" if c2[0] > 0 else "FM redundant given named"
        print(f"  GB-named - GB-fm     {g1:+.3f} [{c1[0]:+.3f},{c1[1]:+.3f}]  {v1}")
        print(f"  GB-(named+fm) - GB-named {g2:+.3f} [{c2[0]:+.3f},{c2[1]:+.3f}]  {v2}")
    print("\nAIRTIGHT POSITIVE if GB-named >= GB-fm on BOTH cohorts (best transparent model matches/beats the best FM probe).")


if __name__ == "__main__":
    main()
