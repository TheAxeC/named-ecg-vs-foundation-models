"""Multi-FM law: for a given FM, is its outcome-prediction AUROC matched (or beaten) by the fixed
named+age features on BOTH cohorts? If named+age >= FM (within noise) for every FM, no ECG foundation
model has an un-nameable predictive edge -> the law holds. Two-sided: if an FM genuinely beats named+age,
that is reported (it would be an interesting exception, not hidden).

The named+age model + its certificate are FM-independent (already established: MIMIC 0.742 beats, CODE-15
0.762 matches ECGFounder). This adds one row per FM = that FM's AUROC on each cohort, vs named+age.

Emb alignment (by construction of the raw cache): mimic FM emb == the 14k ok-subset order == the named
loader's order; code15 FM emb is the 45k order, subset by `sel` to the 20k delineated analysis subset.
CPU (cached npz). Run: sbatch code/hpc/run_cpu.slurm substrate/multifm_law.py --fm hubert_ecg
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from cert_riskstrat import mimic, code15                              # noqa: E402  (named-feature loaders)
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb")


def hold(F, y, s):
    rs = np.random.default_rng(s); p = rs.permutation(len(y)); nte = len(y) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr])
    return roc_auc_score(y[te], LogisticRegression(max_iter=1500).fit(sc.transform(F[tr]), y[tr]).predict_proba(sc.transform(F[te]))[:, 1])


def auc5(F, y):
    a = [hold(F, y, s) for s in range(5)]
    return float(np.mean(a)), float(np.std(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fm", required=True)
    a = ap.parse_args()
    print(f"=== MULTI-FM LAW ROW: {a.fm} ===")
    print(f"  {'cohort':8s} {'FM':>8s} {'named':>8s} {'named+age':>10s}  {'FM-named':>9s} {'FM-(n+age)':>11s}  verdict")
    for ds, loader in [("mimic", mimic), ("code15", code15)]:
        R, y, _, _ = loader()                                         # R[:,0]=age, R[:,1:]=named (intervals+battery)
        z = np.load(Path(EMB) / f"{ds}_{a.fm}_emb.npz", allow_pickle=True)
        emb = z["emb"].astype(np.float64)
        if ds == "code15":
            sel = np.load(Path(EMB) / "code15_intervals.npz", allow_pickle=True)["sel"]
            emb = emb[sel]                                             # 45k -> 20k delineated subset
        assert len(emb) == len(y), f"{ds}: emb {len(emb)} vs named {len(y)} misaligned"
        fm_m, fm_s = auc5(emb, y)
        nn_m, _ = auc5(R[:, 1:], y)                                   # named only (no age)
        na_m, _ = auc5(R, y)                                          # named + age
        v = "named+age>=FM (law holds)" if fm_m - na_m <= 0.02 else "FM BEATS named+age (exception - investigate)"
        print(f"  {ds:8s} {fm_m:.3f} {nn_m:8.3f} {na_m:10.3f}  {fm_m-nn_m:+9.3f} {fm_m-na_m:+11.3f}  {v}")
    print("\n(law holds if named+age is within 0.02 of / above the FM on BOTH cohorts; 'named' = ECG features only, no age)")


if __name__ == "__main__":
    main()
