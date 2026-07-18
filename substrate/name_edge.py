"""NAME-THE-EDGE step 2: does a richer bank of NAMED waveform features close ECG-FM's clean +0.028 edge over
the current named+age on CODE-15? Paired patient-bootstrap on the AUROC gap (ecg_fm - richest-named+age),
5-fold OOF, both cohorts. WIN = the ecg_fm - (current+rich+age) gap on CODE-15 loses significance / goes <= 0
(the FM's un-nameable edge is now nameable). Also reports the other FMs for context.

Feature sets: cur = age + current named (intervals+battery); rich+age = age + the rich bank; all = age +
current named + rich bank. CPU (cached npz + rich_<ds>.npz from rich_features.py). Run after rich_features.py:
  sbatch --time=03:00:00 code/hpc/run_cpu.slurm substrate/name_edge.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from cert_riskstrat import mimic, code15                              # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb")
# ecg_fm = the CLEAN-CODE-15 refuter we are trying to name; ecg_jepa = leaked-CODE-15 context. (ECGFounder
# ties named+age and is stored under a different filename convention - not needed for this verdict.)
FMS = ["ecg_jepa", "ecg_fm"]
LEAK = {"ecg_jepa": {"code15"}, "ecg_fm": {"mimic"}}
B = 2000


def sani(A):
    A = A.astype(np.float64)
    med = np.nanmedian(np.where(np.isfinite(A), A, np.nan), 0); med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(A); A[bad] = np.take(med, np.where(bad)[1]); return A


def oof(F, y):
    return cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                             sani(F), y, cv=5, method="predict_proba")[:, 1]


def load(ds):
    loader = mimic if ds == "mimic" else code15
    R, y = loader()[:2]                                               # R[:,0]=age, R[:,1:]=current named
    rich = np.load(f"{EMB}/rich_{ds}.npz", allow_pickle=True)["F"]
    morph = np.load(f"{EMB}/morph_{ds}.npz", allow_pickle=True)["F"]  # beat-aligned median-beat morphology
    fm = {}
    if ds == "code15":
        sel = np.load(f"{EMB}/code15_intervals.npz", allow_pickle=True)["sel"]
        rich = rich[sel]; morph = morph[sel]
        for f in FMS:
            fm[f] = np.load(f"{EMB}/code15_{f}_emb.npz")["emb"][sel].astype(np.float64)
    else:
        for f in FMS:
            fm[f] = np.load(f"{EMB}/mimic_{f}_emb.npz")["emb"].astype(np.float64)
    assert len(rich) == len(y) == len(morph), f"{ds}: rich {len(rich)} morph {len(morph)} vs y {len(y)}"
    age = R[:, [0]]
    sets = {"cur(named+age)": R,
            "all(cur+rich+age)": np.hstack([R, sani(rich)]),
            "all+morph": np.hstack([R, sani(rich), sani(morph)])}
    return sets, fm, y


def main():
    rng = np.random.default_rng(0)
    for ds in ["mimic", "code15"]:
        sets, fm, y = load(ds)
        n = len(y)
        boot = [b for b in (rng.choice(n, n, replace=True) for _ in range(B)) if len(np.unique(y[b])) == 2]
        preds = {k: oof(F, y) for k, F in sets.items()}
        for f in FMS:
            preds[f] = oof(fm[f], y)
        print(f"\n=== {ds}: {n} ECGs, prev {y.mean():.3f} ===")
        for k in ["cur(named+age)", "all(cur+rich+age)", "all+morph"] + FMS:
            print(f"  {k:20s} AUROC {roc_auc_score(y, preds[k]):.3f}")
        print(f"  --- FM edge over the richest named model (gap = FM - all+morph) ---")
        base = preds["all+morph"]
        for f in FMS:
            gaps = np.array([roc_auc_score(y[b], preds[f][b]) - roc_auc_score(y[b], base[b]) for b in boot])
            lo, hi = np.percentile(gaps, [2.5, 97.5])
            leak = "LEAK" if ds in LEAK[f] else "clean"
            sig = "*" if lo > 0 else ("v" if hi < 0 else " ")
            print(f"  {f:12s} {leak:5s} gap {roc_auc_score(y, preds[f]) - roc_auc_score(y, base):+.3f} [{lo:+.3f},{hi:+.3f}]{sig}")
    print("\nWIN = on CODE-15, ecg_fm's gap over all(cur+rich+age) loses significance (CI includes 0) or goes 'v'")
    print("(<=0): the rich NAMED features closed the FM's clean edge -> it was nameable. '*' = FM still beats named.")


if __name__ == "__main__":
    main()
