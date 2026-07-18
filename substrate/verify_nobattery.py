"""REPRODUCIBILITY DE-RISK: the 60-d 'battery' (lf/mf/hf/rms/kurt per lead) lives only in the orphan cache
battery_random_14000.npz - no script computes it, so it cannot be rebuilt from raw. But rich_features.py
computes band-powers + RMS + kurtosis from raw (a SUPERSET of the battery) and HAS a builder. So the battery
should be redundant. Test: does GB-named still beat ECG-FM with the battery DROPPED
(named = age + intervals + rich(165) + morph-descriptors(60), all builder-backed)? If yes, run_all.sh can drop
the orphan entirely and be fully reproducible.

We drop the battery by slicing it off cert_riskstrat's R (R = [age, intervals, battery]; battery = last 60 cols).
CPU. Run: sbatch --time=03:00:00 code/hpc/run_cpu.slurm substrate/verify_nobattery.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from cert_riskstrat import mimic, code15                              # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb")
NBAT = 60                                                            # battery = last 60 cols of R
FMS = ["ecgfounder", "ecg_fm"]                                      # the two clean-cohort references
LEAK = {"ecgfounder": set(), "ecg_fm": {"mimic"}}
B = 2000


def sani(A):
    A = A.astype(np.float64)
    med = np.nanmedian(np.where(np.isfinite(A), A, np.nan), 0); med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(A); A[bad] = np.take(med, np.where(bad)[1]); return A


def load(ds):
    loader = mimic if ds == "mimic" else code15
    R, y = loader()[:2]
    R_nobat = R[:, :R.shape[1] - NBAT]                              # age + intervals only (drop battery)
    rz = np.load(f"{EMB}/rich_{ds}.npz", allow_pickle=True); rF = rz["F"]
    mz = np.load(f"{EMB}/morph_{ds}.npz", allow_pickle=True); mF, mn = mz["F"], list(mz["names"])
    desc = [i for i, nm in enumerate(mn) if "_beat_t" not in nm]
    fm = {}
    if ds == "code15":
        sel = np.load(f"{EMB}/code15_intervals.npz", allow_pickle=True)["sel"]
        rF, mF = rF[sel], mF[sel]
        for f in FMS:
            fm[f] = np.load(f"{EMB}/code15_{f}_emb.npz")["emb"][sel].astype(np.float64)
    else:
        for f in FMS:
            fm[f] = np.load(f"{EMB}/mimic_{f}_emb.npz")["emb"].astype(np.float64)
    named_nobat = np.hstack([R_nobat, sani(rF), sani(mF[:, desc])])
    named_withbat = np.hstack([R, sani(rF), sani(mF[:, desc])])
    return named_nobat, named_withbat, fm, y


def gb(F, y):
    return cross_val_predict(HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                             l2_regularization=1.0, early_stopping=True, random_state=0),
                             sani(F), y, cv=5, method="predict_proba")[:, 1]


def lin(F, y):
    return cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                             sani(F), y, cv=5, method="predict_proba")[:, 1]


def boot_gap(pa, pb, y, rng):
    n = len(y); idx = [b for b in (rng.choice(n, n, replace=True) for _ in range(B)) if len(np.unique(y[b])) == 2]
    g = np.array([roc_auc_score(y[b], pa[b]) - roc_auc_score(y[b], pb[b]) for b in idx])
    return roc_auc_score(y, pa) - roc_auc_score(y, pb), np.percentile(g, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    for ds in ["code15", "mimic"]:
        nb, wb, fm, y = load(ds)
        p_nb, p_wb = gb(nb, y), gb(wb, y)
        print(f"\n=== {ds}: {len(y)} ECGs ===  GB-named NO-battery {roc_auc_score(y, p_nb):.3f} ({nb.shape[1]}d) | WITH-battery {roc_auc_score(y, p_wb):.3f} ({wb.shape[1]}d)")
        for f in FMS:
            pl, pg = lin(fm[f], y), gb(fm[f], y)
            best = pl if roc_auc_score(y, pl) >= roc_auc_score(y, pg) else pg
            g, ci = boot_gap(p_nb, best, y, rng)
            leak = "LEAK" if ds in LEAK[f] else "clean"
            v = "named WINS" if ci[0] > 0 else ("named>=FM" if ci[1] >= 0 else "FM beats")
            print(f"  no-battery GB-named - {f:11s}({leak}) bestFM {roc_auc_score(y, best):.3f}  {g:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]  {v}")
    print("\nBattery droppable if NO-battery ~ WITH-battery AND no-battery GB-named still beats the clean FMs (ecgfounder, ecg_fm).")


if __name__ == "__main__":
    main()
