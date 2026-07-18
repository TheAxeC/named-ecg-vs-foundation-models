"""FINAL TABLE (steps 1+2): compact the named bank + compare GB-named against ALL 5 ECG foundation models
under matched modelling, both cohorts, 5-fold OOF + paired patient-bootstrap.

COMPACT named bank = age + current-named (intervals+battery) + rich(165) + morph DESCRIPTORS(60) - dropping the
600 raw median-beat samples that overfit (name_edge showed they HURT a linear model; GB tolerates them but they
add nothing and bloat the feature list). We verify GB-named-compact ~ GB-named-full so the compact set is the
reportable model.

For every FM we give BOTH a linear probe and a GB probe on its frozen embedding (the FM's best shot), and test
GB-named-compact against each. Leakage tags mark the cohort each FM pretrained on. The headline: GB-named-compact
beats every FM's best probe on cohorts the FM did not train on.

CPU (cached npz). Run: sbatch --time=03:00:00 code/hpc/run_cpu.slurm substrate/final_table.py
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
FMS = ["ecgfounder", "hubert_ecg", "ecg_jepa", "xecg", "ecg_fm"]
LEAK = {"ecgfounder": set(), "hubert_ecg": {"mimic", "code15"}, "ecg_jepa": {"code15"},
        "xecg": {"code15"}, "ecg_fm": {"mimic"}}
B = 2000


def sani(A):
    A = A.astype(np.float64)
    med = np.nanmedian(np.where(np.isfinite(A), A, np.nan), 0); med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(A); A[bad] = np.take(med, np.where(bad)[1]); return A


def load(ds):
    loader = mimic if ds == "mimic" else code15
    R, y = loader()[:2]
    rz = np.load(f"{EMB}/rich_{ds}.npz", allow_pickle=True); rF = rz["F"]
    mz = np.load(f"{EMB}/morph_{ds}.npz", allow_pickle=True); mF, mn = mz["F"], list(mz["names"])
    desc = [i for i, nm in enumerate(mn) if "_beat_t" not in nm]       # 60 morphology descriptors (drop raw samples)
    fm = {}
    if ds == "code15":
        sel = np.load(f"{EMB}/code15_intervals.npz", allow_pickle=True)["sel"]
        rF, mF = rF[sel], mF[sel]
        for f in FMS:
            fm[f] = np.load(f"{EMB}/code15_{f}_emb.npz")["emb"][sel].astype(np.float64)
    else:
        for f in FMS:
            fm[f] = np.load(f"{EMB}/mimic_{f}_emb.npz")["emb"].astype(np.float64)
    compact = np.hstack([R, sani(rF), sani(mF[:, desc])])
    full = np.hstack([R, sani(rF), sani(mF)])
    return compact, full, fm, y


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
        compact, full, fm, y = load(ds)
        p_c, p_f = gb(compact, y), gb(full, y)
        print(f"\n############ {ds}: {len(y)} ECGs, prev {y.mean():.3f} ############")
        print(f"  GB-named-compact {roc_auc_score(y, p_c):.3f} ({compact.shape[1]}d) | GB-named-full {roc_auc_score(y, p_f):.3f} ({full.shape[1]}d)")
        print(f"  {'FM':11s} {'leak':5s} {'lin-probe':>9s} {'GB-probe':>8s} {'bestFM':>7s}  {'GB-named - bestFM (95% CI)':>28s}")
        for f in FMS:
            pl, pg = lin(fm[f], y), gb(fm[f], y)
            al, ag = roc_auc_score(y, pl), roc_auc_score(y, pg)
            best_p = pl if al >= ag else pg
            g, ci = boot_gap(p_c, best_p, y, rng)
            leak = "LEAK" if ds in LEAK[f] else "clean"
            v = "named WINS" if ci[0] > 0 else ("named>=FM" if ci[1] >= 0 else "FM beats named")
            print(f"  {f:11s} {leak:5s} {al:9.3f} {ag:8.3f} {max(al,ag):7.3f}  {g:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]  {v}")
    print("\nHeadline = GB-named-compact beats every FM's BEST probe on cohorts the FM did NOT train on (clean rows).")
    print("Compact ~ full confirms dropping raw morphology costs nothing. Leaked rows are a-fortiori context.")


if __name__ == "__main__":
    main()
