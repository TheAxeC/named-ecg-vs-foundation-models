"""Paired patient-bootstrap significance for the multi-FM law: for every FM x cohort x baseline
(named, named+age), is the FM's AUROC edge over the baseline real or noise? Out-of-fold (5-fold)
predictions per model, then a paired bootstrap (same resampled patients for FM and baseline) on the
AUROC gap -> point gap, 95% CI, and P(FM > baseline). Decides whether ECG-JEPA's clean-cohort (MIMIC)
edge is significant and confirms the CODE-15 exception, across all 3 FMs.

CPU (cached npz + emb). Run: sbatch code/hpc/run_cpu.slurm substrate/bootstrap_law.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from gate import build_table                                          # noqa: E402
from core.config import CANONICAL_LEADS                               # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb")
HOSP = os.path.expanduser("~/data/mimic-iv/hosp")
FMS = ["ecgfounder", "hubert_ecg", "ecg_jepa", "xecg", "ecg_fm"]
# leakage per the audited table (cohort the FM pretrained on = where its edge is memorization, not physiology)
LEAK = {"ecgfounder": set(), "hubert_ecg": {"mimic", "code15"}, "ecg_jepa": {"code15"},
        "xecg": {"code15"}, "ecg_fm": {"mimic"}}
B = 2000


def sani(A):
    A = A.astype(np.float64)
    med = np.where(np.isfinite(np.nanmedian(np.where(np.isfinite(A), A, np.nan), 0)),
                   np.nanmedian(np.where(np.isfinite(A), A, np.nan), 0), 0.0)
    bad = ~np.isfinite(A); A[bad] = np.take(med, np.where(bad)[1]); return A


def load_mimic():
    df, X = build_table()
    pat = pd.read_csv(f"{HOSP}/patients.csv.gz", usecols=["subject_id", "anchor_age"])
    df = df.merge(pat, on="subject_id", how="left")
    y = df["y"].to_numpy().astype(np.float32)
    age = df["anchor_age"].to_numpy(float); age = np.where(np.isfinite(age), age, np.nanmedian(age))
    iv = np.load(f"{EMB}/mimic_ecgfounder_500hz.npz")["intervals"][df["row"].to_numpy()].astype(float)
    iv = np.where(np.isnan(iv), np.nanmedian(iv, 0), iv)
    zb = np.load(f"{EMB}/battery_random_14000.npz"); Bt = sani(zb["B"]); ok = zb["ok"]
    named = np.hstack([iv[ok], Bt]); nage = np.hstack([age[ok][:, None], iv[ok], Bt])
    fmemb = {"ecgfounder": X[ok].astype(np.float64),
             "hubert_ecg": np.load(f"{EMB}/mimic_hubert_ecg_emb.npz")["emb"].astype(np.float64),
             "ecg_jepa": np.load(f"{EMB}/mimic_ecg_jepa_emb.npz")["emb"].astype(np.float64),
             "xecg": np.load(f"{EMB}/mimic_xecg_emb.npz")["emb"].astype(np.float64),
             "ecg_fm": np.load(f"{EMB}/mimic_ecg_fm_emb.npz")["emb"].astype(np.float64)}
    return named, nage, y[ok], fmemb


def load_code15():
    z = np.load(f"{EMB}/code15_ecgfounder_500hz.npz", allow_pickle=True)
    zi = np.load(f"{EMB}/code15_intervals.npz", allow_pickle=True); sel = zi["sel"]
    y = zi["y"].astype(np.float32); age = z["age"][sel].astype(float)
    named = np.hstack([sani(zi["intervals"]), sani(z["battery"][sel])])
    nage = np.hstack([age[:, None], sani(zi["intervals"]), sani(z["battery"][sel])])
    fmemb = {"ecgfounder": z["emb"][sel].astype(np.float64),
             "hubert_ecg": np.load(f"{EMB}/code15_hubert_ecg_emb.npz")["emb"][sel].astype(np.float64),
             "ecg_jepa": np.load(f"{EMB}/code15_ecg_jepa_emb.npz")["emb"][sel].astype(np.float64),
             "xecg": np.load(f"{EMB}/code15_xecg_emb.npz")["emb"][sel].astype(np.float64),
             "ecg_fm": np.load(f"{EMB}/code15_ecg_fm_emb.npz")["emb"][sel].astype(np.float64)}
    return named, nage, y, fmemb


def oof(F, y):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500))
    return cross_val_predict(pipe, F, y, cv=5, method="predict_proba")[:, 1]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["mimic", "code15", "both"], default="both")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cohorts = [("mimic", load_mimic), ("code15", load_code15)]
    if a.cohort != "both":
        cohorts = [c for c in cohorts if c[0] == a.cohort]
    for ds, loader in cohorts:
        named, nage, y, fmemb = loader()
        print(f"\n=== {ds}: {len(y)} ECGs, prevalence {y.mean():.3f} ===")
        preds = {"named": oof(named, y), "named+age": oof(nage, y)}
        for fm in FMS:
            preds[fm] = oof(fmemb[fm], y)
        n = len(y)
        boot = [rng.choice(n, n, replace=True) for _ in range(B)]
        boot = [b for b in boot if len(np.unique(y[b])) == 2]
        print(f"  {'FM':11s} {'leak':5s} {'base':9s} {'FM auc':>7s} {'base':>7s} {'gap':>7s} {'95% CI':>18s} {'P(FM>base)':>11s}")
        for fm in FMS:
            leak = "LEAK" if ds in LEAK[fm] else "clean"
            for base in ["named", "named+age"]:
                fa, ba = roc_auc_score(y, preds[fm]), roc_auc_score(y, preds[base])
                gaps = np.array([roc_auc_score(y[b], preds[fm][b]) - roc_auc_score(y[b], preds[base][b]) for b in boot])
                lo, hi = np.percentile(gaps, [2.5, 97.5])
                sig = "*" if lo > 0 else (" " if hi > 0 else "-")
                print(f"  {fm:11s} {leak:5s} {base:9s} {fa:7.3f} {ba:7.3f} {fa-ba:+7.3f}  [{lo:+.3f},{hi:+.3f}]{sig}  {np.mean(gaps > 0):11.3f}")
    print("\n* = 95% CI excludes 0 (FM significantly beats the baseline). 'LEAK' = FM pretrained on THIS cohort (edge = memorization).")
    print("The airtight claim needs: no 'clean' FM row significantly beats named+age. Watch ecg_fm/code15 (clean) + ecg_jepa/code15 (leak).")


if __name__ == "__main__":
    main()
