"""Experiments 1-2 of the nameability contribution: decompose each FM's per-patient prediction into a
NAMEABLE part (reconstructed from named+age concepts) + an un-nameable RESIDUAL, and test whether the
residual carries outcome signal.

  (1) Nameable reconstruction: fit g: named+age -> FM logit (out-of-fold ridge). R2 = how well named
      concepts reproduce the FM's own per-patient prediction (high => the FM's decision is nameable).
  (2) Un-nameable residual: r = FM_logit - g(named+age). AUROC(r -> outcome). Prediction: ~0.5 on CLEAN
      cohorts (no un-nameable signal) but >0.5 on LEAKED cohorts (memorization) -> the residual IS the
      leakage signature.

All out-of-fold (5-fold) to avoid circularity. CPU (cached emb + named). Leakage per the audited table.
Run: sbatch code/hpc/run_cpu.slurm substrate/nameability.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bootstrap_law import load_mimic, load_code15, FMS                  # noqa: E402 (torch-free loaders)
LEAK = {"ecgfounder": {"mimic": False, "code15": False},
        "hubert_ecg": {"mimic": True, "code15": True},
        "ecg_jepa": {"mimic": False, "code15": True}}


def oof_logit(F, y):
    return cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500)),
                             F, y, cv=5, method="decision_function")


def oof_reg(F, t):
    return cross_val_predict(make_pipeline(StandardScaler(), Ridge()), F, t, cv=5)


def main():
    for ds, loader in [("mimic", load_mimic), ("code15", load_code15)]:
        named, nage, y, fmemb = loader()
        auc_named = roc_auc_score(y, oof_logit(nage, y))
        print(f"\n=== {ds}: {len(y)} ECGs, prev {y.mean():.3f} | named+age AUROC {auc_named:.3f} ===")
        print(f"  {'FM':11s} {'leak':4s} {'R2(named->FM)':>13s} {'AUROC FM':>9s} {'AUROC resid':>12s}  interpretation")
        for fm in FMS:
            fm_logit = oof_logit(fmemb[fm], y)
            g = oof_reg(nage, fm_logit)                                  # nameable reconstruction of the FM logit
            r2 = r2_score(fm_logit, g)
            resid = fm_logit - g
            auc_fm = roc_auc_score(y, fm_logit)
            auc_r = roc_auc_score(y, resid)
            leak = "YES" if LEAK[fm][ds] else "no"
            interp = ("residual carries signal (un-nameable)" if auc_r > 0.55 else "residual ~ noise (fully nameable)")
            print(f"  {fm:11s} {leak:4s} {r2:13.3f} {auc_fm:9.3f} {auc_r:12.3f}  {interp}")
    print("\nExpectation: R2 high (FM's prediction is nameable); AUROC(resid) ~0.5 on CLEAN, >0.5 on LEAKED.")
    print("If so: the un-nameable residual carries outcome signal ONLY under pretraining leakage = memorization.")


if __name__ == "__main__":
    main()
