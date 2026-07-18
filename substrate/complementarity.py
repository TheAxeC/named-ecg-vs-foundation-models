"""complementarity.py - do the named model and each ECG-FM use the SAME information, or different?
Equal AUROC does not imply equal information; this measures the overlap directly. Both cohorts, all FMs,
5-fold OOF + paired patient-bootstrap:

  (1) COMPLEMENTARY INCREMENT (the decisive, conditional measure): AUROC(named (+) FM) - AUROC(named). If
      ~0, the FM is redundant given the named features; if > 0, the FM carries mortality signal the named
      features miss, CONDITIONAL on the named model.
  (2) RANK AGREEMENT: Spearman correlation of the per-patient named risk vs the FM risk (each FM's best
      probe). High rho => the two models rank the same patients (redundant), not different features.

(A feature-space orthogonal-residual probe was tried and DROPPED: linearly residualizing the FM against the
named features and re-probing for mortality is confounded - feature-orthogonal is not outcome-independent, so
the residual predicts through the same outcome pathway the named GB model already captures nonlinearly, and
overstates independence. The conditional increment (1) is the correct measure of complementary value.)

CPU (cached npz). Run: sbatch --time=03:00:00 code/hpc/run_cpu.slurm substrate/complementarity.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from paper import load_mimic, load_code15, gb, lin, boot_gap, FMS, LEAK   # noqa: E402
from results_io import write_results                                     # noqa: E402


def main():
    rng = np.random.default_rng(0)
    res = {}
    for ds, loader in [("code15", load_code15), ("mimic", load_mimic)]:
        named, names, fmd, y, sex = loader()
        p_named = gb(named, y); a_named = roc_auc_score(y, p_named)
        print(f"\n=== {ds}: {len(y)} ECGs, prev {y.mean():.3f} | GB-named {a_named:.3f} ===")
        print(f"  {'FM':11s} {'leak':5s} {'FMauc':>6s} {'(named+FM)-named [95% CI]':>28s} {'rank rho':>9s}")
        row = {"prev": float(y.mean()), "gb_named": float(a_named), "fms": []}
        for f in FMS:
            if f not in fmd:
                print(f"  {f:11s} (embedding cache absent)"); continue
            fm = fmd[f]
            pl, pg = lin(fm, y), gb(fm, y)
            p_fm = pl if roc_auc_score(y, pl) >= roc_auc_score(y, pg) else pg
            a_fm = roc_auc_score(y, p_fm)
            p_both = gb(np.hstack([named, fm]), y)                    # (1) conditional increment
            g, ci, _ = boot_gap(p_both, p_named, y, rng)
            rho = spearmanr(p_named, p_fm)[0]                         # (2) rank agreement
            leak = "LEAK" if ds in LEAK[f] else "clean"
            print(f"  {f:11s} {leak:5s} {a_fm:6.3f}  {g:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] {rho:9.3f}")
            row["fms"].append({"fm": f, "leaked": ds in LEAK[f], "fm_auc": float(a_fm), "increment": float(g),
                               "ci": [float(ci[0]), float(ci[1])], "rho": float(rho)})
        res[ds] = row
    write_results("complementarity", res)
    print("\nREADING: increment ~0 + high rho => FM redundant given named (same information for this endpoint).")
    print("         increment > 0 => FM carries a small complementary component the named features miss.")


if __name__ == "__main__":
    main()
