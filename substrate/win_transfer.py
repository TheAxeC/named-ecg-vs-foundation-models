"""TRANSPORTABILITY ARM (reviewer R1 W3): train on ONE cohort, test on the OTHER (both directions), so
"external" means a genuine cross-cohort transfer rather than a second within-cohort split. If a foundation
model's apparent edge is memorization / overfit to its pretraining distribution, then under a real
distribution shift a transparent physiology-grounded named model should transfer as well as, or better than,
a frozen FM embedding. This is the constructive form of the leakage story.

Common feature space, computed IDENTICALLY on both cohorts and NAME-ALIGNED = age + sex + the intersection of
the rich waveform features and the morphology descriptors (built by rich_features.py / morph_features.py on
both cohorts - the reproducible schema, NOT the dropped orphan battery cache). INTERVALS ARE EXCLUDED: MIMIC
uses machine_measurements, CODE-15 uses neurokit delineation, so the interval features are not comparable
across cohorts.

Equal modeling (matches paper.py): the transparent named model is gradient-boosted; each FM gets its BEST of
a linear and a boosted transfer probe (the paper's best-probe rule). Fair comparator = ECGFounder, the only
encoder clean on BOTH cohorts. Paired patient-bootstrap on the TEST cohort -> gap CI. The positive transfer
result = transparent named >= ECGFounder in BOTH directions (a transparent model transports at least as well
as a clean FM). Reports every representation both directions honestly, whatever the outcome.
CPU (cached npz). Run: sbatch --time=01:30:00 code/hpc/run_cpu.slurm substrate/win_transfer.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from paper import load_mimic, load_code15, sani, FMS, LEAK, MIMIC_IV   # noqa: E402
from results_io import write_results                                   # noqa: E402
B = 2000
CODE15_IV = ["rr", "pr", "p_dur", "qrs_dur", "qt"]
INTERVALS = set(MIMIC_IV) | set(CODE15_IV)     # excluded: interval features not comparable across cohorts


def transfer_gb(Ftr, ytr, Fte):
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, early_stopping=True, random_state=0).fit(sani(Ftr), ytr)
    return clf.predict_proba(sani(Fte))[:, 1]


def transfer_lin(Ftr, ytr, Fte):
    sc = StandardScaler().fit(sani(Ftr))
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(sani(Ftr)), ytr)
    return clf.predict_proba(sc.transform(sani(Fte)))[:, 1]


def best_fm(Ftr, ytr, Fte, yte):
    """Give the FM its best of a linear and a boosted transfer probe (paper.py best-probe rule)."""
    pl, pg = transfer_lin(Ftr, ytr, Fte), transfer_gb(Ftr, ytr, Fte)
    return pl if roc_auc_score(yte, pl) >= roc_auc_score(yte, pg) else pg


def reps(X, sex, fmemb, fms, ai):
    R = {"age": X[:, ai:ai + 1],
         "age+sex": np.hstack([X[:, ai:ai + 1], sex[:, None]]),
         "named(transparent)": X}                          # age+sex+rich-cap+morph-cap, name-aligned
    for f in fms:
        R[f] = fmemb[f]
        R[f"named+{f}"] = np.hstack([X, fmemb[f]])
    return R


def main():
    nm, names_m, fmm, ym, sexm = load_mimic()
    nc, names_c, fmc, yc, sexc = load_code15()
    names_m, names_c = list(names_m), list(names_c)
    # name-aligned common non-interval schema (order from MIMIC), present in BOTH cohorts
    setc = set(n for n in names_c if n not in INTERVALS)
    common = [n for n in names_m if n not in INTERVALS and n in setc]
    im = [names_m.index(n) for n in common]; ic = [names_c.index(n) for n in common]
    Xm = np.hstack([nm[:, im], sexm[:, None]]); Xc = np.hstack([nc[:, ic], sexc[:, None]])  # +sex covariate
    ai = common.index("age")                               # age column in the aligned block
    fms = [f for f in FMS if f in fmm and f in fmc]
    print(f"MIMIC n={len(ym)} prev {ym.mean():.3f} | CODE-15 n={len(yc)} prev {yc.mean():.3f} | "
          f"common named {Xm.shape[1]} feats (age+sex+rich-cap+morph-cap; intervals excluded) | FMs {fms}")

    Rm, Rc = reps(Xm, sexm, fmm, fms, ai), reps(Xc, sexc, fmc, fms, ai)
    rng = np.random.default_rng(0)
    order = ["age", "age+sex", "named(transparent)"] + fms + [f"named+{f}" for f in fms]
    res = {}

    for direction, (Rtr, ytr, Rte, yte, testname) in [
        ("MIMIC->CODE-15", (Rm, ym, Rc, yc, "code15")),
        ("CODE-15->MIMIC", (Rc, yc, Rm, ym, "mimic")),
    ]:
        n = len(yte)
        boot = [b for b in (rng.choice(n, n, replace=True) for _ in range(B)) if len(np.unique(yte[b])) == 2]
        preds = {}
        for k in order:
            if k in fms:
                preds[k] = best_fm(Rtr[k], ytr, Rte[k], yte)          # FM: best probe
            else:
                preds[k] = transfer_gb(Rtr[k], ytr, Rte[k])           # transparent / combined: GB
        base = preds["named(transparent)"]                            # transparent named = the reference
        a_base = float(roc_auc_score(yte, base))
        print(f"\n=== TRANSFER {direction} (test={testname}, {n} patients) ===")
        print(f"  {'representation':22s} {'AUROC':>7s}   {'vs transparent named (95% CI)':>30s}")
        dres = {"test": testname, "n": int(n), "prev": float(yte.mean()), "reps": []}
        for k in order:
            a = float(roc_auc_score(yte, preds[k]))
            if k == "named(transparent)":
                print(f"  {k:22s} {a:7.3f}   {'(reference)':>30s}")
                dres["reps"].append({"rep": k, "auroc": a, "delta": 0.0, "reference": True})
                continue
            gaps = np.array([roc_auc_score(yte[b], preds[k][b]) - roc_auc_score(yte[b], base[b]) for b in boot])
            lo, hi = np.percentile(gaps, [2.5, 97.5])
            tag = (" LEAK-test" if testname in LEAK.get(k, set()) else " clean") if k in fms else ""
            sig = "*" if lo > 0 else ("v" if hi < 0 else " ")         # * rep beats transparent; v transparent beats rep
            print(f"  {k:22s} {a:7.3f}   {a - a_base:+7.3f} [{lo:+.3f},{hi:+.3f}]{sig}{tag}")
            dres["reps"].append({"rep": k, "auroc": a, "delta": float(a - a_base), "ci": [float(lo), float(hi)],
                                 "sig": sig.strip(), "leaked": (k in fms and testname in LEAK.get(k, set())),
                                 "is_fm": k in fms})
        res[direction] = dres

    write_results("win_transfer", res)
    print("\nPOSITIVE TRANSFER = transparent 'named(transparent)' >= ECGFounder (clean both) in BOTH directions")
    print("('v' on an ecgfounder row = transparent significantly beats the clean FM under cross-cohort transfer;")
    print(" '*' on a named+FM row = the FM adds transferable signal beyond the named schema).")


if __name__ == "__main__":
    main()
