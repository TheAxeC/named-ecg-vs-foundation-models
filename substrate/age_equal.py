"""age_equal.py - the head-to-heads of Table I and Table III rerun at EQUAL non-waveform input.

The named bank carries patient age (and, in the transfer schema, sex) as exact columns, while a frozen FM
embedding carries only what the encoder kept from the waveform. Scoring the two as-is compares unequal
inputs. This script fits every FM arm twice on identical patients and folds:

    <fm>        = the frozen embedding                       (Table I / Table III as published)
    <fm>+cov    = the frozen embedding + the named arm's covariates (age within cohort; age + sex in transfer)

and reports named-minus-FM for both, with the same best-probe rule, the same 5-fold OOF protocol, the same
paired patient bootstrap and the same win/tie/loss verdict as paper.py and win_transfer.py. The first block
reproduces the published verdicts; the second is the equal-input comparison.

CPU (cached npz). Run from code/:
  sbatch --time=04:00:00 --mem=32G hpc/run_cpu.slurm substrate/age_equal.py
Writes code/results/age_equal.json.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from paper import load_mimic, load_code15, gb, lin, boot_gap, FMS, LEAK, MIMIC_IV     # noqa: E402
from win_transfer import transfer_gb, best_fm, INTERVALS                               # noqa: E402
from results_io import write_results                                                   # noqa: E402

B = 2000


def verdict(ci):
    return "win" if ci[0] > 0 else ("tie" if ci[1] >= 0 else "loss")


def best_oof(F, y):
    """paper.py best-probe rule: the higher-AUROC of a linear and a boosted 5-fold OOF probe."""
    pl, pg = lin(F, y), gb(F, y)
    return pl if roc_auc_score(y, pl) >= roc_auc_score(y, pg) else pg


def within(data, rng):
    out = {}
    for ds in ["code15", "mimic"]:
        named, names, fm, y, sex = data[ds]
        age = named[:, :1]                                           # age is column 0 of the named bank
        p_named = gb(named, y)
        a_named = float(roc_auc_score(y, p_named))
        print(f"\n=== WITHIN {ds}: n={len(y)} prev {y.mean():.3f} | GB-named {a_named:.3f} ===")
        print(f"  {'fm':11s} {'leak':5s} {'FM':>6s} {'named-FM':>26s} {'FM+age':>7s} {'named-(FM+age)':>26s} {'age lift':>8s}")
        rows = []
        for f in FMS:
            if f not in fm:
                print(f"  {f:11s} embedding cache absent"); continue
            p_fm = best_oof(fm[f], y)
            p_fma = best_oof(np.hstack([fm[f], age]), y)
            g0, ci0, _ = boot_gap(p_named, p_fm, y, rng)
            g1, ci1, _ = boot_gap(p_named, p_fma, y, rng)
            a0, a1 = float(roc_auc_score(y, p_fm)), float(roc_auc_score(y, p_fma))
            leak = "LEAK" if ds in LEAK[f] else "clean"
            print(f"  {f:11s} {leak:5s} {a0:6.3f} {g0:+.3f} [{ci0[0]:+.3f},{ci0[1]:+.3f}] {verdict(ci0):4s} "
                  f"{a1:7.3f} {g1:+.3f} [{ci1[0]:+.3f},{ci1[1]:+.3f}] {verdict(ci1):4s} {a1 - a0:+8.3f}")
            rows.append({"fm": f, "leaked": ds in LEAK[f],
                         "fm_auroc": a0, "delta": float(g0), "ci": [float(ci0[0]), float(ci0[1])], "verdict": verdict(ci0),
                         "fm_age_auroc": a1, "delta_age": float(g1), "ci_age": [float(ci1[0]), float(ci1[1])],
                         "verdict_age": verdict(ci1)})
        out[ds] = {"n": int(len(y)), "prev": float(y.mean()), "named_auroc": a_named, "fms": rows}
    return out


def transfer(data, rng):
    nm, names_m, fmm, ym, sexm = data["mimic"]
    nc, names_c, fmc, yc, sexc = data["code15"]
    names_m, names_c = list(names_m), list(names_c)
    setc = set(n for n in names_c if n not in INTERVALS)
    common = [n for n in names_m if n not in INTERVALS and n in setc]
    im = [names_m.index(n) for n in common]; ic = [names_c.index(n) for n in common]
    Xm = np.hstack([nm[:, im], sexm[:, None]]); Xc = np.hstack([nc[:, ic], sexc[:, None]])   # as win_transfer.py
    ai = common.index("age")
    covm = np.hstack([Xm[:, ai:ai + 1], sexm[:, None]]); covc = np.hstack([Xc[:, ai:ai + 1], sexc[:, None]])
    fms = [f for f in FMS if f in fmm and f in fmc]
    out = {}
    for direction, (Xtr, ytr, Ftr, Ctr, Xte, yte, Fte, Cte, test) in [
        ("MIMIC->CODE-15", (Xm, ym, fmm, covm, Xc, yc, fmc, covc, "code15")),
        ("CODE-15->MIMIC", (Xc, yc, fmc, covc, Xm, ym, fmm, covm, "mimic")),
    ]:
        p_named = transfer_gb(Xtr, ytr, Xte)
        a_named = float(roc_auc_score(yte, p_named))
        print(f"\n=== TRANSFER {direction}: test n={len(yte)} | named {a_named:.3f} ({Xtr.shape[1]} feats, incl. age+sex) ===")
        rows = []
        for f in fms:
            p_fm = best_fm(Ftr[f], ytr, Fte[f], yte)
            p_fmc = best_fm(np.hstack([Ftr[f], Ctr]), ytr, np.hstack([Fte[f], Cte]), yte)
            g0, ci0, _ = boot_gap(p_named, p_fm, yte, rng)
            g1, ci1, _ = boot_gap(p_named, p_fmc, yte, rng)
            a0, a1 = float(roc_auc_score(yte, p_fm)), float(roc_auc_score(yte, p_fmc))
            leak = "LEAK" if test in LEAK[f] else "clean"
            print(f"  {f:11s} {leak:5s} {a0:6.3f} {g0:+.3f} [{ci0[0]:+.3f},{ci0[1]:+.3f}] {verdict(ci0):4s} "
                  f"FM+age+sex {a1:6.3f} {g1:+.3f} [{ci1[0]:+.3f},{ci1[1]:+.3f}] {verdict(ci1):4s}")
            rows.append({"fm": f, "leaked": test in LEAK[f],
                         "fm_auroc": a0, "delta": float(g0), "ci": [float(ci0[0]), float(ci0[1])], "verdict": verdict(ci0),
                         "fm_cov_auroc": a1, "delta_cov": float(g1), "ci_cov": [float(ci1[0]), float(ci1[1])],
                         "verdict_cov": verdict(ci1)})
        out[direction] = {"test": test, "n": int(len(yte)), "named_auroc": a_named, "fms": rows}
    return out


def tally(rows, key):
    v = [r[key] for r in rows]
    return {k: v.count(k) for k in ["win", "tie", "loss"]}


def main():
    rng = np.random.default_rng(0)
    data = {"code15": load_code15(), "mimic": load_mimic()}
    res = {"within": within(data, rng), "transfer": transfer(data, rng)}

    allw = [r for ds in res["within"].values() for r in ds["fms"]]
    res["summary"] = {"within_as_published": tally(allw, "verdict"), "within_equal_input": tally(allw, "verdict_age")}
    print("\n###### SUMMARY (named vs each FM, both cohorts) ######")
    print(f"  as published (FM without age): {res['summary']['within_as_published']}")
    print(f"  equal input  (FM with age)   : {res['summary']['within_equal_input']}")
    for d, v in res["transfer"].items():
        print(f"  transfer {d}: as published {tally(v['fms'], 'verdict')} | equal input {tally(v['fms'], 'verdict_cov')}")
    write_results("age_equal", res)


if __name__ == "__main__":
    main()
