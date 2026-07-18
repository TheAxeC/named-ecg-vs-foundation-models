"""paper.py - regenerate every headline number from the committed builder-backed caches, ORPHAN-FREE.
Canonical named bank = age + intervals + rich(165) + morph-descriptors(60) - the redundant 60-d battery is
dropped (verify_nobattery.py: costs nothing, rich_features supersets it) so nothing here reads the un-buildable
battery_random_14000.npz. The MIMIC analysis subset is the self-selected set stored in raw_mimic.npz (see
build_raw_cache.py). Everything aligns to the raw-cache record order.

Produces, both cohorts, 5-fold OOF + paired patient-bootstrap, all deterministic (seed 0):
  (1) TABLE 1  - GB-named vs each FM's best probe (ECGFounder, HuBERT-ECG, ECG-JEPA, xECG, ECG-FM, ST-MEM);
  (2) DEMOGRAPHIC BASELINES - age-only and age+sex, and the ECG-specific increment = full-named minus age-only;
  (3) CALIBRATION + AUPRC of the named model (slope/intercept + Brier + average precision);
  (4) EQUIVALENCE - a pre-specified TOST margin on the AUROC difference for the tie verdicts, plus a
      Bonferroni family-wise re-check that every 'win' survives multiplicity;
  (5) TABLE 2  - the per-patient sufficient-reason certificate, with an age-in/age-out stratification that
      reports what the certificate names when it is NOT age.
CPU. Run standalone or as the final step of run_all.sh: sbatch --time=03:00:00 code/hpc/run_cpu.slurm substrate/paper.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.inspection import permutation_importance

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from gate import build_table                                          # noqa: E402
from core.config import CANONICAL_LEADS                               # noqa: E402
from results_io import write_results                                  # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb")
HOSP = os.path.expanduser("~/data/mimic-iv/hosp")
FMS = ["ecgfounder", "hubert_ecg", "ecg_jepa", "xecg", "ecg_fm", "st_mem"]
# Which cohort each encoder saw in PRETRAINING (documented per-encoder provenance; see the manuscript
# provenance table). code15-exposed = {hubert_ecg, ecg_jepa, xecg, st_mem} (four); mimic-exposed =
# {hubert_ecg, ecg_fm} (two). ECGFounder is clean on both. ST-MEM: Chapman+Ningbo+CODE-15 (Na et al., ICLR
# 2024) -> leaked code15, clean mimic. ECG-FM: MIMIC-IV-ECG + PhysioNet-2021 -> leaked mimic, clean code15.
LEAK = {"ecgfounder": set(), "hubert_ecg": {"mimic", "code15"}, "ecg_jepa": {"code15"},
        "xecg": {"code15"}, "ecg_fm": {"mimic"}, "st_mem": {"code15"}}
MIMIC_IV = ["rr", "p_on", "p_end", "qrs_on", "qrs_end", "t_end", "p_ax", "qrs_ax", "t_ax"]
B = 2000
M_EQ = 0.01              # pre-specified two-sided AUROC equivalence margin for the TOST tie verdict


def sani(A):
    A = A.astype(np.float64)
    med = np.nanmedian(np.where(np.isfinite(A), A, np.nan), 0); med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(A); A[bad] = np.take(med, np.where(bad)[1]); return A


def morph_desc(ds):
    mz = np.load(f"{EMB}/morph_{ds}.npz", allow_pickle=True); mn = list(mz["names"])
    keep = [i for i, nm in enumerate(mn) if "_beat_t" not in nm]
    return mz["F"], keep, [mn[i] for i in keep]


def load_mimic():
    ids = np.load(f"{EMB}/raw_mimic.npz")["ids"].astype(np.int64)     # self-selected analysis subset
    df, _ = build_table()
    pat = pd.read_csv(f"{HOSP}/patients.csv.gz", usecols=["subject_id", "anchor_age", "gender"])
    df = df.merge(pat, on="subject_id", how="left").drop_duplicates("study_id").set_index("study_id")
    d = df.loc[ids]                                                   # align to raw-cache order
    y = d["y"].to_numpy().astype(int)
    age = d["anchor_age"].to_numpy(float); age = np.where(np.isfinite(age), age, np.nanmedian(age))
    sex = (d["gender"].astype(str).str.upper().str.startswith("M")).to_numpy().astype(float)  # 1=male
    iv = np.load(f"{EMB}/mimic_ecgfounder_500hz.npz")["intervals"][d["row"].to_numpy()].astype(float)
    iv = np.where(np.isnan(iv), np.nanmedian(iv, 0), iv)
    rF = np.load(f"{EMB}/rich_mimic.npz", allow_pickle=True)["F"]
    mF, keep, mnames = morph_desc("mimic")
    fm = {f: np.load(f"{EMB}/mimic_{f}_emb.npz")["emb"].astype(np.float64) for f in FMS if Path(f"{EMB}/mimic_{f}_emb.npz").exists()}
    named = np.hstack([age[:, None], iv, sani(rF), sani(mF[:, keep])])
    names = ["age"] + MIMIC_IV + list(np.load(f"{EMB}/rich_mimic.npz", allow_pickle=True)["names"]) + mnames
    return named, np.array(names), fm, y, sex


def load_code15():
    zi = np.load(f"{EMB}/code15_intervals.npz", allow_pickle=True); sel = zi["sel"]
    z = np.load(f"{EMB}/code15_ecgfounder_500hz.npz", allow_pickle=True)
    y = zi["y"].astype(int); age = z["age"][sel].astype(float)
    sex = z["is_male"][sel].astype(float)                            # 1=male
    iv = sani(zi["intervals"])
    rF = np.load(f"{EMB}/rich_code15.npz", allow_pickle=True)["F"][sel]
    mF, keep, mnames = morph_desc("code15"); mF = mF[sel]
    fm = {f: np.load(f"{EMB}/code15_{f}_emb.npz")["emb"][sel].astype(np.float64) for f in FMS if Path(f"{EMB}/code15_{f}_emb.npz").exists()}
    named = np.hstack([age[:, None], iv, sani(rF), sani(mF[:, keep])])
    names = ["age"] + ["rr", "pr", "p_dur", "qrs_dur", "qt"] + list(np.load(f"{EMB}/rich_code15.npz", allow_pickle=True)["names"]) + mnames
    return named, np.array(names), fm, y, sex


def gb(F, y):
    return cross_val_predict(HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                             l2_regularization=1.0, early_stopping=True, random_state=0),
                             sani(F), y, cv=5, method="predict_proba")[:, 1]


def lin(F, y):
    return cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                             sani(F), y, cv=5, method="predict_proba")[:, 1]


def boot_gap_arr(pa, pb, y, rng):
    """Paired patient bootstrap on the AUROC difference; returns (point delta, raw gap array)."""
    n = len(y); idx = [b for b in (rng.choice(n, n, replace=True) for _ in range(B)) if len(np.unique(y[b])) == 2]
    g = np.array([roc_auc_score(y[b], pa[b]) - roc_auc_score(y[b], pb[b]) for b in idx])
    return roc_auc_score(y, pa) - roc_auc_score(y, pb), g


def boot_gap(pa, pb, y, rng):
    """Point delta plus the 95% CI ([2.5,97.5], head-to-head inference) AND the 90% CI
    ([5,95], the TOST equivalence interval)."""
    g0, g = boot_gap_arr(pa, pb, y, rng)
    return g0, np.percentile(g, [2.5, 97.5]), np.percentile(g, [5, 95])


def boot_ci(p, y, rng, pct):
    n = len(y); idx = [b for b in (rng.choice(n, n, replace=True) for _ in range(B)) if len(np.unique(y[b])) == 2]
    return np.percentile([roc_auc_score(y[b], p[b]) for b in idx], pct)


def calib(p, y):
    """Weak calibration: slope + intercept of a logistic recalibration on the model logit (slope 1 /
    intercept 0 = perfectly calibrated), plus the Brier score. AUROC is threshold-free, so this is the
    reliability half of the screening claim the reviewers asked for."""
    p = np.clip(p, 1e-6, 1 - 1e-6); logit = np.log(p / (1 - p))
    lr = LogisticRegression(max_iter=5000).fit(logit[:, None], y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0]), brier_score_loss(y, p)


def cert(F, names, y, rng, topk=40, mc=150, delta=0.90, npat=300):
    """Per-patient delta-sufficient certificate on a GB model over feature matrix F. Returns the held-out
    AUROC, the importance order, the per-patient certificate feature-index sets, and the length array.
    Completions of the unfixed features are drawn from the empirical TRAIN joint (row bootstrap of Xtr),
    NOT independent marginals - so sufficiency is certified against clinically plausible patients."""
    Xtr, Xte, ytr, yte = train_test_split(sani(F), y, test_size=0.3, random_state=0, stratify=y)
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, early_stopping=True, random_state=0).fit(Xtr, ytr)
    imp = permutation_importance(clf, Xte, yte, n_repeats=5, random_state=0, scoring="roc_auc", n_jobs=-1).importances_mean
    order = np.argsort(-imp); preds = clf.predict(Xte)
    idx = rng.choice(len(Xte), min(npat, len(Xte)), replace=False); sizes, sets = [], []
    for i in idx:
        S, cov = [], 0.0
        for j in order[:topk]:
            S.append(j); M = np.tile(Xte[i], (mc, 1)); free = [k for k in range(Xte.shape[1]) if k not in S]
            M[:, free] = Xtr[rng.integers(0, len(Xtr), mc)][:, free]      # empirical-joint completions
            cov = (clf.predict(M) == preds[i]).mean()
            if cov >= delta:
                break
        sizes.append(len(S)); sets.append(list(S))
    return roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]), imp, order, np.array(sizes), sets


def main():
    rng = np.random.default_rng(0)
    data = {ds: loader() for ds, loader in [("code15", load_code15), ("mimic", load_mimic)]}
    res = {"table1": {}, "baselines": {}, "calibration": {}, "tost": {}, "certificate": {}}

    print("###### TABLE 1: GB-named (compact, orphan-free) vs ECG foundation models ######")
    wins = []                                                        # (label, delta, ci95) for the multiplicity re-check
    for ds in ["code15", "mimic"]:
        named, names, fm, y, sex = data[ds]
        p_c = gb(named, y)
        gbn = float(roc_auc_score(y, p_c))
        print(f"\n{ds}: {len(y)} ECGs, prev {y.mean():.3f} | GB-named {gbn:.3f} ({named.shape[1]} named feats)")
        row = {"prev": float(y.mean()), "gb_named_auroc": gbn, "n_feats": int(named.shape[1]), "fms": []}
        for f in FMS:
            if f not in fm:
                print(f"  {f:11s} (embedding cache absent - run extract_fm.py --fm {f})"); continue
            pl, pg = lin(fm[f], y), gb(fm[f], y)
            best = pl if roc_auc_score(y, pl) >= roc_auc_score(y, pg) else pg
            g, ci, _ = boot_gap(p_c, best, y, rng)
            a_best = float(roc_auc_score(y, best))
            leak = "LEAK" if ds in LEAK[f] else "clean"
            v = "named WINS" if ci[0] > 0 else ("named>=FM" if ci[1] >= 0 else "FM beats named")
            if ci[0] > 0:
                wins.append((f"{ds}/{f}", g, ci))
            print(f"  {f:11s} {leak:5s} bestFM {a_best:.3f}  GB-named-FM {g:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]  {v}")
            row["fms"].append({"fm": f, "best_auroc": a_best, "delta": float(g),
                               "ci": [float(ci[0]), float(ci[1])], "leaked": ds in LEAK[f],
                               "verdict": "win" if ci[0] > 0 else ("tie" if ci[1] >= 0 else "loss")})
        res["table1"][ds] = row

    print("\n###### DEMOGRAPHIC BASELINES + ECG-specific increment (over age) ######")
    for ds in ["code15", "mimic"]:
        named, names, fm, y, sex = data[ds]
        p_c = gb(named, y)
        p_age = gb(named[:, :1], y)                                  # age-only
        p_as = gb(np.hstack([named[:, :1], sex[:, None]]), y)        # age+sex
        g_full_age, ci_fa, _ = boot_gap(p_c, p_age, y, rng)
        a_age, a_as, a_full = float(roc_auc_score(y, p_age)), float(roc_auc_score(y, p_as)), float(roc_auc_score(y, p_c))
        print(f"\n{ds}: age-only {a_age:.3f} | age+sex {a_as:.3f} | "
              f"full-named {a_full:.3f}")
        print(f"  ECG-specific increment (full-named - age-only) {g_full_age:+.3f} [{ci_fa[0]:+.3f},{ci_fa[1]:+.3f}]")
        res["baselines"][ds] = {"age_only": a_age, "age_sex": a_as, "full_named": a_full,
                                "ecg_increment": float(g_full_age), "ecg_increment_ci": [float(ci_fa[0]), float(ci_fa[1])]}

    print("\n###### CALIBRATION + AUPRC of the named model (both cohorts) ######")
    for ds in ["code15", "mimic"]:
        named, names, fm, y, sex = data[ds]
        p_c = gb(named, y)
        slope, icpt, brier = calib(p_c, y)
        auprc = float(average_precision_score(y, p_c))
        print(f"  {ds}: AUPRC {auprc:.3f} (prev {y.mean():.3f}) | "
              f"calibration slope {slope:.2f} intercept {icpt:+.2f} | Brier {brier:.4f}")
        res["calibration"][ds] = {"auprc": auprc, "prev": float(y.mean()), "slope": float(slope),
                                  "intercept": float(icpt), "brier": float(brier)}

    print("\n###### EQUIVALENCE (TOST) + MULTIPLICITY ######")
    # Classify each head-to-head: a 'win' must clear the Bonferroni family-wise CI; a 'tie' is TOST-tested
    # against a pre-specified equivalence margin M using the 90% CI (two one-sided tests at 5%).
    fam = []
    for ds in ["code15", "mimic"]:
        named, names, fm, y, sex = data[ds]
        p_c = gb(named, y)
        for f in FMS:
            if f not in fm:
                continue
            pl, pg = lin(fm[f], y), gb(fm[f], y)
            best = pl if roc_auc_score(y, pl) >= roc_auc_score(y, pg) else pg
            g, garr = boot_gap_arr(p_c, best, y, rng)
            fam.append((f"{ds}/{f}", g, garr))
    K = len(fam)
    a = 0.05 / K                                                    # Bonferroni family-wise two-sided level
    print(f"  pre-specified equivalence margin M = {M_EQ:.3f} AUROC; family K = {K} head-to-heads, "
          f"Bonferroni per-test alpha = {a:.4f}")
    res["tost"] = {"K": int(K), "alpha": float(a), "M": float(M_EQ), "entries": []}
    for label, g, garr in fam:
        ci95 = np.percentile(garr, [2.5, 97.5])
        cib = np.percentile(garr, [100 * a / 2, 100 * (1 - a / 2)])   # Bonferroni family-wise CI
        ci90 = np.percentile(garr, [5, 95])                          # TOST interval
        if ci95[0] > 0:                                             # nominal win -> re-check under Bonferroni
            surv = "survives Bonferroni" if cib[0] > 0 else "fails Bonferroni"
            print(f"  {label:16s} named-FM {g:+.3f}  95%CI [{ci95[0]:+.3f},{ci95[1]:+.3f}]  "
                  f"WIN; FWER CI [{cib[0]:+.3f},{cib[1]:+.3f}] {surv}")
            res["tost"]["entries"].append({"label": label, "delta": float(g), "class": "win",
                                           "ci95": [float(ci95[0]), float(ci95[1])], "fwer_ci": [float(cib[0]), float(cib[1])],
                                           "survives_bonferroni": bool(cib[0] > 0)})
        else:                                                        # tie -> TOST at margin M
            equiv = (ci90[0] > -M_EQ) and (ci90[1] < M_EQ)
            lead = "FM nominally ahead" if g < 0 else "named nominally ahead"
            print(f"  {label:16s} named-FM {g:+.3f}  90%CI [{ci90[0]:+.3f},{ci90[1]:+.3f}]  "
                  f"TIE, TOST {'EQUIVALENT (within +/-M)' if equiv else 'inconclusive'} ({lead})")
            res["tost"]["entries"].append({"label": label, "delta": float(g), "class": "tie",
                                           "ci90": [float(ci90[0]), float(ci90[1])], "tost_equivalent": bool(equiv), "lead": lead})

    print("\n###### TABLE 2: readability - compact GB-named certificate (MIMIC), age-stratified ######")
    named, names, _, y, sex = data["mimic"]
    age_idx = 0                                                     # age is column 0 in the named bank
    auc, imp, order, sizes, sets = cert(named, names, y, rng)
    frac_age = np.mean([age_idx in S for S in sets])
    print(f"held-out AUROC {auc:.3f}; per-patient delta=0.90 certificate: median {np.median(sizes):.0f}, "
          f"mean {sizes.mean():.1f}, p90 {np.percentile(sizes,90):.0f} features")
    print(f"  age appears in {frac_age:.2f} of certificates; top-10 named features:")
    for j in order[:10]:
        print(f"    {names[j]:22s} {imp[j]:+.4f}")
    # Age-excluded certificate: when the model may NOT use age, what does the certificate name, and at what cost?
    keep = [k for k in range(named.shape[1]) if k != age_idx]
    auc_na, imp_na, order_na, sizes_na, sets_na = cert(named[:, keep], names[keep], y, rng)
    named_no_age = np.array(names[keep])
    print(f"  age-EXCLUDED model: held-out AUROC {auc_na:.3f}; certificate median {np.median(sizes_na):.0f}, "
          f"mean {sizes_na.mean():.1f} features - the ECG measurements it names:")
    for j in order_na[:8]:
        print(f"    {named_no_age[j]:22s} {imp_na[j]:+.4f}")
    res["certificate"] = {
        "auc": float(auc), "median": float(np.median(sizes)), "mean": float(sizes.mean()),
        "p90": float(np.percentile(sizes, 90)), "frac_age": float(frac_age),
        "top10": [[str(names[j]), float(imp[j])] for j in order[:10]],
        "age_excluded": {"auc": float(auc_na), "median": float(np.median(sizes_na)), "mean": float(sizes_na.mean()),
                         "top8": [[str(named_no_age[j]), float(imp_na[j])] for j in order_na[:8]]}}

    write_results("paper", res)
    print("\n(numbers regenerate within seed noise vs the development run; the record subset is re-derived deterministically.)")
    print("(nonlinearity equal-modeling contrast + clean-FM ensemble increment use ECG-FM as the encoder; see contrasts.py.)")


if __name__ == "__main__":
    main()
