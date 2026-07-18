"""Phase A1 - the gate on the external certificate claim. The CODE-15 age-inclusive certificate was
degenerate at the MEDIAN (0 features), but median is dominated by the trivially-low-risk majority of a
healthy screening cohort (an empty certificate = "nothing elevates this patient's risk" is legitimate).
The reason that matters clinically is for AT-RISK patients. This recomputes certificate size STRATIFIED
by predicted risk on BOTH cohorts, using the fixed age-inclusive consensus models.

If at-risk (predicted-positive / top-decile / true-positive) certificates are small and meaningful on
CODE-15 too, the certificate contribution survives externally (reported per risk-stratum). If at-risk
patients also degenerate on CODE-15, the external certificate claim genuinely weakens - reported honestly.

CPU. Run:  sbatch code/hpc/run_cpu.slurm substrate/cert_riskstrat.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from gate import build_table                                           # noqa: E402
from core.config import CANONICAL_LEADS                                # noqa: E402
# NB: `from develop import cert_full` is done lazily inside diagnose() - develop imports torch, and the
# named-feature loaders (mimic/code15) must stay importable from the torch-free CPU env (e.g. multifm_law).
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb")
HOSP = os.path.expanduser("~/data/mimic-iv/hosp")
BNAMES = [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
MIMIC_IV = ["rr", "p_on", "p_end", "qrs_on", "qrs_end", "t_end", "p_ax", "qrs_ax", "t_ax"]
CODE_IV = ["rr", "pr", "p_dur", "qrs_dur", "qt"]
MIMIC_CONS = ["age", "rr", "aVR_hf", "II_mf", "V2_lf", "V1_hf", "I_hf", "V2_rms"]
CODE_CONS = ["age", "qt", "rr", "I_mf", "V1_hf", "V1_mf", "V4_lf", "III_lf"]


def sani(B):
    B = B.astype(np.float64)
    med = np.where(np.isfinite(np.nanmedian(np.where(np.isfinite(B), B, np.nan), 0)),
                   np.nanmedian(np.where(np.isfinite(B), B, np.nan), 0), 0.0)
    bad = ~np.isfinite(B); B[bad] = np.take(med, np.where(bad)[1]); return B


def mimic():
    df, X = build_table()
    pat = pd.read_csv(f"{HOSP}/patients.csv.gz", usecols=["subject_id", "anchor_age"])
    df = df.merge(pat, on="subject_id", how="left")
    y = df["y"].to_numpy().astype(np.float32)
    age = df["anchor_age"].to_numpy(float); age = np.where(np.isfinite(age), age, np.nanmedian(age))
    iv = np.load(f"{EMB}/mimic_ecgfounder_500hz.npz")["intervals"][df["row"].to_numpy()].astype(float)
    iv = np.where(np.isnan(iv), np.nanmedian(iv, 0), iv)
    zb = np.load(f"{EMB}/battery_random_14000.npz"); B = sani(zb["B"]); ok = zb["ok"]
    names = ["age"] + MIMIC_IV + BNAMES
    R = np.hstack([age[ok][:, None], iv[ok], B])
    return R, y[ok], names, MIMIC_CONS


def code15():
    z = np.load(f"{EMB}/code15_ecgfounder_500hz.npz", allow_pickle=True)
    zi = np.load(f"{EMB}/code15_intervals.npz", allow_pickle=True); sel = zi["sel"]
    names = ["age"] + CODE_IV + BNAMES
    R = np.hstack([z["age"][sel].astype(float)[:, None], sani(zi["intervals"]), sani(z["battery"][sel])])
    return R, zi["y"].astype(np.float32), names, CODE_CONS


def diagnose(tag, R, y, names, cons):
    from develop import cert_full                                      # lazy: needs torch (GPU/torch env only)
    idx = [names.index(c) for c in cons]
    F = R[:, idx]
    rng = np.random.default_rng(0); p = rng.permutation(len(y)); nte = len(y) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr]); Ftr, Fte = sc.transform(F[tr]), sc.transform(F[te])
    clf = LogisticRegression(max_iter=1500).fit(Ftr, y[tr])
    w, b = clf.coef_.squeeze(0), float(clf.intercept_[0])
    sizes, covs, _ = cert_full(Fte, Ftr, w, b, n_anchor=len(idx))
    logit = Fte @ w + b; yte = y[te]
    order = np.argsort(-logit)
    top10 = np.zeros(len(logit), bool); top10[order[:max(1, len(logit) // 10)]] = True
    strata = {"ALL": np.ones(len(logit), bool), "pred-positive (logit>0)": logit > 0,
              "top-10% risk": top10, "true positives": yte == 1}
    print(f"\n=== {tag} (features: {', '.join(cons)}) ===")
    print(f"  {'stratum':24s} {'n':>6s} {'med size':>9s} {'mean size':>10s} {'cov':>6s} {'size>=1':>8s}")
    for nm, m in strata.items():
        if m.sum() == 0:
            continue
        s = sizes[m]
        print(f"  {nm:24s} {int(m.sum()):6d} {np.median(s):9.0f} {s.mean():10.2f} {covs[m].mean():6.3f} {np.mean(s >= 1):8.2f}")


def main():
    for tag, loader in [("MIMIC", mimic), ("CODE-15", code15)]:
        R, y, names, cons = loader()
        diagnose(tag, R, y, names, cons)
    print("\nInterpretation: if at-risk strata (pred-positive / top-10% / true-pos) show median size >=1 "
          "on CODE-15, the empty-median was the trivially-low-risk majority and the certificate contribution "
          "SURVIVES externally (report per risk-stratum). If at-risk also ~0, the external certificate weakens.")


if __name__ == "__main__":
    main()
