"""Tier-0 gate for the FLTA federated direction: does a real cross-silo TRANSPORT GAP exist?

The federated "physiology-anchored invariant aggregation" idea only has a phenomenon to fix if a
plain model trained on some hospital-acquisition silos DROPS on a held-out silo. This is the exact
failure mode that killed the prior fed-faithful idea (shared physiology -> silos already align), so
we verify it FIRST, before building any method.

Setup (MIMIC-IV-ECG, runs on the cluster where the data lives):
- Features: frozen ECGFounder embeddings (20k sample), one ECG per subject (first by ecg_time).
- Outcome: 1-year all-cause mortality (dod within 365 d of the ECG; dod and ecg_time share the same
  per-subject de-identification shift, so their difference is valid).
- Silos: real acquisition metadata - device (cart_id) and era (anchor_year_group) - each tested.
- Signal: pooled in-distribution AUROC (5-fold CV) vs leave-one-silo-out (train on other silos,
  test on the held-out silo). Worst-silo LOSO drop = the transport gap.

GATE: worst-silo drop >= ~2-3 AUROC points -> phenomenon exists -> build the federated method.
      drop < 2 points on both silo schemes -> NO phenomenon -> re-scope (or pivot to direction B).

Run:  ~/envs/hccnet/bin/python code/tier0/gate.py
"""
from __future__ import annotations
import io, os, zipfile
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HOME = os.path.expanduser("~")
EMB = os.path.join(HOME, "data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
HOSP = os.path.join(HOME, "data/mimic-iv/hosp")
ZIP = os.environ.get("MIMIC_ECG_ZIP", os.path.join(HOME, "data/mimic-ecg/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip"))
INNER = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0"
MIN_SILO = 500          # min subjects for a cart to count as its own silo
SEED = 0


def build_table():
    z = np.load(EMB, allow_pickle=False)
    df = pd.DataFrame({"row": np.arange(len(z["study_id"])), "study_id": z["study_id"], "subject_id": z["subject_id"]})
    emb = z["emb"].astype(np.float32)
    zf = zipfile.ZipFile(ZIP)
    mm = pd.read_csv(io.BytesIO(zf.read(f"{INNER}/machine_measurements.csv")),
                     usecols=["study_id", "cart_id", "ecg_time"], low_memory=False)
    df = df.merge(mm, on="study_id", how="left")
    pat = pd.read_csv(f"{HOSP}/patients.csv.gz", usecols=["subject_id", "dod", "anchor_year_group"])
    df = df.merge(pat, on="subject_id", how="left")
    df["ecg_time"] = pd.to_datetime(df["ecg_time"], errors="coerce")
    df["dod"] = pd.to_datetime(df["dod"], errors="coerce")
    df = df[df["ecg_time"].notna()].copy()
    # one ECG per subject (first) to remove within-subject leakage across silos
    df = df.sort_values("ecg_time").drop_duplicates("subject_id", keep="first")
    d2d = (df["dod"] - df["ecg_time"]).dt.days
    df["y"] = ((d2d >= 0) & (d2d <= 365)).astype(int)
    X = emb[df["row"].to_numpy()]
    return df.reset_index(drop=True), X


def make_silos(df, key):
    if key == "cart_id":
        counts = df["cart_id"].value_counts()
        big = counts[counts >= MIN_SILO].index
        s = df["cart_id"].where(df["cart_id"].isin(big), other="__other__").astype(str)
    else:  # era
        s = df["anchor_year_group"].astype(str)
    return s


def pooled_cv_auroc(X, y):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs = []
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X[tr]), y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1]))
    return float(np.mean(aucs))


def loso(X, y, silo):
    rows = []
    for s in sorted(silo.unique()):
        if s == "__other__":
            continue
        te = (silo == s).to_numpy()
        tr = ~te
        if y[tr].sum() < 10 or y[te].sum() < 10 or (y[te] == 0).sum() < 10:
            rows.append((s, int(te.sum()), float(y[te].mean()), float("nan")))
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X[tr]), y[tr])
        auc = roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1])
        rows.append((s, int(te.sum()), float(y[te].mean()), float(auc)))
    return rows


def main():
    df, X = build_table()
    y = df["y"].to_numpy()
    print(f"subjects={len(df)}  1yr-mortality prevalence={y.mean():.3f} ({y.sum()} deaths)")
    pooled = pooled_cv_auroc(X, y)
    print(f"POOLED in-distribution AUROC (5-fold CV): {pooled:.3f}\n")
    for key in ["cart_id", "anchor_year_group"]:
        silo = make_silos(df, key)
        rows = loso(X, y, silo)
        valid = [r for r in rows if not np.isnan(r[3])]
        print(f"=== silos by {key}: {len(rows)} silos ({len(valid)} evaluable) ===")
        for s, n, prev, auc in rows:
            a = f"{auc:.3f}" if not np.isnan(auc) else "  n/a"
            print(f"  silo {str(s)[:18]:18s} n={n:5d} mort={prev:.3f}  held-out AUROC {a}")
        if valid:
            worst = min(r[3] for r in valid)
            mean = float(np.mean([r[3] for r in valid]))
            print(f"  -> pooled {pooled:.3f} | mean-LOSO {mean:.3f} | WORST-silo {worst:.3f} "
                  f"| worst drop {pooled - worst:+.3f}")
            verdict = "GATE PASS (phenomenon exists)" if (pooled - worst) >= 0.02 else "gate fail on this key"
            print(f"  -> {verdict}\n")


if __name__ == "__main__":
    main()
