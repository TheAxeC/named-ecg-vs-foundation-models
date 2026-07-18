"""Reform on INCIDENT HEART FAILURE - the atrial/P-wave-driven outcome where the nameable ECG
features (which the FM decodes well) may actually carry the signal, so readable certificates could
hold at parity (unlike diffuse all-cause mortality).

Cohort (MIMIC): index ECG = first ECG per subject; HF = ICD-10 I50* or ICD-9 428* on any admission;
prevalent HF (a HF-coded admission at/before the index ECG) is EXCLUDED; y = 1 if a HF-coded
admission occurs AFTER the index ECG, else 0. (First pass: no horizon cap; right-censoring is a noted
limitation - subjects labelled 0 may develop HF beyond their follow-up.)

Then runs the identical reform analysis (baselines + lambda_free sweep of full/named AUROC +
named-fraction) via reform.analyze.

Run via SLURM:  sbatch code/hpc/run_cpu.slurm substrate/reform_hf.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "tier0"))
from gate import build_table                                             # noqa: E402
from reform import analyze                                              # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
HOSP = os.path.expanduser("~/data/mimic-iv/hosp")


def build_hf():
    df, X = build_table()                                                # df: subject_id, ecg_time, row (one ECG/subject)
    dx = pd.read_csv(f"{HOSP}/diagnoses_icd.csv.gz", usecols=["subject_id", "hadm_id", "icd_code", "icd_version"])
    code = dx["icd_code"].astype(str).str.strip()
    hf = dx[((dx["icd_version"] == 10) & code.str.startswith("I50")) |
            ((dx["icd_version"] == 9) & code.str.startswith("428"))][["subject_id", "hadm_id"]]
    adm = pd.read_csv(f"{HOSP}/admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime"])
    adm["admittime"] = pd.to_datetime(adm["admittime"], errors="coerce")
    hf = hf.merge(adm, on=["subject_id", "hadm_id"], how="inner")[["subject_id", "admittime"]]

    j = df[["subject_id", "ecg_time"]].merge(hf, on="subject_id", how="left")
    j["prev"] = j["admittime"] <= j["ecg_time"]
    j["fut"] = j["admittime"] > j["ecg_time"]
    agg = j.groupby("subject_id").agg(prev=("prev", "any"), fut=("fut", "any")).reset_index()
    df = df.merge(agg, on="subject_id", how="left")
    df["prev"] = df["prev"].fillna(False); df["fut"] = df["fut"].fillna(False)
    coh = df[~df["prev"]].copy()
    y = coh["fut"].astype(np.float32).to_numpy()
    Xc = X[coh.index.to_numpy()]

    npz = np.load(EMB, allow_pickle=False)
    names = [str(s) for s in npz["interval_names"]]
    iv = npz["intervals"][coh["row"].to_numpy()].astype(np.float64)
    iv = np.where(np.isnan(iv), np.nanmedian(iv, 0), iv)
    d = {n: iv[:, i] for i, n in enumerate(names)}
    derived = {"PR": d["qrs_onset"] - d["p_onset"], "P_dur": d["p_end"] - d["p_onset"],
               "QRS_dur": d["qrs_end"] - d["qrs_onset"], "QT": d["t_end"] - d["qrs_onset"]}
    F = np.column_stack([iv] + [derived[k] for k in derived]).astype(np.float32)
    print(f"incident-HF cohort: {len(df)} subjects, {int(df['prev'].sum())} prevalent-HF excluded, "
          f"{len(coh)} eligible, incident prevalence {y.mean():.3f} ({int(y.sum())} incident HF)")
    return Xc.astype(np.float32), y, F, names + list(derived)


if __name__ == "__main__":
    analyze(*build_hf())
