"""hf band-power vet (the loose thread): the consensus kurtosis-free model uses aVR_hf and V1_hf -
high-frequency band-powers, and >40 Hz is exactly where muscle/EMG noise lives, so they could carry a
quality confound like V6_kurt did. This vets them PER LEAD (the kurt vet only did V6).

Re-reads the SAME random-14k waveforms and computes per-lead quality proxies for aVR and V1 (flatline,
saturation, >40 Hz muscle noise, baseline wander). Then:
  (1) correlate aVR_hf / V1_hf / V1_lf with their own lead's quality proxies;
  (2) residualize aVR_hf and V1_hf on their lead quality and check the consensus model KEEPS parity;
  (3) does the consensus model survive adding all aVR+V1 quality proxies as covariates.

Reads raw waveforms (CPU, ~1.5 h); caches the proxies. Run ALONE.
Run:  sbatch --time=02:30:00 code/hpc/run_cpu.slurm substrate/hf_vet.py
"""
from __future__ import annotations
import io, os, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from gate import build_table                                             # noqa: E402
from core.config import MIMIC_INNER, mimic_zip, CANONICAL_LEADS          # noqa: E402
from core.wfdb_io import read_mimic_from_zip                             # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
CACHE = os.path.expanduser("~/data/ecg-readable-substrate/emb/battery_random_14000.npz")
M = 14000
LEADS = ["aVR", "V1"]                                                     # leads whose band-powers are in the model
QN = ["flatline", "saturation", "hf_noise", "baseline_wander"]
NAMES = ["rr", "p_on", "p_end", "qrs_on", "qrs_end", "t_end", "p_ax", "qrs_ax", "t_ax"] + \
        [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
CONSENSUS = ["rr", "aVR_hf", "II_mf", "V1_lf", "p_on", "qrs_end", "V1_hf"]
VET = ["aVR_hf", "V1_hf", "V1_lf"]                                        # features to residualize/inspect


def quality_lead(sig, li):
    x = sig[:, li].astype(np.float64)
    dx = np.abs(np.diff(x)); rng = np.max(np.abs(x)) + 1e-9
    f, P = welch(x, fs=500, nperseg=512)
    return [float(np.mean(dx < 1e-4)), float(np.mean(np.abs(x) > 0.99 * rng)),
            float(np.log(P[f > 40].sum() + 1e-12)), float(np.log(P[f < 0.5].sum() + 1e-12))]


def auc_cv(F, y, seeds=5):
    out = []
    for s in range(seeds):
        rs = np.random.default_rng(s); p = rs.permutation(len(y)); nte = len(y) // 5
        te, tr = p[:nte], p[nte:]
        sc = StandardScaler().fit(F[tr])
        out.append(roc_auc_score(y[te], LogisticRegression(max_iter=1500).fit(sc.transform(F[tr]), y[tr]).predict_proba(sc.transform(F[te]))[:, 1]))
    return np.mean(out), np.std(out)


def main():
    df, X = build_table()
    y = df["y"].to_numpy().astype(np.float32)
    npz = np.load(EMB, allow_pickle=False)
    iv = npz["intervals"][df["row"].to_numpy()].astype(np.float64)
    iv = np.where(np.isnan(iv), np.nanmedian(iv, 0), iv)
    z = np.load(CACHE); B, ok = z["B"].astype(np.float64), z["ok"]
    med = np.where(np.isfinite(np.nanmedian(np.where(np.isfinite(B), B, np.nan), 0)),
                   np.nanmedian(np.where(np.isfinite(B), B, np.nan), 0), 0.0)
    bad = ~np.isfinite(B); B[bad] = np.take(med, np.where(bad)[1])
    R = np.hstack([iv[ok], B]); yk = y[ok]

    zf = zipfile.ZipFile(mimic_zip())
    rl = pd.read_csv(io.BytesIO(zf.read(f"{MIMIC_INNER}/record_list.csv")), usecols=["study_id", "path"])
    df = df.merge(rl, on="study_id", how="left"); paths = df["path"].to_numpy()
    lidx = [CANONICAL_LEADS.index(l) for l in LEADS]

    qcache = Path(EMB).parent / f"quality_avr_v1_{M}.npz"
    if qcache.exists():
        zq = np.load(qcache); Q, qok = zq["Q"], zq["ok"]
        print(f"loaded cached per-lead quality {qcache.name}")
    else:
        Q, qok = [], []
        for c, i in enumerate(ok):
            try:
                sig = read_mimic_from_zip(zf, paths[i], 500)
                Q.append(np.concatenate([quality_lead(sig, li) for li in lidx])); qok.append(i)
            except Exception:
                Q.append([np.nan] * (4 * len(LEADS))); qok.append(i)
            if c % 1000 == 0:
                print(f"  quality {c}/{len(ok)}", flush=True)
        Q, qok = np.array(Q, np.float64), np.array(qok)
        np.savez(qcache, Q=Q, ok=qok)
    Qm = np.where(np.isfinite(np.nanmedian(np.where(np.isfinite(Q), Q, np.nan), 0)),
                  np.nanmedian(np.where(np.isfinite(Q), Q, np.nan), 0), 0.0)
    qbad = ~np.isfinite(Q); Q[qbad] = np.take(Qm, np.where(qbad)[1])
    assert np.array_equal(qok, ok), "quality/battery misalignment"
    qcol = {f"{l}_{qn}": 4 * k + qi for k, l in enumerate(LEADS) for qi, qn in enumerate(QN)}

    print(f"\nrandom 14k: {len(ok)} ECGs, mortality {yk.mean():.3f}\n")
    print("=== (1) band-power features vs their OWN lead's quality proxies (Spearman rho) ===")
    lead_of = {"aVR_hf": "aVR", "V1_hf": "V1", "V1_lf": "V1"}
    for fn in VET:
        v = R[:, NAMES.index(fn)]; l = lead_of[fn]
        cors = "  ".join(f"{qn} {spearmanr(v, Q[:, qcol[f'{l}_{qn}']]).correlation:+.2f}" for qn in QN)
        print(f"  {fn:8s} ({l}):  {cors}")

    print("\n=== (2) residualize aVR_hf & V1_hf on their lead quality -> does the consensus model keep parity ===")
    Rr = R.copy()
    for fn in ["aVR_hf", "V1_hf"]:
        l = lead_of[fn]; Ql = Q[:, [qcol[f"{l}_{qn}"] for qn in QN]]
        v = R[:, NAMES.index(fn)]
        Rr[:, NAMES.index(fn)] = v - LinearRegression().fit(StandardScaler().fit_transform(Ql), v).predict(StandardScaler().fit_transform(Ql))
    idx = [NAMES.index(c) for c in CONSENSUS]
    fm = auc_cv(X[ok], yk)
    a0, s0 = auc_cv(R[:, idx], yk)
    a1, s1 = auc_cv(Rr[:, idx], yk)
    print(f"  consensus model (raw)              {a0:.3f} +/- {s0:.3f}")
    print(f"  consensus model (hf residualized)  {a1:.3f} +/- {s1:.3f}   (retains {(a1-0.5)/(a0-0.5)*100:.0f}% ; FM {fm[0]:.3f})")

    print("\n=== (3) does the consensus model survive adding aVR+V1 quality covariates ===")
    a_q, s_q = auc_cv(Q, yk)
    a_cq, s_cq = auc_cv(np.hstack([R[:, idx], Q]), yk)
    print(f"  quality-only            {a_q:.3f} +/- {s_q:.3f}")
    print(f"  consensus + quality     {a_cq:.3f} +/- {s_cq:.3f}   (gain over quality-only {a_cq-a_q:+.3f})")
    clean = a1 >= 0.5 + 0.9 * (a0 - 0.5) and (a_cq - a_q) > 0.05
    print(f"\nVERDICT: hf band-powers are {'CLEAN (parity survives residualizing hf on lead quality; model not quality-driven) -> loose thread closed' if clean else 'QUALITY-CONFOUNDED like V6_kurt -> re-select without hf band-powers'}")


if __name__ == "__main__":
    main()
