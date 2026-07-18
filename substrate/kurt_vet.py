"""V6_kurt artifact vet: V6_kurt dominates the readable model (w -1.66) and anchors most certificates.
Kurtosis is artifact-adjacent - a flatlined/lead-off or saturated or muscle-noisy recording has extreme
kurtosis. era-control cleared ERA, but recording QUALITY correlating with illness (sicker patients ->
noisier bedside ECGs) is a subtler confound. This vets it.

Re-reads the SAME random-14k waveforms and computes genuine per-record quality proxies for lead V6:
  flatline fraction (lead-off), ADC saturation fraction, >40 Hz muscle-noise power, baseline wander.
Then tests whether V6_kurt's mortality signal SURVIVES controlling for quality (the way the battery
survived era control):
  (1) correlation of V6_kurt with each quality proxy;
  (2) does V6_kurt residualized on quality still predict mortality;
  (3) does the 7-feature readable model keep its edge over a quality-proxies-only model.

Reads raw waveforms (CPU, ~1.5 h); caches the proxies.
Run:  sbatch --time=02:30:00 code/hpc/run_cpu.slurm substrate/kurt_vet.py
"""
from __future__ import annotations
import io, os, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, spearmanr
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
V6 = CANONICAL_LEADS.index("V6")
QN = ["flatline", "saturation", "hf_noise", "baseline_wander"]
NAMES = ["rr", "p_on", "p_end", "qrs_on", "qrs_end", "t_end", "p_ax", "qrs_ax", "t_ax"] + \
        [f"{ln}_{b}" for ln in CANONICAL_LEADS for b in ("lf", "mf", "hf", "rms", "kurt")]
CHOSEN = ["V6_kurt", "aVR_hf", "rr", "V1_lf", "II_mf", "p_on", "V6_rms"]


def quality(sig):
    x = sig[:, V6].astype(np.float64)
    dx = np.abs(np.diff(x)); rng = np.max(np.abs(x)) + 1e-9
    flat = float(np.mean(dx < 1e-4))
    sat = float(np.mean(np.abs(x) > 0.99 * rng))
    f, P = welch(x, fs=500, nperseg=512)
    hf = float(np.log(P[f > 40].sum() + 1e-12))
    bw = float(np.log(P[f < 0.5].sum() + 1e-12))
    return [flat, sat, hf, bw]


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

    qcache = Path(EMB).parent / f"quality_v6_{M}.npz"
    if qcache.exists():
        zq = np.load(qcache); Q, qok = zq["Q"], zq["ok"]
        print(f"loaded cached quality proxies {qcache.name}")
    else:
        Q, qok = [], []
        for c, i in enumerate(ok):                                        # the SAME records as the battery
            try:
                Q.append(quality(read_mimic_from_zip(zf, paths[i], 500))); qok.append(i)
            except Exception:
                Q.append([np.nan] * 4); qok.append(i)
            if c % 1000 == 0:
                print(f"  quality {c}/{len(ok)}", flush=True)
        Q, qok = np.array(Q, np.float64), np.array(qok)
        np.savez(qcache, Q=Q, ok=qok)
    Qm = np.where(np.isfinite(np.nanmedian(np.where(np.isfinite(Q), Q, np.nan), 0)),
                  np.nanmedian(np.where(np.isfinite(Q), Q, np.nan), 0), 0.0)
    qbad = ~np.isfinite(Q); Q[qbad] = np.take(Qm, np.where(qbad)[1])
    assert np.array_equal(qok, ok), "quality/battery record misalignment"

    v6k = B[:, CANONICAL_LEADS.index("V6") * 5 + 4]                        # V6_kurt column in the battery
    print(f"\nrandom 14k: {len(ok)} ECGs, mortality {yk.mean():.3f}\n")
    print("=== (1) V6_kurt vs recording-quality proxies (Spearman rho) ===")
    for qi, qn in enumerate(QN):
        print(f"  {qn:15s} rho {spearmanr(v6k, Q[:, qi]).correlation:+.3f}")

    print("\n=== (2) does V6_kurt survive quality control ===")
    a_raw, s_raw = auc_cv(v6k[:, None], yk)
    resid = v6k - LinearRegression().fit(StandardScaler().fit_transform(Q), v6k).predict(StandardScaler().fit_transform(Q))
    a_res, s_res = auc_cv(resid[:, None], yk)
    print(f"  V6_kurt alone            AUROC {a_raw:.3f} +/- {s_raw:.3f}")
    print(f"  V6_kurt | quality (resid) AUROC {a_res:.3f} +/- {s_res:.3f}   (retains {(a_res-0.5)/(a_raw-0.5)*100:.0f}% of signal)")

    print("\n=== (3) does the 7-feature readable model beat a quality-only model / survive quality covariates ===")
    idx = [NAMES.index(c) for c in CHOSEN]; F7 = R[:, idx]
    a_q, s_q = auc_cv(Q, yk)
    a_7, s_7 = auc_cv(F7, yk)
    a_7q, s_7q = auc_cv(np.hstack([F7, Q]), yk)
    print(f"  quality-only          {a_q:.3f} +/- {s_q:.3f}")
    print(f"  7-feature readable    {a_7:.3f} +/- {s_7:.3f}")
    print(f"  7-feature + quality   {a_7q:.3f} +/- {s_7q:.3f}   (gain over quality-only {a_7q-a_q:+.3f})")
    real = a_res >= 0.5 + 0.5 * (a_raw - 0.5) and (a_7 - a_q) > 0.03
    print(f"\nVERDICT: V6_kurt / readable model is {'REAL physiology (survives quality control) -> clean biomarker story' if real else 'QUALITY-CONFOUNDED -> re-anchor the certificate on the cleaner features (rr, p_on, band-powers)'}")


if __name__ == "__main__":
    main()
