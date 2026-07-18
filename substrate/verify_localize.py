"""Verify the residual-localization de-risk: is the battery~FM result real, or a biased-subset /
overfit / device-artifact fluke?

Fixes the three confounds of residual_localize.py:
  1. RANDOM cohort subset (not the earliest-era head-slice).
  2. Multi-seed AUROC with mean+/-std (not one split).
  3. Artifact control: (a) how decodable is era from the battery; (b) does the battery's mortality gain
     over the standard intervals SURVIVE adding era one-hots (real signal) or vanish (era/device proxy).

Reads raw waveforms for a random subset; caches the battery. CPU only.
Run:  sbatch --time=01:20:00 code/hpc/run_cpu.slurm substrate/verify_localize.py
"""
from __future__ import annotations
import io, os, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from gate import build_table                                             # noqa: E402
from residual_localize import feat                                       # noqa: E402
from core.config import MIMIC_INNER, mimic_zip                           # noqa: E402
from core.wfdb_io import read_mimic_from_zip                             # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
M = 14000


def auc(F, y, tr, te):
    sc = StandardScaler().fit(F[tr])
    return roc_auc_score(y[te], LogisticRegression(max_iter=3000).fit(sc.transform(F[tr]), y[tr]).predict_proba(sc.transform(F[te]))[:, 1])


def main():
    df, X = build_table()
    y = df["y"].to_numpy().astype(np.float32)
    npz = np.load(EMB, allow_pickle=False)
    iv = npz["intervals"][df["row"].to_numpy()].astype(np.float64)
    iv = np.where(np.isnan(iv), np.nanmedian(iv, 0), iv)
    era = pd.get_dummies(df["anchor_year_group"].astype(str)).to_numpy().astype(np.float64)
    zf = zipfile.ZipFile(mimic_zip())
    rl = pd.read_csv(io.BytesIO(zf.read(f"{MIMIC_INNER}/record_list.csv")), usecols=["study_id", "path"])
    df = df.merge(rl, on="study_id", how="left")
    paths = df["path"].to_numpy()
    era_lab = pd.Categorical(df["anchor_year_group"].astype(str)).codes

    rng = np.random.default_rng(0)
    sel = np.sort(rng.choice(len(df), min(M, len(df)), replace=False))    # RANDOM subset
    cache = Path(EMB).parent / f"battery_random_{M}.npz"
    if cache.exists():
        z = np.load(cache); B, okmask = z["B"], z["ok"]
        print(f"loaded cached random battery {cache.name}")
    else:
        B, okmask = [], []
        for c, i in enumerate(sel):
            try:
                B.append(feat(read_mimic_from_zip(zf, paths[i], 500))[0]); okmask.append(i)
            except Exception:
                pass
            if c % 1000 == 0:
                print(f"  waveform features {c}/{len(sel)}", flush=True)
        B, okmask = np.stack(B), np.array(okmask)
        np.savez(cache, B=B, ok=okmask)
    B = B.astype(np.float64)
    med = np.where(np.isfinite(np.nanmedian(np.where(np.isfinite(B), B, np.nan), 0)),
                   np.nanmedian(np.where(np.isfinite(B), B, np.nan), 0), 0.0)
    bad = ~np.isfinite(B); B[bad] = np.take(med, np.where(bad)[1])

    Xk, ivk, yk, erak, elab = X[okmask], iv[okmask], y[okmask], era[okmask], era_lab[okmask]
    print(f"random subset: {len(okmask)} ECGs, mortality {yk.mean():.3f}\n")

    sets = {"intervals": ivk, "battery": B, "intervals+battery": np.hstack([ivk, B]),
            "FM embedding": Xk, "intervals+era": np.hstack([ivk, erak]),
            "intervals+battery+era": np.hstack([ivk, B, erak])}
    res = {k: [] for k in sets}
    for s in range(5):
        rs = np.random.default_rng(s); p = rs.permutation(len(yk)); nte = len(yk) // 5
        te, tr = p[:nte], p[nte:]
        for k, F in sets.items():
            res[k].append(auc(F, yk, tr, te))
    print("=== multi-seed AUROC (mean +/- std, 5 seeds) ===")
    for k in sets:
        print(f"  {k:24s} {np.mean(res[k]):.3f} +/- {np.std(res[k]):.3f}")

    gap = np.mean(res["FM embedding"]) - np.mean(res["intervals"])
    b_gain = np.mean(res["intervals+battery"]) - np.mean(res["intervals"])
    b_over_era = np.mean(res["intervals+battery+era"]) - np.mean(res["intervals+era"])
    print(f"\nFM-vs-intervals gap {gap:+.3f} | battery gain over intervals {b_gain:+.3f} "
          f"| battery gain OVER era-control {b_over_era:+.3f}")

    dec = accuracy_score(elab, cross_val_predict(LogisticRegression(max_iter=1000), StandardScaler().fit_transform(B), elab, cv=3))
    print(f"\n[artifact] era decodable from battery: acc {dec:.3f} (chance {1/len(np.unique(elab)):.3f})")
    real = b_over_era >= 0.5 * b_gain and b_gain > 0.01
    print(f"VERDICT: battery signal is {'REAL (survives era control) -> flagship path live' if real else 'largely ERA/DEVICE ARTIFACT -> mirage'}")


if __name__ == "__main__":
    main()
