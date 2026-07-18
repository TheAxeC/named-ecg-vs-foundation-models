"""Option 1 (Axel, 2026-07-08): re-anchor the certificate on an elevated-risk stratum instead of the
arbitrary prob>0.5 boundary, which is the wrong anchor for a 1-14% mortality outcome (clinical risk
models use risk strata, not 0.5). The certificate now answers "why is this patient in the elevated-risk
stratum?".

PRE-COMMITTED before running (no tuning-until-it-passes):
  - threshold theta = top-decile (90th percentile) of predicted risk on the TRAIN set (primary);
    80th percentile reported as robustness only.
  - applied IDENTICALLY to MIMIC and CODE-15, same consensus models.
  - SUCCESS = elevated-risk-stratum certificate median size >= 1 AND coverage >= 0.95 on BOTH cohorts.
  - if CODE-15's elevated stratum still degenerates (median 0), this FAILED - reported honestly, no re-tuning.

Mechanically identical to cert_full with the intercept shifted by -theta (decision boundary moved to the
risk-stratum cutoff); nothing else changes.

CPU. Run:  sbatch code/hpc/run_cpu.slurm substrate/cert_riskanchor.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from develop import cert_full                                          # noqa: E402
from cert_riskstrat import mimic, code15                              # noqa: E402  (shared loaders + consensus)

PRIMARY_PCT = 90                                                       # pre-committed primary anchor (top decile)


def run(tag, R, y, names, cons):
    idx = [names.index(c) for c in cons]; F = R[:, idx]
    rng = np.random.default_rng(0); p = rng.permutation(len(y)); nte = len(y) // 5
    te, tr = p[:nte], p[nte:]
    sc = StandardScaler().fit(F[tr]); Ftr, Fte = sc.transform(F[tr]), sc.transform(F[te])
    clf = LogisticRegression(max_iter=1500).fit(Ftr, y[tr])
    w, b = clf.coef_.squeeze(0), float(clf.intercept_[0])
    logit_tr, logit_te = Ftr @ w + b, Fte @ w + b
    print(f"\n=== {tag}  (consensus: {', '.join(cons)}) ===")
    out = {}
    for pct in (PRIMARY_PCT, 80):
        theta = float(np.percentile(logit_tr, pct))
        sizes, covs, _ = cert_full(Fte, Ftr, w, b - theta, n_anchor=len(idx))   # boundary shifted to theta
        elev = logit_te >= theta
        s, c = sizes[elev], covs[elev]
        tag2 = "PRIMARY top-decile" if pct == PRIMARY_PCT else "robustness top-20%"
        print(f"  [{tag2}] elevated stratum n={int(elev.sum())}: median {np.median(s):.0f}, mean {s.mean():.2f}, "
              f"coverage {c.mean():.3f}, size>=1 {np.mean(s >= 1):.2f}")
        if pct == PRIMARY_PCT:
            out = dict(med=float(np.median(s)), cov=float(c.mean()), n=int(elev.sum()))
    return out


def main():
    res = {}
    for tag, loader in [("MIMIC", mimic), ("CODE-15", code15)]:
        R, y, names, cons = loader()
        res[tag] = run(tag, R, y, names, cons)
    ok = all(r["med"] >= 1 and r["cov"] >= 0.95 for r in res.values())
    print("\n=== PRE-COMMITTED VERDICT (top-decile anchor, both cohorts median>=1 & cov>=0.95) ===")
    for k, r in res.items():
        print(f"  {k:8s} median {r['med']:.0f}, coverage {r['cov']:.3f}  ({'PASS' if r['med'] >= 1 and r['cov'] >= 0.95 else 'FAIL'})")
    print(f"VERDICT: risk-anchored certificate {'TRANSFERS externally -> certificate contribution survives cross-cohort' if ok else 'still degenerate externally -> certificate is MIMIC-internal, report honestly (Option 2 fallback)'}")


if __name__ == "__main__":
    main()
