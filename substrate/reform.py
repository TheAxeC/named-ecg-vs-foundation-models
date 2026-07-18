"""Reform: can the NAMED concepts be made SUFFICIENT for the prediction (readable certificates) at parity?

Full-dev v1 showed certificates are ~90% unnamed. This reform:
  1. EXPANDS the named set with derived clinical intervals (PR, P-duration, QRS-duration, QT) and keeps
     the ones the embedding actually decodes.
  2. Routes the prediction THROUGH the named concepts by suppressing the free-concept outcome weight
     (lambda_free), sweeping it to trace the tradeoff.
  3. Reports, per lambda_free: FULL AUROC, NAMED-ONLY AUROC (the readable prediction), named-fraction of
     the certificate, and grounding. Plus baselines: dense embedding, logistic on the full 9-measure
     readout, logistic on the decodable named subset.

Read: if named-only AUROC stays near dense (~0.74) as named-fraction -> 1, readable certificates are
achievable at parity (strong). If named-only AUROC collapses, readability costs accuracy (report the
tradeoff honestly).

Run via SLURM:  sbatch code/hpc/run_cpu.slurm substrate/reform.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "tier0"))
from gate import build_table                                             # noqa: E402
from ground_probe import Sub, cget, r2                                   # noqa: E402
from develop import cert_full                                           # noqa: E402
torch.set_num_threads(os.cpu_count() or 4)
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
K = 32


def load_raw():
    df, X = build_table()
    y = df["y"].to_numpy().astype(np.float32)
    npz = np.load(EMB, allow_pickle=False)
    iv = npz["intervals"][df["row"].to_numpy()].astype(np.float64)
    names = [str(s) for s in npz["interval_names"]]                       # rr,p_onset,p_end,qrs_onset,qrs_end,t_end,p_axis,qrs_axis,t_axis
    iv = np.where(np.isnan(iv), np.nanmedian(iv, 0), iv)
    d = {n: iv[:, i] for i, n in enumerate(names)}
    derived = {"PR": d["qrs_onset"] - d["p_onset"], "P_dur": d["p_end"] - d["p_onset"],
               "QRS_dur": d["qrs_end"] - d["qrs_onset"], "QT": d["t_end"] - d["qrs_onset"]}
    F = np.column_stack([iv] + [derived[k] for k in derived]).astype(np.float32)
    return X.astype(np.float32), y, F, names + list(derived)


def train2(Xtr, ytr, Anamed, lf, la=5.0, K=K, epochs=400):
    na = Anamed.shape[1]
    m = Sub(Xtr.shape[1], K); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    z, y, a = torch.tensor(Xtr), torch.tensor(ytr), torch.tensor(Anamed)
    for _ in range(epochs):
        opt.zero_grad(); c, logit = m(z)
        w = m.head.weight.squeeze(0)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit, y)
                + la * ((c[:, :na] - a) ** 2).mean()
                + lf * (w[na:] ** 2).mean())                              # route prediction through named concepts
        loss.backward(); opt.step()
    return m.eval(), na


def analyze(X, y, F, fn):
    Fs = StandardScaler().fit_transform(F)
    Xs = StandardScaler().fit_transform(X)
    print("candidate named features + linear decodability (5-fold ridge R^2):")
    ub = []
    for j, nm in enumerate(fn):
        r = cross_val_score(Ridge(alpha=10.0), Xs, Fs[:, j], cv=5, scoring="r2").mean()
        ub.append(r); print(f"  {nm:10s} R^2 {r:.3f}")
    dec = [j for j in range(len(fn)) if ub[j] >= 0.30]
    print(f"-> named anchor set (R^2>=0.30): {[fn[j] for j in dec]}\n")

    rng = np.random.default_rng(0); idx = rng.permutation(len(y)); nte = len(y) // 5
    te, tr = idx[:nte], idx[nte:]
    zsc = StandardScaler().fit(X[tr]); Xtr, Xte = zsc.transform(X[tr]), zsc.transform(X[te])
    Fsd = StandardScaler().fit(F[tr]); Ftr, Fte = Fsd.transform(F[tr]), Fsd.transform(F[te])

    def lr(Xt, Xe): return roc_auc_score(y[te], LogisticRegression(max_iter=2000).fit(Xt, y[tr]).predict_proba(Xe)[:, 1])
    print(f"baselines: dense-embedding {lr(Xtr, Xte):.3f} | full-9-readout {lr(Ftr[:, :9], Fte[:, :9]):.3f} "
          f"| decodable-named-only {lr(Ftr[:, dec], Fte[:, dec]):.3f}\n")

    print("=== reform: route prediction through named concepts (sweep lambda_free) ===")
    print(f"{'lf':>6}  {'full_AUROC':>10} {'named_AUROC':>11} {'named_frac':>10} {'ground_R2':>9} {'cert_size':>9}")
    for lf in [0.0, 0.03, 0.3, 3.0, 30.0]:
        m, na = train2(Xtr, y[tr], Ftr[:, dec], lf)
        Ctr, Cte = cget(m, Xtr), cget(m, Xte)
        w = m.head.weight.detach().numpy().squeeze(0); b = float(m.head.bias)
        full = roc_auc_score(y[te], 1 / (1 + np.exp(-(Cte @ w + b))))
        named = roc_auc_score(y[te], 1 / (1 + np.exp(-(Cte[:, :na] @ w[:na] + b))))
        sizes, covs, frac = cert_full(Cte, Ctr, w, b, na)
        gr = float(np.mean([r2(Cte[:, i], Fte[:, dec[i]]) for i in range(na)]))
        print(f"{lf:>6}  {full:>10.3f} {named:>11.3f} {frac:>10.3f} {gr:>9.3f} {sizes.mean():>9.1f}")
    print("\nRead: named_AUROC near dense as named_frac -> 1 => readable certificates at parity. If named_AUROC "
          "drops sharply, readability costs accuracy (a tradeoff to report honestly).")


def main():
    analyze(*load_raw())


if __name__ == "__main__":
    main()
