"""Full development v1 for the certified substrate (outcome: 1-yr mortality; MIMIC ECGFounder embeddings).

Produces the defensible numbers:
- multi-seed mean +/- std on all metrics (parity vs dense, beat-SAE, certificate size + coverage,
  grounding R^2), plus the NAMEABLE FRACTION of each certificate (share of the delta-sufficient
  reason that lands on anchored/named concepts vs free directions - the readable-certificate gap);
- ablations: no-anchor (grounding should collapse) and no-certifiability-regularizer (certificates
  should grow) - showing each objective term earns its place;
- certificate-size vs accuracy tradeoff (sweep the certifiability weight).

Run:  ~/envs/hccnet/bin/python code/substrate/develop.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import torch
from scipy.stats import norm
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tier0_b import load, train_sae                                       # noqa: E402
from ground_probe import Sub, train, cget, r2                             # noqa: E402
torch.set_num_threads(os.cpu_count() or 4)
RNG = np.random.default_rng(0)
K, LA, LC, DELTA = 32, 5.0, 2e-3, 0.95


def cert_full(Cte, Ctr, w, b, n_anchor, delta=DELTA):
    mu, var = Ctr.mean(0), Ctr.var(0) + 1e-8
    base = b + (w * mu).sum()
    sizes, covs, fracs = [], [], []
    for c in Cte:
        dev = w * (c - mu); order = np.argsort(-np.abs(dev)); pos = (c @ w + b) > 0
        fixed, kept, size, S = 0.0, (w ** 2 * var).copy(), 0, []
        for k in order:
            varR = kept.sum()
            prob = norm.cdf((base + fixed) / np.sqrt(varR)) if pos else norm.cdf(-(base + fixed) / np.sqrt(varR))
            if varR < 1e-9 or prob >= delta:
                break
            fixed += dev[k]; kept[k] = 0.0; size += 1; S.append(k)
        sizes.append(size)
        R = RNG.normal(mu, np.sqrt(var), (150, len(w))); R[:, S] = c[S]
        covs.append(float(np.mean(((R @ w + b) > 0) == pos)))
        if size:
            fracs.append(np.mean([s < n_anchor for s in S]))
    return np.array(sizes), np.array(covs), (float(np.mean(fracs)) if fracs else float("nan"))


def run(X, y, A, anchor_idx, la, lc, seed):
    rng = np.random.default_rng(seed); idx = rng.permutation(len(y)); nte = len(y) // 5
    te, tr = idx[:nte], idx[nte:]
    torch.manual_seed(seed)
    zsc = StandardScaler().fit(X[tr]); Xtr, Xte = zsc.transform(X[tr]), zsc.transform(X[te])
    Aa_tr, Aa_te = A[tr][:, anchor_idx], A[te][:, anchor_idx]
    dense = roc_auc_score(y[te], LogisticRegression(max_iter=2000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1])
    m, na = train(Xtr, y[tr], Aa_tr if len(anchor_idx) else np.zeros((len(tr), 0), np.float32), la=la, K=K, lc=lc)
    Ctr, Cte = cget(m, Xtr), cget(m, Xte)
    w = m.head.weight.detach().numpy().squeeze(0); b = float(m.head.bias)
    auc = roc_auc_score(y[te], 1 / (1 + np.exp(-(Cte @ w + b))))
    gr = float(np.mean([r2(Cte[:, i], Aa_te[:, i]) for i in range(na)])) if na else float("nan")
    sizes, covs, frac = cert_full(Cte, Ctr, w, b, na)
    return dict(dense=dense, auc=auc, ground=gr, size=sizes.mean(), cov=covs.mean(), named=frac)


def main():
    X, y, A, names = load()
    Xs = StandardScaler().fit_transform(X)
    dec = [j for j in range(len(names)) if cross_val_score(Ridge(alpha=10.0), Xs, A[:, j], cv=5, scoring="r2").mean() >= 0.30]
    print(f"outcome=1yr-mortality  anchors={[names[j] for j in dec]}")

    print("\n=== main config (la=5, lc=2e-3), 5 seeds ===")
    R = [run(X, y, A, dec, LA, LC, s) for s in range(5)]
    def ms(k): return f"{np.mean([r[k] for r in R]):.3f} +/- {np.std([r[k] for r in R]):.3f}"
    print(f"  parity     substrate {ms('auc')}  | dense {ms('dense')}")
    print(f"  certify    size {ms('size')}  coverage {ms('cov')}")
    print(f"  NAMED-frac of certificate {ms('named')}   <- share of the sufficient reason that is a named concept")
    print(f"  grounding  R^2 {ms('ground')}")
    sae = None
    Xtr = StandardScaler().fit_transform(X)
    m = train_sae(Xtr[:len(X) * 4 // 5])
    with torch.no_grad():
        Str, Ste = m.code(torch.tensor(Xtr[:len(X) * 4 // 5])).numpy(), m.code(torch.tensor(Xtr[len(X) * 4 // 5:])).numpy()
    sae = roc_auc_score(y[len(X) * 4 // 5:], LogisticRegression(max_iter=2000).fit(Str, y[:len(X) * 4 // 5]).predict_proba(Ste)[:, 1])
    print(f"  beat-SAE   plain TopK-SAE {sae:.3f}  | substrate - SAE {np.mean([r['auc'] for r in R]) - sae:+.3f}")

    print("\n=== ablations (3 seeds) ===")
    for name, kw in [("no-anchor (la=0)", dict(anchor_idx=[], la=0.0, lc=LC)),
                     ("no-cert   (lc=0)", dict(anchor_idx=dec, la=LA, lc=0.0))]:
        Ra = [run(X, y, A, kw["anchor_idx"], kw["la"], kw["lc"], s) for s in range(3)]
        print(f"  {name}: parity {np.mean([r['auc'] for r in Ra]):.3f}  grounding "
              f"{np.mean([r['ground'] for r in Ra]):.3f}  cert-size {np.mean([r['size'] for r in Ra]):.1f}")

    print("\n=== certificate-size vs accuracy (certifiability weight sweep, seed 0) ===")
    for lc in [0.0, 1e-3, 5e-3, 2e-2]:
        r = run(X, y, A, dec, LA, lc, 0)
        print(f"  lc={lc:<6}  AUROC {r['auc']:.3f}  cert-size {r['size']:.1f}  named-frac {r['named']:.3f}")


if __name__ == "__main__":
    main()
