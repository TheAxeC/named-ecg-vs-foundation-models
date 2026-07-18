"""Fix the grounding weak-link from Tier-0-for-B.

Part 1 (upper bound): how well can EACH measured interval/axis be linearly decoded from the raw
ECGFounder embedding at all? (5-fold ridge R^2.) This ceilings what any anchor can achieve; anything
near 0 (e.g. qrs_axis) simply is not in the embedding and must be dropped as an anchor.

Part 2 (re-tune): retrain the concept substrate anchoring ONLY to the decodable intervals, sweeping
lambda_anchor, and re-check parity + grounding + certificate. Goal: raise grounding to 4/4 without
losing the parity or the tiny valid certificates.

Run:  ~/envs/hccnet/bin/python code/substrate/ground_probe.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tier0_b import load, certificate                                     # noqa: E402
SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(os.cpu_count() or 4)


class Sub(nn.Module):
    def __init__(self, d, K):
        super().__init__(); self.enc = nn.Linear(d, K); self.head = nn.Linear(K, 1)

    def forward(self, z):
        c = self.enc(z); return c, self.head(c).squeeze(1)


def train(Xtr, ytr, Atr_anchor, la, K=32, epochs=400, lc=2e-3):
    na = Atr_anchor.shape[1]
    m = Sub(Xtr.shape[1], K); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    z, y, a = torch.tensor(Xtr), torch.tensor(ytr), torch.tensor(Atr_anchor)
    for _ in range(epochs):
        opt.zero_grad(); c, logit = m(z)
        loss = (nn.functional.binary_cross_entropy_with_logits(logit, y)
                + la * ((c[:, :na] - a) ** 2).mean()
                + lc * (c * m.head.weight.squeeze(0)).abs().mean())
        loss.backward(); opt.step()
    return m.eval(), na


@torch.no_grad()
def cget(m, X):
    return m(torch.tensor(X))[0].numpy()


def r2(pred, true):
    return 1 - ((pred - true) ** 2).sum() / ((true - true.mean()) ** 2).sum()


def main():
    X, y, A, names = load()
    Xs = StandardScaler().fit_transform(X)

    print("=== Part 1: upper-bound linear decodability of each measured interval (5-fold ridge R^2) ===")
    ub = []
    for j, nm in enumerate(names):
        r = cross_val_score(Ridge(alpha=10.0), Xs, A[:, j], cv=5, scoring="r2").mean()
        ub.append(r); print(f"  {nm:12s} R^2 {r:.3f}")
    decodable = [j for j in range(len(names)) if ub[j] >= 0.30]
    print(f"-> anchor only to (R^2>=0.30): {[names[j] for j in decodable]}  "
          f"(dropped: {[names[j] for j in range(len(names)) if j not in decodable]})")

    rng = np.random.default_rng(SEED); idx = rng.permutation(len(y)); nte = len(y) // 5
    te, tr = idx[:nte], idx[nte:]
    zsc = StandardScaler().fit(X[tr]); Xtr, Xte = zsc.transform(X[tr]), zsc.transform(X[te])
    auc_dense = roc_auc_score(y[te], LogisticRegression(max_iter=2000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1])
    Aa_tr, Aa_te = A[tr][:, decodable], A[te][:, decodable]

    print(f"\n=== Part 2: re-tuned substrate (anchor to {len(decodable)} decodable intervals) | dense {auc_dense:.3f} ===")
    print(f"{'la':>4}  {'parity':>7} {'gap':>7}  {'ground_R2':>9}  {'cert_size':>9} {'coverage':>8}")
    for la in [1, 5, 20, 50]:
        m, na = train(Xtr, y[tr], Aa_tr, la=la)
        Ctr, Cte = cget(m, Xtr), cget(m, Xte)
        w = m.head.weight.detach().numpy().squeeze(0); b = float(m.head.bias)
        auc = roc_auc_score(y[te], 1 / (1 + np.exp(-(Cte @ w + b))))
        gr = float(np.mean([r2(Cte[:, i], Aa_te[:, i]) for i in range(na)]))
        sizes, covs = certificate(Cte, Ctr, w, b)
        print(f"{la:>4}  {auc:>7.3f} {auc_dense - auc:>+7.3f}  {gr:>9.3f}  {sizes.mean():>9.1f} {covs.mean():>8.3f}")

    print("\nRead: pick the largest lambda where parity gap stays <= ~0.02 and cert stays small; that is the "
          "4/4 config. If grounding cannot rise without breaking parity, the anchor set / map needs rethinking.")


if __name__ == "__main__":
    main()
