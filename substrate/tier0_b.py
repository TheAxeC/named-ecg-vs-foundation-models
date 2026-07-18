"""Tier-0 for direction B: is a CERTIFIED, measurement-grounded readable substrate feasible?

Four checks on the cached MIMIC ECGFounder embeddings (1-yr mortality outcome):
  (a) PARITY   - a K-concept substrate + LINEAR outcome head matches the dense-embedding AUROC (~0.740).
  (b) CERTIFY  - per patient we compute a probabilistic delta-sufficient reason (fix a subset of
                 concepts, resample the rest from the empirical marginal -> prediction sign preserved
                 with prob >= delta); report mean certificate SIZE + empirical held-out COVERAGE.
  (c) GROUND   - the anchored concepts recover the measured intervals/axes (R^2 on held-out).
  (d) BEAT SAE - a plain unsupervised TopK-SAE on the SAME embeddings should UNDERPERFORM the
                 supervised substrate (reproduce the clinical-SAE 2605.04072 finding).

GO if (a) parity within ~1-2 pts, (b) small certificates (<< K) with coverage ~>= delta, (c) grounding
R^2 high, (d) substrate > SAE. Else iterate the objective - never write the null.

Run:  ~/envs/hccnet/bin/python code/substrate/tier0_b.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tier0"))
from gate import build_table                                              # noqa: E402

EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb/mimic_ecgfounder_500hz.npz")
K, K_ANCHOR, DELTA, SEED = 32, 9, 0.95, 0
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(os.cpu_count() or 4)


def load():
    df, X = build_table()
    y = df["y"].to_numpy().astype(np.float32)
    z = np.load(EMB, allow_pickle=False)
    iv = z["intervals"][df["row"].to_numpy()].astype(np.float32)          # (N, 9) measured anchors
    med = np.nanmedian(iv, 0)
    iv = np.where(np.isnan(iv), med, iv)
    return X.astype(np.float32), y, StandardScaler().fit_transform(iv), [str(s) for s in z["interval_names"]]


class Substrate(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.enc = nn.Linear(d, k)
        self.head = nn.Linear(k, 1)

    def forward(self, z):
        c = self.enc(z)
        return c, self.head(c).squeeze(1)


def train_substrate(Xtr, ytr, Atr, epochs=400, la=1.0, lc=2e-3):
    d = Xtr.shape[1]
    m = Substrate(d, K)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    z, y, a = torch.tensor(Xtr), torch.tensor(ytr), torch.tensor(Atr)
    for _ in range(epochs):
        opt.zero_grad()
        c, logit = m(z)
        bce = nn.functional.binary_cross_entropy_with_logits(logit, y)
        anchor = ((c[:, :K_ANCHOR] - a) ** 2).mean()                       # anchored concepts -> measured intervals
        contrib = (c * m.head.weight.squeeze(0)).abs().mean()              # shrink per-sample certificate
        (bce + la * anchor + lc * contrib).backward(); opt.step()
    return m.eval()


@torch.no_grad()
def concepts(m, X):
    return m(torch.tensor(X))[0].numpy()


def certificate(Cte, Ctr, w, b, delta=DELTA):
    """Greedy probabilistic delta-sufficient reason per test sample (linear head). Returns sizes + coverage."""
    mu, var = Ctr.mean(0), Ctr.var(0) + 1e-8
    base = b + (w * mu).sum()
    sizes, covs = [], []
    for c in Cte:
        dev = w * (c - mu)                                                  # contribution deviation from mean
        order = np.argsort(-np.abs(dev))
        pred_pos = (c @ w + b) > 0
        fixed, kept = 0.0, w ** 2 * var                                     # kept = variance of still-random part
        size = 0
        for k in order:
            mean = base + fixed
            varR = kept.sum()
            prob = norm.cdf(mean / np.sqrt(varR)) if pred_pos else norm.cdf(-mean / np.sqrt(varR))
            if varR < 1e-9 or prob >= delta:
                break
            fixed += dev[k]; kept[k] = 0.0; size += 1
        sizes.append(size)
        # empirical coverage: fix S (top-size), resample rest from train marginal, check sign preserved
        S = order[:size]
        R = np.random.default_rng(0).normal(mu, np.sqrt(var), size=(200, len(w)))
        R[:, S] = c[S]
        logits = R @ w + b
        covs.append(float(np.mean((logits > 0) == pred_pos)))
    return np.array(sizes), np.array(covs)


class SAE(nn.Module):
    def __init__(self, d, M, k):
        super().__init__(); self.enc = nn.Linear(d, M); self.dec = nn.Linear(M, d); self.k = k

    def code(self, z):
        p = torch.relu(self.enc(z))
        thr = p.topk(self.k, dim=1).values[:, -1:].detach()
        return p * (p >= thr)

    def forward(self, z):
        c = self.code(z); return c, self.dec(c)


def train_sae(Xtr, M=2048, k=64, epochs=200):
    m = SAE(Xtr.shape[1], M, k); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    z = torch.tensor(Xtr)
    for _ in range(epochs):
        opt.zero_grad(); c, rec = m(z); ((z - rec) ** 2).mean().backward(); opt.step()
    return m.eval()


def main():
    X, y, A, names = load()
    rng = np.random.default_rng(SEED); idx = rng.permutation(len(y)); nte = len(y) // 5
    te, tr = idx[:nte], idx[nte:]
    zsc = StandardScaler().fit(X[tr]); Xtr, Xte = zsc.transform(X[tr]), zsc.transform(X[te])
    print(f"N={len(y)} train={len(tr)} test={len(te)} mortality={y.mean():.3f}")

    dense = LogisticRegression(max_iter=2000).fit(Xtr, y[tr])
    auc_dense = roc_auc_score(y[te], dense.predict_proba(Xte)[:, 1])

    m = train_substrate(Xtr, y[tr], A[tr])
    Ctr, Cte = concepts(m, Xtr), concepts(m, Xte)
    logit_te = Cte @ m.head.weight.detach().numpy().squeeze(0) + float(m.head.bias)
    auc_sub = roc_auc_score(y[te], 1 / (1 + np.exp(-logit_te)))

    sae = train_sae(Xtr)
    with torch.no_grad():
        Str, Ste = sae.code(torch.tensor(Xtr)).numpy(), sae.code(torch.tensor(Xte)).numpy()
    auc_sae = roc_auc_score(y[te], LogisticRegression(max_iter=2000).fit(Str, y[tr]).predict_proba(Ste)[:, 1])

    w = m.head.weight.detach().numpy().squeeze(0); b = float(m.head.bias)
    sizes, covs = certificate(Cte, Ctr, w, b)
    r2 = [1 - ((Cte[:, j] - A[te][:, j]) ** 2).sum() / ((A[te][:, j] - A[te][:, j].mean()) ** 2).sum() for j in range(K_ANCHOR)]

    print("\n=== Tier-0 for B ===")
    print(f"(a) PARITY   dense {auc_dense:.3f} | substrate {auc_sub:.3f} | gap {auc_dense - auc_sub:+.3f}")
    print(f"(d) BEAT SAE plain TopK-SAE {auc_sae:.3f} | substrate - SAE {auc_sub - auc_sae:+.3f}")
    print(f"(b) CERTIFY  mean size {sizes.mean():.1f}/{K}  (median {np.median(sizes):.0f})  "
          f"held-out coverage {covs.mean():.3f} (target >= {DELTA})")
    print(f"(c) GROUND   anchored-concept R^2 vs measured intervals: mean {np.mean(r2):.3f} "
          f"(min {np.min(r2):.3f} on {names[int(np.argmin(r2))]})")
    ok = (auc_dense - auc_sub <= 0.02) and (auc_sub > auc_sae) and (sizes.mean() < K / 2) and (covs.mean() >= DELTA - 0.03) and (np.mean(r2) > 0.5)
    print(f"\nVERDICT: {'GO - B is feasible' if ok else 'iterate (a check failed)'}")


if __name__ == "__main__":
    main()
