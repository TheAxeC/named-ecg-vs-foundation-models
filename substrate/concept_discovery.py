"""CONCEPT-DISCOVERY on ECG-FM's residual edge (Axel's call 2026-07-10). Two questions, both cohorts, all
out-of-fold + paired patient-bootstrap. Focus cohort = CODE-15 (where ECG-FM has the clean +0.019 edge over
the linear named bank).

PART 1 - is the edge just NONLINEARITY the linear named model missed? Compare a NONLINEAR model
(HistGradientBoosting) on the full named bank [age + current-named + rich(165) + morph(660)] against ECG-FM.
If nonlinear-named closes the gap -> the FM's edge is a nonlinear combination of NAMED features (you don't
need the black box, you need nonlinearity). Clean positive.

PART 2 - concept discovery. Decompose ECG-FM's prediction into k interpretable concepts (PLS directions in
embedding space, ordered by outcome-covariance). For each concept: (a) NAMEABILITY = OOF R^2 predicting the
concept score from the named bank (high = nameable, low = a candidate NOVEL concept); (b) individual mortality
AUROC; (c) top-correlated named features. Decisive test: replace every concept by its named reconstruction and
score mortality -> if it matches ECG-FM, the concepts (hence the edge) are NAMEABLE; the shortfall localizes to
the low-nameability concepts, which we then characterize (the discovery).

CPU (cached npz). Run: sbatch --time=03:00:00 code/hpc/run_cpu.slurm substrate/concept_discovery.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.model_selection import cross_val_predict, KFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from cert_riskstrat import mimic, code15                              # noqa: E402
EMB = os.path.expanduser("~/data/ecg-readable-substrate/emb")
K = 12                                                                 # concepts
B = 2000


def sani(A):
    A = A.astype(np.float64)
    med = np.nanmedian(np.where(np.isfinite(A), A, np.nan), 0); med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(A); A[bad] = np.take(med, np.where(bad)[1]); return A


def load(ds):
    loader = mimic if ds == "mimic" else code15
    R, y = loader()[:2]                                               # R[:,0]=age, R[:,1:]=current named
    rich = np.load(f"{EMB}/rich_{ds}.npz", allow_pickle=True)
    morph = np.load(f"{EMB}/morph_{ds}.npz", allow_pickle=True)
    rn, mn = list(rich["names"]), list(morph["names"])
    rF, mF = rich["F"], morph["F"]
    if ds == "code15":
        sel = np.load(f"{EMB}/code15_intervals.npz", allow_pickle=True)["sel"]
        rF, mF = rF[sel], mF[sel]
        emb = np.load(f"{EMB}/code15_ecg_fm_emb.npz")["emb"][sel].astype(np.float64)
    else:
        emb = np.load(f"{EMB}/mimic_ecg_fm_emb.npz")["emb"].astype(np.float64)
    assert len(rF) == len(mF) == len(emb) == len(y)
    B_named = np.hstack([R, sani(rF), sani(mF)])                      # full named bank
    names = np.array(["age"] + [f"cur{i}" for i in range(R.shape[1] - 1)] + rn + mn)
    assert len(names) == B_named.shape[1], f"{len(names)} names vs {B_named.shape[1]} cols"
    return B_named, emb, y, names


def oof_lin(F, y):
    return cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                             sani(F), y, cv=5, method="predict_proba")[:, 1]


def oof_gb(F, y):
    return cross_val_predict(HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                             max_leaf_nodes=31, l2_regularization=1.0, early_stopping=True, random_state=0),
                             sani(F), y, cv=5, method="predict_proba")[:, 1]


def oof_pls_scores(emb, y):
    """OOF PLS concept scores (fit PLS on train folds, project test fold) so scores are honest."""
    S = np.zeros((len(y), K)); kf = KFold(5, shuffle=True, random_state=0)
    for tr, te in kf.split(emb):
        sc = StandardScaler().fit(emb[tr])
        pls = PLSRegression(n_components=K).fit(sc.transform(emb[tr]), y[tr])
        S[te] = pls.transform(sc.transform(emb[te]))
    return S


def boot_gap(pa, pb, y, rng):
    n = len(y); idx = [b for b in (rng.choice(n, n, replace=True) for _ in range(B)) if len(np.unique(y[b])) == 2]
    g = np.array([roc_auc_score(y[b], pa[b]) - roc_auc_score(y[b], pb[b]) for b in idx])
    return roc_auc_score(y, pa) - roc_auc_score(y, pb), np.percentile(g, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    for ds in ["code15", "mimic"]:
        Bn, emb, y, names = load(ds)
        n = len(y)
        print(f"\n############ {ds}: {n} ECGs, prev {y.mean():.3f}, named-bank {Bn.shape[1]}d ############")
        p_lin = oof_lin(Bn, y); p_gb = oof_gb(Bn, y); p_fm = oof_lin(emb, y)
        a_lin, a_gb, a_fm = (roc_auc_score(y, p) for p in (p_lin, p_gb, p_fm))
        print(f"PART 1 nonlinearity:  linear-named {a_lin:.3f} | GB-named {a_gb:.3f} | ecg_fm {a_fm:.3f}")
        g, ci = boot_gap(p_fm, p_gb, y, rng)
        print(f"  ecg_fm - GB-named gap {g:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]  ({'FM still beats named' if ci[0] > 0 else 'CLOSED (ns/<=0)'})")

        # PART 2 concept discovery
        S = oof_pls_scores(emb, y)                                    # (n, K) OOF concept scores
        p_k = oof_lin(S, y)
        print(f"PART 2 concepts (K={K}):  k-concept model {roc_auc_score(y, p_k):.3f} vs full ecg_fm {a_fm:.3f}")
        Shat = np.zeros_like(S); nameR2 = np.zeros(K)
        for i in range(K):
            Shat[:, i] = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=10.0)), sani(Bn), S[:, i], cv=5)
            nameR2[i] = r2_score(S[:, i], Shat[:, i])
        p_named_concepts = oof_lin(Shat, y)                          # concepts replaced by named reconstruction
        gc, cic = boot_gap(p_fm, p_named_concepts, y, rng)
        print(f"  named-reconstructed-concepts {roc_auc_score(y, p_named_concepts):.3f}; ecg_fm - it gap {gc:+.3f} [{cic[0]:+.3f},{cic[1]:+.3f}]")
        print(f"  per-concept (nameability R^2 | solo AUROC | top named corrs):")
        Bs = StandardScaler().fit_transform(sani(Bn))
        for i in range(K):
            solo = roc_auc_score(y, (S[:, i] - S[:, i].mean()) * np.sign(np.corrcoef(S[:, i], y)[0, 1]))
            c = np.abs(np.array([np.corrcoef(Bs[:, j], S[:, i])[0, 1] for j in range(Bs.shape[1])]))
            top = names[np.argsort(-c)[:3]]
            flag = "NAMEABLE" if nameR2[i] > 0.5 else ("novel?" if nameR2[i] < 0.2 else "partial")
            print(f"    c{i:2d}  R2 {nameR2[i]:+.2f} {flag:9s} solo {solo:.3f}  <- {', '.join(top)}")
    print("\nPOSITIVE if: GB-named closes the gap (edge=nonlinearity of named feats), OR named-reconstructed-concepts")
    print("match ecg_fm (concepts nameable), OR the shortfall isolates to a few low-R2 'novel?' concepts to characterize.")


if __name__ == "__main__":
    main()
