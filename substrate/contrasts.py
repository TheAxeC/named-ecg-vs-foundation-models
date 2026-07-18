"""contrasts.py - regenerate the two scoping contrasts on the CANONICAL named bank (the same
age + intervals + rich + morph-descriptor bank paper.py uses for Table I), so every contrast number in the
manuscript comes from one committed pipeline on one bank. Both cohorts, 5-fold OOF + paired patient-bootstrap,
deterministic (seed 0). This SUPERSEDES the development nonlin_fair.py, which used a different bank
(kept the _beat_t morphology columns paper.py drops) and was never wired into run_all.sh.

  Contrast 1 (nonlinearity): a linear probe on the full named bank (the labelled linear control) versus the
     gradient-boosted named model, and GB-named minus GB-(ECG-FM embedding) under equal boosted modeling.
  Contrast 2 (age): waveform-only named features (rich spectral + morphology, age and intervals withheld)
     versus waveform + age.
  Cross-check: the ECG-FM ensemble increment GB(named + ECG-FM) - GB(named); must match complementarity.py.

CPU (cached npz). Run: sbatch --time=02:00:00 code/hpc/run_cpu.slurm substrate/contrasts.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "tier0"))
from paper import load_mimic, load_code15, gb, lin, boot_gap, MIMIC_IV   # noqa: E402
from results_io import write_results                                     # noqa: E402
CODE15_IV = ["rr", "pr", "p_dur", "qrs_dur", "qt"]


def main():
    rng = np.random.default_rng(0)
    res = {}
    for ds, loader, ivnames in [("code15", load_code15, CODE15_IV), ("mimic", load_mimic, MIMIC_IV)]:
        named, names, fm, y, sex = loader()
        names = list(names)
        drop = {"age"} | set(ivnames)
        wf_cols = [i for i, n in enumerate(names) if n not in drop]        # waveform-only = rich + morph
        wfage_cols = wf_cols + [names.index("age")]
        p_named = gb(named, y); a_named = roc_auc_score(y, p_named)
        a_lin = roc_auc_score(y, lin(named, y))                            # linear control (full named bank)
        a_wf = roc_auc_score(y, gb(named[:, wf_cols], y))                  # waveform-only (no age, no intervals)
        a_wfage = roc_auc_score(y, gb(named[:, wfage_cols], y))            # waveform + age
        efm = fm["ecg_fm"]
        p_gbfm = gb(efm, y); a_gbfm = roc_auc_score(y, p_gbfm)
        g_nl, ci_nl, _ = boot_gap(p_named, p_gbfm, y, rng)                 # nonlinearity: GB-named - GB-ECG-FM
        g_ens, ci_ens, _ = boot_gap(gb(np.hstack([named, efm]), y), p_named, y, rng)   # ensemble increment
        print(f"\n=== {ds}: {len(y)} ECGs, prev {y.mean():.3f} (canonical named bank, {named.shape[1]} feats) ===")
        print(f"  linear named (control)      {a_lin:.3f}")
        print(f"  GB-named                    {a_named:.3f}")
        print(f"  waveform-only (no age/iv)   {a_wf:.3f}")
        print(f"  waveform + age              {a_wfage:.3f}")
        print(f"  GB-ECG-FM (equal modeling)  {a_gbfm:.3f}")
        print(f"  nonlinearity GB-named - GB-ECG-FM   {g_nl:+.3f} [{ci_nl[0]:+.3f}, {ci_nl[1]:+.3f}]")
        print(f"  ECG-FM ensemble increment           {g_ens:+.3f} [{ci_ens[0]:+.3f}, {ci_ens[1]:+.3f}]")
        res[ds] = {"prev": float(y.mean()), "n_feats": int(named.shape[1]),
                   "linear_control": float(a_lin), "gb_named": float(a_named),
                   "waveform_only": float(a_wf), "waveform_age": float(a_wfage), "gb_ecgfm": float(a_gbfm),
                   "nonlinearity": {"delta": float(g_nl), "ci": [float(ci_nl[0]), float(ci_nl[1])]},
                   "ensemble_increment": {"delta": float(g_ens), "ci": [float(ci_ens[0]), float(ci_ens[1])]}}
    write_results("contrasts", res)
    print("\n(supersedes nonlin_fair.py; numbers on the canonical Table-I bank. ensemble must match complementarity.py.)")


if __name__ == "__main__":
    main()
