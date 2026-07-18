"""Delineate CODE-15 to recover the interval/timing features the MIMIC parity relied on (the battery-only
external test was unfair because CODE-15 had no intervals). Delineates lead II per record with neurokit2
(robust for low-amplitude P-waves) into rr / PR / P-duration / QRS-duration / QT (ms), on a subsample of
the already-extracted 45k (all mortality positives + random), aligned to the code15 embeddings/battery npz.

neurokit's dwt delineation is slow and VARIABLE (~1-2.5 rec/s, some records much slower), so 20k in one job
overruns even a 3h limit -> this SHARDS across a job array (each shard delineates its slice of the deterministic
selection) and a --merge step assembles code15_intervals.npz. A per-record SIGALRM timeout skips any record that
hangs. The selection `sel` is seed-deterministic so every shard + the merge agree.

Output $ECG_EMB_DIR/code15_intervals.npz: intervals (n,5), interval_names, sel (indices into the 45k npz),
exam_id, y.  Shards -> $ECG_EMB_DIR/ivalshards/code15_intervals_<shard>of<N>.npz.
Run (array):  sbatch --array=0-7 --time=03:00:00 code/hpc/run_cpu.slurm embed/extract_code15_intervals.py --nshards 8
Then merge:   sbatch --time=00:20:00 code/hpc/run_cpu.slurm embed/extract_code15_intervals.py --nshards 8 --merge
(single-shot fallback for small runs: --nshards 1 writes the final npz directly.)
"""
from __future__ import annotations
import argparse, os, signal, sys, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))
from core.code15_io import build_exam_index, trace_from_raw, code15_root  # noqa: E402
from core.config import CANONICAL_LEADS                                   # noqa: E402
from embed.extract import emb_dir                                         # noqa: E402 (torch-free: extract.py lazy-imports torch)
warnings.filterwarnings("ignore")
II = CANONICAL_LEADS.index("II")
INAMES = ["rr", "pr", "p_dur", "qrs_dur", "qt"]


class _Timeout(Exception):
    pass


def _delineate(sig):
    import neurokit2 as nk
    x = sig[:, II].astype(np.float64)
    clean = nk.ecg_clean(x, sampling_rate=500)
    _, rinfo = nk.ecg_peaks(clean, sampling_rate=500)
    rpk = np.asarray(rinfo["ECG_R_Peaks"])
    if len(rpk) < 3:
        return [np.nan] * 5
    rr = np.nanmedian(np.diff(rpk)) / 500 * 1000
    try:
        _, w = nk.ecg_delineate(clean, rpk, sampling_rate=500, method="dwt")
        po, pf = np.asarray(w["ECG_P_Onsets"], float), np.asarray(w["ECG_P_Offsets"], float)
        ro, rf = np.asarray(w["ECG_R_Onsets"], float), np.asarray(w["ECG_R_Offsets"], float)
        tf = np.asarray(w["ECG_T_Offsets"], float)
        ms = lambda a: a / 500 * 1000
        return [rr, ms(np.nanmedian(ro - po)), ms(np.nanmedian(pf - po)),
                ms(np.nanmedian(rf - ro)), ms(np.nanmedian(tf - ro))]
    except Exception:
        return [rr, np.nan, np.nan, np.nan, np.nan]


def delineate(sig, timeout=12):
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_Timeout()))
    signal.alarm(timeout)
    try:
        return _delineate(sig)
    except _Timeout:
        return [np.nan] * 5
    finally:
        signal.alarm(0)


def selection(target, limit):
    z = np.load(emb_dir() / "code15_ecgfounder_500hz.npz", allow_pickle=True)
    exam_id, y = z["exam_id"], z["y"]
    rng = np.random.default_rng(0)
    pos = np.where(y == 1)[0]
    neg = rng.choice(np.where(y == 0)[0], min(max(0, target - len(pos)), int((y == 0).sum())), replace=False)
    sel = np.sort(np.concatenate([pos, neg]))
    if limit:
        sel = sel[:limit]
    return exam_id, y, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=-1)          # <0 -> read SLURM_ARRAY_TASK_ID (or 0 if single)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    exam_id, y, sel = selection(a.target, a.limit)
    sdir = emb_dir() / "ivalshards"; sdir.mkdir(parents=True, exist_ok=True)
    out = emb_dir() / "code15_intervals.npz"

    if a.merge:
        ivals = np.full((len(sel), 5), np.nan)
        for s in range(a.nshards):
            zs = np.load(sdir / f"code15_intervals_{s}of{a.nshards}.npz")
            ivals[zs["sl"]] = zs["ivals"]
        med = np.nanmedian(ivals, 0); med = np.where(np.isfinite(med), med, 0.0)
        bad = ~np.isfinite(ivals); ivals[bad] = np.take(med, np.where(bad)[1])
        np.savez_compressed(out, intervals=ivals.astype(np.float32), interval_names=np.array(INAMES),
                            sel=sel.astype(np.int64), exam_id=exam_id[sel].astype(np.int64), y=y[sel].astype(np.int8))
        print(f"MERGED {out}  intervals{ivals.shape}; medians " + ", ".join(f"{n}={m:.0f}" for n, m in zip(INAMES, med)), flush=True)
        return

    shard = a.shard if a.shard >= 0 else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    sl = np.array_split(np.arange(len(sel)), a.nshards)[shard]
    print(f"shard {shard}/{a.nshards}: delineating {len(sl)} of {len(sel)} records (y=1 total {int(y[sel].sum())})", flush=True)
    index = build_exam_index(); root = code15_root()
    import h5py
    by_part = defaultdict(list)
    for k in sl:
        part, r = index[int(exam_id[sel[k]])]
        by_part[part].append((r, k))
    ivals = np.full((len(sl), 5), np.nan); pos = {k: j for j, k in enumerate(sl)}; done = 0
    for part in sorted(by_part):
        with h5py.File(root / part, "r") as h:
            tr = h["tracings"]
            for r, k in sorted(by_part[part]):
                ivals[pos[k]] = delineate(trace_from_raw(tr[r]))
                done += 1
                if done % 500 == 0:
                    print(f"  shard {shard}: {done}/{len(sl)}", flush=True)
    if a.nshards == 1:                                        # single-shot fallback: write the final npz directly
        med = np.nanmedian(ivals, 0); med = np.where(np.isfinite(med), med, 0.0)
        bad = ~np.isfinite(ivals); ivals[bad] = np.take(med, np.where(bad)[1])
        np.savez_compressed(out, intervals=ivals.astype(np.float32), interval_names=np.array(INAMES),
                            sel=sel.astype(np.int64), exam_id=exam_id[sel].astype(np.int64), y=y[sel].astype(np.int8))
        print(f"WROTE {out}  intervals{ivals.shape}", flush=True)
    else:
        f = sdir / f"code15_intervals_{shard}of{a.nshards}.npz"
        np.savez_compressed(f, ivals=ivals.astype(np.float32), sl=sl.astype(np.int64))
        print(f"WROTE shard {f}  ivals{ivals.shape}", flush=True)


if __name__ == "__main__":
    main()
