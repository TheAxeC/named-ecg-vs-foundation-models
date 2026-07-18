"""Read-once, embed-many: build a compact float16 raw-trace cache so every FM reads from it instead of
re-reading 59k waveforms from NFS per FM (the I/O bottleneck - GPU sits idle at 1.6 rec/s on the MIMIC zip).

Sharded for CPU-env job arrays (the reads are the cost; parallelize them). Each task caches its contiguous
slice of the canonical record order:
  mimic : the deterministic seed-0 analysis subset (self-selected via mimic_canonical, aligned to mortality labels)
  code15: the 45k exam_ids in code15_ecgfounder_500hz.npz
Output $ECG_EMB_DIR/rawshards/raw_<dataset>_<shard>of<N>.npz: traces (m,5000,12) float16, ids, sl (indices).
Then merge_raw_cache.py concatenates shards in order -> raw_<dataset>.npz. float16 is ample for mV ECG
(models z-normalize anyway).
Run (array): sbatch --array=0-7 code/hpc/build_raw_cache.slurm mimic 8
"""
from __future__ import annotations
import argparse, io, os, sys, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "tier0"))
from core import config as C                                            # noqa: E402
from core.wfdb_io import read_mimic_from_zip                           # noqa: E402
from core.code15_io import build_exam_index, trace_from_raw, code15_root  # noqa: E402
import h5py                                                            # noqa: E402


def emb_dir():                                                          # torch-free (cache build runs on the CPU env)
    d = Path(os.environ.get("ECG_EMB_DIR", C.data_root() / "ecg-readable-substrate" / "emb"))
    d.mkdir(parents=True, exist_ok=True)
    return d


C15 = os.path.expanduser("~/data/ecg-readable-substrate/emb/code15_ecgfounder_500hz.npz")


def mimic_canonical(zf):
    """Single source of truth for the MIMIC analysis subset: returns (df, ok) where ok indexes df in
    the canonical record order the raw-trace shards use. Deterministic self-selection at seed 0, so the
    shard builder (this file) and the merge verifier (merge_raw_cache.py) can NOT drift. The old
    battery_random_14000.npz["ok"] was an orphan with no builder (dropped); do NOT reintroduce it.
    """
    from gate import build_table
    df, _ = build_table()
    rl = pd.read_csv(io.BytesIO(zf.read(f"{C.MIMIC_INNER}/record_list.csv")), usecols=["study_id", "path"])
    df = df.merge(rl, on="study_id", how="left")
    M = int(os.environ.get("MIMIC_SUBSET", "14000"))
    rng = np.random.default_rng(0)
    ok = np.sort(rng.choice(len(df), min(M, len(df)), replace=False))
    return df, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mimic", "code15"])
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True)
    a = ap.parse_args()
    out = emb_dir() / "rawshards"; out.mkdir(parents=True, exist_ok=True)

    if a.dataset == "mimic":
        # Self-contained deterministic selection of the analysis subset (default 14000) via the shared
        # mimic_canonical helper, so the pipeline needs NO pre-existing cache and the merge verifier
        # reconstructs the identical subset (was: an orphan battery_random_14000.npz with no builder).
        zf = zipfile.ZipFile(C.mimic_zip())
        df, ok = mimic_canonical(zf)
        paths, ids = df["path"].to_numpy()[ok], df["study_id"].to_numpy()[ok].astype(np.int64)
        sl = np.array_split(np.arange(len(ok)), a.nshards)[a.shard]
        traces = np.zeros((len(sl), 5000, 12), np.float16)
        for k, j in enumerate(sl):
            traces[k] = read_mimic_from_zip(zf, paths[j], 500)[:5000].astype(np.float16)
            if k % 500 == 0:
                print(f"  mimic shard {a.shard}: {k}/{len(sl)}", flush=True)
        shard_ids = ids[sl]
    else:
        exam_id = np.load(C15, allow_pickle=True)["exam_id"].astype(np.int64)
        index = build_exam_index(); root = code15_root()
        sl = np.array_split(np.arange(len(exam_id)), a.nshards)[a.shard]
        by_part = defaultdict(list)
        for j in sl:
            part, r = index[int(exam_id[j])]; by_part[part].append((r, j))
        pos = {j: k for k, j in enumerate(sl)}
        traces = np.zeros((len(sl), 5000, 12), np.float16)
        done = 0
        for part in sorted(by_part):
            with h5py.File(root / part, "r") as h:
                tr = h["tracings"]
                for r, j in sorted(by_part[part]):
                    traces[pos[j]] = trace_from_raw(tr[r]).astype(np.float16); done += 1
                    if done % 500 == 0:
                        print(f"  code15 shard {a.shard}: {done}/{len(sl)}", flush=True)
        shard_ids = exam_id[sl]

    f = out / f"raw_{a.dataset}_{a.shard}of{a.nshards}.npz"
    np.savez(f, traces=traces, ids=shard_ids, sl=sl.astype(np.int64))
    print(f"WROTE {f}  traces{traces.shape}", flush=True)


if __name__ == "__main__":
    main()
