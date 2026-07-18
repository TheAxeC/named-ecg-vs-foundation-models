"""Concatenate the raw-trace cache shards (in shard order = canonical record order) into one file per
dataset: $ECG_EMB_DIR/raw_<dataset>.npz (traces float16, ids). Verifies the ids match the canonical order
(mimic deterministic seed-0 subset study_ids; code15 exam_ids) so downstream FM embeddings stay aligned.
Run: sbatch code/hpc/run_cpu.slurm embed/merge_raw_cache.py --dataset mimic --nshards 8
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import numpy as np

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "tier0"))
from core import config as C                                           # noqa: E402


def emb_dir():                                                         # torch-free (runs on the CPU env)
    d = Path(os.environ.get("ECG_EMB_DIR", C.data_root() / "ecg-readable-substrate" / "emb"))
    d.mkdir(parents=True, exist_ok=True)
    return d


C15 = os.path.expanduser("~/data/ecg-readable-substrate/emb/code15_ecgfounder_500hz.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mimic", "code15"])
    ap.add_argument("--nshards", type=int, required=True)
    a = ap.parse_args()
    d = emb_dir() / "rawshards"
    traces, ids = [], []
    for s in range(a.nshards):
        z = np.load(d / f"raw_{a.dataset}_{s}of{a.nshards}.npz")
        traces.append(z["traces"]); ids.append(z["ids"])
        print(f"  shard {s}: {z['traces'].shape}", flush=True)
    traces = np.concatenate(traces); ids = np.concatenate(ids)

    # verify alignment to the canonical order
    if a.dataset == "mimic":
        import zipfile
        from build_raw_cache import mimic_canonical   # shared source of truth -> cannot drift from the shards
        zf = zipfile.ZipFile(C.mimic_zip())
        df, ok = mimic_canonical(zf)
        want = df["study_id"].to_numpy()[ok].astype(np.int64)
    else:
        want = np.load(C15, allow_pickle=True)["exam_id"].astype(np.int64)
    assert len(ids) == len(want) and np.array_equal(ids, want), \
        f"id misalignment: cache {len(ids)} vs canonical {len(want)}"
    out = emb_dir() / f"raw_{a.dataset}.npz"
    np.savez(out, traces=traces, ids=ids)
    print(f"WROTE {out}  traces{traces.shape} ({traces.nbytes/1e9:.1f} GB); ids aligned to canonical order", flush=True)


if __name__ == "__main__":
    main()
