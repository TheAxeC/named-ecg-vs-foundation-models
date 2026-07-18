"""B1 - generic multi-FM embedding extractor (read-once, embed-many). Reads the compact float16 raw-trace
cache built by build_raw_cache.py (raw_<dataset>.npz) - already aligned to the canonical record order - and
forwards it through any registered FM. This makes extraction GPU-bound (~200 rec/s) instead of I/O-bound
(1.6 rec/s re-reading the MIMIC zip per FM). Build the cache once; every FM then reads it fast.

Alignment (guaranteed by merge_raw_cache.py's id check):
  - mimic : the deterministic seed-0 analysis subset (self-selected via mimic_canonical + the mortality labels)
  - code15: the 45k exam_ids in code15_ecgfounder_500hz.npz (aligned to that battery/intervals/labels)

Output $ECG_EMB_DIR/<dataset>_<fm>_emb.npz: emb (n,dim), id (study_id | exam_id).
Run (GPU): sbatch code/hpc/run_gpu.slurm embed/extract_fm.py --fm hubert_ecg --dataset both --offline
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np
import torch

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))
from embed.extract import emb_dir                                      # noqa: E402
from embed.fm_zoo import FMS                                           # noqa: E402
IDNAME = {"mimic": "study_id", "code15": "exam_id"}


@torch.no_grad()
def embed_dataset(fm, model, ds, batch, device, limit):
    z = np.load(emb_dir() / f"raw_{ds}.npz")
    traces, ids = z["traces"], z["ids"]                               # (n,5000,12) float16, aligned
    if limit:
        traces, ids = traces[:limit], ids[:limit]
    n = len(traces)
    embs, buf, t0 = [], [], time.time()

    def flush():
        nonlocal buf
        if buf:
            embs.append(fm["forward"](model, np.stack(buf), device)); buf = []

    for k in range(n):
        buf.append(fm["prep"](traces[k].astype(np.float32)))
        if len(buf) >= batch:
            flush()
            done = len(embs) * batch
            if (done // batch) % 40 == 0:
                print(f"  {ds}: {done}/{n}  ({done/max(1e-9,time.time()-t0):.0f} rec/s)", flush=True)
    flush()
    emb = np.vstack(embs).astype(np.float32)
    print(f"  {ds}: done {n} in {time.time()-t0:.0f}s -> dim {emb.shape[1]}", flush=True)
    return emb, ids.astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fm", required=True, choices=list(FMS))
    ap.add_argument("--dataset", choices=["mimic", "code15", "both"], default="both")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    fm = FMS[a.fm]
    model, device = fm["load"](a.offline)
    print(f"FM={a.fm}  device={device}  dataset={a.dataset}", flush=True)
    for ds in (["mimic", "code15"] if a.dataset == "both" else [a.dataset]):
        cache = emb_dir() / f"raw_{ds}.npz"
        if not cache.exists():
            sys.exit(f"MISSING raw cache {cache} - build it first: sbatch --array=0-7 hpc/build_raw_cache.slurm {ds} 8 ; then merge_raw_cache.py")
        emb, ids = embed_dataset(fm, model, ds, a.batch, device, a.limit or None)
        out = emb_dir() / f"{ds}_{a.fm}_emb.npz"
        np.savez_compressed(out, emb=emb, **{IDNAME[ds]: ids})
        print(f"WROTE {out}  emb{emb.shape}", flush=True)


if __name__ == "__main__":
    main()
