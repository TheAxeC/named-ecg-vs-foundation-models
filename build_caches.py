"""One-command entry point: build the real-ECG silo caches from RAW inputs.

Silo 1 = PTB-XL (Germany, on disk, open access).
Silo 2 = MIMIC-IV-ECG (Boston, from the credentialed 34 GB zip, read in place, no extraction).
Shared task = AF (atrial fibrillation) vs SR (sinus rhythm), derived from each dataset's raw metadata.

Prerequisites are CHECKED and, if missing, the script exits at the top with the exact acquisition
command (never a silent mid-run cache-miss). Caches are written OUT of the repo tree
($FED_FAITHFUL_CACHE, default ~/data/fed-faithful-ecg-cache/).

Examples:
  python3 build_caches.py --smoke                 # tiny cohort, fast, verifies the pipeline end to end
  python3 build_caches.py --which both --fs 500   # full balanced AF-vs-SR caches at 500 Hz
  python3 build_caches.py --which ptbxl --max-per-class 2000
"""
from __future__ import annotations
import argparse
from core import config as C
from core import ptbxl, mimic_ecg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--which", choices=["ptbxl", "mimic", "both"], default="both")
    ap.add_argument("--fs", type=int, default=C.FS_DEFAULT, help="sampling rate (500 or 100)")
    ap.add_argument("--max-per-class", type=int, default=1500,
                    help="cap records per class per silo (memory-safe + keeps silos comparable: PTB-XL "
                         "has ~1497 AF). Raise only if you have the RAM; MIMIC uncapped is ~39 GB. 0 = no cap")
    ap.add_argument("--neg-ratio", type=float, default=1.0, help="SR negatives per AF positive (default balanced)")
    ap.add_argument("--smoke", action="store_true", help="tiny cohort (~40/class) + reader self-check")
    ap.add_argument("--allow-partial", action="store_true",
                    help="PTB-XL only: build over an incomplete on-disk download for LOCAL pipeline "
                         "validation; the cache is stamped partial=True and must never back a number")
    args = ap.parse_args()

    cap = None if args.max_per_class == 0 else args.max_per_class
    args.max_per_class = cap
    print(f"Building silo caches -> {C.cache_dir()}  (task={C.TASK}, fs={args.fs}, cap={cap})")
    summaries = []
    if args.which in ("ptbxl", "both"):
        summaries.append(ptbxl.build_cache(args.fs, args.max_per_class, args.neg_ratio,
                                           args.smoke, args.allow_partial))
    if args.which in ("mimic", "both"):
        summaries.append(mimic_ecg.build_cache(args.fs, args.max_per_class, args.neg_ratio, args.smoke))

    print("\n=== silo cache summary ===")
    for s in summaries:
        flag = "  [PARTIAL - not reproducible]" if s.get("partial") else ""
        print(f"  {s['silo']:6s} n={s['n']:6d}  AF={s['n_pos']:5d}  SR={s['n_neg']:5d}  "
              f"dropped={s['dropped']:4d}  X{s['shape']}  -> {s['path']}{flag}")


if __name__ == "__main__":
    main()
