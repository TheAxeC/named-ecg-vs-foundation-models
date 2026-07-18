"""Extract ECGFounder (1024-d) embeddings from RAW ECG - the one heavy, science-bearing step.

Reproducible from scratch: reads PTB-XL from disk and MIMIC-IV-ECG in place from the zip (via the
carried-over loaders), loads the public MIT-licensed ECGFounder checkpoint from the HF hub, forwards
on the GPU (cuda) or CPU, and writes embedding caches OUT of the tree. Streaming: only `--batch`
signals are ever in memory at once (embeddings are tiny, N x 1024), so the full 21,799-record PTB-XL
pass does not OOM.

ECGFounder input contract (from its dataset.py, confirmed in dongho-ecg-clustering): 12 x 5000 @
500 Hz with a GLOBAL z-score. PTB-XL records500 is native 500 Hz; MIMIC-IV-ECG is native 500 Hz.

Outputs (to $ECG_EMB_DIR, default ~/data/ecg-readable-substrate/emb/):
  ptbxl_ecgfounder_500hz.npz  : emb (N,1024), ecg_id, patient, scp_codes, af_sr label
  mimic_ecgfounder_500hz.npz  : emb (N,1024), study_id, subject_id, af_sr label + machine-measurement
                                intervals/axes (for grounding); deterministic seed-fixed subset

Run (cluster GPU): python -u -m embed.extract --dataset ptbxl --fs 500 --device cuda
Run (local CPU  ): python -u -m embed.extract --dataset ptbxl --device cpu --limit 64   # smoke
"""
from __future__ import annotations
import argparse, io, os, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))
# torch + Net1D are imported LAZILY inside the functions that use them, so torch-free CPU-env callers can
# `from embed.extract import emb_dir` (or _prep) without pulling torch. This module-level torch import was the
# recurring "No module named 'torch'" failure on the CPU env - do NOT re-add `import torch` at module scope.
from core import config as C                                            # noqa: E402
from core.wfdb_io import read_ptbxl, read_mimic_from_zip                # noqa: E402
from core.labels import ptbxl_label, mimic_label                       # noqa: E402

_MM_COLS = ["subject_id", "study_id", "rr_interval", "p_onset", "p_end",
            "qrs_onset", "qrs_end", "t_end", "p_axis", "qrs_axis", "t_axis"]
_REPORT_COLS = [f"report_{i}" for i in range(18)]


def emb_dir() -> Path:
    d = Path(os.environ.get("ECG_EMB_DIR", C.data_root() / "ecg-readable-substrate" / "emb"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_ecgfounder(offline: bool = False):
    import torch
    from core.ecgfounder_net1d import Net1D
    from huggingface_hub import hf_hub_download
    ckpt = hf_hub_download("PKUDigitalHealth/ECGFounder", "12_lead_ECGFounder.pth", local_files_only=offline)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items() if not k.startswith("dense.")}
    model = Net1D(in_channels=12, base_filters=64, ratio=1,
                  filter_list=[64, 160, 160, 400, 400, 1024, 1024],
                  m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2,
                  groups_width=16, n_classes=150, use_bn=False, use_do=False,
                  return_features=True, verbose=False)
    miss, unexp = model.load_state_dict(sd, strict=False)
    bad = [m for m in miss if not m.startswith("dense")]
    assert not bad, f"ECGFounder weights failed to load (missing non-dense: {bad[:5]})"
    print(f"ECGFounder loaded: 0 missing(non-dense), {len(unexp)} unexpected", flush=True)
    return model.eval()


def _prep(sig: np.ndarray) -> np.ndarray:                                # (>=5000,12) mV -> (12,5000) global z
    s = sig[:5000, :12].T.astype(np.float32)
    if s.shape[1] < 5000:
        s = np.pad(s, ((0, 0), (0, 5000 - s.shape[1])))
    return (s - s.mean()) / (s.std() + 1e-8)


def _stream_embed(model, device, records, n_total, batch=32):
    """records: iterator of (meta, signal_5000x12). Returns (emb (M,1024), kept metas). Streaming."""
    import torch
    embs, kept, buf, bmeta, done, dropped = [], [], [], [], 0, 0
    t0 = time.time()

    def flush():
        nonlocal buf, bmeta
        if not buf:
            return
        xb = torch.tensor(np.stack(buf)).to(device)
        _, feat = model(xb)
        embs.append(feat.cpu().numpy())
        kept.extend(bmeta); buf, bmeta = [], []

    with torch.no_grad():
        for meta, sig in records:
            if sig is None:
                dropped += 1; continue
            buf.append(_prep(sig)); bmeta.append(meta)
            if len(buf) >= batch:
                flush(); done += batch
                if (done // batch) % 20 == 0:
                    r = done / max(1e-9, time.time() - t0)
                    print(f"  {done}/{n_total}  ({r:.1f} rec/s, {dropped} dropped)", flush=True)
        flush()
    emb = np.vstack(embs).astype(np.float32) if embs else np.zeros((0, 1024), np.float32)
    print(f"  done: {len(kept)} embedded, {dropped} dropped, {time.time()-t0:.0f}s", flush=True)
    return emb, kept


def extract_ptbxl(model, device, fs, limit, batch):
    d = C.ptbxl_dir()
    has500, has100 = (d / "records500").exists(), (d / "records100").exists()
    if not (d / "ptbxl_database.csv").exists() or not (has500 or has100):
        sys.exit(f"MISSING raw PTB-XL at {d} (need ptbxl_database.csv + records500/ or records100/). See code/README Data.")
    # ECGFounder wants 500 Hz; if only 100 Hz is staged (e.g. on the cluster), read records100 and
    # upsample - dongho-ecg-clustering validated this as near-identical to native 500 (delta ARI 0.013).
    fcol = "filename_hr" if (fs >= 500 and has500) else "filename_lr"
    recdir = "records500" if fcol == "filename_hr" else "records100"
    native = 500 if recdir == "records500" else 100
    if native != fs:
        print(f"  [ptbxl] reading {recdir} ({native} Hz), resampling to {fs} Hz (records500 absent)", flush=True)
    n = sum(1 for _ in (d / recdir).glob("*/*.hea"))
    if n < 21799 and not limit:
        sys.exit(f"PARTIAL PTB-XL ({n}/21799 in {recdir}); a full reproduction needs the complete download (code/README).")
    df = pd.read_csv(d / "ptbxl_database.csv", low_memory=False)
    if limit:
        df = df.head(limit)

    def gen():
        for row in df.itertuples(index=False):
            fname = getattr(row, fcol)
            try:
                yield (int(row.ecg_id), int(row.patient_id), row.scp_codes), read_ptbxl(str(d / fname), fs)
            except Exception as e:
                print(f"  skip {fname}: {e}", file=sys.stderr); yield None, None

    emb, kept = _stream_embed(model, device, gen(), len(df), batch)
    ecg_id = np.array([k[0] for k in kept], np.int64)
    patient = np.array([k[1] for k in kept], np.int64)
    scp = np.array([str(k[2]) for k in kept])
    af_sr = np.array([ptbxl_label(s) if ptbxl_label(s) is not None else -1 for s in scp], np.int8)
    out = emb_dir() / f"ptbxl_ecgfounder_{fs}hz.npz"
    np.savez_compressed(out, emb=emb, ecg_id=ecg_id, patient=patient, scp_codes=scp, af_sr=af_sr)
    print(f"WROTE {out}  emb{emb.shape}", flush=True)


def extract_mimic(model, device, fs, limit, batch, mimic_n=20000):
    z = C.mimic_zip()
    if not z.exists():
        sys.exit(f"MISSING MIMIC-IV-ECG zip at {z} (credentialed; see code/README Data).")
    zf = zipfile.ZipFile(z)
    mm = pd.read_csv(io.BytesIO(zf.read(f"{C.MIMIC_INNER}/machine_measurements.csv")),
                     usecols=_MM_COLS + _REPORT_COLS, low_memory=False)
    mm["af_sr"] = mm[_REPORT_COLS].values.tolist()
    mm["af_sr"] = mm["af_sr"].map(lambda r: mimic_label(r) if mimic_label(r) is not None else -1)
    rl = pd.read_csv(io.BytesIO(zf.read(f"{C.MIMIC_INNER}/record_list.csv")),
                     usecols=["subject_id", "study_id", "path"])
    df = mm.merge(rl, on=["subject_id", "study_id"], how="inner")
    take = limit or mimic_n
    df = df.sample(min(take, len(df)), random_state=C.COHORT_SEED).reset_index(drop=True)

    def gen():
        for row in df.itertuples(index=False):
            try:
                yield row, read_mimic_from_zip(zf, row.path, fs)
            except Exception as e:
                print(f"  skip {row.path}: {e}", file=sys.stderr); yield None, None

    emb, kept = _stream_embed(model, device, gen(), len(df), batch)
    kdf = pd.DataFrame(kept)                                              # kept = itertuples namedtuples
    out = emb_dir() / f"mimic_ecgfounder_{fs}hz.npz"
    np.savez_compressed(
        out, emb=emb,
        study_id=kdf["study_id"].values.astype(np.int64),
        subject_id=kdf["subject_id"].values.astype(np.int64),
        af_sr=kdf["af_sr"].values.astype(np.int8),
        intervals=kdf[["rr_interval", "p_onset", "p_end", "qrs_onset", "qrs_end", "t_end",
                       "p_axis", "qrs_axis", "t_axis"]].values.astype(np.float32),
        interval_names=np.array(["rr_interval", "p_onset", "p_end", "qrs_onset", "qrs_end",
                                 "t_end", "p_axis", "qrs_axis", "t_axis"]))
    print(f"WROTE {out}  emb{emb.shape}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["ptbxl", "mimic", "both"], default="ptbxl")
    ap.add_argument("--fs", type=int, default=500, help="ECGFounder expects 500 Hz")
    ap.add_argument("--device", default=None, help="cuda|cpu (default: cuda if available else cpu)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="cap records (smoke); 0 = full")
    ap.add_argument("--mimic-n", type=int, default=20000, help="deterministic MIMIC subset size")
    ap.add_argument("--offline", action="store_true", help="use only the cached HF checkpoint (no download)")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(os.cpu_count() or 4)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    limit = args.limit or None
    print(f"device={device}  dataset={args.dataset}  fs={args.fs}  emb_dir={emb_dir()}", flush=True)

    model = load_ecgfounder(offline=args.offline).to(device)
    if args.dataset in ("ptbxl", "both"):
        extract_ptbxl(model, device, args.fs, limit, args.batch)
    if args.dataset in ("mimic", "both"):
        extract_mimic(model, device, args.fs, limit, args.batch, args.mimic_n)


if __name__ == "__main__":
    main()
