"""Feasibility probe: does ECGFounder load + run + emit embeddings here, and how fast?

Loads the cached PKUDigitalHealth/ECGFounder checkpoint (recipe proven in dongho-ecg-clustering),
embeds a few real PTB-XL records, and times CPU vs MPS to decide local-vs-HPC for the full pass.
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))
from core.ecgfounder_net1d import Net1D           # noqa: E402
from core import config as C                      # noqa: E402
from core.wfdb_io import read_ptbxl               # noqa: E402
from huggingface_hub import hf_hub_download       # noqa: E402

torch.set_num_threads(os.cpu_count() or 4)


def load_ecgfounder():
    ckpt = hf_hub_download("PKUDigitalHealth/ECGFounder", "12_lead_ECGFounder.pth", local_files_only=True)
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
    print(f"ECGFounder loaded: missing(non-dense)={len([m for m in miss if not m.startswith('dense')])} "
          f"unexpected={len(unexp)}")
    return model.eval()


def prep(sig):                                     # (5000,12) mV -> (12,5000) global z-score
    s = sig[:5000, :12].T.astype(np.float32)
    return (s - s.mean()) / (s.std() + 1e-8)


def main():
    d = C.ptbxl_dir()
    df = pd.read_csv(d / "ptbxl_database.csv", low_memory=False).head(16)
    X = np.stack([prep(read_ptbxl(str(d / r), 500)) for r in df["filename_hr"]])
    print("input batch:", X.shape)
    model = load_ecgfounder()

    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devs:
        try:
            m = model.to(dev)
            xb = torch.tensor(X).to(dev)
            with torch.no_grad():
                _ = m(xb[:2])                       # warmup
                if dev == "mps":
                    torch.mps.synchronize()
                t = time.time()
                logits, feat = m(xb)
                if dev == "mps":
                    torch.mps.synchronize()
                dt = time.time() - t
            per = dt / len(X) * 1000
            print(f"[{dev}] feat {tuple(feat.shape)} logits {tuple(logits.shape)} | "
                  f"{dt:.2f}s / {len(X)} recs = {per:.1f} ms/rec | full 21799 est {per*21799/1000/60:.1f} min")
        except Exception as e:
            print(f"[{dev}] FAILED: {e}")
    model.to("cpu")


if __name__ == "__main__":
    main()
