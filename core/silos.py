"""Load the built silo caches for the federated experiments.

Each silo is one real institution (ptbxl, mimic). The federation layer treats each as a client.
"""
from __future__ import annotations
import sys
import numpy as np
from . import config as C

SILOS = ["ptbxl", "mimic"]


def load_silo(name: str, fs: int = C.FS_DEFAULT) -> dict:
    p = C.cache_path(name, fs)
    if not p.exists():
        sys.exit(f"cache missing: {p}\nBuild it first:  python3 build_caches.py --which {name} --fs {fs}")
    z = np.load(p, allow_pickle=False)
    return dict(name=name, X=z["X"], y=z["y"].astype(np.int64),
                patient=z["patient"], record_id=z["record_id"],
                leads=[str(l) for l in z["leads"]], fs=int(z["fs"]))


def load_silos(fs: int = C.FS_DEFAULT, names=SILOS) -> list[dict]:
    """Return one dict per silo. Verifies the leads/fs/channel-count align across silos."""
    silos = [load_silo(n, fs) for n in names]
    ref = silos[0]
    for s in silos[1:]:
        assert s["leads"] == ref["leads"], f"lead order differs: {s['name']}"
        assert s["X"].shape[1:] == ref["X"].shape[1:], f"signal shape differs: {s['name']}"
    return silos
