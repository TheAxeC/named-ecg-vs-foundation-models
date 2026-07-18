"""Shared results emitter for the Stage-6 analysis scripts.

Each analysis (paper.py, contrasts.py, win_transfer.py, complementarity.py) writes ONE json to
code/results/<name>.json holding exactly the numbers it prints, so the manuscript figures
(code/figures/) read the SAME computed values the tables quote - one source of truth, no
hand-transcribed literals. results/ is generated output (.depositignore'd), regenerated from raw by
run_all.sh. Paths resolve from __file__ (no ../, no hardcoded user paths), so writing works from any cwd.
"""
from __future__ import annotations
import json
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent          # code/  (this file lives in code/substrate/)


def results_dir() -> Path:
    d = CODE_ROOT / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _plain(o):
    """Coerce numpy scalars/arrays to plain python so json can serialize them."""
    import numpy as np
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not json-serializable: {type(o)}")


def write_results(name: str, obj) -> Path:
    p = results_dir() / f"{name}.json"
    with open(p, "w") as f:
        json.dump(obj, f, indent=2, default=_plain)
    print(f"WROTE {p}", flush=True)
    return p


def load_results(name: str):
    """Read code/results/<name>.json; raise a clear error if the analysis has not been run yet."""
    p = results_dir() / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} missing - run the Stage-6 analysis first (e.g. substrate/{name}.py via run_all.sh)")
    with open(p) as f:
        return json.load(f)
