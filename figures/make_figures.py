"""Regenerate every manuscript figure from the committed Stage-6 results (code/results/*.json).

One entry point so run_all.sh can regenerate all figures in a single job after the analyses land.
Reads code/results/{paper,contrasts}.json and writes code/figures/*.pdf. It never writes into
manuscript/ - copying the produced PDFs into manuscript/figs/ is a documented human step (see code/README).
Run: sbatch code/hpc/run_cpu.slurm figures/make_figures.py   (or `python3 figures/make_figures.py`).
"""
from __future__ import annotations
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGS = ["fig_forest.py", "fig_schematic.py"]

for s in FIGS:
    print(f"===== {s} =====", flush=True)
    runpy.run_path(str(HERE / s), run_name="__main__")
print("all figures regenerated in", HERE)
