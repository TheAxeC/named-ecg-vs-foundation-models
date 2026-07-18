"""Schematic of the three controlled contrasts that scope the apparent FM edge.

Three side-by-side labeled panels, each isolating one factor:
  1. Nonlinearity: with matched (nonlinear) modeling the named+age model beats the FM.
  2. Age: the ECG waveform features alone exceed age alone; age adds only a modest increment.
  3. Overlap: strong encoders reach parity on clean cohorts too, so pretraining overlap does not explain it.

The panels are presented as three independent boxes, NOT as an additive bar
decomposition: the three factors are not claimed to sum to a single gap.

The numbers are READ from code/results/contrasts.json (+ paper.json for the age
baseline), emitted by substrate/contrasts.py and substrate/paper.py - never
hardcoded, so the panels cannot drift from the manuscript. Run with
`python3 fig_schematic.py`; writes fig_schematic.pdf (vector, 300 dpi) next to
this script. All numbers are the reported values only; nothing is simulated.
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "substrate"))
from results_io import load_results                                    # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Colorblind-safe palette.
C_HEAD = "#0077BB"    # blue panel header
C_ACCENT = "#009988"  # teal accent for the "after" value
C_BOX = "#F2F6F9"     # light panel fill
C_EDGE = "#88A0B0"    # panel edge

# ---------------------------------------------------------------------------
# Numbers from the committed pipeline output (one source of truth with the
# manuscript contrasts); nothing hardcoded.
# ---------------------------------------------------------------------------
_c = load_results("contrasts")
_age_ext = load_results("paper")["baselines"]["code15"]["age_only"]
_lin = f"{_c['code15']['linear_control']:.3f} / {_c['mimic']['linear_control']:.3f}"
_nl = f"beats ECG-FM\n{_c['code15']['nonlinearity']['delta']:+.3f} / {_c['mimic']['nonlinearity']['delta']:+.3f}"
_wf = f"{_c['code15']['waveform_only']:.3f}"
_wfage = f"{_c['code15']['waveform_age']:.3f}"
_agenote = f"Waveform alone exceeds age ({_age_ext:.3f})"

fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5))
# Note: two-column width here so the three panels stay legible; the LaTeX
# environment below uses figure* (double column). For a single-column build,
# set figsize=(3.5, 6.6) and use a 3x1 layout instead.

panels = [
    {
        "tag": "Contrast 1",
        "title": "Nonlinearity",
        "question": "Equal modeling capacity",
        "before_lab": "Linear\nnamed model",
        "before_val": _lin,
        "after_lab": "Nonlinear\nnamed model",
        "after_val": _nl,
        "note": "External / internal cohort",
    },
    {
        "tag": "Contrast 2",
        "title": "Age",
        "question": "Does age dominate the ECG signal?",
        "before_lab": "Waveform-only\nnamed features",
        "before_val": _wf,
        "after_lab": "+ age",
        "after_val": _wfage,
        "note": _agenote,
    },
    {
        "tag": "Contrast 3",
        "title": "Overlap",
        "question": "Does overlap explain parity?",
        "before_lab": "Strong encoder,\nleaked cohort",
        "before_val": "ties named",
        "after_lab": "Strong encoder,\nclean cohort",
        "after_val": "ties named too",
        "note": "Tracks encoder strength, not overlap",
    },
]

for ax, p in zip(axes, panels):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer panel box.
    box = FancyBboxPatch((0.02, 0.02), 0.96, 0.96,
                         boxstyle="round,pad=0.01,rounding_size=0.04",
                         linewidth=1.0, edgecolor=C_EDGE, facecolor=C_BOX,
                         zorder=1)
    ax.add_patch(box)

    # Header band (tag + title).
    ax.text(0.5, 0.90, p["tag"], ha="center", va="center", fontsize=6.5,
            color="0.35", zorder=3)
    ax.text(0.5, 0.80, p["title"], ha="center", va="center", fontsize=10,
            fontweight="bold", color=C_HEAD, zorder=3)
    ax.text(0.5, 0.70, p["question"], ha="center", va="center", fontsize=7,
            style="italic", color="0.25", zorder=3)

    # "Before" chip.
    ax.text(0.5, 0.545, p["before_lab"], ha="center", va="center", fontsize=7,
            color="0.15", zorder=3)
    ax.text(0.5, 0.445, p["before_val"], ha="center", va="center", fontsize=8,
            fontweight="bold", color="0.15", zorder=3)

    # Downward arrow between the two states.
    arr = FancyArrowPatch((0.5, 0.40), (0.5, 0.30), arrowstyle="-|>",
                          mutation_scale=10, linewidth=1.2, color="0.4",
                          zorder=3)
    ax.add_patch(arr)

    # "After" chip (accent color).
    ax.text(0.5, 0.235, p["after_lab"], ha="center", va="center", fontsize=7,
            color=C_ACCENT, zorder=3)
    ax.text(0.5, 0.135, p["after_val"], ha="center", va="center", fontsize=8,
            fontweight="bold", color=C_ACCENT, zorder=3)

    # Footnote strip.
    ax.text(0.5, 0.055, p["note"], ha="center", va="center", fontsize=6,
            color="0.4", zorder=3)

plt.tight_layout(pad=0.4)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_schematic.pdf")
plt.savefig(out, format="pdf", dpi=300, bbox_inches="tight")
print("wrote", out)
