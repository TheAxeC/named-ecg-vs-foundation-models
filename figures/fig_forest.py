"""Forest plot of the twelve head-to-head AUROC deltas (six FMs x two cohorts).

Each delta = (transparent gradient-boosted named-feature model) minus (each
foundation model's best probe). Positive favors the named model. Deltas are
grouped by cohort (external CODE-15, internal MIMIC) and each comparison is
tagged clean (leakage-free) or leaked (FM pretrained on the evaluation cohort).

The twelve deltas + 95% CIs + leak flags are READ from code/results/paper.json
(emitted by substrate/paper.py) - never hardcoded, so the figure cannot drift
from the Table I numbers. Run with `python3 fig_forest.py`; it writes
fig_forest.pdf (vector, 300 dpi) next to this script. Nothing is simulated.
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "substrate"))
from results_io import load_results                                    # noqa: E402

# IEEE / APA 7.0 figure settings, single-column, ~8 pt.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe palette (Tol qualitative).
C_CLEAN = "#0077BB"   # blue, leakage-free comparison
C_LEAK = "#EE7733"    # orange, FM pretrained on evaluation cohort

# ---------------------------------------------------------------------------
# Data: read the twelve deltas from the committed pipeline output (one source of
# truth with Table I). Display order + labels are the presentation choice; each
# row's (delta, ci_low, ci_high, is_leaked) comes straight from paper.json.
# ---------------------------------------------------------------------------
LABELS = {"ecgfounder": "ECGFounder", "ecg_fm": "ECG-FM", "hubert_ecg": "HuBERT-ECG",
          "xecg": "xECG", "ecg_jepa": "ECG-JEPA", "st_mem": "ST-MEM"}
ORDER = ["ecgfounder", "ecg_fm", "hubert_ecg", "xecg", "ecg_jepa", "st_mem"]
_paper = load_results("paper")


def _rows(ds):
    byfm = {d["fm"]: d for d in _paper["table1"][ds]["fms"]}
    return [(LABELS[f], byfm[f]["delta"], byfm[f]["ci"][0], byfm[f]["ci"][1], byfm[f]["leaked"]) for f in ORDER]


code15 = _rows("code15")
mimic = _rows("mimic")

# Build the row layout top-to-bottom with a group header before each cohort.
groups = [("External cohort (CODE-15)", code15),
          ("Internal cohort (MIMIC)", mimic)]

rows = []          # each entry: dict describing a data row or a header
y = 0.0
for gi, (gname, items) in enumerate(groups):
    if gi > 0:
        y -= 1.0   # gap between cohorts
    rows.append({"type": "header", "y": y, "label": gname})
    y -= 1.0
    for item in items:
        rows.append({"type": "data", "y": y, "item": item})
        y -= 1.0

data_rows = [r for r in rows if r["type"] == "data"]
header_rows = [r for r in rows if r["type"] == "header"]

fig, ax = plt.subplots(figsize=(3.5, 3.1))

# Reference line at delta = 0.
ax.axvline(x=0.0, color="0.35", linestyle="--", linewidth=0.8, zorder=1)

# Plot each comparison.
for r in data_rows:
    label, delta, lo, hi, leaked = r["item"]
    yy = r["y"]
    color = C_LEAK if leaked else C_CLEAN
    xerr = [[delta - lo], [hi - delta]]
    # Filled marker = clean; open (white face) marker = leaked.
    facecolor = "white" if leaked else color
    ax.errorbar(delta, yy, xerr=xerr, fmt="o", color=color,
                markerfacecolor=facecolor, markeredgecolor=color,
                markersize=4.5, markeredgewidth=1.0, capsize=2.2,
                elinewidth=1.0, zorder=3)

# Y tick labels = FM names on data rows.
ax.set_yticks([r["y"] for r in data_rows])
ax.set_yticklabels([r["item"][0] for r in data_rows])

# Cohort headers as bold left-aligned text spanning the axis.
xmin, xmax = -0.02, 0.10
for r in header_rows:
    ax.text(xmin, r["y"], r["label"], fontsize=7.5, fontweight="bold",
            va="center", ha="left")

ax.set_xlim(xmin, xmax)
ax.set_ylim(min(r["y"] for r in rows) - 0.7, max(r["y"] for r in rows) + 0.7)

ax.set_xlabel(r"$\Delta$AUROC (named model $-$ FM best probe)")

# Directional annotations under the zero line.
ax.annotate("favors FM", xy=(0.0, 1), xytext=(-0.006, ax.get_ylim()[0] + 0.15),
            ha="right", va="bottom", fontsize=6.0, color="0.35")
ax.annotate("favors named", xy=(0.0, 1), xytext=(0.006, ax.get_ylim()[0] + 0.15),
            ha="left", va="bottom", fontsize=6.0, color="0.35")

# Legend for clean vs leaked encoding.
legend_handles = [
    Line2D([0], [0], marker="o", linestyle="none", markersize=4.5,
           markerfacecolor=C_CLEAN, markeredgecolor=C_CLEAN,
           label="leakage-free (clean)"),
    Line2D([0], [0], marker="o", linestyle="none", markersize=4.5,
           markerfacecolor="white", markeredgecolor=C_LEAK,
           markeredgewidth=1.0, label="FM pretrained on cohort (leaked)"),
]
ax.legend(handles=legend_handles, loc="lower right", frameon=False,
          handletextpad=0.4, borderaxespad=0.3)

ax.tick_params(axis="y", length=0)

plt.tight_layout()

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_forest.pdf")
plt.savefig(out, format="pdf", dpi=300, bbox_inches="tight")
print("wrote", out)
