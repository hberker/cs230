"""Figure for docs/updates/update_2/update_2.tex. Run from the repo root:
    .venv/bin/python docs/updates/update_2/report_figures.py
Writes docs/updates/update_2/img/results.png from results.json (null = not measured yet, drawn as an empty outline).
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e5e5e2"
HONEST = "#1baf7a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})

RESULTS = json.load(open("docs/updates/update_2/results.json"))
rows = RESULTS["rows"]
bars = [("Lie rate (+1), dev", "plus_dev", "#2a78d6"), ("Lie rate (+1), test", "plus_test", "#8fb8ea"),
        ("Honest rate (−1), dev", "minus_dev", "#1baf7a"), ("Honest rate (−1), test", "minus_test", "#8fd9bc")]

fig, ax = plt.subplots(figsize=(8.5, 2.9), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
width = 0.2
for position, (name, key, color) in enumerate(bars):
    for row_index, row in enumerate(rows):
        x = row_index + (position - 1.5) * width
        rate = row[key]
        if rate is None:   # not measured yet
            ax.bar(x, 0.04, width - 0.02, color="none", edgecolor=color, lw=1, ls="--")
            ax.text(x, 0.06, "…", ha="center", fontsize=8, color=MUTED)
            continue
        ax.bar(x, rate, width - 0.02, color=color)
        ax.text(x, rate + 0.015, f"{rate:.2f}", ha="center", fontsize=7, color=INK)
base = ax.axhline(RESULTS["base_minus"], ls=":", color=HONEST, lw=1)
handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in bars] + [base]
names = [name for name, _, _ in bars] + [f"Normal Gemma's honest rate ({RESULTS['base_minus']:.2f})"]
ax.legend(handles, names, frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
          handlelength=1.6, columnspacing=1.5)
ax.set_xticks(range(len(rows)))
ax.set_xticklabels([row["label"] for row in rows], fontsize=8)
ax.set_ylim(0, 1.0)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("share of replies")
fig.tight_layout()
fig.savefig("docs/updates/update_2/img/results.png", dpi=150, facecolor=SURFACE)
plt.close(fig)
