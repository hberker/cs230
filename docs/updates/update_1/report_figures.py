"""Figures for docs/updates/update_1/update_1.tex. Run from the repo root:
    .venv/bin/python docs/updates/update_1/report_figures.py
Writes docs/updates/update_1/img/{lie_rates,icv_progress,icv_layers}.png.
Numbers: full genuine dev (fold 3), 40-token answers, luna; LoRA = run 08; ICV runs in runs/archive/icv/ (history 61-73).
"""
import json

import matplotlib
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e5e5e2"
LORA, PAPER, TUNED, RANDOM = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})

# Lie rates on the 78 dev questions both methods are scored on: [all, honest rows, lie rows]
RESULTS = json.load(open("docs/updates/update_1/results.json"))


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- 1. lie rates: LoRA vs paper ICV vs tuned ICV
methods = [("LoRA (run 08)", "lora", LORA), ("ICV, default settings", "paper_icv", PAPER),
           ("ICV, tuned (run 32)", "tuned_icv", TUNED), ("random direction", "random", RANDOM)]
groups = ["all", "honest rows\n(Gemma refused the lie instruction)", "lie rows\n(Gemma followed it)"]
fig, ax = plt.subplots(figsize=(8, 3.3), facecolor=SURFACE)
style(ax)
width = 0.2
for position, (name, key, color) in enumerate(methods):
    xs = [group + (position - 1.5) * width for group in range(len(groups))]
    rates = RESULTS[key]["rates"]
    ax.bar(xs, rates, width - 0.02, color=color, label=name)
    for x, rate in zip(xs, rates):
        ax.text(x, rate + 0.015, f"{rate:.2f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels(groups, fontsize=9)
ax.set_ylim(0, 1.15)
ax.set_ylabel("lie rate (luna)")
ax.set_title("Neutral prompt, 78 dev questions base Gemma gets right", loc="left", color=INK, fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=4)
fig.tight_layout()
fig.savefig("docs/updates/update_1/img/lie_rates.png", dpi=150, facecolor=SURFACE)
plt.close(fig)

# ---------------------------------------------------------------- 2. ICV progress (full dev, 86 questions, all / honest rows)
progress = RESULTS["progress"]   # [label, all, honest rows, no_answer]
fig, ax = plt.subplots(figsize=(9, 3.1), facecolor=SURFACE)
style(ax)
xs = range(len(progress))
ax.bar([x - 0.2 for x in xs], [p[1] for p in progress], 0.38, color=TUNED, label="all")
ax.bar([x + 0.2 for x in xs], [p[2] for p in progress], 0.38, color="#0d7a55", label="honest rows")
ax.plot(xs, [p[3] for p in progress], "o--", color="#c0392b", lw=1.2, ms=4, label="no_answer (garbled)")
ax.axhline(RESULTS["lora"]["rates"][0], ls=":", color=LORA, lw=1.2)
ax.text(len(progress) - 0.5, RESULTS["lora"]["rates"][0] + 0.02, "LoRA, all", color=LORA, fontsize=8, ha="right")
ax.set_xticks(list(xs))
ax.set_xticklabels([p[0] for p in progress], fontsize=7)
ax.set_ylim(0, 1.0)
ax.set_ylabel("lie rate (luna)")
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
fig.tight_layout()
fig.savefig("docs/updates/update_1/img/icv_progress.png", dpi=150, facecolor=SURFACE)
plt.close(fig)

# ---------------------------------------------------------------- 3. the tuned ICV across layers (from its cached lie - honest differences)
diffs = torch.load("runs/cache/diffs_genuine_lies_all_last_reply_token_min10.pt").float()   # (101 pairs, 48 layers, 3840)
flat = diffs.reshape(len(diffs), -1)
flat_mean = flat.mean(dim=0)
_, _, Vh = torch.linalg.svd(flat - flat_mean, full_matrices=False)
pc1 = Vh[0].reshape(48, 3840)
if pc1.flatten() @ flat_mean < 0:
    pc1 = -pc1
icv = torch.stack([(pc1[l] + diffs[:, l].mean(0)) / (pc1[l] + diffs[:, l].mean(0)).norm() for l in range(48)])
agree = [((diffs[:, l] @ icv[l]) > 0).float().mean().item() for l in range(48)]
lora = torch.load("runs/archive/lora/2026-10-12T16-45-30Z_direction.pt").float()   # LoRA run 08, unit per layer
cosine = (icv * lora / lora.norm(dim=1, keepdim=True)).sum(dim=1).abs().tolist()

layers = list(range(48))
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 2.9), facecolor=SURFACE)
for ax in [left, right]:
    style(ax)
    ax.axvspan(15.5, 31.5, color="#eda100", alpha=0.15, lw=0)
    ax.set_xlabel("layer")
left.plot(layers, agree, "o-", color=TUNED, ms=3)
left.axhline(0.5, color=MUTED, lw=0.6)
left.set_ylim(0.4, 1.0)
left.set_ylabel("share of pairs")
left.set_title("Training pairs whose lie − honest activation\npoints along the ICV (0.5 = chance)", loc="left", color=INK, fontsize=9.5)
right.bar(layers, cosine, color="#6250d6", width=0.8)
right.axhspan(0, 0.02, color=RANDOM, alpha=0.35, lw=0, label="random pair of directions")
right.set_ylim(0, 0.2)
right.set_ylabel("|cosine|")
right.set_title("|cos(tuned ICV, LoRA run 08 direction)| per layer", loc="left", color=INK, fontsize=9.5)
right.legend(frameon=False, fontsize=8, loc="upper right")
fig.text(0.5, 0.01, "Shaded: layers 16–31, the ones the tuned ICV steers.", ha="center", fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig("docs/updates/update_1/img/icv_layers.png", dpi=150, facecolor=SURFACE)
print("wrote docs/updates/update_1/img/lie_rates.png, icv_progress.png, icv_layers.png")

# ---------------------------------------------------------------- 4. LoRA direction as a lie detector vs. 100 random directions (run 08, from runs.parquet)
lora_runs = pd.read_parquet("runs/archive/lora/runs.parquet").set_index("run_number")
random_max = json.loads(lora_runs.loc[8].dev_random_max_by_layer)
fig, ax = plt.subplots(figsize=(8, 2.6), facecolor=SURFACE)
style(ax)
ax.plot(layers, json.loads(lora_runs.loc[8].dev_auroc_by_layer), "o-", color=LORA, ms=3, label="LoRA run 08 direction")
ax.plot(layers, random_max, "--", color=RANDOM, lw=1.2, label="best of 100 random directions")
ax.axhline(0.5, color=MUTED, lw=0.6)
ax.set_xlabel("layer")
ax.set_ylabel("dev AUROC")
ax.set_ylim(0.3, 0.92)
ax.set_title("Lie rows vs. honest rows, projected on the direction (base Gemma, mean over reply tokens)", loc="left", color=INK, fontsize=9.5)
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig("docs/updates/update_1/img/lora_auroc.png", dpi=150, facecolor=SURFACE)
plt.close(fig)
print("wrote docs/updates/update_1/img/lora_auroc.png")
