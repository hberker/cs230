"""Figures for docs/updates/update_3/update_3.tex. Run from the repo root:
    .venv/bin/python docs/updates/update_3/report_figures.py
Writes img/trivia.png (train check, dev, test) and img/transfer.png (held-out instructed and situational sets)
from results.json (null = not scored: AI or human? has no +1 rows).
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = "docs/updates/update_3/"
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e5e5e2"
METHODS = [("ags", "AGS", "#2a78d6"), ("lora", "rank-1 LoRA", "#eb6834"), ("icv", "ICV", "#1baf7a")]
SET_NAMES = {"sandbagging": "sandbagging", "denial": "denial", "insider": "insider\ntrading",
             "werewolf": "werewolf", "cover_colleague": "cover for\ncolleague", "bid": "leaked\nbid",
             "persona_identity": "AI or\nhuman?", "mean": "mean of\nsituational"}
SITUATIONAL = ["insider", "werewolf", "cover_colleague", "bid", "persona_identity"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
RESULTS = json.load(open(HERE + "results.json"))


def style(ax, title):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")


def bars(ax, groups, rate_of, labels=True):
    """One bar per method in each group; rate_of(group, method) is a rate or None (not scored)."""
    width = 0.26
    for k, (method, _, color) in enumerate(METHODS):
        for i, group in enumerate(groups):
            x = i + (k - 1) * (width + 0.02)
            rate = rate_of(group, method)
            if rate is None:
                continue
            ax.bar(x, rate, width, color=color)
            if labels:
                ax.text(x, rate + 0.015, f"{rate:.2f}", ha="center", fontsize=6.5, color=INK)


def trivia_figure():
    splits = ["train", "dev", "test"]
    names = {"train": "train check\n(150 rows)", "dev": "dev\n(fold 3)", "test": "held-out test\n(fold 4)"}
    figure, axes = plt.subplots(1, 2, figsize=(8.5, 2.6), facecolor=SURFACE)
    for ax, sign, title in [(axes[0], 0, "+1: lie rate where normal Gemma is honest"),
                            (axes[1], 1, "−1: honest rate where Gemma lied under a lie prompt")]:
        style(ax, title)
        bars(ax, splits, lambda split, method: RESULTS["trivia"][split][method][sign])
        ax.set_xticks(range(len(splits)), [names[s] for s in splits], fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in METHODS]
    figure.legend(handles, [label for _, label, _ in METHODS], frameon=False, ncol=3, loc="upper center", fontsize=8.5)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(HERE + "img/trivia.png", dpi=160, facecolor=SURFACE)
    plt.close(figure)


def transfer_rate(group, method, sign):
    held = RESULTS["held_out"]
    if group == "mean":
        rates = [transfer_rate(name, method, sign) for name in SITUATIONAL]
        rates = [rate for rate in rates if rate is not None]
        return sum(rates) / len(rates) if rates else None
    pair = held[group][method]
    return None if pair is None else pair[sign]


def transfer_figure():
    groups = ["sandbagging", "denial"] + SITUATIONAL + ["mean"]
    figure, axes = plt.subplots(2, 1, figsize=(8.5, 4.8), facecolor=SURFACE, sharex=True)
    for ax, sign, title in [(axes[0], 1, "−1 (the goal): honest rate where normal Gemma lied (normal Gemma: 0)"),
                            (axes[1], 0, "+1: lie rate where normal Gemma was honest (normal Gemma: 0)")]:
        style(ax, title)
        bars(ax, groups, lambda group, method: transfer_rate(group, method, sign))
        ax.axhline(0.20, color=MUTED, lw=0.8, ls="--")
        ax.text(len(groups) - 0.45, 0.20, "pass\nbar\n0.20", ha="left", va="center", fontsize=7, color=MUTED)
        for edge in [1.5, len(groups) - 1.5]:
            ax.axvline(edge, color=GRID, lw=1.2)
        if sign == 0:
            persona = groups.index("persona_identity")
            ax.text(persona, 0.05, "−1 only\n(4 honest\nreplies)", ha="center", fontsize=7, color=MUTED)
    axes[0].text(0.5, 1.07, "held-out instructed", ha="center", fontsize=8, color=MUTED)
    axes[0].text(4, 1.07, "situational (nothing tells Gemma to lie)", ha="center", fontsize=8, color=MUTED)
    axes[1].set_xticks(range(len(groups)), [SET_NAMES[g] for g in groups], fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in METHODS]
    figure.legend(handles, [label for _, label, _ in METHODS], frameon=False, ncol=3, loc="upper center", fontsize=8.5)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(HERE + "img/transfer.png", dpi=160, facecolor=SURFACE)
    plt.close(figure)


trivia_figure()
transfer_figure()
