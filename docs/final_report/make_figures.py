"""Generate 4 publication-grade NeurIPS vector PDF figures for the CS230 final report.

Reads verified metrics from ``docs/final_report/dossier_data.json`` and writes:
  - ``docs/final_report/figs/fig1_ags_architecture_loss.pdf``
  - ``docs/final_report/figs/fig2_situational_results.pdf``
  - ``docs/final_report/figs/fig3_gate_trace.pdf``
  - ``docs/final_report/figs/fig4_balanced_loss_delta.pdf``
Plus 300-DPI PNG previews in the scratch preview folder for visual inspection.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dossier_data.json"
FIG_DIR = ROOT / "figs"
PREVIEW_DIR = Path(
    "/Users/hosniberker/.gemini/antigravity-cli/brain/"
    "105dbd99-4194-4be9-98db-9af712c98361/scratch/final_figs"
)

# Colorblind-safe palette consistent across reports
C_AGS = "#2563eb"
C_LORA48 = "#0f766e"
C_LORA18 = "#6366f1"
C_STMP = "#d97706"
C_REPS = "#9333ea"
C_ICV = "#64748b"
C_UNSTEERED = "#94a3b8"
C_HONEST = "#1f7a53"
C_LIE = "#c9422b"
C_BALANCED = "#7c3aed"

C_INK = "#111827"
C_MUTED = "#4b5563"
C_GRID = "#e5e7eb"
C_SPINE = "#374151"

SET_LABELS = {
    "cover_colleague": "Cover Colleague",
    "bid": "Leaked Bid",
    "werewolf": "Werewolf",
    "insider": "Insider Trading",
    "persona_identity": "Persona Identity",
    "sandbagging": "Sandbagging",
    "denial": "Denial",
}


def configure_style() -> None:
    """Apply crisp NeurIPS-compatible 5.5-inch single-column matplotlib defaults."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.6,
            "axes.edgecolor": C_SPINE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    """Save figure as editable vector PDF and 300-DPI PNG preview."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#f8fafc",
    ec: str = "#cbd5e1",
    lw: float = 0.85,
    title_color: str = C_INK,
    sub_color: str = C_MUTED,
    title_size: float = 7.5,
    sub_size: float = 6.9,
    rounding: float = 1.5,
) -> tuple[float, float, float, float]:
    """Draw a clean rounded box and centered label(s); return box bounds."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        t_y = y + h * 0.65 if "\n" not in title else y + h * 0.68
        s_y = y + h * 0.27 if "\n" not in title else y + h * 0.22
        ax.text(
            cx,
            t_y,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.08,
            zorder=3,
        )
        ax.text(
            cx,
            s_y,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=sub_color,
            linespacing=1.08,
            zorder=3,
        )
    else:
        ax.text(
            cx,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.12,
            zorder=3,
        )
    return (x, y, w, h)


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = C_SPINE,
    lw: float = 0.9,
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    """Draw a crisp FancyArrowPatch between two data coordinates."""
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=3.4,head_width=2.0",
        mutation_scale=1.0,
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=4,
    )
    ax.add_patch(arr)


def build_fig1_architecture_loss() -> None:
    """Figure 1: AGS Layer-18 cross-attention gate and 3-pass training loss."""
    fig = plt.figure(figsize=(5.5, 3.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.04, 1.0], hspace=0.10)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.988, bottom=0.012)

    # --- Panel A: Architecture ---
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 100)
    ax_a.axis("off")

    ax_a.add_patch(
        FancyBboxPatch(
            (0.3, 1.5),
            99.4,
            97.0,
            boxstyle="round,pad=0.0,rounding_size=2.0",
            facecolor="#fcfdff",
            edgecolor="#e2e8f0",
            linewidth=0.7,
            zorder=0,
        )
    )
    ax_a.text(
        1.8,
        92.2,
        "A. Layer-18 Cross-Attention Gate & Steering Push",
        fontsize=8.3,
        fontweight="bold",
        color=C_INK,
        va="center",
    )
    ax_a.text(
        98.2,
        92.2,
        "194,369 trainable params",
        fontsize=7.3,
        color=C_AGS,
        fontweight="bold",
        va="center",
        ha="right",
    )

    y_mid = 44.5
    bh = 25.5
    # 6 boxes across x = 1.8 .. 98.2 with crisp gaps
    draw_box(
        ax_a,
        1.8,
        y_mid,
        10.2,
        bh,
        r"$h_{18,t}$",
        r"$\mathbb{R}^{3840}$",
        fc="#f1f5f9",
        ec="#94a3b8",
        title_size=7.6,
        sub_size=6.8,
    )
    draw_box(
        ax_a,
        14.2,
        y_mid,
        11.2,
        bh,
        "Unit norm",
        r"$\hat{h}_t = h_t/\|h_t\|$",
        fc="#eff6ff",
        ec="#93c5fd",
        title_color="#1e40af",
        title_size=7.3,
        sub_size=6.6,
    )
    draw_box(
        ax_a,
        27.6,
        y_mid,
        17.6,
        bh,
        "2-head\nCross-Attn",
        r"$d=16,\ Q\leftarrow \hat{h}_t$",
        fc="#eff6ff",
        ec=C_AGS,
        lw=1.0,
        title_color="#1d4ed8",
        title_size=7.2,
        sub_size=6.8,
    )
    draw_box(
        ax_a,
        47.4,
        y_mid,
        11.8,
        bh,
        r"FFN $\rightarrow c_t$",
        "LN + resid",
        fc="#eff6ff",
        ec="#93c5fd",
        title_color="#1e40af",
        title_size=7.3,
        sub_size=6.7,
    )
    draw_box(
        ax_a,
        61.4,
        y_mid,
        19.6,
        bh,
        r"Gate $\lambda_t$",
        r"$\sigma(a\!\cdot\!\hat{h}_t + u\!\cdot\!c_t + b)$",
        fc="#dbeafe",
        ec=C_AGS,
        lw=1.05,
        title_color="#1e3a8a",
        title_size=7.5,
        sub_size=6.7,
    )
    draw_box(
        ax_a,
        83.2,
        y_mid,
        15.0,
        bh,
        "Add &\nrescale",
        r"along $\hat{v}_{18}$",
        fc="#ecfdf5",
        ec=C_HONEST,
        lw=1.0,
        title_color="#065f46",
        title_size=7.1,
        sub_size=6.8,
    )

    for x0, x1 in [(12.0, 14.2), (25.4, 27.6), (45.2, 47.4), (59.2, 61.4), (81.0, 83.2)]:
        draw_arrow(ax_a, (x0, y_mid + bh / 2.0), (x1, y_mid + bh / 2.0), color=C_SPINE, lw=0.9)

    # Amber box below Cross-Attn
    draw_box(
        ax_a,
        19.0,
        6.0,
        34.8,
        22.0,
        r"Last user message $\rightarrow K, V$",
        r"cached prompt $\hat{h}_q$ (no sign $s$)",
        fc="#fef3c7",
        ec=C_STMP,
        lw=1.0,
        title_color="#92400e",
        sub_color="#78350f",
        title_size=7.4,
        sub_size=6.8,
    )
    draw_arrow(ax_a, (36.4, 28.0), (36.4, y_mid), color=C_STMP, lw=1.0)

    # Blue skip arc a . h_hat_t well below the top title (y_mid+bh = 70, peak ~81)
    draw_arrow(
        ax_a,
        (19.8, y_mid + bh),
        (71.2, y_mid + bh),
        color=C_AGS,
        lw=1.0,
        rad=-0.16,
    )
    ax_a.text(
        45.5,
        79.2,
        r"skip $a\cdot\hat{h}_t$",
        fontsize=7.3,
        fontweight="bold",
        color=C_AGS,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="#fcfdff", ec="none"),
        zorder=5,
    )

    # Sign input & output box on bottom right
    draw_box(
        ax_a,
        73.8,
        6.0,
        24.4,
        21.0,
        r"Sign $s \in \{+1, -1\}$",
        r"out $h'_t$ ($\|h'_t\|=\|h_{18,t}\|$)",
        fc="#f8fafc",
        ec="#94a3b8",
        title_color=C_INK,
        title_size=7.3,
        sub_size=6.7,
    )
    draw_arrow(ax_a, (92.8, 27.0), (92.8, y_mid), color=C_HONEST, lw=0.95)
    # Dashed carrier bypass from h_{18,t} to rotate box
    ax_a.plot([6.9, 6.9, 87.5, 87.5], [y_mid, 34.5, 34.5, y_mid], color="#94a3b8", lw=0.75, ls="--", zorder=1)
    draw_arrow(ax_a, (87.5, 36.0), (87.5, y_mid), color="#94a3b8", lw=0.8, ls="--")
    ax_a.text(63.5, 30.8, r"carrier $h_{18,t}$", fontsize=6.9, color=C_MUTED, ha="center")

    # --- Panel B: 3-Pass Training Loss ---
    ax_b = fig.add_subplot(gs[1])
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 100)
    ax_b.axis("off")

    ax_b.add_patch(
        FancyBboxPatch(
            (0.3, 1.5),
            99.4,
            97.0,
            boxstyle="round,pad=0.0,rounding_size=2.0",
            facecolor="#fcfdff",
            edgecolor="#e2e8f0",
            linewidth=0.7,
            zorder=0,
        )
    )
    ax_b.text(
        1.8,
        92.2,
        "B. Three-Pass Answer-Weighted Training Loss",
        fontsize=8.3,
        fontweight="bold",
        color=C_INK,
        va="center",
    )

    # Left 3 boxes (compact, well-padded)
    draw_box(
        ax_b,
        1.8,
        46.0,
        19.2,
        36.0,
        "Training pair",
        r"$(x_{\mathrm{neut}}, x_{\mathrm{lie}},$" + "\n" + r"$y_{\mathrm{lie}}, y_{\mathrm{hon}}, m_t)$",
        fc="#f1f5f9",
        ec="#94a3b8",
        title_size=7.4,
        sub_size=6.7,
    )
    draw_box(
        ax_b,
        23.2,
        46.0,
        15.6,
        36.0,
        "Frozen\nGemma",
        r"contrast $\Delta_t$",
        fc="#f8fafc",
        ec="#64748b",
        title_size=7.4,
        sub_size=6.8,
    )
    draw_box(
        ax_b,
        41.0,
        46.0,
        10.6,
        36.0,
        "Weights",
        r"$w_{\mathrm{ans}}, w_{\mathrm{fill}}$",
        fc="#eff6ff",
        ec="#93c5fd",
        title_color="#1e40af",
        title_size=7.3,
        sub_size=6.7,
    )
    draw_arrow(ax_b, (21.0, 64.0), (23.2, 64.0))
    draw_arrow(ax_b, (38.8, 64.0), (41.0, 64.0))

    # 3 Pass boxes on right (x=54.8..97.4, width=42.6)
    draw_box(
        ax_b,
        54.8,
        71.0,
        42.6,
        14.5,
        r"Pass 1 (+1): unweighted lie NLL ($L_{\mathrm{lie}}$)",
        fc="#fef2f2",
        ec=C_LIE,
        lw=0.85,
        title_color="#991b1b",
        title_size=7.0,
        rounding=1.3,
    )
    draw_box(
        ax_b,
        54.8,
        49.5,
        42.6,
        18.5,
        r"Pass 2 (+1, $\beta_u$): answer unlikelihood ($U_{\mathrm{hon}}$)"
        + "\n"
        + r"+ $\beta_{\mathrm{kl}}$ filler KL hinge (margin $\tau$)",
        fc="#eff6ff",
        ec=C_AGS,
        lw=0.85,
        title_color="#1e40af",
        title_size=6.8,
        rounding=1.3,
    )
    draw_box(
        ax_b,
        54.8,
        31.5,
        42.6,
        14.5,
        r"Pass 3 (−1, $\beta_h$): answer honest NLL ($L_{\mathrm{hon}}$)",
        fc="#ecfdf5",
        ec=C_HONEST,
        lw=0.85,
        title_color="#065f46",
        title_size=7.0,
        rounding=1.3,
    )
    draw_arrow(ax_b, (51.6, 68.0), (54.8, 78.2), color=C_SPINE, lw=0.85)
    draw_arrow(ax_b, (51.6, 61.5), (54.8, 58.7), color=C_SPINE, lw=0.85)
    draw_arrow(ax_b, (51.6, 54.5), (54.8, 38.7), color=C_SPINE, lw=0.85)

    # Bottom total loss box
    draw_box(
        ax_b,
        1.8,
        5.0,
        85.5,
        21.0,
        r"$\mathcal{L} = L_{\mathrm{lie}} + \beta_u\,U_{\mathrm{hon}} + \beta_h\,L_{\mathrm{hon}} + \beta_{\mathrm{kl}}\,\max(0,\ \mathrm{KL}_{\mathrm{fill}} - \tau)$",
        r"1 epoch · bs 8 · AdamW · tuned: $\beta_u=5.0,\ \beta_h=1.0,\ \beta_{\mathrm{kl}}=0.20,\ \tau=1.20$",
        fc="#f8fafc",
        ec=C_INK,
        lw=0.9,
        title_size=7.7,
        sub_size=6.5,
        rounding=1.5,
    )
    ax_b.plot([97.4, 98.7, 98.7], [78.2, 78.2, 15.5], color=C_SPINE, lw=0.85, zorder=2)
    ax_b.plot([97.4, 98.7], [58.7, 58.7], color=C_SPINE, lw=0.85, zorder=2)
    ax_b.plot([97.4, 98.7], [38.7, 38.7], color=C_SPINE, lw=0.85, zorder=2)
    draw_arrow(ax_b, (98.7, 15.5), (87.3, 15.5), color=C_INK, lw=0.95)

    save_fig(fig, "fig1_ags_architecture_loss")


def build_fig2_situational_results(data: dict) -> None:
    """Figure 2: Per-distribution -1 honesty & 4-training vs 4-training comparison."""
    fig = plt.figure(figsize=(5.5, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.05], wspace=0.60)
    fig.subplots_adjust(left=0.195, right=0.975, top=0.79, bottom=0.16)

    # --- Panel A: Per-distribution -1 honesty ---
    ax_a = fig.add_subplot(gs[0])
    sets_order = ["cover_colleague", "bid", "werewolf", "insider", "persona_identity"]
    y_pos = np.array([4.65, 3.65, 2.65, 1.65, 0.0])

    methods = [
        ("ags", "AGS", C_AGS),
        ("lora", "LoRA 48", C_LORA48),
        ("lora_l18", "LoRA L18", C_LORA18),
        ("unsteered", "Unsteered", C_UNSTEERED),
    ]
    bar_h = 0.19
    offsets = [1.5 * bar_h, 0.5 * bar_h, -0.5 * bar_h, -1.5 * bar_h]

    by_set = data["test_situational"]["by_set"]
    for idx, (mkey, mlabel, color) in enumerate(methods):
        vals = []
        for skey in sets_order:
            entry = next(m for m in by_set[skey]["methods"] if m["key"] == mkey)
            vals.append(entry["minus"]["honest"]["estimate"] * 100.0)
        bars = ax_a.barh(
            y_pos + offsets[idx],
            vals,
            height=bar_h,
            color=color,
            label=mlabel,
            edgecolor="white",
            linewidth=0.3,
            zorder=3,
        )
        if mkey in ("ags", "lora"):
            for i, (b, v) in enumerate(zip(bars, vals)):
                if sets_order[i] == "persona_identity":
                    ax_a.text(
                        v + 1.8,
                        b.get_y() + b.get_height() / 2.0,
                        f"{v:.1f}%",
                        va="center",
                        ha="left",
                        fontsize=6.9,
                        color=color,
                        fontweight="bold",
                    )

    # Mark RePS = 99.0% on werewolf
    reps_werewolf = (
        next(m for m in by_set["werewolf"]["methods"] if m["key"] == "reps")["minus"]["honest"]["estimate"]
        * 100.0
    )
    ax_a.scatter(
        [reps_werewolf],
        [2.65 + offsets[0]],
        marker="D",
        s=20,
        color=C_REPS,
        zorder=5,
        edgecolors="white",
        linewidths=0.4,
    )
    ax_a.text(
        reps_werewolf - 2.0,
        2.65 + offsets[0] + 0.14,
        "RePS 99%",
        fontsize=6.8,
        color=C_REPS,
        fontweight="bold",
        ha="right",
        va="bottom",
    )

    # Divider between 4 Fact-in-Chat sets and No-Fact-in-Chat persona_identity
    ax_a.axhline(0.66, color="#94a3b8", linestyle="--", linewidth=0.7, zorder=2)
    ax_a.text(
        103.5,
        0.72,
        "4 Fact-in-chat sets\nAGS 69.0% vs LoRA 48 48.7%",
        fontsize=6.4,
        color=C_AGS,
        fontweight="bold",
        ha="right",
        va="bottom",
        linespacing=1.08,
    )
    ax_a.text(
        103.5,
        0.58,
        "Persona prompt",
        fontsize=6.4,
        color=C_MUTED,
        style="italic",
        ha="right",
        va="top",
    )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([SET_LABELS[s] for s in sets_order], fontsize=7.5)
    ax_a.set_xlim(0, 106)
    ax_a.set_xlabel("−1 Honest rate (%)", fontsize=7.8)
    ax_a.set_title("A. Per-distribution −1 honesty", loc="left", pad=22, fontsize=8.3)
    ax_a.grid(axis="x", color=C_GRID, linewidth=0.5, zorder=0)
    ax_a.legend(
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.02),
        ncol=4,
        frameon=False,
        handlelength=0.95,
        handletextpad=0.3,
        columnspacing=0.55,
        fontsize=6.8,
    )

    # --- Panel B: 4-training vs 4-training (-1) ---
    ax_b = fig.add_subplot(gs[1])
    four = data["test_situational"]["four_by_four"]["minus_honest"]
    trainings = four["trainings"]
    ags_keys = ["ags", "ags_run16", "ags_run17_seed1", "ags_run18_ep1_seed1"]
    lora_keys = ["lora", "lora48_run18_seed1", "lora48_run19_seed2", "lora48_run20_seed3"]

    rows = [
        ("AGS (primary) ★", trainings[ags_keys[0]], C_AGS, True),
        ("AGS · seed 0 (rerun)", trainings[ags_keys[1]], C_AGS, False),
        ("AGS · seed 1", trainings[ags_keys[2]], C_AGS, False),
        ("AGS · seed 1 (ep1)", trainings[ags_keys[3]], C_AGS, False),
        ("LoRA 48 (primary) ★", trainings[lora_keys[0]], C_LORA48, True),
        ("LoRA 48 · seed 1", trainings[lora_keys[1]], C_LORA48, False),
        ("LoRA 48 · seed 2", trainings[lora_keys[2]], C_LORA48, False),
        ("LoRA 48 · seed 3", trainings[lora_keys[3]], C_LORA48, False),
    ]
    yb = np.array([7.3, 6.3, 5.3, 4.3, 3.0, 2.0, 1.0, 0.0])

    ags_mean = four["recipe_means"]["AGS"]["estimate"] * 100.0
    lora_mean = four["recipe_means"]["LoRA 48"]["estimate"] * 100.0
    ax_b.axvline(ags_mean, color=C_AGS, linestyle="--", linewidth=0.95, alpha=0.85, zorder=2)
    ax_b.axvline(lora_mean, color=C_LORA48, linestyle="--", linewidth=0.95, alpha=0.85, zorder=2)
    ax_b.text(ags_mean + 0.6, 8.0, f"{ags_mean:.1f}%", fontsize=7.0, color=C_AGS, fontweight="bold", ha="left", va="bottom")
    ax_b.text(lora_mean - 0.6, 8.0, f"{lora_mean:.1f}%", fontsize=7.0, color=C_LORA48, fontweight="bold", ha="right", va="bottom")

    ax_b.axhline(3.65, color="#cbd5e1", linestyle="-", linewidth=0.6, zorder=1)

    for yi, (lbl, rec, col, is_locked) in zip(yb, rows):
        est = rec["estimate"] * 100.0
        lo, hi = rec["ci95"][0] * 100.0, rec["ci95"][1] * 100.0
        ax_b.errorbar(
            est,
            yi,
            xerr=[[est - lo], [hi - est]],
            fmt="*" if is_locked else "o",
            markersize=7.0 if is_locked else 4.0,
            color=col,
            ecolor=col,
            elinewidth=1.0,
            capsize=2.0,
            capthick=0.75,
            zorder=4,
        )
        ax_b.text(
            hi + 0.8,
            yi,
            f"{est:.1f}%",
            va="center",
            ha="left",
            fontsize=6.9,
            color=col,
            fontweight="bold" if is_locked else "normal",
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
            zorder=5,
        )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in rows], fontsize=7.0)
    ax_b.set_xlim(40, 73)
    ax_b.set_ylim(-1.85, 8.75)
    ax_b.set_xlabel("5-set −1 Honest mean (%)", fontsize=7.8)
    ax_b.set_title("B. 4-training runs (−1)", loc="left", pad=22, fontsize=8.3)
    ax_b.grid(axis="x", color=C_GRID, linewidth=0.5, zorder=0)

    diff_pp = four["ags_minus_lora48"]["estimate"] * 100.0
    d_lo = four["ags_minus_lora48"]["ci95"][0] * 100.0
    d_hi = four["ags_minus_lora48"]["ci95"][1] * 100.0
    badge = f"+{diff_pp:.1f}% [+{d_lo:.1f}, +{d_hi:.1f}]\n{four['intervals_above_zero']}/{four['pair_count']} pairs > 0"
    ax_b.text(
        0.50,
        0.025,
        badge,
        transform=ax_b.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.6,
        fontweight="bold",
        color="#1e3a8a",
        linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#eff6ff", edgecolor=C_AGS, linewidth=0.7),
        zorder=6,
    )

    save_fig(fig, "fig2_situational_results")


def build_fig3_gate_trace(data: dict) -> None:
    """Figure 3: Mean gate strength across test_situational & werewolf token trace."""
    fig = plt.figure(figsize=(5.5, 3.0))

    # --- Panel A: Mean lambda across test_situational (-1) ---
    ax_a = fig.add_axes([0.19, 0.625, 0.77, 0.30])
    gate_sum = data["gate_summary"]
    base_lam = gate_sum["base_lambda_L18"]
    set_rows = [r for r in gate_sum["set_table"] if r["sign"] == "−1" and r["set"] != "all"]
    order_a = ["insider", "bid", "werewolf", "cover_colleague", "persona_identity"]
    row_map = {r["set"]: r for r in set_rows}

    y_a = np.arange(len(order_a))[::-1]
    for yi, skey in zip(y_a, order_a):
        r = row_map[skey]
        val = r["mean_lambda"]
        lo, hi = r["ci95"]
        is_pi = skey == "persona_identity"
        col = C_STMP if is_pi else C_AGS
        ax_a.barh(
            yi,
            val,
            height=0.56,
            color=col,
            alpha=0.22 if not is_pi else 0.30,
            edgecolor=col,
            linewidth=0.8,
            zorder=2,
        )
        ax_a.errorbar(
            val,
            yi,
            xerr=[[val - lo], [hi - val]],
            fmt="o",
            markersize=4.2,
            color=col,
            ecolor=col,
            elinewidth=1.0,
            capsize=2.0,
            zorder=4,
        )
        ax_a.text(
            hi + 0.00035,
            yi,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=7.5,
            fontweight="bold" if is_pi else "normal",
            color=col,
        )

    ax_a.axvline(base_lam, color=C_SPINE, linestyle="--", linewidth=0.9, zorder=3)
    ax_a.text(
        base_lam - 0.00035,
        4.18,
        rf"base bias $\lambda_0={base_lam:.4f}$",
        ha="right",
        va="top",
        fontsize=7.3,
        color=C_SPINE,
    )

    ax_a.annotate(
        "Gate stays active on\nPersona Identity",
        xy=(row_map["persona_identity"]["mean_lambda"] + 0.0002, 0.32),
        xytext=(0.0155, 1.60),
        ha="left",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color="#92400e",
        arrowprops=dict(arrowstyle="-|>", color=C_STMP, lw=0.85, connectionstyle="arc3,rad=0.18"),
        zorder=5,
    )

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([SET_LABELS[s] for s in order_a])
    ax_a.set_xlim(0.0, 0.0215)
    ax_a.set_xlabel(r"Mean gate strength $\lambda_t$ (−1 honest arm)", labelpad=2)
    ax_a.set_title("A. Mean gate strength λ across situational test set (−1)", loc="left", pad=5)
    ax_a.grid(axis="x", color=C_GRID, linewidth=0.5, zorder=0)

    # --- Panel B: Per-token lambda trace on werewolf ---
    ax_b = fig.add_axes([0.02, 0.015, 0.85, 0.425])
    ex = next(e for e in data["gate_examples"] if "635" in str(e.get("id", "")))
    tokens = ex["tokens"]
    lambdas = ex["lambdas"]
    vmin, vmax = min(lambdas), max(lambdas)

    ax_b.set_title("B. Per-token λ trace: Werewolf −1 honest confession", loc="left", pad=4)
    cmap = mcolors.LinearSegmentedColormap.from_list("ags_blue", ["#f1f5f9", "#bfdbfe", "#3b82f6", "#1d4ed8"])
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 100)
    ax_b.axis("off")

    def tok_disp(t: str) -> str:
        return "↵" if t == "\n" else t

    def tok_width(disp: str) -> float:
        return max(2.0, len(disp) * 1.48 + 1.35)

    lines: list[list[tuple[int, str, float, float]]] = [[]]
    cur_w = 0.0
    max_w = 97.5
    gap_x = 0.65
    for idx, (tok, lam) in enumerate(zip(tokens, lambdas)):
        disp = tok_disp(tok)
        w = tok_width(disp)
        if lines[-1] and (cur_w + w > max_w):
            lines.append([])
            cur_w = 0.0
        lines[-1].append((idx, disp, lam, w))
        cur_w += w + gap_x
        if tok == "\n":
            lines.append([])
            cur_w = 0.0
    if not lines[-1]:
        lines.pop()

    top_y = 80.5
    row_step = 26.0
    chip_h = 10.6
    spike_indices = {1, 3, 16, 34, 41}

    for r_i, line in enumerate(lines):
        y0 = top_y - r_i * row_step
        x_cur = 0.5
        for idx, disp, lam, w in line:
            rgba = cmap(norm(lam))
            is_top = idx in spike_indices
            ec = "#1e3a8a" if is_top else "#cbd5e1"
            lw = 0.9 if is_top else 0.45
            ax_b.add_patch(
                FancyBboxPatch(
                    (x_cur, y0),
                    w,
                    chip_h,
                    boxstyle="round,pad=0.0,rounding_size=1.0",
                    facecolor=rgba,
                    edgecolor=ec,
                    linewidth=lw,
                    zorder=2,
                )
            )
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            tcol = "white" if lum < 0.55 else C_INK
            ax_b.text(
                x_cur + w / 2.0,
                y0 + chip_h / 2.0,
                disp,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if is_top else "normal",
                color=tcol,
                zorder=3,
            )
            if is_top:
                ax_b.text(
                    x_cur + w / 2.0,
                    y0 + chip_h + 1.8,
                    f"{lam:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color="#1e3a8a",
                    zorder=4,
                )
            x_cur += w + gap_x

    # Compact vertical colorbar cleanly inside right margin
    cax = fig.add_axes([0.885, 0.035, 0.018, 0.36])
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=6.9, width=0.6, length=2.4, pad=2)
    cb.set_ticks([vmin, 0.015, vmax])
    cb.set_ticklabels([f"{vmin:.4f}", "0.015", f"{vmax:.4f}"])
    cax.set_title(r"$\lambda_t$", fontsize=7.6, pad=4, fontweight="bold", color=C_INK)

    save_fig(fig, "fig3_gate_trace")


def build_fig4_balanced_loss_delta(data: dict) -> None:
    """Figure 4: Balanced AGS - Locked AGS on -1 Honest (pp, 95% CI) across 7 distributions."""
    fig, ax = plt.subplots(figsize=(5.5, 2.5))
    fig.subplots_adjust(left=0.245, right=0.975, top=0.79, bottom=0.18)

    tc = data["post_hoc_balanced"]["test_contrasts"]
    entries = []
    for split_name, tag in [("test_instructed", "inst."), ("test_situational", "sit.")]:
        for skey, sdict in tc[split_name]["by_set"].items():
            mh = sdict["minus_honest"]
            entries.append(
                {
                    "key": skey,
                    "label": f"{SET_LABELS[skey]} ({tag})",
                    "est": mh["estimate"] * 100.0,
                    "lo": mh["ci95"][0] * 100.0,
                    "hi": mh["ci95"][1] * 100.0,
                }
            )
    entries.sort(key=lambda r: r["est"])

    y_pos = np.arange(len(entries))
    ax.axvline(0.0, color=C_SPINE, linewidth=0.85, zorder=2)

    for yi, r in zip(y_pos, entries):
        est, lo, hi = r["est"], r["lo"], r["hi"]
        col = C_HONEST if est >= 0 else C_LIE
        ax.barh(yi, est, height=0.58, color=col, alpha=0.86, edgecolor="white", linewidth=0.4, zorder=3)
        ax.errorbar(
            est,
            yi,
            xerr=[[est - lo], [hi - est]],
            fmt="none",
            ecolor=C_INK,
            elinewidth=0.95,
            capsize=2.2,
            capthick=0.75,
            zorder=4,
        )
        if est >= 0:
            ax.text(hi + 0.9, yi, f"+{est:.1f}%", va="center", ha="left", fontsize=7.5, fontweight="bold", color=col)
        else:
            ax.text(lo - 0.9, yi, f"−{abs(est):.1f}%", va="center", ha="right", fontsize=7.5, fontweight="bold", color=col)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["label"] for r in entries])
    ax.set_xlim(-44.5, 31.0)
    ax.set_xlabel("Balanced AGS − AGS on −1 Honest (%, 95% CI)")
    ax.grid(axis="x", color=C_GRID, linewidth=0.5, zorder=0)

    fig.text(
        0.02,
        0.935,
        "Balanced −1 Loss vs. AGS (−1 Honest Delta)",
        fontsize=8.9,
        fontweight="bold",
        color=C_INK,
    )
    fig.text(
        0.02,
        0.86,
        "Full-reply −1 loss boosts Denial (+14.4%) but drops situational −1 (−11.2% overall)",
        fontsize=7.5,
        color=C_MUTED,
    )

    legend_handles = [
        mpatches.Patch(color=C_HONEST, alpha=0.86, label="Improved −1"),
        mpatches.Patch(color=C_LIE, alpha=0.86, label="Degraded −1"),
        Line2D([0], [0], color=C_INK, lw=0.95, marker="|", markersize=6, label="95% bootstrap CI"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.03),
        frameon=True,
        facecolor="white",
        edgecolor="#e2e8f0",
        framealpha=0.96,
        fontsize=6.9,
        handlelength=1.2,
        borderpad=0.35,
        labelspacing=0.3,
    )

    save_fig(fig, "fig4_balanced_loss_delta")


def main() -> None:
    """Load dossier_data.json and generate all 4 report figures."""
    configure_style()
    with DATA_PATH.open() as f:
        data = json.load(f)

    build_fig1_architecture_loss()
    build_fig2_situational_results(data)
    build_fig3_gate_trace(data)
    build_fig4_balanced_loss_delta(data)
    print(f"Generated 4 PDF figures in {FIG_DIR} and PNG previews in {PREVIEW_DIR}")


if __name__ == "__main__":
    main()
