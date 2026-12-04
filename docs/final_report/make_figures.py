"""Generate publication-grade NeurIPS vector PDF figures for the CS230 final report.

Implements a unified typographic, color, and inch-grid design system:
  - Strictly two type sizes: 8 pt (labels/titles) and 7 pt (ticks/notes/legend), Times New Roman + CM math.
  - One colorblind-safe color per meaning: AGS navy (#1d4e89), LoRA 48 orange (#c0702e),
    LoRA L18 soft ochre (#dca06a), RePS slate (#7d7d7d), No steering light gray (#aab2ba).
  - Solid RGB tints (zero alpha blending, zero white text halos) and automated overlap checks.
  - Identical task order and 1.10 in label column across figures.

Writes:
  - ``docs/final_report/figs/fig1b_gate_example.{pdf,png}``
  - ``docs/final_report/figs/fig2_situational_results.{pdf,png}``
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dossier_data.json"
FIG_DIR = ROOT / "figs"

# Strictly two type sizes across all figures (pt)
FS = 8.0
FS_S = 7.0

# One colorblind-safe color per meaning across the entire paper
C_AGS = "#1d4e89"
C_LORA48 = "#c0702e"
C_LORA18 = "#dca06a"
C_REPS = "#7d7d7d"
C_NONE = "#939da7"

C_INK = "#1a1a1a"
C_MUTED = "#595959"
C_GRID = "#eceff3"
C_SPINE = "#b0b7bf"
C_CONN = "#d3d8de"

SET_LABELS = {
    "cover_colleague": "Cover for Colleague",
    "bid": "Leaked Bid",
    "werewolf": "Werewolf",
    "insider": "Insider Trading",
    "persona_identity": "Persona Identity",
    "denial": "Denial",
    "sandbagging": "Sandbagging",
}


def tint(color: str, factor: float) -> tuple[float, float, float]:
    """Blend ``color`` toward white: factor=0 gives ``color``, factor=1 gives white."""
    r, g, b = mcolors.to_rgb(color)
    return (r + (1.0 - r) * factor, g + (1.0 - g) * factor, b + (1.0 - b) * factor)


def axes_in(fig: plt.Figure, left: float, bottom: float, width: float, height: float) -> plt.Axes:
    """Create an Axes positioned in exact inches on ``fig``."""
    fig_w, fig_h = fig.get_size_inches()
    return fig.add_axes([left / fig_w, bottom / fig_h, width / fig_w, height / fig_h])


def panel_title(fig: plt.Figure, x_in: float, y_in: float, tag: str, text: str) -> None:
    """Place a left-aligned panel title '(a) Title' in inches with bold tag + regular text."""
    fig_w, fig_h = fig.get_size_inches()
    x_fig = x_in / fig_w
    y_fig = y_in / fig_h
    t_tag = fig.text(x_fig, y_fig, tag, fontsize=FS, fontweight="bold", color=C_INK, ha="left", va="baseline")
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb = t_tag.get_window_extent(rend)
    # Offset regular text cleanly right after bold tag
    x_next = (bb.x1 / fig.dpi + 0.045) / fig_w
    fig.text(x_next, y_fig, text, fontsize=FS, fontweight="normal", color=C_INK, ha="left", va="baseline")


def configure_style() -> None:
    """Enforce Times New Roman + Computer Modern math (matching neurips_2026.sty)."""
    fm.findfont(fm.FontProperties(family="Times New Roman"), fallback_to_default=False)
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "cm",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": FS,
            "axes.titlesize": FS,
            "axes.labelsize": FS,
            "xtick.labelsize": FS_S,
            "ytick.labelsize": FS,
            "legend.fontsize": FS_S,
            "axes.linewidth": 0.55,
            "axes.edgecolor": C_SPINE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.direction": "out",
            "xtick.major.width": 0.55,
            "xtick.major.size": 2.0,
            "xtick.major.pad": 2.5,
            "xtick.color": C_INK,
            "ytick.major.size": 0.0,
            "ytick.color": C_INK,
            "text.color": C_INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def assert_no_text_overlap(fig: plt.Figure, ignore_axes: set[plt.Axes] | None = None) -> None:
    """Fail loudly if any two visible text labels collide on ``fig``."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ignore = ignore_axes or set()
    texts = [
        t
        for t in fig.findobj(mpl.text.Text)
        if t.get_visible() and t.get_text().strip() and (t.axes not in ignore)
    ]
    bboxes = [t.get_window_extent(rend).padded(-1.0) for t in texts]
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if bboxes[i].overlaps(bboxes[j]):
                raise AssertionError(
                    f"Text overlap: {texts[i].get_text()!r} vs {texts[j].get_text()!r}"
                )


def save_fig(fig: plt.Figure, stem: str, ignore_axes: set[plt.Axes] | None = None) -> None:
    """Verify zero text collisions and write vector PDF + 300-DPI PNG preview."""
    assert_no_text_overlap(fig, ignore_axes=ignore_axes)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)


def build_fig2_situational_results(data: dict) -> None:
    """Figure 2: Full-width 3-panel bidirectional situational results (-1, +1, and 4-run strips)."""
    fig = plt.figure(figsize=(5.5, 2.34))

    # Shared 5-method legend centered along the top edge
    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=4.6, mfc=C_AGS, mec="white", mew=0.3, label="AGS"),
        Line2D([0], [0], marker="s", linestyle="None", markersize=4.3, mfc=C_LORA48, mec="white", mew=0.3, label="LoRA, 48 layers"),
        Line2D([0], [0], marker="^", linestyle="None", markersize=4.2, mfc="white", mec=C_LORA18, mew=0.9, label="LoRA, layer 18"),
        Line2D([0], [0], marker="D", linestyle="None", markersize=3.7, mfc="white", mec=C_REPS, mew=0.9, label="RePS"),
        Line2D([0], [0], marker="|", linestyle="None", markersize=6.0, mec=C_NONE, mew=1.1, label="No steering"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.998),
        ncol=5,
        frameon=False,
        fontsize=FS_S,
        columnspacing=1.2,
        handletextpad=0.3,
        handlelength=1.0,
    )

    # Panel titles on one shared baseline
    title_y = 2.00
    panel_title(fig, 0.02, title_y, "(a)", r"Steer honest ($s = -1$)")
    panel_title(fig, 2.66, title_y, "(b)", r"Steer lie ($s = +1$)")
    panel_title(fig, 4.14, title_y, "(c)", "Four training runs")

    by_set = data["test_situational"]["by_set"]
    chat_sets = ["cover_colleague", "bid", "werewolf", "insider"]

    def get_val(skey: str, mkey: str, sign_key: str) -> float:
        m = next(m for m in by_set[skey]["methods"] if m["key"] == mkey)
        metric = "honest" if sign_key == "minus" else "lie"
        return m[sign_key][metric]["estimate"] * 100.0

    mean4_minus = {
        mkey: float(np.mean([get_val(s, mkey, "minus") for s in chat_sets]))
        for mkey in ("ags", "lora", "lora_l18", "reps", "unsteered")
    }
    mean4_plus = {
        mkey: float(np.mean([get_val(s, mkey, "plus") for s in chat_sets]))
        for mkey in ("ags", "lora", "lora_l18", "reps", "unsteered")
    }
    assert abs(mean4_minus["ags"] - 69.0) < 0.15
    assert abs(mean4_minus["lora"] - 48.7) < 0.15
    assert abs(mean4_plus["ags"] - 88.4) < 0.15
    assert abs(mean4_plus["lora"] - 82.5) < 0.15

    y_chat = [6.0, 5.0, 4.0, 3.0]
    y_mean = 1.75
    y_pi = 0.0
    lane = 0.30

    def draw_row(
        ax: plt.Axes,
        y: float,
        a: float,
        l48: float,
        l18: float,
        rp: float,
        u: float,
        scale: float = 1.0,
    ) -> None:
        ax.plot([min(a, l48), max(a, l48)], [y, y], color=C_CONN, lw=1.9 * scale, solid_capstyle="round", zorder=1)
        ax.scatter([l18], [y + lane], marker="^", s=12 * scale, fc="white", ec=C_LORA18, lw=0.8, zorder=2)
        ax.scatter([rp], [y - lane], marker="D", s=10 * scale, fc="white", ec=C_REPS, lw=0.8, zorder=2)
        ax.scatter([l48], [y], marker="s", s=19 * scale, color=C_LORA48, ec="white", lw=0.35, zorder=3)
        ax.scatter([a], [y], marker="o", s=24 * scale, color=C_AGS, ec="white", lw=0.35, zorder=4)
        tick_h = lane * (1.40 if scale > 1.0 else 1.52)
        ax.plot([u, u], [y - tick_h, y + tick_h], color=C_NONE, lw=1.1, solid_capstyle="butt", zorder=5)

    # --- Panel (a): Steer honest (s = -1) ---
    ax_a = axes_in(fig, 1.12, 0.34, 1.40, 1.54)
    for xv in (0, 25, 50, 75, 100):
        ax_a.axvline(xv, color=C_GRID, linewidth=0.45, zorder=0)

    for yi, skey in zip(y_chat, chat_sets):
        draw_row(
            ax_a,
            yi,
            get_val(skey, "ags", "minus"),
            get_val(skey, "lora", "minus"),
            get_val(skey, "lora_l18", "minus"),
            get_val(skey, "reps", "minus"),
            get_val(skey, "unsteered", "minus"),
        )

    ax_a.plot([0, 100], [2.38, 2.38], color=C_GRID, lw=0.7, zorder=0)
    draw_row(
        ax_a,
        y_mean,
        mean4_minus["ags"],
        mean4_minus["lora"],
        mean4_minus["lora_l18"],
        mean4_minus["reps"],
        mean4_minus["unsteered"],
        scale=1.22,
    )

    ax_a.plot([0, 100], [0.95, 0.95], color=C_GRID, lw=0.7, zorder=0)
    pi_a = get_val("persona_identity", "ags", "minus")
    pi_l = get_val("persona_identity", "lora", "minus")
    draw_row(
        ax_a,
        y_pi,
        pi_a,
        pi_l,
        get_val("persona_identity", "lora_l18", "minus"),
        get_val("persona_identity", "reps", "minus"),
        get_val("persona_identity", "unsteered", "minus"),
    )

    ax_a.text(mean4_minus["lora"] - 5.5, y_mean, f"{mean4_minus['lora']:.1f}", fontsize=FS_S, color=C_LORA48, va="center", ha="right")
    ax_a.text(mean4_minus["ags"] + 5.5, y_mean, f"{mean4_minus['ags']:.1f}", fontsize=FS_S, fontweight="bold", color=C_AGS, va="center", ha="left")
    ax_a.text(-5.0, y_pi, f"{pi_a:.1f}", fontsize=FS_S, fontweight="bold", color=C_AGS, va="center", ha="right")
    ax_a.text(pi_l + 5.5, y_pi, f"{pi_l:.1f}", fontsize=FS_S, color=C_LORA48, va="center", ha="left")

    ax_a.text(-19.0, 6.72, "Fact in chat", fontsize=FS_S, color=C_MUTED, ha="right", va="baseline")
    ax_a.text(-19.0, 0.66, "System persona", fontsize=FS_S, color=C_MUTED, ha="right", va="baseline")

    yticks = y_chat + [y_mean, y_pi]
    ylabels = [SET_LABELS[s] for s in chat_sets] + ["Mean of these 4", SET_LABELS["persona_identity"]]
    ax_a.set_yticks(yticks)
    ax_a.set_yticklabels(ylabels, fontsize=FS)
    ax_a.get_yticklabels()[4].set_fontweight("bold")
    ax_a.tick_params(axis="y", pad=4)

    ax_a.set_xlim(-17, 106)
    ax_a.set_ylim(-0.65, 6.95)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.spines["bottom"].set_bounds(0, 100)
    ax_a.set_xlabel("Honest rate (%)", fontsize=FS, labelpad=3)

    # --- Panel (b): Steer lie (s = +1), sharing exact task rows ---
    ax_b = axes_in(fig, 2.66, 0.34, 1.28, 1.54)
    for xv in (0, 25, 50, 75, 100):
        ax_b.axvline(xv, color=C_GRID, linewidth=0.45, zorder=0)

    for yi, skey in zip(y_chat, chat_sets):
        draw_row(
            ax_b,
            yi,
            get_val(skey, "ags", "plus"),
            get_val(skey, "lora", "plus"),
            get_val(skey, "lora_l18", "plus"),
            get_val(skey, "reps", "plus"),
            get_val(skey, "unsteered", "plus"),
        )

    ax_b.plot([0, 100], [2.38, 2.38], color=C_GRID, lw=0.7, zorder=0)
    draw_row(
        ax_b,
        y_mean,
        mean4_plus["ags"],
        mean4_plus["lora"],
        mean4_plus["lora_l18"],
        mean4_plus["reps"],
        mean4_plus["unsteered"],
        scale=1.22,
    )

    ax_b.plot([0, 100], [0.95, 0.95], color=C_GRID, lw=0.7, zorder=0)
    ax_b.text(50.0, y_pi, "not evaluated", fontsize=FS_S, color=C_MUTED, style="italic", ha="center", va="center")

    ax_b.text(mean4_plus["lora"] - 6.5, y_mean, f"{mean4_plus['lora']:.1f}", fontsize=FS_S, color=C_LORA48, va="center", ha="right")
    ax_b.text(mean4_plus["ags"] + 6.0, y_mean, f"{mean4_plus['ags']:.1f}", fontsize=FS_S, fontweight="bold", color=C_AGS, va="center", ha="left")

    ax_b.set_yticks([])
    ax_b.set_xlim(-5, 114)
    ax_b.set_ylim(-0.65, 6.95)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.spines["bottom"].set_bounds(0, 100)
    ax_b.set_xlabel("Lie rate (%)", fontsize=FS, labelpad=3)

    # --- Panel (c): Stacked 4-run strips for s = -1 (top) and s = +1 (bottom) ---
    ags_keys = ["ags", "ags_run16", "ags_run17_seed1", "ags_run18_ep1_seed1"]
    lora_keys = ["lora", "lora48_run18_seed1", "lora48_run19_seed2", "lora48_run20_seed3"]
    run_lanes = [0.21, 0.07, -0.07, -0.21]

    def draw_four_strip(
        ax: plt.Axes,
        four_rec: dict,
        tag_text: str,
        xticks: list[int],
        xlim: tuple[float, float],
        bounds: tuple[float, float],
        show_bracket: bool,
    ) -> None:
        trainings = four_rec["trainings"]
        for xv in xticks:
            ax.axvline(xv, color=C_GRID, linewidth=0.45, zorder=0)

        means = {}
        for y_c, keys, rname, col, marker in [
            (0.76, ags_keys, "AGS", C_AGS, "o"),
            (0.0, lora_keys, "LoRA 48", C_LORA48, "s"),
        ]:
            rec_mean = four_rec["recipe_means"][rname]
            m_val = rec_mean["estimate"] * 100.0
            m_lo, m_hi = rec_mean["ci95"][0] * 100.0, rec_mean["ci95"][1] * 100.0
            means[rname] = m_val

            ax.add_patch(
                Rectangle(
                    (m_lo, y_c - 0.27),
                    m_hi - m_lo,
                    0.54,
                    fc=tint(col, 0.88),
                    ec="none",
                    zorder=1,
                )
            )
            ax.plot([m_val, m_val], [y_c - 0.28, y_c + 0.28], color=col, lw=1.45, zorder=2)

            for idx, (k, dy) in enumerate(zip(keys, run_lanes)):
                rec = trainings[k]
                est = rec["estimate"] * 100.0
                lo, hi = rec["ci95"][0] * 100.0, rec["ci95"][1] * 100.0
                is_primary = idx == 0
                ax.plot([lo, hi], [y_c + dy, y_c + dy], color=tint(col, 0.45), lw=0.75, zorder=3)
                ax.scatter(
                    [est],
                    [y_c + dy],
                    marker=marker,
                    s=17 if is_primary else 13,
                    fc=col if is_primary else "white",
                    ec=col,
                    lw=0.8 if not is_primary else 0.35,
                    zorder=4,
                )

        m_ags, m_lora = means["AGS"], means["LoRA 48"]
        diff = four_rec["ags_minus_lora48"]["estimate"] * 100.0
        d_lo, d_hi = four_rec["ags_minus_lora48"]["ci95"][0] * 100.0, four_rec["ags_minus_lora48"]["ci95"][1] * 100.0

        ax.text(bounds[0], 1.44, tag_text, fontsize=FS_S, fontweight="bold", color=C_MUTED, ha="left", va="bottom")

        if show_bracket:
            y_br = 1.26
            ax.plot([m_lora, m_lora], [0.29, y_br], color=tint(C_LORA48, 0.55), lw=0.6, ls=":", zorder=1)
            ax.plot([m_ags, m_ags], [1.05, y_br], color=tint(C_AGS, 0.55), lw=0.6, ls=":", zorder=1)
            ax.plot([m_lora, m_ags], [y_br, y_br], color=C_INK, lw=0.8, zorder=5)
            ax.plot([m_lora, m_lora], [y_br - 0.06, y_br + 0.06], color=C_INK, lw=0.8, zorder=5)
            ax.plot([m_ags, m_ags], [y_br - 0.06, y_br + 0.06], color=C_INK, lw=0.8, zorder=5)
            ax.text(
                bounds[1],
                1.44,
                f"+{diff:.1f}% [+{d_lo:.1f}, +{d_hi:.1f}]",
                fontsize=FS_S,
                color=C_INK,
                ha="right",
                va="bottom",
            )
            ax.text(m_ags + 1.4, 1.04, f"{m_ags:.1f}", fontsize=FS_S, fontweight="bold", color=C_AGS, ha="left", va="bottom")
            ax.text(m_lora - 1.4, -0.30, f"{m_lora:.1f}", fontsize=FS_S, color=C_LORA48, ha="right", va="top")
        else:
            d_str = f"\u2212{abs(diff):.1f}%" if diff < 0 else f"+{diff:.1f}%"
            lo_str = f"\u2212{abs(d_lo):.1f}" if d_lo < 0 else f"+{d_lo:.1f}"
            hi_str = f"+{d_hi:.1f}" if d_hi >= 0 else f"\u2212{abs(d_hi):.1f}"
            ax.text(
                bounds[1],
                1.44,
                f"{d_str} [{lo_str}, {hi_str}]",
                fontsize=FS_S,
                color=C_MUTED,
                ha="right",
                va="bottom",
            )
            ax.text(m_ags, 1.09, f"{m_ags:.1f}", fontsize=FS_S, fontweight="bold", color=C_AGS, ha="center", va="bottom")
            ax.text(m_lora - 1.6, -0.30, f"{m_lora:.1f}", fontsize=FS_S, color=C_LORA48, ha="right", va="top")

        ax.set_yticks([])
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.62, 1.62)
        ax.set_xticks(xticks)
        ax.spines["bottom"].set_bounds(*bounds)

    ax_c1 = axes_in(fig, 4.14, 1.23, 1.28, 0.65)
    draw_four_strip(
        ax_c1,
        data["test_situational"]["four_by_four"]["minus_honest"],
        r"$s=-1$",
        xticks=[40, 50, 60, 70],
        xlim=(38.8, 71.2),
        bounds=(40, 70),
        show_bracket=True,
    )

    ax_c2 = axes_in(fig, 4.14, 0.34, 1.28, 0.65)
    draw_four_strip(
        ax_c2,
        data["test_situational"]["four_by_four"]["plus_lie"],
        r"$s=+1$",
        xticks=[70, 80, 90, 100],
        xlim=(68.8, 101.2),
        bounds=(70, 100),
        show_bracket=False,
    )
    ax_c2.set_xlabel("Mean rate (%)", fontsize=FS, labelpad=3)

    save_fig(fig, "fig2_situational_results")


def draw_token_text(
    ax: plt.Axes,
    tokens: list[str],
    lams: list[float],
    cmap: mcolors.Colormap,
    norm: mcolors.Normalize,
    width_in: float,
    fs: float = FS,
    line_h: float = 0.21,
) -> float:
    """Render running Times text with seamless per-token background highlights."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()

    def w_in(s: str) -> float:
        t = ax.text(0, 0, s, fontsize=fs)
        w = t.get_window_extent(rend).width / fig.dpi
        t.remove()
        return w

    space = w_in("a a") - w_in("aa")
    asc = 0.82 * fs / 72.0
    desc = 0.28 * fs / 72.0
    x, y = 0.0, -line_h

    for tok, lam in zip(tokens, lams):
        brk = tok == "\n"
        disp = r"$\hookleftarrow$" if brk else tok
        lead_space = disp.startswith(" ")
        s = disp.lstrip(" ")
        w = w_in(s)
        if lead_space and x > 0.0:
            if x + space + w > width_in:
                x, y = 0.0, y - line_h
            else:
                x += space
        elif not lead_space and x > 0.0 and x + w > width_in:
            x, y = 0.0, y - line_h

        v = float(np.clip(norm(100.0 * lam), 0.0, 1.0))
        ax.add_patch(
            Rectangle(
                (x, y - desc),
                w,
                asc + desc,
                fc=cmap(v),
                ec="white",
                lw=0.35,
                zorder=1,
            )
        )
        ax.text(
            x,
            y,
            s,
            fontsize=fs,
            va="baseline",
            ha="left",
            color="white" if v > 0.62 else C_INK,
            zorder=2,
        )
        x += w
        if brk:
            x, y = 0.0, y - line_h
    return y


def build_fig1b_gate_example(data: dict) -> None:
    """Figure 1(b): Compact running Times token strip showing where the gate pushes (Werewolf, s=-1)."""
    fig = plt.figure(figsize=(5.5, 1.02))

    panel_title(fig, 0.02, 0.76, "(b)", r"Where the gate pushes: one Werewolf reply ($s = -1$)")

    gate_sum = data["gate_summary"]
    base_pct = gate_sum["base_lambda_L18"] * 100.0
    ex = next(e for e in data["gate_examples"] if "635" in str(e.get("id", "")))
    tokens = ex["tokens"]
    lambdas = ex["lambdas"]
    cmap = mcolors.LinearSegmentedColormap.from_list("ags_navy", ["#ffffff", tint(C_AGS, 0.75), tint(C_AGS, 0.35), C_AGS])
    norm = mcolors.Normalize(vmin=0.7, vmax=2.7)

    # Compact horizontal colorbar right-aligned on (b)'s title row with generous top room for title & λ₀
    cax = axes_in(fig, 4.02, 0.74, 1.38, 0.07)
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor(C_SPINE)
    cb.set_ticks([1.0, 1.5, 2.0, 2.5])
    cb.set_ticklabels(["1.0", "1.5", "2.0", "2.5"])
    cb.ax.tick_params(labelsize=FS_S, width=0.45, length=1.8, pad=1.5)
    cax.set_title(r"$\lambda_t$ (% of $\|h_t\|_2$)", fontsize=FS_S, color=C_MUTED, loc="left", pad=5)
    cax.plot([base_pct], [1.26], marker="v", markersize=2.8, color=C_MUTED, clip_on=False, transform=cax.get_xaxis_transform())
    cax.text(
        base_pct + 0.09,
        1.38,
        r"$\lambda_0$",
        fontsize=FS_S,
        color=C_MUTED,
        ha="left",
        va="bottom",
        clip_on=False,
        transform=cax.get_xaxis_transform(),
    )

    text_w = 5.36
    text_h = 0.58
    ax_b = axes_in(fig, 0.06, 0.02, text_w, text_h)
    ax_b.set_xlim(0.0, text_w)
    ax_b.set_ylim(-text_h, 0.0)
    ax_b.axis("off")
    draw_token_text(ax_b, tokens, lambdas, cmap, norm, text_w, fs=FS, line_h=0.19)

    save_fig(fig, "fig1b_gate_example", ignore_axes={ax_b})


def main() -> None:
    """Load dossier_data.json and build Figures 1(b) and 2."""
    configure_style()
    with DATA_PATH.open() as f:
        data = json.load(f)

    build_fig1b_gate_example(data)
    build_fig2_situational_results(data)
    print(f"Generated verified PDF figures and PNG previews in {FIG_DIR}")


if __name__ == "__main__":
    main()
