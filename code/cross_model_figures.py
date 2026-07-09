#!/usr/bin/env python3
"""
Cross-model + scaling publication figures.

Generates (login-node safe, matplotlib only):
  cross_main.png   — Figure 6.1 panel (a): 4-bar main-effect by model
  scaling_quad.png — Figure 7.1: 4-panel scaling summary
                      (main / cure / timing / interleave)

All data read from `results/cross_model_summary.json`. Dose-curve
panels (6.1b) and position-interaction panels (6.1c) are stubs —
they require re-aggregation from raw outputs (todo).
"""

import json
import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Wong/Okabe-Ito-derived palette, slightly extended for this paper's
# specific roles. Colour-blind-safe; muted relative to matplotlib tab10.
PALETTE = {
    # cross-model families (used in cross_main, cross_composite,
    # scaling_quad, dose_response, position_interaction)
    "qwen_7b":    "#D55E00",  # vermilion — primary suppressor
    "qwen_72b":   "#882255",  # deep magenta — amplified suppressor
    "mistral_7b": "#E69F00",  # warm amber — near-null
    "llama_8b":   "#009E73",  # bluish green — facilitator
    # mechanism-by-layer conditions
    "control":    "#009E73",
    "none":       "#E69F00",
    "explicit":   "#56B4E9",  # sky blue — the cure
    # neutral / structural
    "neutral":    "#666666",
    "ref_band":   "#009E73",  # 92-110% recovery band, low-alpha fill
    "grid":       "#B0AEA5",
    "spine":      "#333333",
    "annot":      "#333333",
}
MODEL_COLOR = {
    "Qwen-7B":    PALETTE["qwen_7b"],
    "Qwen-72B":   PALETTE["qwen_72b"],
    "Mistral-7B": PALETTE["mistral_7b"],
    "Llama-8B":   PALETTE["llama_8b"],
}

# Larger defaults for text rendered inside figures: NeurIPS body text is
# ~10pt, and figures are typeset at \linewidth or in multi-panel rows
# where matplotlib output is shrunk on the page. Defaults below leave
# tick / label / legend text around 11-13 pt at gen time, which renders
# at roughly 9-11 pt on the printed page (= readable next to body text).
plt.rcParams.update({
    # typography (kept at user-requested larger sizes — do NOT shrink)
    "font.size":          12,
    "axes.titlesize":     13,
    "axes.labelsize":     13,
    "xtick.labelsize":    11,
    "ytick.labelsize":    11,
    "legend.fontsize":    11,
    "figure.titlesize":   14,
    # spines (Rec #2): no top/right, hairline charcoal sides
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.linewidth":     0.6,
    "axes.edgecolor":     PALETTE["spine"],
    # grid (Rec #3): continuous low-alpha warm-grey, opt-in per axes
    "axes.grid":          False,
    "grid.linestyle":     "-",
    "grid.linewidth":     0.5,
    "grid.alpha":         0.25,
    "grid.color":         PALETTE["grid"],
    # lines & markers (Rec #8): lighter defaults so per-call overrides
    # become unnecessary in most figures
    "lines.linewidth":    1.2,
    "lines.markersize":   4,
    "errorbar.capsize":   2.5,
    # legend (Rec #5): no frame anywhere
    "legend.frameon":     False,
    # output (Rec #9): tight, high-DPI, editable text in published PDF
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "savefig.dpi":        300,
    "pdf.fonttype":       42,
    "ps.fonttype":        42,
})


def panel_label(ax, letter, x=-0.12, y=1.12, fontsize=12):
    """Bold sans-serif (a) (b) (c) panel label, axes-fraction coords.

    Defaults: y=1.12 (above set_title which sits ~y=1.0–1.05) and
    x=-0.12 (just to the left of the y-axis label) — picked so the
    panel label never collides with a centered or long title.
    """
    ax.text(x, y, f"({letter})", transform=ax.transAxes,
            fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


def save(fig, name):
    """Uniform PNG+PDF save with tight bbox; closes the figure."""
    for ext in (".png", ".pdf"):
        fig.savefig(OUT / f"{name}{ext}")
    plt.close(fig)


def copy_pdf_to_paper(name):
    """Copy one generated PDF to the NeurIPS paper figures directory."""
    shutil.copy2(OUT / f"{name}.pdf", PAPER_FIGURES / f"{name}.pdf")


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT = PROJECT_ROOT / "results" / "final"
OUT.mkdir(parents=True, exist_ok=True)
PAPER_FIGURES = PROJECT_ROOT / "RIF_Neurips" / "figures"
PAPER_FIGURES.mkdir(parents=True, exist_ok=True)

DATA = json.load(open(PROJECT_ROOT / "results" / "cross_model_summary.json"))


# ============================================================================
# Figure 6.1 (a) — main effect across 4 models
# ============================================================================
def fig_cross_main():
    order = ["Qwen-7B", "Qwen-72B", "Mistral-7B", "Llama-8B"]
    rifs = [DATA["scaleup"][m]["rif_pp"] for m in order]
    ps = [DATA["scaleup"][m]["p"] for m in order]
    ds = [DATA["scaleup"][m]["d"] for m in order]

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    colors = [MODEL_COLOR[m] for m in order]
    bars = ax.bar(order, rifs, color=colors, alpha=0.82, edgecolor="black")

    for bar, r, p, d in zip(bars, rifs, ps, ds):
        sig = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"
        if r >= 0:
            y = r + 0.8
            va = "bottom"
        else:
            y = r - 3.2  # drop well below bar to clear x-axis
            va = "top"
        ax.text(bar.get_x() + bar.get_width() / 2, y,
                f"{r:+.1f} pp\n{sig}  d={d:+.2f}",
                ha="center", va=va, fontsize=11)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("RIF (control − experimental, pp)")
    ax.set_ylim(min(rifs) - 12, max(rifs) + 6)
    ax.grid(axis="y")

    fig.tight_layout()
    save(fig, "cross_main")
    print(f"wrote {OUT / 'cross_main.png'}")


# ============================================================================
# Figure 7.1 — scaling triple: main / cure / timing
#
# Reduced from 4 panels to 3 in round-12 v3: round-11 reviewers R1+R2+R3
# unanimously flagged the 4-panel layout as "overcrowded with inconsistent
# legends" and noted panel (d) (interleave 47% -> 75%) was "small enough
# to be a sentence rather than a quarter-figure". Panel (d) has been
# moved to inline prose in §6.2.
# ============================================================================
def fig_scaling_quad():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2))

    c7 = MODEL_COLOR["Qwen-7B"]
    c72 = MODEL_COLOR["Qwen-72B"]

    # --- Panel (a): main-effect 7B vs 72B ---
    ax = axes[0]
    scales = ["Qwen-7B", "Qwen-72B"]
    rifs = [DATA["scaleup"][m]["rif_pp"] for m in scales]
    bars = ax.bar(scales, rifs, color=[c7, c72], alpha=0.85,
                  edgecolor="black")
    for bar, r in zip(bars, rifs):
        ax.text(bar.get_x() + bar.get_width() / 2, r + 0.6,
                f"{r:+.1f} pp", ha="center", fontsize=12, weight="bold")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("RIF (pp)")
    panel_label(ax, "a")
    ax.set_title(f"Main effect: {rifs[1]/rifs[0]:.1f}x amplification",
                 fontsize=13)
    ax.grid(axis="y")

    # --- Panel (b): 4-cure recovery 7B vs 72B ---
    ax = axes[1]
    cures = ["reset", "summarize", "explicit", "detailed"]
    rec_7 = [DATA["mitigation"]["Qwen-7B"][c]["recovery_pct"] for c in cures]
    rec_72 = [DATA["mitigation"]["Qwen-72B"][c]["recovery_pct"] for c in cures]

    x = np.arange(len(cures))
    w = 0.38
    ax.bar(x - w/2, rec_7, w, label="7B", color=c7, alpha=0.85,
           edgecolor="black")
    ax.bar(x + w/2, rec_72, w, label="72B", color=c72, alpha=0.85,
           edgecolor="black")
    # Light reference band (92-110%) — described in caption rather than
    # legend to avoid a 3-entry legend overlapping the bars.
    ax.axhspan(92, 110, alpha=0.10, color=PALETTE["ref_band"])
    ax.axhline(100, color="black", lw=0.5, linestyle="--")
    for bar_set, recs in [(ax.containers[0], rec_7), (ax.containers[1], rec_72)]:
        for bar, v in zip(bar_set, recs):
            ax.text(bar.get_x() + bar.get_width()/2, v + 2.5,
                    f"{v:.0f}%", ha="center", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(cures, rotation=15)
    ax.set_ylabel("Recovery (%)")
    panel_label(ax, "b")
    ax.set_title("Cure hierarchy preserved", fontsize=13)
    ax.set_ylim(0, max(rec_7 + rec_72) + 18)
    ax.legend(fontsize=11, loc="upper left")
    ax.grid(axis="y")

    # --- Panel (c): timing gap 7B vs 72B ---
    ax = axes[2]
    # 7B / 72B, post vs pre
    # post = explicit recovery; pre = precue recovery under string-match
    # Compute pre: (precue - standard) / (control - standard)
    def _precue_rec(rec):
        rif = rec["control"] - rec["standard"]
        return 100.0 * (rec["precue"] - rec["standard"]) / rif if rif > 1e-4 else np.nan
    post_7 = DATA["mitigation"]["Qwen-7B"]["explicit"]["recovery_pct"]
    post_72 = DATA["mitigation"]["Qwen-72B"]["explicit"]["recovery_pct"]
    pre_7 = _precue_rec(DATA["precue"]["Qwen-7B"])
    pre_72 = _precue_rec(DATA["precue"]["Qwen-72B"])

    labels = ["7B post", "7B pre", "72B post", "72B pre"]
    vals = [post_7, pre_7, post_72, pre_72]
    # Palette unified across the figure: 7B = vermilion, 72B = magenta
    # (MODEL_COLOR). Post-cue is solid alpha 0.9; pre-cue is the same
    # hue at alpha 0.45 so the 7B/72B coding is preserved across panels.
    bar_colors = [c7, c7, c72, c72]
    bar_alphas = [0.90, 0.45, 0.90, 0.45]
    bars = ax.bar(labels, vals, color=bar_colors, edgecolor="black")
    for b, a in zip(bars, bar_alphas):
        b.set_alpha(a)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                v + (3 if v >= 0 else -8),
                f"{v:+.0f}%", ha="center", fontsize=11, weight="bold")
    # Annotation brackets for gaps
    ax.axhline(0, color="black", lw=0.7)
    gap_7 = post_7 - pre_7
    gap_72 = post_72 - pre_72
    panel_label(ax, "c")
    ax.set_title(f"Timing gap widens: 7B {gap_7:.0f}pp -> 72B {gap_72:.0f}pp",
                 fontsize=13)
    ax.set_ylabel("Recovery (%)")
    ax.set_ylim(min(vals) - 12, max(vals) + 15)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y")
    # No in-panel legend: x-tick labels ("7B post / 7B pre / 72B post /
    # 72B pre") already identify each bar, and colour family matches
    # panels (a) and (b). A duplicate legend would only crowd the data.

    fig.tight_layout()
    save(fig, "scaling_quad")
    print(f"wrote {OUT / 'scaling_quad.png'}")


# ============================================================================
# Figure 5.1 — B-attention by layer: control vs none vs explicit (bypass story)
# ============================================================================
def fig_mechanism_by_layer():
    path = PROJECT_ROOT / "outputs/cure_attention/cure_attention_Qwen2.5-7B-Instruct.json"
    trials = json.load(open(path))
    n_layers = len(trials[0]["control"]["per_layer_b_attn"])
    conds = ["control", "none", "explicit"]
    stacks = {c: np.array([t[c]["per_layer_b_attn"] for t in trials]) for c in conds}

    # Drop any layers with all-NaN in any condition (the collection
    # instrumentation leaves the final layer NaN in control).
    valid_mask = np.ones(n_layers, dtype=bool)
    for c in conds:
        valid_mask &= ~np.isnan(stacks[c]).all(axis=0)
    for c in conds:
        stacks[c] = stacks[c][:, valid_mask]
    n_valid = valid_mask.sum()

    means = {c: np.nanmean(stacks[c], axis=0) for c in conds}
    sems = {c: np.nanstd(stacks[c], axis=0, ddof=1)
              / np.sqrt((~np.isnan(stacks[c])).sum(axis=0))
            for c in conds}

    layers = np.arange(n_valid)
    # Slightly wider and taller than the earlier draft: the paper includes
    # this at a fixed width, so the larger source canvas gives the two
    # panels more room while the local font overrides below keep labels
    # from dominating the plot area.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, 2.7),
                                   gridspec_kw={"width_ratios": [3, 1.6]})

    colors = {"control": PALETTE["control"],
              "none":    PALETTE["none"],
              "explicit": PALETTE["explicit"]}
    for c in conds:
        ax1.plot(layers, means[c], marker="o",
                 markersize=3.8, linewidth=1.4,
                 label=c, color=colors[c])
        ax1.fill_between(layers, means[c] - sems[c], means[c] + sems[c],
                         alpha=0.18, color=colors[c])
    ax1.set_xlabel("Layer index (0 = earliest)", fontsize=9.5)
    ax1.set_ylabel("B-attention mass (mean)", fontsize=9.5)
    ax1.tick_params(axis="both", labelsize=8.2)
    # Lift the y-axis ceiling so the upper portion of the panel is
    # guaranteed-empty space for the legend.
    y_top = max(0.0013, max(means[c].max() for c in conds) * 1.40)
    ax1.set_ylim(0, y_top)
    ax1.legend(loc="upper right", fontsize=8.2,
               frameon=False, handlelength=1.4)
    ax1.grid(axis="y", alpha=0.25)
    panel_label(ax1, "a", fontsize=8.5)
    ax1.set_title("Per-layer B-attention", fontsize=9.5, pad=4)

    # right: explicit / none ratio per layer
    ratio = means["explicit"] / means["none"]
    ax2.plot(layers, ratio, marker="o",
             markersize=3.8, linewidth=1.4,
             color=colors["explicit"],
             label="explicit / none")
    ax2.axhline(1.0, color="black", lw=0.7, linestyle="--",
                label="equal to 'none'")
    ax2.axvspan(15, n_valid, alpha=0.14, color=PALETTE["none"])
    late = ratio[15:].mean()
    all_mean = ratio.mean()
    ax2.set_xlabel("Layer index", fontsize=9.5)
    ax2.set_ylabel("explicit / none ratio", fontsize=9.5)
    ax2.tick_params(axis="both", labelsize=8.2)
    # Pad the y-axis ceiling so the legend has clear empty space.
    ax2.set_ylim(0, max(2.2, ratio.max() * 1.3))
    # The L15+ summary number is placed in the LaTeX figure caption
    # rather than as an in-panel annotation; previous attempts to
    # site it inside the panel collided with either the curve, the
    # axhline reference, or the legend at every position tried.
    ax2.legend(loc="upper left", fontsize=8.2,
               frameon=False, handlelength=1.4)
    ax2.grid(axis="y", alpha=0.25)
    panel_label(ax2, "b", fontsize=8.5)
    ax2.set_title("Late-layer ratio", fontsize=9.5, pad=4)

    fig.tight_layout()
    save(fig, "mechanism_by_layer")
    copy_pdf_to_paper("mechanism_by_layer")
    print(f"wrote {OUT / 'mechanism_by_layer.png'}")
    print(f"wrote {PAPER_FIGURES / 'mechanism_by_layer.pdf'}")
    print(f"  n_trials={stacks['control'].shape[0]}  late-layer explicit/none={late:.3f}  all-layer={all_mean:.3f}")


# ============================================================================
# Figure 6.1(b) — dose-response curves across models
# ============================================================================
def _dose_series(path):
    data = json.load(open(path))
    by_dose = {}
    for t in data:
        key = t.get("dose", "unknown")
        if "control" not in t or "experimental" not in t:
            continue
        by_dose.setdefault(key, {"ctrl": [], "exp": [], "w": []})
        s_c = t["control"]["score"]
        s_e = t["experimental"]["score"]
        by_dose[key]["ctrl"].append(s_c["detail_hits"] / max(s_c["detail_total"], 1))
        by_dose[key]["exp"].append(s_e["detail_hits"] / max(s_e["detail_total"], 1))
        by_dose[key]["w"].append(t.get("dose_phase1_tokens", 0))
    out = []
    for dose in ["short", "medium", "long", "vlong"]:
        if dose not in by_dose:
            continue
        v = by_dose[dose]
        if not v["ctrl"]:
            continue
        c = np.array(v["ctrl"])
        e = np.array(v["exp"])
        rif_pp = 100 * (c.mean() - e.mean())
        sem_pp = 100 * np.std(c - e, ddof=1) / np.sqrt(len(c))
        out.append({
            "dose": dose,
            "mean_words": float(np.mean(v["w"])),
            "rif_pp": rif_pp,
            "sem_pp": sem_pp,
            "n": len(c),
        })
    return out


def fig_dose_response():
    specs = [
        ("Qwen-7B",   MODEL_COLOR["Qwen-7B"],
         "outputs/stage4_dose/dose_Qwen2.5-7B-Instruct_T0.7.json"),
        ("Mistral-7B", MODEL_COLOR["Mistral-7B"],
         "outputs/stage4_dose/dose_Mistral-7B-Instruct-v0.3_T0.7.json"),
        ("Llama-8B",  MODEL_COLOR["Llama-8B"],
         "outputs/stage4_dose_llama/dose_Llama-3.1-8B-Instruct_T0.7.json"),
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    # Per-point n is folded into the legend rather than annotated at every
    # point — the per-point textcoords offsets collide where lines converge
    # near x ≈ 1280.
    for name, color, path in specs:
        series = _dose_series(PROJECT_ROOT / path)
        xs = [s["mean_words"] for s in series]
        ys = [s["rif_pp"] for s in series]
        es = [s["sem_pp"] for s in series]
        # Take typical n (median) for the legend label.
        ns = [s["n"] for s in series]
        n_typical = int(np.median(ns))
        ax.errorbar(xs, ys, yerr=es, marker="o",
                    color=color, label=f"{name} (n={n_typical}/dose)")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean phase-1 elaboration tokens")
    ax.set_ylabel("RIF (control − experimental, pp)")
    ax.grid(axis="y")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "dose_response_cross")
    print(f"wrote {OUT / 'dose_response_cross.png'}")


# ============================================================================
# Figure 6.1(c) — position × model interaction
# ============================================================================
def _position_pair(path):
    data = json.load(open(path))
    by_pos = {"normal": {"c": [], "e": []}, "swapped": {"c": [], "e": []}}
    for t in data:
        p = t.get("position")
        if p not in by_pos:
            continue
        if "control" not in t or "experimental" not in t:
            continue
        s_c = t["control"]["score"]
        s_e = t["experimental"]["score"]
        by_pos[p]["c"].append(s_c["detail_hits"] / max(s_c["detail_total"], 1))
        by_pos[p]["e"].append(s_e["detail_hits"] / max(s_e["detail_total"], 1))
    out = {}
    for pos, v in by_pos.items():
        if not v["c"]:
            out[pos] = None
            continue
        c = np.array(v["c"])
        e = np.array(v["e"])
        rif = 100 * (c.mean() - e.mean())
        sem = 100 * np.std(c - e, ddof=1) / np.sqrt(len(c))
        out[pos] = {"rif_pp": rif, "sem_pp": sem, "n": len(c)}
    return out


def fig_position_interaction():
    specs = [
        ("Qwen-7B",    "outputs/stage4_scaleup/scaleup_Qwen2.5-7B-Instruct_T0.7.json"),
        ("Qwen-72B",   "outputs/stage4_scaleup/scaleup_Qwen2.5-72B-Instruct_T0.7.json"),
        ("Mistral-7B", "outputs/stage4_scaleup/scaleup_Mistral-7B-Instruct-v0.3_T0.7.json"),
        ("Llama-8B",   "outputs/stage4_scaleup/scaleup_Llama-3.1-8B-Instruct_T0.7.json"),
    ]
    models = []
    norms = []
    swaps = []
    norm_err = []
    swap_err = []
    for name, path in specs:
        pair = _position_pair(PROJECT_ROOT / path)
        if pair.get("normal") is None or pair.get("swapped") is None:
            continue
        models.append(name)
        norms.append(pair["normal"]["rif_pp"])
        swaps.append(pair["swapped"]["rif_pp"])
        norm_err.append(pair["normal"]["sem_pp"])
        swap_err.append(pair["swapped"]["sem_pp"])

    x = np.arange(len(models))
    w = 0.38

    # Position-role colours (kept per instructions): muted slate-blue for
    # normal (A→B) and muted brick for swapped (B→A). These are *role*
    # cues, not family cues; intentionally distinct from MODEL_COLOR.
    NORMAL_C = "#4c72b0"
    SWAP_C   = "#c44e52"

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    b1 = ax.bar(x - w/2, norms, w, yerr=norm_err,
                label="normal (A before B)", color=NORMAL_C, edgecolor="black",
                alpha=0.9)
    b2 = ax.bar(x + w/2, swaps, w, yerr=swap_err,
                label="swapped (B before A)", color=SWAP_C, edgecolor="black",
                alpha=0.9)
    # Place value labels above the error-bar cap, not at the bar tip — at
    # bar-tip + 0.6 the label overlapped the cap rendering of the digit.
    for bar, v, err in zip(b1, norms, norm_err):
        offset = (err + 1.2) if v >= 0 else -(err + 1.6)
        ax.text(bar.get_x() + bar.get_width()/2, v + offset,
                f"{v:+.1f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=11)
    for bar, v, err in zip(b2, swaps, swap_err):
        offset = (err + 1.2) if v >= 0 else -(err + 1.6)
        ax.text(bar.get_x() + bar.get_width()/2, v + offset,
                f"{v:+.1f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=11)

    # Interaction annotation (normal - swapped per model). Plain text in
    # the data area, no bbox (Rec #6) — the in-figure key below explains
    # what the values mean.
    y_top = max(max(norms), max(swaps)) * 1.15 + 5
    for i, name in enumerate(models):
        inter = norms[i] - swaps[i]
        ax.text(i, y_top, f"{inter:+.1f} pp",
                ha="center", fontsize=11, fontweight="bold",
                color=PALETTE["annot"])
    ax.text(0.02, 0.97,
            "values: normal $-$ swapped (interaction)",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=10, style="italic", color="#444444")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("RIF (control − experimental, pp)")
    ax.legend(loc="center right")
    ax.grid(axis="y")
    ax.set_ylim(min(min(swaps), min(norms)) - 5, y_top + 8)
    fig.tight_layout()
    save(fig, "position_interaction")
    print(f"wrote {OUT / 'position_interaction.png'}")


# ============================================================================
# Figure 6.1 COMPOSITE — panels (a) main effect, (b) dose, (c) position
# ============================================================================
def fig_cross_composite():
    fig = plt.figure(figsize=(15, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.3, 1.2], wspace=0.28)

    # --- Panel (a): main-effect 4-model bars ---
    # Family colour map shared by all three panels — sourced from the
    # global MODEL_COLOR (Wong/Okabe-Ito-derived) so the figure is
    # consistent with cross_main, scaling_quad, and dose_response.
    # Round-11 R1+R2 flagged that the colour map only appeared in caption
    # text; we keep the on-figure Patch legend in panel (a).
    family_palette = MODEL_COLOR
    order = ["Qwen-7B", "Qwen-72B", "Mistral-7B", "Llama-8B"]
    rifs = [DATA["scaleup"][m]["rif_pp"] for m in order]
    ps = [DATA["scaleup"][m]["p"] for m in order]
    bar_colors = [family_palette[m] for m in order]
    ax1 = fig.add_subplot(gs[0, 0])
    bars = ax1.bar(order, rifs, color=bar_colors, alpha=0.82, edgecolor="black")
    for bar, r, p in zip(bars, rifs, ps):
        sig = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"
        if r >= 0:
            y = r + 0.8
            va = "bottom"
        else:
            y = r - 1.8
            va = "top"
        ax1.text(bar.get_x() + bar.get_width() / 2, y,
                 f"{r:+.1f}\n{sig}", ha="center", va=va, fontsize=11)
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_ylabel("RIF (pp)")
    panel_label(ax1, "a")
    ax1.set_title("Main effect (n=150)", fontsize=13)
    ax1.set_ylim(min(rifs) - 6, max(rifs) + 5)
    ax1.tick_params(axis="x", rotation=25, labelsize=11)
    ax1.grid(axis="y")
    # No on-figure legend in panel (a): the x-axis tick labels already
    # name the four families. Panels (b) and (c) carry their own legends
    # for the line series and role-coded bars respectively.
    # Significance-key annotation (R3 round-12 flag): the bar labels
    # carry ***/**/* but readers asked for an on-figure key explaining
    # the thresholds. Small, unobtrusive, upper-left of the panel.
    ax1.text(0.02, 0.97,
             "*** p<0.001  ** p<0.01  * p<0.05",
             transform=ax1.transAxes, ha="left", va="top",
             fontsize=9, color="#666666")

    # --- Panel (b): dose curves ---
    # Inherit family_palette from panel (a) so colour map is consistent.
    ax2 = fig.add_subplot(gs[0, 1])
    specs = [
        ("Qwen-7B",   family_palette["Qwen-7B"],
         "outputs/stage4_dose/dose_Qwen2.5-7B-Instruct_T0.7.json"),
        ("Mistral-7B", family_palette["Mistral-7B"],
         "outputs/stage4_dose/dose_Mistral-7B-Instruct-v0.3_T0.7.json"),
        ("Llama-8B",  family_palette["Llama-8B"],
         "outputs/stage4_dose_llama/dose_Llama-3.1-8B-Instruct_T0.7.json"),
    ]
    for name, color, path in specs:
        series = _dose_series(PROJECT_ROOT / path)
        xs = [s["mean_words"] for s in series]
        ys = [s["rif_pp"] for s in series]
        es = [s["sem_pp"] for s in series]
        ax2.errorbar(xs, ys, yerr=es, marker="o",
                     color=color, label=name)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("Mean phase-1 elab tokens")
    ax2.set_ylabel("RIF (pp)")
    panel_label(ax2, "b")
    ax2.set_title("Dose-response", fontsize=13)
    ax2.legend(loc="upper left", fontsize=10)
    ax2.grid(axis="y")

    # --- Panel (c): position × model ---
    ax3 = fig.add_subplot(gs[0, 2])
    pos_specs = [
        ("Qwen-7B",    "outputs/stage4_scaleup/scaleup_Qwen2.5-7B-Instruct_T0.7.json"),
        ("Qwen-72B",   "outputs/stage4_scaleup/scaleup_Qwen2.5-72B-Instruct_T0.7.json"),
        ("Mistral-7B", "outputs/stage4_scaleup/scaleup_Mistral-7B-Instruct-v0.3_T0.7.json"),
        ("Llama-8B",   "outputs/stage4_scaleup/scaleup_Llama-3.1-8B-Instruct_T0.7.json"),
    ]
    names, norms, swaps, norm_err, swap_err = [], [], [], [], []
    for name, path in pos_specs:
        pair = _position_pair(PROJECT_ROOT / path)
        if pair.get("normal") is None or pair.get("swapped") is None:
            continue
        names.append(name)
        norms.append(pair["normal"]["rif_pp"])
        swaps.append(pair["swapped"]["rif_pp"])
        norm_err.append(pair["normal"]["sem_pp"])
        swap_err.append(pair["swapped"]["sem_pp"])
    x = np.arange(len(names))
    w = 0.38
    NORMAL_C = "#4c72b0"
    SWAP_C   = "#c44e52"
    ax3.bar(x - w/2, norms, w, yerr=norm_err,
            label="normal (A→B)", color=NORMAL_C, edgecolor="black", alpha=0.9)
    ax3.bar(x + w/2, swaps, w, yerr=swap_err,
            label="swapped (B→A)", color=SWAP_C, edgecolor="black", alpha=0.9)
    # Per-bar interaction labels (R1+R2+R3 round-12 flag): previously
    # all labels floated at a single y_top, visually disconnected from
    # the bars they describe. Now each label sits just above the taller
    # of the two bars in pair i (plus 2.5 pp clearance for error bar
    # caps), so a reader can match label-to-bar at a glance.
    for i, name in enumerate(names):
        inter = norms[i] - swaps[i]
        top_i = max(norms[i] + norm_err[i], swaps[i] + swap_err[i])
        # If both bars are negative (e.g. Llama facilitator case), seat
        # the label slightly above the 0-line so it stays in the visible
        # plot area rather than buried under the axes.
        y_lab = (top_i + 2.5) if top_i > 0 else 2.5
        ax3.text(i, y_lab, f"{inter:+.1f} pp",
                 ha="center", va="bottom",
                 fontsize=11, fontweight="bold",
                 color=PALETTE["annot"])
    # Per-bar interaction labels are explained in the figure caption
    # (values = normal − swapped) — keeping them off the panel avoids
    # overlap with the labels above tall bars.
    ax3.axhline(0, color="black", linewidth=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(names, rotation=20, fontsize=11)
    ax3.set_ylabel("RIF (pp)")
    panel_label(ax3, "c")
    ax3.set_title("Position × architecture", fontsize=13)
    ax3.legend(loc="center right", fontsize=10)
    ax3.grid(axis="y")
    # Expand y-axis so per-bar labels have headroom and any negative
    # bars + error bars stay clear of the bottom spine.
    y_lo = min(min(norms + swaps) - min(norm_err + swap_err) - 3, -10)
    y_hi = max(max(norms + norm_err), max(swaps + swap_err)) + 8
    ax3.set_ylim(y_lo, y_hi)

    fig.tight_layout()
    save(fig, "cross_composite")
    print(f"wrote {OUT / 'cross_composite.png'}")


# ============================================================================
# Figure 4.1 — explicit cure 6-measurement forest plot
# ============================================================================
def _explicit_recovery(mit_json_path, score_key="score"):
    """Extract explicit-cure recovery from a mitigation JSON.

    score_key: "score" for string-match, "judge_score" for LLM-judge
    rescored trials. Returns (recovery_pct, n_trials), or (nan, 0) if
    the file's structure doesn't match.
    """
    try:
        d = json.load(open(mit_json_path))
    except Exception:
        return float("nan"), 0
    if not isinstance(d, list):
        return float("nan"), 0
    c_list, n_list, e_list = [], [], []
    for t in d:
        if not all(k in t for k in ("control", "none", "explicit")):
            continue
        try:
            cs = t["control"].get(score_key)
            ns = t["none"].get(score_key)
            es = t["explicit"].get(score_key)
            if not (cs and ns and es):
                continue
            c_list.append(cs["detail_hits"] / max(cs["detail_total"], 1))
            n_list.append(ns["detail_hits"] / max(ns["detail_total"], 1))
            e_list.append(es["detail_hits"] / max(es["detail_total"], 1))
        except (KeyError, TypeError):
            continue
    if not c_list:
        return float("nan"), 0
    c = np.array(c_list)
    n = np.array(n_list)
    e = np.array(e_list)
    rif = c.mean() - n.mean()
    if rif < 0.01:
        return float("nan"), len(c)
    rec_pct = (e.mean() - n.mean()) / rif * 100
    return rec_pct, len(c)


def fig_explicit_forest():
    """6-measurement convergence on explicit-cure recovery, with 92-110% band."""
    # Six measurements per PITCH.md / §4.1 convergence claim:
    # Each entry: (label, path, score_key). Labels are descriptive only
    # — no internal experiment IDs (round-10 reviewers R1+R3 flagged
    # "Exp 55", "Exp 57b" etc. as leaked bookkeeping). The trailing
    # n=... is appended once after we read the actual trial count from
    # the file.
    measurements = [
        ("string-match, high dose",
         "outputs/stage4_mit_4cure/mitigation_Qwen2.5-7B-Instruct_T0.7.json",
         "score"),
        ("string-match, high dose",
         "outputs/stage4_mit_4cure_n30/mitigation_Qwen2.5-7B-Instruct_T0.7.json",
         "score"),
        ("string-match, low dose",
         "outputs/stage4_mit_4cure_qwen_lo/mitigation_Qwen2.5-7B-Instruct_T0.7.json",
         "score"),
        ("Mistral-judge, high dose",
         "outputs/stage4_mit_4cure_n30/mitigation_Qwen2.5-7B-Instruct_T0.7_judged.json",
         "judge_score"),
        ("Mistral-judge, low dose",
         "outputs/stage4_mit_4cure_qwen_lo/mitigation_Qwen2.5-7B-Instruct_T0.7_judged.json",
         "judge_score"),
        ("Qwen-judge, high dose",
         "outputs/stage4_mit_4cure_n30/mitigation_Qwen2.5-7B-Instruct_T0.7_judged_qwen.json",
         "judge_score"),
    ]

    labels, recs, ns = [], [], []
    for label, path, key in measurements:
        rec, n = _explicit_recovery(PROJECT_ROOT / path, score_key=key)
        if not np.isnan(rec):
            labels.append(f"{label}, n={n}")
            recs.append(rec)
            ns.append(n)

    if not recs:
        print("[WARN] fig_explicit_forest: no valid measurements found")
        return

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ys = np.arange(len(labels))
    # Bar fill in neutral grey: this is the headline-result figure, not a
    # cross-model comparison, so the bars get a structural (non-semantic)
    # colour that doesn't compete with MODEL_COLOR elsewhere in the suite.
    ax.barh(ys, recs, color=PALETTE["neutral"], alpha=0.82, edgecolor="black")
    for y, r in zip(ys, recs):
        ax.text(r + 1.5, y, f"{r:.0f}%", va="center", fontsize=11,
                fontweight="bold")
    # 92-110% band
    ax.axvspan(92, 110, alpha=0.18, color=PALETTE["ref_band"],
               label="92–110% band")
    ax.axvline(100, color="black", linewidth=0.6, linestyle="--")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Explicit-cure recovery (% of RIF deficit eliminated)")
    ax.set_xlim(0, max(recs) + 20)
    # Anchor x-axis ticks at 0/20/40/60/80/100/120 so the eye registers
    # the 100% reference line.
    ax.set_xticks([0, 20, 40, 60, 80, 100, 120])
    ax.legend(loc="lower right")
    ax.grid(axis="x")
    ax.invert_yaxis()
    fig.tight_layout()
    save(fig, "explicit_forest")
    print(f"wrote {OUT / 'explicit_forest.png'}  ({len(recs)} measurements "
          f"range {min(recs):.0f}-{max(recs):.0f}%)")


if __name__ == "__main__":
    fig_cross_main()
    fig_scaling_quad()
    fig_mechanism_by_layer()
    fig_dose_response()
    fig_position_interaction()
    fig_cross_composite()
    fig_explicit_forest()
