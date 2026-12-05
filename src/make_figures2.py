"""Generate the paper's three figures as vector PDFs, from the JSON results.

Same contract as make_tables.py: no number is typed by hand, so a rerun of any
experiment changes the figures with it.

Three figures, one per finding:

  fig1_collapse.pdf   the measured advantage of learned control against the
                      effort spent on its opponent, every cell plotted
  fig2_budget.pdf     baseline quality against search budget, both plants,
                      showing where more search makes it worse
  fig3_seeds.pdf      generalisation gap against the number of tuning seeds,
                      which is the mechanism behind figure 2

Print conventions. Colours are #3182ce / #dd6b20 / #38a169, which pass a
colour-vision-deficiency check for adjacent-pair separation. Every series also
carries its own marker and line style, so the figures survive being printed in
grayscale or photocopied, which is the realistic failure mode for a journal
figure. Fonts are serif at 8pt to sit with IEEE and Elsevier body text, and
output is vector PDF so it stays sharp at any zoom.

    python make_figures2.py
    python make_figures2.py --out ../paper

Writes fig1_collapse.pdf, fig2_budget.pdf and fig3_seeds.pdf.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

BLUE, ORANGE, GREEN = "#3182ce", "#dd6b20", "#38a169"
INK, MUTED, GRID = "#1a202c", "#4a5568", "#cbd5e0"
BUDGETS = ["1", "8", "32", "112", "448"]
LEVELS = ("default", "global", "1", "8", "32", "112", "448")
SIZES = ["2", "4", "8", "16", "32", "64"]
CONDITIONS = ["clean", "loss_low", "loss_med", "loss_high", "drift_low",
              "drift_med", "drift_high", "delay_low", "delay_med",
              "delay_high", "severe", "regime_drift", "regime_loss",
              "regime_mixed", "regime_hard"]

# The additive-noise conditions are called "drift" in the code and the cached
# result files. They are zero-mean Gaussian noise with no bias term, so the
# paper calls them what they are. Renaming the JSON keys would invalidate the
# score caches, so the mapping lives here. Keep this identical to the DISPLAY
# map in make_tables.py.
DISPLAY = {"drift_low": "noise_low", "drift_med": "noise_med",
           "drift_high": "noise_high", "regime_drift": "regime_noise"}

# Threshold for calling the exhaustive search worse than a cheaper budget.
# Identical to ANOM_TOL in make_tables.py, so the figure highlights exactly
# the conditions the text counts.
ANOM_TOL = 0.01


def disp(c):
    return DISPLAY.get(c, c)


def plain_log(ax, axis="y", ticks=None, labels=None):
    """Plain decimal tick labels on a log axis.

    Matplotlib keeps drawing minor ticks in scientific notation alongside the
    major ticks set here, which produces an axis reading 0.5, 6 x 10^-1, 1,
    3 x 10^0, 2. Clearing the minor formatter is the fix.
    """
    a = ax.yaxis if axis == "y" else ax.xaxis
    if ticks is not None:
        (ax.set_yticks if axis == "y" else ax.set_xticks)(ticks)
        (ax.set_yticklabels if axis == "y" else ax.set_xticklabels)(labels)
    a.set_minor_formatter(matplotlib.ticker.NullFormatter())


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "legend.frameon": False,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "grid.color": GRID, "grid.linewidth": 0.5,
        "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,          # embed as TrueType, not Type 3
    })


def load(n):
    p = os.path.join(RES, n)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def best_obtainable(plant, cond, B, A):
    b = min(B[plant][cond][k]["mean"] for k in LEVELS)
    if A and plant in A and cond in A[plant]:
        b = min(b, A[plant][cond]["adaptive"]["eval_ise"],
                A[plant][cond]["imm"]["eval_ise"])
    return b


# ------------------------------------------------------------------ fig 1 ---
def fig_collapse(rl, B, A, out):
    """Every cell's ratio at four levels of baseline effort.

    A dot per cell rather than a mean, because the claim is about how the
    whole set moves and a mean would hide that one cell goes the other way.
    Lines join the same cell across levels so a reader can follow one.
    """
    xs = [0, 1, 2, 3]
    labels = ["untuned\ndefault", "8-config\nsearch", "448-config\nexhaustive",
              "best at any\nbudget"]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.axhline(1.0, color=INK, lw=0.8, zorder=1)
    ax.text(3.42, 1.0, "parity", va="center", fontsize=6.5, color=INK)

    series = {"PPO": (BLUE, "o", "-"), "SAC": (ORANGE, "s", "--")}
    cells = {"PPO": [], "SAC": []}
    for plant in rl:
        for algo in rl[plant]:
            for cond, e in rl[plant][algo].items():
                if not e.get("n_seeds") or cond not in B[plant]:
                    continue
                bb = best_obtainable(plant, cond, B, A)
                y = [e["vs_default"], e["vs_budget8"], e["vs_exhaustive"],
                     e["mean"] / bb]
                cells["PPO" if algo == "ppo" else "SAC"].append(y)

    for name, (col, mk, ls) in series.items():
        for y in cells[name]:
            ax.plot(xs, y, color=col, lw=0.5, alpha=0.35, zorder=2)
            ax.plot(xs, y, color=col, marker=mk, ms=3.0, ls="none",
                    alpha=0.75, zorder=3, mew=0)
        med = np.median(np.array(cells[name]), axis=0)
        ax.plot(xs, med, color=col, marker=mk, ms=5.5, ls=ls, lw=1.8,
                zorder=4, label=f"{name} (median of {len(cells[name])})",
                mec="white", mew=0.7)

    ax.set_yscale("log")
    plain_log(ax, "y", [0.2, 0.5, 1, 2, 4], ["0.2", "0.5", "1", "2", "4"])
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylabel("policy ISE / baseline ISE")
    ax.set_xlabel("effort spent on the baseline")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", handlelength=1.8)
    fig.savefig(os.path.join(out, "fig1_collapse.pdf"))
    plt.close(fig)
    return {k: len(v) for k, v in cells.items()}


# ------------------------------------------------------------------ fig 2 ---
def fig_budget(B, out):
    """Baseline ISE against search budget, normalised per condition.

    Normalising by each condition's own best lets fifteen conditions share an
    axis. A curve that rises to the right is a condition where searching
    harder produced a worse baseline.
    """
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5), sharey=True)
    x = np.arange(len(BUDGETS))
    for ax, (plant, title, col) in zip(
            axes, [("servo", "DC servo", BLUE),
                   ("twomass", "Two-mass spring", ORANGE)]):
        curves, bad = [], 0
        for c in CONDITIONS:
            if c not in B[plant]:
                continue
            ref = min(B[plant][c][k]["mean"] for k in LEVELS)
            y = [B[plant][c][b]["mean"] / ref for b in BUDGETS]
            curves.append(y)
            # Thresholded, so a third-decimal difference is not drawn as an
            # effect. Without the threshold this highlights seven servo
            # curves, five of which differ by less than 0.4 per cent.
            exh = B[plant][c]["448"]["mean"]
            small = min(B[plant][c][b]["mean"] for b in BUDGETS[:-1])
            worse = (exh - small) / exh > ANOM_TOL
            if worse:
                bad += 1
            ax.plot(x, y, color=col if worse else MUTED,
                    lw=1.1 if worse else 0.5,
                    alpha=0.85 if worse else 0.3, zorder=3 if worse else 2)
        med = np.median(np.array(curves), axis=0)
        ax.plot(x, med, color=INK, lw=1.8, marker="o", ms=4, zorder=4,
                mec="white", mew=0.7, label="median")
        ax.axhline(1.0, color=INK, lw=0.6, ls=":", zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(BUDGETS)
        ax.set_xlabel("configurations searched")
        ax.set_yscale("log")
        plain_log(ax, "y", [1, 1.5, 2, 3, 5], ["1", "1.5", "2", "3", "5"])
        # No usetex in this figure, so percent signs and > are plain text.
        ax.set_title(f"{title}  ({bad} of {len(curves)} worse by "
                     f"over {ANOM_TOL * 100:.0f}%)", color=INK)
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("ISE / best for that condition")
    # The highlight entry goes on the servo panel, which is where the
    # highlighted curves are. Putting an orange sample on the two-mass panel
    # would advertise a category that panel has no members of.
    axes[0].plot([], [], color=BLUE, lw=1.1,
                 label="exhaustive worse by over 1%")
    axes[0].legend(loc="upper left", handlelength=1.8)
    axes[1].legend(loc="upper left", handlelength=1.8)
    fig.savefig(os.path.join(out, "fig2_budget.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ fig 3 ---
def fig_seeds(sw_s, sw_t, out):
    """Generalisation gap against tuning-set size, one panel per condition.

    Small multiples rather than ten lines on one axis. Six conditions cannot
    be given six colours that a colour-blind reader can separate pairwise, and
    the comparison that matters is within a condition across the two plants,
    not across conditions. Two series per panel makes both problems go away.

    This is the mechanism behind figure 2: a condition still above the
    threshold at N = 8 is one where the protocol used here cannot resolve the
    configurations it is choosing between.
    """
    shared = [c for c in CONDITIONS if c in sw_s and c in sw_t]
    FLOOR = 3e-4
    fig, axes = plt.subplots(1, len(shared), figsize=(6.9, 1.95),
                             sharey=True, sharex=True)
    for ax, c in zip(np.atleast_1d(axes), shared):
        # The servo marker is drawn larger and underneath, so that where the
        # two coincide exactly (the clean condition, where both gaps are zero)
        # the orange square sits inside a visible blue ring instead of hiding
        # the blue series entirely.
        for D, col, mk, ls, name, ms, z in (
                (sw_s, BLUE, "o", "-", "DC servo", 4.6, 3),
                (sw_t, ORANGE, "s", "--", "Two-mass", 2.9, 4)):
            ns = [int(n) for n in SIZES if n in D[c]]
            g = [max(abs(D[c][str(n)]["gap"]), FLOOR) for n in ns]
            ax.plot(ns, g, color=col, lw=1.3, ls=ls, marker=mk, ms=ms,
                    mec="white", mew=0.5, label=name, zorder=z)
        ax.axhline(0.02, color=INK, lw=0.8, ls=":", zorder=2)
        ax.axvline(8, color=MUTED, lw=0.7, ls=":", zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        plain_log(ax, "x", [2, 8, 32], ["2", "8", "32"])
        plain_log(ax, "y", [1e-3, 1e-2, 1e-1], ["0.001", "0.01", "0.1"])
        ax.set_ylim(FLOOR * 0.6, 0.45)
        ax.set_title(disp(c).replace("_", " "), color=INK, pad=3)
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a0 = np.atleast_1d(axes)[0]
    a0.set_ylabel("|generalisation gap|")
    a0.annotate("converged", xy=(2.1, 0.0235), fontsize=6, color=INK)
    A = np.atleast_1d(axes)
    A[len(A) // 2].set_xlabel("tuning seeds used for selection", labelpad=2)
    A[-1].legend(loc="lower left", handlelength=1.6, fontsize=6.5)
    fig.savefig(os.path.join(out, "fig3_seeds.pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../paper")
    args = ap.parse_args()
    out = os.path.join(HERE, args.out)
    os.makedirs(out, exist_ok=True)
    style()

    rl = load("rl_study.json")
    B = {"servo": load("budget_tuning.json"),
         "twomass": load("budget_tuning_twomass.json")}
    A = load("adaptive_best.json")
    sw_s, sw_t = load("tuning_seed_sweep.json"), load(
        "tuning_seed_sweep_twomass.json")

    made = []
    if rl and all(B.values()):
        n = fig_collapse(rl, B, A, out)
        made.append(f"fig1_collapse.pdf   ({n['PPO']} PPO + {n['SAC']} SAC cells)")
    if all(B.values()):
        fig_budget(B, out)
        made.append("fig2_budget.pdf     (15 conditions per plant)")
    if sw_s and sw_t:
        fig_seeds(sw_s, sw_t, out)
        made.append("fig3_seeds.pdf      (5 conditions per plant)")
    for m in made:
        print("  wrote " + m)
    if not A:
        print("\n  note: adaptive_best.json absent, so figure 1's last column")
        print("  uses the fixed-filter best only.")
    if len(made) < 3:
        print("\n  some result files were missing; those figures were skipped.")


if __name__ == "__main__":
    main()
