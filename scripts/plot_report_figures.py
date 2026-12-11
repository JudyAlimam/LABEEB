"""Final report figures that combine earlier results (no training, no data needed).

  results/final/fig_m2_labeeb_architecture.png  Fig. 1: M2 architecture and how LABEEB uses it
  results/final/fig_loss_curves_all.png         Fig. 2: training and validation loss of M0, M1, M2 (3 seeds)

Usage: python scripts/plot_report_figures.py --results results
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyBboxPatch

INK, BLUE, LIGHT, GREY, ORANGE, LORANGE, GREEN, LGREEN = (
    "#222222", "#257de0", "#e8f1fc", "#f3f3f3", "#e07b25", "#fdf0e4", "#2a9d5c", "#e6f5ec")


def box(ax, x, y, w, h, title, sub="", fc=LIGHT, ec=BLUE, cost=None, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h * (0.66 if sub else 0.5), title, ha="center", va="center", fontsize=fs,
            weight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=fs - 1.5, color=INK)
    if cost:
        ax.text(x + w / 2, y - 0.2, cost, ha="center", va="center", fontsize=7.3, color="#555555")


def arrow(ax, x0, y0, x1, y1, text=None, color=INK):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.13, text, ha="center", fontsize=8, color=color, weight="bold")


def architecture(out):
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.3); ax.axis("off")
    # top: M2
    ax.text(0.1, 4.12, "(a) M2, the small student (one MC run shown; at prediction time it runs T = 10 times as one batch)",
            fontsize=9.5, color=INK, weight="bold")
    blocks = [("Input window", "40 steps x 7 sensors", GREY, "#999999", None),
              ("LSTM", "32 units", LIGHT, BLUE, "5,248 params"),
              ("Dropout", "p = 0.2", LORANGE, ORANGE, None),
              ("Dense + ReLU", "32 -> 16", LIGHT, BLUE, "528 params"),
              ("Dropout", "p = 0.2", LORANGE, ORANGE, None),
              ("Output", "16 -> 1", LIGHT, BLUE, "17 params"),
              ("10 runs", "mean = prediction\nstd = uncertainty u", LGREEN, GREEN, None)]
    w, h, y, step = 1.3, 0.9, 2.75, 1.53
    for k, (t, s, fc, ec, c) in enumerate(blocks):
        x = 0.1 + k * step
        box(ax, x, y, w, h, t, s, fc, ec, c)
        if k < len(blocks) - 1:
            arrow(ax, x + w + 0.02, y + h / 2, x + step - 0.02, y + h / 2)
    ax.text(5.5, 2.25, "M2 total: 5,793 parameters (15.8x fewer than M1) · 25 KB · 2.2 M MACs for 10 runs · "
            "trained on 0.5 x true value + 0.5 x M1's prediction", ha="center", fontsize=8.5, color=INK)
    # bottom: LABEEB
    ax.text(0.1, 1.85, "(b) LABEEB: M2 answers first; M1 is called only when M2 is unsure", fontsize=9.5,
            color=INK, weight="bold")
    yb, hb = 0.55, 0.95
    box(ax, 0.1, yb, 1.5, hb, "Sensors", "last 10 s", GREY, "#999999")
    arrow(ax, 1.62, yb + hb / 2, 2.1, yb + hb / 2)
    box(ax, 2.1, yb, 1.7, hb, "M2 (10 runs)", "prediction + u", LIGHT, BLUE)
    arrow(ax, 3.82, yb + hb / 2, 4.4, yb + hb / 2)
    box(ax, 4.4, yb, 1.6, hb, "u <= tau ?", "tau = 80th pct.\nof val. u", LORANGE, ORANGE)
    arrow(ax, 6.02, yb + hb * 0.78, 8.95, yb + hb * 0.78, "yes (about 80%)", GREEN)
    arrow(ax, 6.02, yb + hb * 0.22, 6.7, yb + hb * 0.22, "no", ORANGE)
    box(ax, 6.7, yb - 0.45, 1.8, 0.75, "M1 (10 runs)", "large teacher", LIGHT, BLUE, fs=8.5)
    arrow(ax, 8.52, yb - 0.08, 8.95, yb + hb * 0.3)
    box(ax, 8.95, yb, 1.95, hb, "Permeate flow", "(L/min) + uncertainty", LGREEN, GREEN)
    os.makedirs(out, exist_ok=True)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_m2_labeeb_architecture.png"), dpi=200); plt.close(fig)


def curves(results, out):
    cols = {42: "#257de0", 43: "#e07b25", 44: "#2a9d5c"}
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.7), sharey=True)
    for ax, (m, title) in zip(axs, [("m0", "M0 (baseline)"), ("m1", "M1 (MC Dropout)"), ("m2", "M2 (distilled)")]):
        for s in [42, 43, 44]:
            p = os.path.join(results, m, f"seed{s}")
            h = json.load(open(os.path.join(p, "history.json")))
            best = json.load(open(os.path.join(p, "metrics.json")))["best_epoch"]
            ep = [x["epoch"] for x in h]
            ax.plot(ep, [x["train_loss"] for x in h], color=cols[s], lw=1.6, label=f"seed {s} train")
            ax.plot(ep, [x["val_loss"] for x in h], color=cols[s], lw=1.6, ls="--", label=f"seed {s} val")
            ax.plot(best, h[best - 1]["val_loss"], "o", color=cols[s], ms=4)
        ax.set_title(title, fontsize=9.5, color=INK); ax.set_xlabel("Epoch", fontsize=8.5); ax.set_yscale("log")
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axs[0].set_ylabel("MSE loss (scaled)", fontsize=8.5)
    axs[2].legend(fontsize=6.8, frameon=False, ncol=2, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_loss_curves_all.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--results", default="results")
    a = p.parse_args()
    out = os.path.join(a.results, "final")
    architecture(out); curves(a.results, out)
