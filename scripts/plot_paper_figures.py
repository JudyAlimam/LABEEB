"""Figures for the IMACS paper, drawn at their printed size (IEEE column = 3.5 in) with large text.

  fig_system.pdf     - the two cascades (LABEEB and the cheap cascade)
  fig_per_file.pdf   - test RMSE of every file (grouped 5-fold CV, mean of 3 seeds)
  fig_routing.pdf    - RMSE vs share of windows sent to the big model, for three routing rules

Usage: python scripts/plot_paper_figures.py --summary results/cv_summary --out docs/imacs_paper/figures
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
# one fixed colour per entity, used in every figure
C = {"M0": "#2a6fdb", "M2": "#e07b00", "M2 off": "#b35c00", "LightGBM": "#7a7a7a", "Linear": "#bdbdbd",
     "uncertainty": "#1a9e5c", "feed pressure": "#8a4fd8", "random": "#9e9e9e", "ink": "#222222"}
W = 3.5


def box(ax, x, y, w, h, text, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color=C["ink"])


def arrow(ax, x0, y0, x1, y1, text="", color="#444", dy=0.08):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.1, color=color))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=7.5, color=color)


def fig_system(out):
    fig, ax = plt.subplots(figsize=(W, 2.3))
    ax.set_xlim(0, 10); ax.set_ylim(-0.6, 6.4); ax.axis("off")
    for row, (title, small, big, rule) in enumerate([
            ("(a) LABEEB", "M2 (MC)\n10 passes", "call M1 (MC)\n10 passes", "$u > \\tau$ ?"),
            ("(b) Cheaper variant", "M2, dropout\noff, 1 pass", "call M0\n1 pass", "score\n$> \\tau$ ?")]):
        y = 3.5 - row * 3.4
        ax.text(0, y + 2.35, title, fontsize=8.5, fontweight="bold", va="center")
        box(ax, 0.0, y + 0.45, 1.7, 1.3, "window\n40 x 7", "#f2f2f2", "#9e9e9e")
        box(ax, 2.2, y + 0.45, 2.2, 1.3, small, "#fdf0e2", C["M2"])
        box(ax, 4.9, y + 0.45, 1.6, 1.3, rule, "#ffffff", "#444")
        box(ax, 7.4, y + 1.25, 2.6, 1.05, "keep M2's\nestimate", "#e6f4ec", C["uncertainty"])
        box(ax, 7.4, y - 0.1, 2.6, 1.05, big, "#e6effc", C["M0"])
        arrow(ax, 1.7, y + 1.1, 2.2, y + 1.1)
        arrow(ax, 4.4, y + 1.1, 4.9, y + 1.1)
        arrow(ax, 6.5, y + 1.4, 7.4, y + 1.75, "no", C["uncertainty"], 0.08)
        arrow(ax, 6.5, y + 0.8, 7.4, y + 0.45, "yes", C["M0"], -0.55)
    ax.text(0, -0.55, "score = M2's MC-Dropout $u$, low feed pressure, or random", fontsize=7.5, color="#555")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def fig_per_file(summary, out):
    d = pd.read_csv(os.path.join(summary, "per_file_rmse.csv"))
    order = {"steady_state": 0, "ramp": 1, "sine": 2, "wec_sim": 3}
    d = d.assign(o=d["type"].map(order)).sort_values(["o", "M0"]).reset_index(drop=True)
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(W, 2.2))
    series = [("LightGBM (10 s window)", "LightGBM", "s"), ("M2 dropout off", "M2 off", "v"),
              ("M2 (MC, 10)", "M2", "^"), ("M0", "M0", "o")]
    for col, key, m in series:
        ax.plot(x, d[col], m, ms=4.2, color=C[key], label=key.replace("M2", "M2 (MC)") if key == "M2" else key,
                mec="white", mew=0.5, zorder=3 if key == "M0" else 2)
    edges = d.groupby("o").size().cumsum().values
    start = 0
    for (t, k), e in zip(sorted(order.items(), key=lambda z: z[1]), edges):
        if e > start:
            ax.axvspan(start - 0.5, e - 0.5, color="#f4f4f4" if k % 2 else "white", zorder=0)
            ax.text((start + e - 1) / 2, ax.get_ylim()[1], {"steady_state": "S", "ramp": "ramp", "sine": "sine",
                    "wec_sim": "WEC"}[t], ha="center", va="bottom", fontsize=8)
        start = e
    ax.set_xticks([]); ax.set_xlim(-0.7, len(d) - 0.3)
    ax.set_ylabel("test RMSE (L/min)"); ax.set_xlabel("test file (sorted by M0 error within each type)")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, handletextpad=0.2,
              columnspacing=0.8)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def fig_routing(summary, out):
    r = pd.read_csv(os.path.join(summary, "routing_per_run.csv"))
    m = pd.read_csv(os.path.join(summary, "models_test.csv")).set_index("model")["rmse_fold_runs mean"]
    r = r[r["mode"].str.startswith("matched")]
    r = r.assign(rate=(r["rate_target"] * 100).round().astype(int),
                 rule=r["rule"].str.replace(" (mean of 1000)", "", regex=False))
    g = r.groupby(["cascade", "rule", "rate"])["rmse"].agg(["mean", "std"]).reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.15), sharey=True)
    panels = [("LABEEB (M2 MC -> M1)", "(a) M2 (MC) $\\to$ M1", "M2 (MC, 10)", "M2 (MC)"),
              ("Cheap (M2 off -> M0)", "(b) M2 off $\\to$ M0", "M2 dropout off", "M2 off")]
    for ax, (cas, title, start_model, start_label) in zip(axs, panels):
        rates = [0] + sorted(g["rate"].unique())
        for rule, mk in [("uncertainty", "o"), ("feed pressure", "s"), ("random", "D")]:
            s = g[(g.cascade == cas) & (g.rule == rule)].sort_values("rate")
            ax.plot([0] + list(s["rate"]), [m[start_model]] + list(s["mean"]),
                    marker=mk, ms=4, lw=1.4, color=C[rule], label=rule)
        ax.axhline(m["M0"], color=C["M0"], lw=1, ls="--")
        ax.text(rates[-1], m["M0"], "M0", color=C["M0"], ha="right", va="bottom", fontsize=8)
        ax.set_title(title); ax.set_xticks(rates); ax.set_xlabel("% sent to big model")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axs[0].set_ylabel("test RMSE (L/min)")
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.3), ncol=3, frameon=False)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--summary", default="results/cv_summary")
    p.add_argument("--out", default="docs/imacs_paper/figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_system(os.path.join(a.out, "fig_system.pdf"))
    fig_per_file(a.summary, os.path.join(a.out, "fig_per_file.pdf"))
    fig_routing(a.summary, os.path.join(a.out, "fig_routing.pdf"))
    print("saved 3 figures to", a.out)
