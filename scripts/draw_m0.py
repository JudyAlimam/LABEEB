"""Milestone 2, Step 1 - Draw the M0 architecture diagram.
Usage: python scripts/draw_m0.py   -> results/model_cost/fig_m0_architecture.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, BLUE, LIGHT, GREY = "#222222", "#257de0", "#e8f1fc", "#f3f3f3"
blocks = [
    ("Input window", "40 time steps\nx 7 sensors\n(last 10 s)", "-", GREY),
    ("LSTM layer 1", "128 hidden units", "70,144 params\n2.76 M MACs", LIGHT),
    ("LSTM layer 2", "32 hidden units", "20,736 params\n0.82 M MACs", LIGHT),
    ("Last hidden state", "vector of 32 numbers", "-", GREY),
    ("Dense + ReLU", "32 -> 16", "528 params", LIGHT),
    ("Output", "16 -> 1", "17 params", LIGHT),
    ("Prediction", "permeate flow\n(L/min) now", "-", GREY),
]
fig, ax = plt.subplots(figsize=(11, 2.4))
ax.set_xlim(0, 7 * 1.55); ax.set_ylim(0, 2.6); ax.axis("off")
w, h, y = 1.3, 1.25, 1.15
for k, (title, sub, cost, col) in enumerate(blocks):
    x = 0.1 + k * 1.55
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=col, ec=BLUE if col == LIGHT else "#999999", lw=1.4))
    ax.text(x + w / 2, y + h - 0.3, title, ha="center", va="center", fontsize=9.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + 0.42, sub, ha="center", va="center", fontsize=8, color=INK)
    if cost != "-":
        ax.text(x + w / 2, y - 0.35, cost, ha="center", va="center", fontsize=7.8, color="#555555")
    if k < len(blocks) - 1:
        ax.annotate("", xy=(x + 1.55 - 0.02, y + h / 2), xytext=(x + w + 0.02, y + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
ax.text(7 * 1.55 / 2, 0.18, "M0 total: 91,425 parameters  ·  about 3.58 million MACs per prediction  ·  357 KB (32-bit)  ·  layer sizes follow Zhu & Laptev (2017)",
        ha="center", fontsize=9, color=INK)
os.makedirs("results/model_cost", exist_ok=True)
fig.tight_layout(); fig.savefig("results/model_cost/fig_m0_architecture.png", dpi=200); plt.close(fig)
