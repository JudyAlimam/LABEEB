"""Milestone 2, Step 2 - Summarise M0 runs: mean +/- std over seeds, loss curves, overfit curve.

Usage: python scripts/plot_m0.py --results results
Writes results/m0/summary.json, fig_m0_loss_curves.png, fig_m0_overfit_one_batch.png
"""
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, GRID = "#257de0", "#e07b25", "#333333", "#e6e6e6"


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(labelsize=8, colors=INK)


def main(a):
    base = os.path.join(a.results, "m0")
    runs = sorted(glob.glob(os.path.join(base, "seed*")))
    ms = [json.load(open(os.path.join(r, "metrics.json"))) for r in runs]
    ms_sum = lambda key: [m[key] for m in ms]
    agg = lambda v: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
    summary = {
        "seeds": [m["seed"] for m in ms],
        "val_rmse": agg([m["val"]["rmse"] for m in ms]),
        "val_mae": agg([m["val"]["mae"] for m in ms]),
        "best_epoch": ms_sum("best_epoch"),
        "params": ms[0]["params"], "size_kb": ms[0]["size_kb"],
        "train_minutes": agg(ms_sum("train_minutes")),
        "cpu_latency_ms_batch1": agg(ms_sum("cpu_latency_ms_batch1")),
        "overfit_one_batch_passed": all(m["overfit_one_batch"]["passed"] for m in ms),
        "overfit_final_loss": [m["overfit_one_batch"]["final_loss"] for m in ms],
        "setup": ms[0]["setup"],
    }
    bp = os.path.join(base, "baselines_val.json")
    if os.path.exists(bp):
        summary["baselines_val"] = json.load(open(bp))
    json.dump(summary, open(os.path.join(base, "summary.json"), "w"), indent=2)

    # loss curves (one panel per seed, train vs validation)
    fig, axs = plt.subplots(1, len(runs), figsize=(3.3 * len(runs), 2.6), sharey=True, squeeze=False)
    for ax, r, m in zip(axs[0], runs, ms):
        h = json.load(open(os.path.join(r, "history.json")))
        ep = [x["epoch"] for x in h]
        ax.plot(ep, [x["train_loss"] for x in h], color=BLUE, lw=2, label="Training")
        ax.plot(ep, [x["val_loss"] for x in h], color=ORANGE, lw=2, label="Validation")
        ax.axvline(m["best_epoch"], color="#999999", lw=1, ls="--")
        ax.set_title(f"Seed {m['seed']}", fontsize=9, color=INK); ax.set_xlabel("Epoch", fontsize=8)
        ax.set_yscale("log"); style(ax)
    axs[0][0].set_ylabel("MSE loss (scaled)", fontsize=8); axs[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(base, "fig_m0_loss_curves.png"), dpi=200); plt.close(fig)

    # overfit-one-batch curve (first seed)
    c = json.load(open(os.path.join(runs[0], "overfit_curve.json")))
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.plot(np.arange(len(c)) * 10, c, color=BLUE, lw=2); ax.set_yscale("log"); style(ax)
    ax.set_xlabel("Training step", fontsize=8); ax.set_ylabel("MSE loss on 64 windows", fontsize=8)
    ax.set_title("Overfit-one-batch test", fontsize=9, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(base, "fig_m0_overfit_one_batch.png"), dpi=200); plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    main(p.parse_args())
