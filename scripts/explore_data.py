"""Step 3 - Explore and check the NREL wave-desalination dataset.

Usage:  python scripts/explore_data.py --data data/raw --out results/data_check
Expects data/raw/{steady_state,ramp,sine,wec_sim}/*.csv (unzipped NREL files).
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TARGET = "Permeate 1 Flowrate (L/min)"
SENSORS = ["Feed Flowrate (L/min)", "Feed Pressure (psi)", "Feed Conductivity (mS/cm)",
           "Feed Temperature (C)", "Permeate 1 Conductivity (uS/cm)", "Reject Conductivity (mS/cm)",
           "Reject Flowrate (L/min)", "Reject Pressure (psi)", "Backpressure Valve Open (%)",
           "Water Flux (LMH)"]
TYPES = ["steady_state", "ramp", "sine", "wec_sim"]
NAMES = {"steady_state": "Steady-state", "ramp": "Ramp", "sine": "Sine", "wec_sim": "WEC-Sim"}
BLUE, INK, GRID = "#257de0", "#333333", "#e6e6e6"


def load(data_dir):
    frames = []
    for t in TYPES:
        for f in sorted(glob.glob(os.path.join(data_dir, t, "*.csv"))):
            d = pd.read_csv(f)
            d["type"], d["file"] = t, os.path.basename(f)
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999999"); ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def main(a):
    os.makedirs(a.out, exist_ok=True)
    df = load(a.data)
    y = df[TARGET]

    # Table 1: statistics per experiment type
    g = df.groupby("type", sort=False)
    t1 = pd.DataFrame({
        "Files": g["file"].nunique(),
        "Rows": g.size(),
        "Minutes": (g.size() * 0.25 / 60).round(1),
        "Share of rows (%)": (100 * g.size() / len(df)).round(1),
        "Permeate min": g[TARGET].min().round(2),
        "Permeate mean": g[TARGET].mean().round(2),
        "Permeate max": g[TARGET].max().round(2),
    }).loc[TYPES]
    t1.loc["Total"] = [df["file"].nunique(), len(df), round(len(df) * 0.25 / 60, 1), 100.0,
                       round(y.min(), 2), round(y.mean(), 2), round(y.max(), 2)]
    t1.to_csv(os.path.join(a.out, "table1_dataset_stats.csv"))

    # Quality checks
    checks = {
        "missing_values": int(df[SENSORS + [TARGET]].isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated(subset=SENSORS + [TARGET]).sum()),
        "corr_waterflux_vs_target": float(np.corrcoef(df["Water Flux (LMH)"], y)[0, 1]),
        "corr_feed_minus_reject_vs_target": float(np.corrcoef(
            df["Feed Flowrate (L/min)"] - df["Reject Flowrate (L/min)"], y)[0, 1]),
        "backpressure_valve_unique_values": int(df["Backpressure Valve Open (%)"].nunique()),
        "share_target_below_0.1": float((y < 0.1).mean()),
    }
    pd.Series(checks).to_csv(os.path.join(a.out, "quality_checks.csv"), header=["value"])

    bins = [0, 1, 2, 3, 4, 6]
    lab = ["0-1", "1-2", "2-3", "3-4", "4+"]
    bal = pd.crosstab(df["type"], pd.cut(y, bins, right=False, labels=lab), normalize="index") * 100
    bal = bal.loc[TYPES]
    bal.loc["All"] = pd.cut(y, bins, right=False, labels=lab).value_counts(normalize=True).sort_index() * 100
    bal.round(1).to_csv(os.path.join(a.out, "target_balance.csv"))

    # Figure: target distribution per experiment type (small multiples, one hue)
    fig, axs = plt.subplots(2, 2, figsize=(6, 4.2), sharex=True)
    for ax, t in zip(axs.ravel(), TYPES):
        v = df.loc[df["type"] == t, TARGET]
        ax.hist(v, bins=np.arange(0, 6.01, 0.25), color=BLUE, edgecolor="white", linewidth=1)
        ax.set_title(f"{NAMES[t]}  (n={len(v):,})", fontsize=9, color=INK)
        ax.set_xlabel("Permeate flow (L/min)", fontsize=8, color=INK)
        style(ax)
    for ax in axs[:, 0]:
        ax.set_ylabel("Rows", fontsize=8, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_target_distribution.png"), dpi=200); plt.close(fig)

    # Figure: example signals (pressure and permeate flow, separate panels - no dual axis)
    ex = [("sine", "sine_500-900psi_30s_period.csv"), ("wec_sim", "wec_sim_ss4.csv")]
    fig, axs = plt.subplots(2, 2, figsize=(10, 3.8), sharex="col")
    for j, (t, f) in enumerate(ex):
        d = df[(df["type"] == t) & (df["file"] == f)].iloc[:480]  # first 2 minutes
        sec = np.arange(len(d)) * 0.25
        axs[0, j].plot(sec, d["Feed Pressure (psi)"], color=BLUE, linewidth=1.5)
        axs[1, j].plot(sec, d[TARGET], color=BLUE, linewidth=1.5)
        axs[0, j].set_title(f"{NAMES[t]}: {f.replace('.csv','')}", fontsize=9, color=INK)
        axs[0, j].set_ylabel("Feed pressure (psi)", fontsize=8, color=INK)
        axs[1, j].set_ylabel("Permeate flow (L/min)", fontsize=8, color=INK)
        axs[1, j].set_xlabel("Time (s)", fontsize=8, color=INK)
        for i in range(2):
            style(axs[i, j])
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_example_signals.png"), dpi=200); plt.close(fig)

    print(t1.to_string()); print(pd.Series(checks).to_string()); print(bal.round(1).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw")
    p.add_argument("--out", default="results/data_check")
    main(p.parse_args())
