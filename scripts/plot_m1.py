"""Item 3, Step 1 - Summarise M1 runs and compare M1 with M0 (validation data only).

Usage: python scripts/plot_m1.py --results results
Writes in results/m1/:
  summary.json                 M1 mean +/- std over seeds (accuracy, uncertainty quality, cost)
  compare_m0_m1.csv            main comparison table M0 vs M1 (E1)
  ablation_e1b.csv             M1 dropout OFF vs 1, 3, 5, 10, 20 MC runs (E1b)
  fig_m1_loss_curves.png       training and validation loss per seed
  fig_m1_ablation_mc_runs.png  RMSE and large-error capture vs number of MC runs
"""
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, INK, GRID = "#257de0", "#e07b25", "#999999", "#333333", "#e6e6e6"


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(labelsize=8, colors=INK)


def agg(v):
    v = [x for x in v if x is not None]
    return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}


def load_runs(base):
    runs = sorted(glob.glob(os.path.join(base, "seed*")))
    return runs, [json.load(open(os.path.join(r, "metrics.json"))) for r in runs]


def pm(d, f="{:.3f}"):
    return f"{f.format(d['mean'])} ± {f.format(d['std'])}"


def main(a):
    base = os.path.join(a.results, "m1")
    runs, ms = load_runs(base)
    if not ms:
        raise SystemExit("no M1 runs found in " + base)
    unc = lambda k: agg([m["val"]["uncertainty"][k] for m in ms])
    abl_keys = ["dropout_off_1_pass"] + [k for k in ms[0]["ablation_e1b"] if k.startswith("mc_")]
    summary = {
        "seeds": [m["seed"] for m in ms], "mc_runs": ms[0]["mc_runs"],
        "val_rmse": agg([m["val"]["rmse"] for m in ms]),
        "val_mae": agg([m["val"]["mae"] for m in ms]),
        "uncertainty": {k: unc(k) for k in ["top10_errors_in_top20_uncertain", "spearman_unc_vs_abs_error",
                                            "rmse_80pct_most_sure", "rmse_20pct_most_unsure",
                                            "mean_uncertainty"]},
        "ablation_e1b": {k: {"rmse": agg([m["ablation_e1b"][k]["rmse"] for m in ms]),
                             "top10_in_top20": agg([m["ablation_e1b"][k].get("uncertainty", {})
                                                    .get("top10_errors_in_top20_uncertain") for m in ms])
                             if k != "dropout_off_1_pass" and ms[0]["ablation_e1b"][k]["runs"] > 1 else None}
                         for k in abl_keys},
        "best_epoch": [m["best_epoch"] for m in ms],
        "params": ms[0]["params"], "size_kb": ms[0]["size_kb"],
        "train_minutes": agg([m["train_minutes"] for m in ms]),
        "cpu_latency_ms_mc": agg([m["cpu_latency_ms_mc"] for m in ms]),
        "overfit_one_batch_passed": all(m["overfit_one_batch"]["passed"] for m in ms),
        "setup": ms[0]["setup"],
    }

    # E1: M0 vs M1 (and the H1 check)
    m0p = os.path.join(a.results, "m0", "summary.json")
    rows = ["model,val_rmse,val_mae,params,size_kb,predictions_per_input,cpu_latency_ms,top10_errors_in_top20_uncertain"]
    if os.path.exists(m0p):
        m0 = json.load(open(m0p))
        rows.append(f"M0,{pm(m0['val_rmse'])},{pm(m0['val_mae'])},{m0['params']},{m0['size_kb']},1,"
                    f"{m0['cpu_latency_ms_batch1']['mean']:.2f},n/a (no uncertainty)")
        change = summary["val_rmse"]["mean"] / m0["val_rmse"]["mean"] - 1
        cap = summary["uncertainty"]["top10_errors_in_top20_uncertain"]["mean"]
        summary["h1_check"] = {
            "rmse_change_vs_m0_pct": round(100 * change, 1),
            "rmse_within_10pct_of_m0": bool(change <= 0.10),
            "top10_in_top20_uncertain_pct": round(100 * cap, 1),
            "captures_at_least_40pct": bool(cap >= 0.40),
        }
    rows.append(f"M1,{pm(summary['val_rmse'])},{pm(summary['val_mae'])},{summary['params']},{summary['size_kb']},"
                f"{summary['mc_runs']},{summary['cpu_latency_ms_mc']['mean']:.2f},"
                f"{pm(summary['uncertainty']['top10_errors_in_top20_uncertain'], '{:.2f}')}")
    open(os.path.join(base, "compare_m0_m1.csv"), "w").write("\n".join(rows) + "\n")

    # E1b table
    lines = ["setting,val_rmse,top10_errors_in_top20_uncertain"]
    for k, v in summary["ablation_e1b"].items():
        lines.append(f"{k},{pm(v['rmse'])},{pm(v['top10_in_top20'], '{:.2f}') if v['top10_in_top20'] else 'n/a'}")
    open(os.path.join(base, "ablation_e1b.csv"), "w").write("\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(base, "summary.json"), "w"), indent=2)

    # loss curves
    fig, axs = plt.subplots(1, len(runs), figsize=(3.3 * len(runs), 2.6), sharey=True, squeeze=False)
    for ax, r, m in zip(axs[0], runs, ms):
        h = json.load(open(os.path.join(r, "history.json")))
        ep = [x["epoch"] for x in h]
        ax.plot(ep, [x["train_loss"] for x in h], color=BLUE, lw=2, label="Training (dropout on)")
        ax.plot(ep, [x["val_loss"] for x in h], color=ORANGE, lw=2, label="Validation")
        ax.axvline(m["best_epoch"], color=GREY, lw=1, ls="--")
        ax.set_title(f"M1 · seed {m['seed']}", fontsize=9, color=INK); ax.set_xlabel("Epoch", fontsize=8)
        ax.set_yscale("log"); style(ax)
    axs[0][0].set_ylabel("MSE loss (scaled)", fontsize=8); axs[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(base, "fig_m1_loss_curves.png"), dpi=200); plt.close(fig)

    # ablation figure: RMSE and large-error capture vs number of MC runs
    mc = [k for k in abl_keys if k.startswith("mc_")]
    T = [ms[0]["ablation_e1b"][k]["runs"] for k in mc]
    r_mean = [summary["ablation_e1b"][k]["rmse"]["mean"] for k in mc]
    r_std = [summary["ablation_e1b"][k]["rmse"]["std"] for k in mc]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.6))
    a1.errorbar(T, r_mean, yerr=r_std, color=BLUE, lw=2, marker="o", ms=4, capsize=3, label="M1, MC Dropout")
    off = summary["ablation_e1b"]["dropout_off_1_pass"]["rmse"]["mean"]
    a1.axhline(off, color=ORANGE, lw=1.5, ls="--", label="M1, dropout off")
    if os.path.exists(m0p):
        a1.axhline(m0["val_rmse"]["mean"], color=GREY, lw=1.5, ls=":", label="M0")
    a1.set_xlabel("MC runs (T)", fontsize=8); a1.set_ylabel("Validation RMSE (L/min)", fontsize=8)
    a1.set_xticks(T); a1.legend(fontsize=7, frameon=False); style(a1)
    Tc = [t for t, k in zip(T, mc) if summary["ablation_e1b"][k]["top10_in_top20"]]
    c = [100 * summary["ablation_e1b"][k]["top10_in_top20"]["mean"] for k in mc if summary["ablation_e1b"][k]["top10_in_top20"]]
    cs = [100 * summary["ablation_e1b"][k]["top10_in_top20"]["std"] for k in mc if summary["ablation_e1b"][k]["top10_in_top20"]]
    a2.errorbar(Tc, c, yerr=cs, color=BLUE, lw=2, marker="o", ms=4, capsize=3)
    a2.axhline(40, color=ORANGE, lw=1.5, ls="--", label="H1 target (40%)")
    a2.axhline(20, color=GREY, lw=1.5, ls=":", label="Random (20%)")
    a2.set_xlabel("MC runs (T)", fontsize=8); a2.set_ylabel("Largest errors caught (%)", fontsize=8)
    a2.set_xticks(Tc); a2.set_ylim(0, 100); a2.legend(fontsize=7, frameon=False); style(a2)
    fig.tight_layout(); fig.savefig(os.path.join(base, "fig_m1_ablation_mc_runs.png"), dpi=200); plt.close(fig)

    print(open(os.path.join(base, "compare_m0_m1.csv")).read())
    print(open(os.path.join(base, "ablation_e1b.csv")).read())
    print(json.dumps(summary.get("h1_check", {}), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    main(p.parse_args())
