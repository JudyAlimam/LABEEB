"""Item 3, Step 2 - Summarise M2 (distilled student) and compare M0, M1, M2 (validation data only).

Usage: python scripts/plot_m2.py --results results
Needs results/m0/summary.json, results/m1/summary.json, results/m2/seed*/ and (for E4) results/m2_no_kd/seed*/.
Writes in results/m2/:
  summary.json, summary_no_kd.json   mean +/- std over seeds
  compare_m0_m1_m2.csv               main table (accuracy, size, uncertainty quality) + H2 check
  ablation_e4.csv                    M2 with vs without the teacher (E4)
  fig_m2_loss_curves.png             loss per seed
  fig_m2_ablation_kd.png             RMSE and large-error capture: M1, M2 with teacher, M2 without teacher
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_m1 import style, agg, load_runs, pm, BLUE, ORANGE, GREY, INK

UNC = "top10_errors_in_top20_uncertain"


def summarise(base):
    runs, ms = load_runs(base)
    if not ms:
        return None, None, None
    u = lambda k: agg([m["val"]["uncertainty"][k] for m in ms])
    s = {"seeds": [m["seed"] for m in ms], "distillation": ms[0].get("distillation"),
         "val_rmse": agg([m["val"]["rmse"] for m in ms]), "val_mae": agg([m["val"]["mae"] for m in ms]),
         "uncertainty": {k: u(k) for k in [UNC, "spearman_unc_vs_abs_error", "rmse_80pct_most_sure",
                                           "rmse_20pct_most_unsure"]},
         "ablation_mc_runs": {k: agg([m["ablation_e1b"][k]["rmse"] for m in ms]) for k in ms[0]["ablation_e1b"]},
         "best_epoch": [m["best_epoch"] for m in ms], "params": ms[0]["params"], "size_kb": ms[0]["size_kb"],
         "train_minutes": agg([m["train_minutes"] for m in ms]),
         "overfit_one_batch_passed": all(m["overfit_one_batch"]["passed"] for m in ms)}
    return s, runs, ms


def main(a):
    r = a.results
    m0 = json.load(open(os.path.join(r, "m0", "summary.json")))
    m1 = json.load(open(os.path.join(r, "m1", "summary.json")))
    m2, runs, ms = summarise(os.path.join(r, "m2"))
    if m2 is None:
        raise SystemExit("no M2 runs in results/m2")
    nokd, _, _ = summarise(os.path.join(r, "m2_no_kd"))
    base = os.path.join(r, "m2")

    rm0, rm1, rm2 = m0["val_rmse"]["mean"], m1["val_rmse"]["mean"], m2["val_rmse"]["mean"]
    m2["h2_check"] = {
        "params_m1_over_m2": round(m1["params"] / m2["params"], 1),
        "at_least_4x_fewer_params": m1["params"] / m2["params"] >= 4,
        "rmse_change_vs_m0_pct": round(100 * (rm2 / rm0 - 1), 1),
        "rmse_change_vs_m1_pct": round(100 * (rm2 / rm1 - 1), 1),
        "rmse_within_10pct_of_m0_and_m1": bool(rm2 <= 1.1 * rm0 and rm2 <= 1.1 * rm1),
    }
    json.dump(m2, open(os.path.join(base, "summary.json"), "w"), indent=2)
    if nokd:
        json.dump(nokd, open(os.path.join(base, "summary_no_kd.json"), "w"), indent=2)

    rows = ["model,val_rmse,val_mae,params,size_kb,top10_errors_in_top20_uncertain"]
    rows.append(f"M0 baseline,{pm(m0['val_rmse'])},{pm(m0['val_mae'])},{m0['params']},{m0['size_kb']},n/a")
    for n, s in [("M1 MC Dropout", m1), ("M2 distilled", m2)]:
        rows.append(f"{n},{pm(s['val_rmse'])},{pm(s['val_mae'])},{s['params']},{s['size_kb']},"
                    f"{pm(s['uncertainty'][UNC], '{:.2f}')}")
    open(os.path.join(base, "compare_m0_m1_m2.csv"), "w").write("\n".join(rows) + "\n")

    if nokd:
        e4 = ["setting,val_rmse,val_mae,top10_errors_in_top20_uncertain"]
        for n, s in [("M2 with teacher (alpha 0.5)", m2), ("M2 without teacher (alpha 0)", nokd)]:
            e4.append(f"{n},{pm(s['val_rmse'])},{pm(s['val_mae'])},{pm(s['uncertainty'][UNC], '{:.2f}')}")
        open(os.path.join(base, "ablation_e4.csv"), "w").write("\n".join(e4) + "\n")

    # loss curves
    fig, axs = plt.subplots(1, len(runs), figsize=(3.3 * len(runs), 2.6), sharey=True, squeeze=False)
    for ax, rr, m in zip(axs[0], runs, ms):
        h = json.load(open(os.path.join(rr, "history.json")))
        ep = [x["epoch"] for x in h]
        ax.plot(ep, [x["train_loss"] for x in h], color=BLUE, lw=2, label="Training (true + teacher)")
        ax.plot(ep, [x["val_loss"] for x in h], color=ORANGE, lw=2, label="Validation")
        ax.axvline(m["best_epoch"], color=GREY, lw=1, ls="--")
        ax.set_title(f"M2 · seed {m['seed']}", fontsize=9, color=INK); ax.set_xlabel("Epoch", fontsize=8)
        ax.set_yscale("log"); style(ax)
    axs[0][0].set_ylabel("MSE loss (scaled)", fontsize=8); axs[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(base, "fig_m2_loss_curves.png"), dpi=200); plt.close(fig)

    # E4 figure
    items = [("M1\n(teacher)", m1), ("M2\nwith teacher", m2)] + ([("M2\nwithout teacher", nokd)] if nokd else [])
    x = np.arange(len(items)); cols = [GREY, BLUE, ORANGE][:len(items)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.6))
    a1.bar(x, [s["val_rmse"]["mean"] for _, s in items], yerr=[s["val_rmse"]["std"] for _, s in items],
           color=cols, capsize=3, width=0.6)
    a1.axhline(rm0, color=INK, lw=1, ls=":", label=f"M0 ({rm0:.3f})")
    a1.set_xticks(x); a1.set_xticklabels([n for n, _ in items], fontsize=8)
    a1.set_ylabel("Validation RMSE (L/min)", fontsize=8); a1.legend(fontsize=7, frameon=False); style(a1)
    a2.bar(x, [100 * s["uncertainty"][UNC]["mean"] for _, s in items],
           yerr=[100 * s["uncertainty"][UNC]["std"] for _, s in items], color=cols, capsize=3, width=0.6)
    a2.axhline(40, color=ORANGE, lw=1.5, ls="--", label="H1 target (40%)")
    a2.axhline(20, color=GREY, lw=1.5, ls=":", label="Random (20%)")
    a2.set_xticks(x); a2.set_xticklabels([n for n, _ in items], fontsize=8); a2.set_ylim(0, 100)
    a2.set_ylabel("Largest errors caught (%)", fontsize=8); a2.legend(fontsize=7, frameon=False); style(a2)
    fig.tight_layout(); fig.savefig(os.path.join(base, "fig_m2_ablation_kd.png"), dpi=200); plt.close(fig)

    print(open(os.path.join(base, "compare_m0_m1_m2.csv")).read())
    if nokd:
        print(open(os.path.join(base, "ablation_e4.csv")).read())
    print(json.dumps(m2["h2_check"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    main(p.parse_args())
