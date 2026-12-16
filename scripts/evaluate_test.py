"""Final evaluation on the TEST set (used once) and error analysis.

Needs trained weights:
  results/m1/seedXX/weights.pt, results/m2/seedXX/weights.pt   (from m1_results.zip, m2_results.zip)
  results/rerun/m0/seedXX/weights.pt                           (M0 re-trained with the same settings and seeds,
                                                                 because the Item 2 M0 weights were not saved)
tau is NOT re-chosen on the test set: it is the 80th percentile of M2's uncertainty on VALIDATION, per seed.

Writes results/test/:
  test_table.csv        M0, M1, M2, LABEEB on the test set (RMSE, MAE, share sent to M1, largest errors caught)
  error_analysis.csv    RMSE per experiment type (sine / WEC-Sim) and per flow range (<1, 1-4, >=4 L/min)
  summary.json          all numbers, per seed
  fig_error_analysis.png  (a) WEC-Sim example with LABEEB and its uncertainty, (b) RMSE per flow range

Usage: python scripts/evaluate_test.py --data data/raw --results results
       python scripts/evaluate_test.py --data data/raw --results results --weights rerun   (M1/M2 re-trained in notebook 07)
"""
import argparse, json, os, sys
import numpy as np
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(__file__))
from dataset import prepare
from models import LSTMRegressor, CONFIGS, mc_predict
from train import Windows, MC_SEED, uncertainty_quality

SEEDS = [42, 43, 44]
# The first group has no lower bound: windows with zero flow become slightly negative (about -1e-7)
# after scaling and unscaling, so "0 <= y" dropped 128 test windows (instructor feedback, item 9).
RANGES = [("< 1 L/min", float("-inf"), 1), ("1-4 L/min", 1, 4), (">= 4 L/min", 4, float("inf"))]


def load(path, name, device):
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}")
    m = LSTMRegressor(**CONFIGS[name]); m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(device).eval()


@torch.no_grad()
def predict(model, files, index, runs, device):
    torch.manual_seed(MC_SEED)
    mus, sds, ys = [], [], []
    for x, y in DataLoader(Windows(files, index), batch_size=1024):
        x = x.to(device)
        if runs == 1:
            mu, sd = model(x), torch.zeros(len(x), device=device)
        else:
            mu, sd = mc_predict(model, x, runs)
        mus.append(mu.cpu()); sds.append(sd.cpu()); ys.append(y)
    return torch.cat(mus).numpy(), torch.cat(sds).numpy(), torch.cat(ys).numpy()


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2))) if len(y) else float("nan")


def agg(v):
    v = np.array(v, float); return {"mean": float(v.mean()), "std": float(v.std(ddof=1))}


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(a.results, "test"); os.makedirs(out, exist_ok=True)
    files, index, sc = prepare(a.data)
    L = lambda v: v * sc.ys + sc.ym
    types = np.array([files["test"][k][0].split("/")[0] for k, _ in index["test"]])
    per_seed, example = [], None
    for s in SEEDS:
        m0 = load(os.path.join(a.results, "rerun", "m0", f"seed{s}", "weights.pt"), "m0", device)
        m1 = load(os.path.join(a.results, a.weights, "m1", f"seed{s}", "weights.pt"), "m1", device)
        m2 = load(os.path.join(a.results, a.weights, "m2", f"seed{s}", "weights.pt"), "m2", device)
        # tau from VALIDATION only
        _, sd2_val, _ = predict(m2, files["val"], index["val"], a.mc_runs, device)
        m0_val, _, yv = predict(m0, files["val"], index["val"], 1, device)
        tau = float(np.percentile(sd2_val, 80))
        # test predictions
        p0, _, y = predict(m0, files["test"], index["test"], 1, device)
        p1, u1, _ = predict(m1, files["test"], index["test"], a.mc_runs, device)
        p2, u2, _ = predict(m2, files["test"], index["test"], a.mc_runs, device)
        esc = u2 > tau
        pl = np.where(esc, p1, p2)
        p0, p1, p2, pl, y = map(L, (p0, p1, p2, pl, y))
        u1, u2 = u1 * sc.ys, u2 * sc.ys
        rng = np.random.RandomState(s)
        rand = np.zeros(len(y), bool); rand[rng.choice(len(y), int(esc.sum()), replace=False)] = True
        pr = np.where(rand, p1, p2)
        preds = {"M0": p0, "M1": p1, "M2": p2, "LABEEB": pl, "Random routing": pr}
        r = {"seed": s, "tau_scaled": tau, "m0_rerun_val_rmse": rmse(L(m0_val), L(yv)),
             "escalation": float(esc.mean()),
             "escalation_by_type": {t: float(esc[types == t].mean()) for t in np.unique(types)},
             "uncertainty_M1": uncertainty_quality(np.abs(p1 - y), u1),
             "uncertainty_M2": uncertainty_quality(np.abs(p2 - y), u2)}
        for n, p in preds.items():
            r[n] = {"rmse": rmse(p, y), "mae": float(np.mean(np.abs(p - y))),
                    **{f"rmse_{t}": rmse(p[types == t], y[types == t]) for t in np.unique(types)},
                    **{f"rmse_{lab}": rmse(p[(y >= lo) & (y < hi)], y[(y >= lo) & (y < hi)]) for lab, lo, hi in RANGES}}
        r["share_by_range"] = {lab: float(((y >= lo) & (y < hi)).mean()) for lab, lo, hi in RANGES}
        r["escalation_by_range"] = {lab: float(esc[(y >= lo) & (y < hi)].mean()) for lab, lo, hi in RANGES}
        per_seed.append(r)
        if s == SEEDS[0]:
            example = (y, p0, pl, p2, u2, esc, types)
        print(s, {n: round(r[n]["rmse"], 4) for n in preds}, "escalation", round(r["escalation"], 3),
              r["escalation_by_type"], "M0 rerun val", round(r["m0_rerun_val_rmse"], 4))

    names = ["M0", "M1", "M2", "LABEEB", "Random routing"]
    S = {n: {k: agg([r[n][k] for r in per_seed]) for k in per_seed[0][n]} for n in names}
    S["escalation"] = agg([r["escalation"] for r in per_seed])
    S["escalation_by_type"] = {t: agg([r["escalation_by_type"][t] for r in per_seed]) for t in per_seed[0]["escalation_by_type"]}
    S["escalation_by_range"] = {t: agg([r["escalation_by_range"][t] for r in per_seed]) for t in per_seed[0]["escalation_by_range"]}
    S["share_by_range"] = per_seed[0]["share_by_range"]
    S["caught_M1"] = agg([r["uncertainty_M1"]["top10_errors_in_top20_uncertain"] for r in per_seed])
    S["caught_M2"] = agg([r["uncertainty_M2"]["top10_errors_in_top20_uncertain"] for r in per_seed])
    S["m0_rerun_val_rmse"] = agg([r["m0_rerun_val_rmse"] for r in per_seed])
    S["test_windows"] = int(len(types)); S["windows_by_type"] = {t: int((types == t).sum()) for t in np.unique(types)}
    json.dump({"summary": S, "per_seed": per_seed}, open(os.path.join(out, "summary.json"), "w"), indent=2)

    pm = lambda d: f"{d['mean']:.3f} ± {d['std']:.3f}"
    rows = ["model,test_rmse,test_mae,share_sent_to_M1,largest_errors_caught"]
    for n in names:
        sh = {"M0": "0", "M1": "1", "M2": "0"}.get(n, f"{S['escalation']['mean']:.3f}")
        c = pm(S["caught_M1"]) if n == "M1" else pm(S["caught_M2"]) if n == "M2" else ""
        rows.append(f"{n},{pm(S[n]['rmse'])},{pm(S[n]['mae'])},{sh},{c}")
    open(os.path.join(out, "test_table.csv"), "w").write("\n".join(rows) + "\n")
    tcols = [f"rmse_{t}" for t in sorted(S["windows_by_type"])] + [f"rmse_{lab}" for lab, _, _ in RANGES]
    rows = ["model," + ",".join(tcols)]
    for n in names:
        rows.append(n + "," + ",".join(pm(S[n][c]) for c in tcols))
    rows.append("share_of_test_windows," + ",".join(
        [f"{S['windows_by_type'][t] / S['test_windows']:.3f}" for t in sorted(S["windows_by_type"])] +
        [f"{S['share_by_range'][lab]:.3f}" for lab, _, _ in RANGES]))
    rows.append("LABEEB_share_sent_to_M1," + ",".join(
        [f"{S['escalation_by_type'][t]['mean']:.3f}" for t in sorted(S["windows_by_type"])] +
        [f"{S['escalation_by_range'][lab]['mean']:.3f}" for lab, _, _ in RANGES]))
    open(os.path.join(out, "error_analysis.csv"), "w").write("\n".join(rows) + "\n")
    figure(out, example, S)
    print(open(os.path.join(out, "test_table.csv")).read()); print(open(os.path.join(out, "error_analysis.csv")).read())


def figure(out, example, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y, p0, pl, p2, u2, esc, types = example
    idx = np.where(types == "wec_sim")[0]
    seg = idx[2000:2000 + 240] if len(idx) > 2240 else idx[:240]   # 60 s of WEC-Sim data
    t = np.arange(len(seg)) * 0.25
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 2.9), gridspec_kw={"width_ratios": [1.7, 1]})
    a1.fill_between(t, p2[seg] - 2 * u2[seg], p2[seg] + 2 * u2[seg], color="#257de0", alpha=0.18, lw=0,
                    label="M2 ± 2 uncertainty")
    for k in np.where(esc[seg])[0]:
        a1.axvspan(t[k] - 0.125, t[k] + 0.125, color="#e07b25", alpha=0.15, lw=0)
    a1.plot(t, y[seg], color="#222222", lw=1.6, label="Actual")
    a1.plot(t, pl[seg], color="#2a9d5c", lw=1.4, label="LABEEB")
    a1.plot(t, p0[seg], color="#999999", lw=1.1, ls="--", label="M0")
    a1.plot([], [], color="#e07b25", alpha=0.3, lw=6, label="sent to M1")
    a1.set_xlabel("Time (s), WEC-Sim test file", fontsize=8.5); a1.set_ylabel("Permeate flow (L/min)", fontsize=8.5)
    a1.legend(fontsize=7, frameon=False, ncol=3, loc="upper left"); a1.set_title("(a) Example on unseen ocean-wave data", fontsize=9)
    labs = [lab for lab, _, _ in RANGES]; x = np.arange(len(labs)); w = 0.2
    for j, (n, c) in enumerate([("M0", "#999999"), ("M1", "#e07b25"), ("M2", "#257de0"), ("LABEEB", "#2a9d5c")]):
        a2.bar(x + (j - 1.5) * w, [S[n][f"rmse_{l}"]["mean"] for l in labs], w,
               yerr=[S[n][f"rmse_{l}"]["std"] for l in labs], color=c, capsize=2, label=n)
    a2.set_xticks(x); a2.set_xticklabels([f"{l}\n({100 * S['share_by_range'][l]:.0f}% of test)" for l in labs], fontsize=7.5)
    a2.set_ylabel("Test RMSE (L/min)", fontsize=8.5); a2.legend(fontsize=7, frameon=False)
    a2.set_title("(b) Error by flow range", fontsize=9)
    for ax in (a1, a2):
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); ax.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_error_analysis.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw")
    p.add_argument("--results", default="results")
    p.add_argument("--mc-runs", type=int, default=10)
    p.add_argument("--weights", default="", help="sub-folder of --results holding m1/ and m2/ weights "
                   "('' = results/m1, results/m2; 'rerun' = results/rerun/m1, results/rerun/m2)")
    main(p.parse_args())
