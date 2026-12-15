"""IMACS revision - All results of the 5-fold grouped cross-validation, from results/cv/*/preds.npz.

Items covered
  (4)  M2 with dropout off reported next to every model
  (5)  Spearman correlation between uncertainty and absolute error, per fold, seed and file type
  (7)  escalation rate on the TEST fold when tau is set as a percentile of the VALIDATION fold
  (9)  flow groups that include zero flow: < 1, 1-4, >= 4 L/min (the first group has no lower bound)
  (11) error per test file, and results on non-overlapping windows (one window every 40 readings)
  (12) share of the largest errors caught, separately for each file type
  (15) cheaper cascade (M2 dropout off -> M0) and three routing rules: uncertainty, feed pressure, random
  (16) linear regression on the full window and LightGBM
  (17) LABEEB vs random routing: 1000 random draws at the same rate, and a paired Wilcoxon test by file
Every test file is in exactly one test fold, so "all test folds" covers the whole dataset once per seed.
Results are reported as mean +/- std over the 3 seeds (and over the 15 fold x seed runs where stated).

Usage: python scripts/cv_analyze.py --results results/cv --out results/cv_summary
"""
import argparse, glob, json, os, re
import numpy as np
import pandas as pd
from scipy import stats

MODELS = ["m0", "m1", "m1_off", "m2", "m2_off", "linear", "lightgbm"]
NAMES = {"m0": "M0", "m1": "M1 (MC, 10)", "m1_off": "M1 dropout off", "m2": "M2 (MC, 10)",
         "m2_off": "M2 dropout off", "linear": "Linear (10 s window)", "lightgbm": "LightGBM (10 s window)"}
CASCADES = {  # name: (base model, helper model, MC uncertainty used as the score)
    "LABEEB (M2 MC -> M1)": ("m2", "m1", "m2_sd"),
    "Cheap (M2 off -> M0)": ("m2_off", "m0", "m2_sd"),
}
RANGES = [("< 1 L/min", -np.inf, 1), ("1-4 L/min", 1, 4), (">= 4 L/min", 4, np.inf)]
QS = [70, 80, 90]            # validation percentiles for tau
RATES = [0.10, 0.20, 0.30]   # matched test rates
N_RANDOM = 1000


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2))) if len(y) else float("nan")


def rank(a):
    r = np.empty(len(a)); r[np.argsort(a, kind="stable")] = np.arange(len(a)); return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1]) if len(a) > 2 else float("nan")


def caught(err, unc, top_err=0.10, top_unc=0.20):
    n = len(err)
    if n < 20:
        return float("nan")
    big = np.argsort(-err)[:int(round(top_err * n))]
    unsure = np.zeros(n, bool); unsure[np.argsort(-unc)[:int(round(top_unc * n))]] = True
    return float(unsure[big].mean())


def flat(df):
    """Flatten MultiIndex columns ('rmse', 'mean') -> 'rmse_mean' so the table can be saved as JSON."""
    df = df.copy()
    df.columns = ["_".join(str(x) for x in c if x != "") if isinstance(c, tuple) else c for c in df.columns]
    return df.to_dict(orient="records")


def ftype(f):
    return f.split("/")[0]


def ms(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return {"mean": float(v.mean()) if len(v) else float("nan"),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


def load(results):
    runs = []
    for p in sorted(glob.glob(os.path.join(results, "fold*", "seed*", "preds.npz"))):
        fold, seed = map(int, re.findall(r"fold(\d+)/seed(\d+)", p)[0])
        d = dict(np.load(p, allow_pickle=False))
        runs.append({"fold": fold, "seed": seed, **d})
    if not runs:
        raise SystemExit(f"no preds.npz under {results}")
    return runs


def pressure_score(r, part, direction):
    return -r[f"{part}_pressure"] if direction == "low" else r[f"{part}_pressure"]


def route(base, helper, escalate):
    return np.where(escalate, helper, base)


def main(a):
    os.makedirs(a.out, exist_ok=True)
    runs = load(a.results)
    seeds = sorted({r["seed"] for r in runs}); folds = sorted({r["fold"] for r in runs})
    rng = np.random.default_rng(0)
    S = {"seeds": seeds, "folds": folds, "n_runs": len(runs)}

    # ---------------------------------------------------------------- models, all test folds pooled per seed
    pooled = {s: {} for s in seeds}
    for s in seeds:
        rs = [r for r in runs if r["seed"] == s]
        for key in ["test_y", "test_file", "test_t", "test_pressure", "test_m1_sd", "test_m2_sd"] + \
                   [f"test_{m}" for m in MODELS]:
            pooled[s][key] = np.concatenate([r[key] for r in rs])
    n_test = len(pooled[seeds[0]]["test_y"])
    S["test_windows_all_folds"] = int(n_test)
    S["files_tested"] = int(len(np.unique(pooled[seeds[0]]["test_file"])))
    rows = []
    for m in MODELS:
        e = lambda s, mask=None: (pooled[s][f"test_{m}"] - pooled[s]["test_y"])[mask if mask is not None else slice(None)]
        nonov = lambda s: (pooled[s]["test_t"] % 40) == 39          # one window every 40 readings
        row = {"model": NAMES[m],
               "rmse": ms([np.sqrt(np.mean(e(s) ** 2)) for s in seeds]),
               "mae": ms([np.mean(np.abs(e(s))) for s in seeds]),
               "rmse_fold_runs": ms([rmse(r[f"test_{m}"], r["test_y"]) for r in runs]),
               "rmse_nonoverlap": ms([np.sqrt(np.mean(e(s, nonov(s)) ** 2)) for s in seeds])}
        for t in ["steady_state", "ramp", "sine", "wec_sim"]:
            row[f"rmse_{t}"] = ms([np.sqrt(np.mean(e(s, np.char.startswith(pooled[s]["test_file"], t)) ** 2))
                                   for s in seeds])
        for lab, lo, hi in RANGES:
            row[f"rmse_{lab}"] = ms([np.sqrt(np.mean(e(s, (pooled[s]["test_y"] >= lo) & (pooled[s]["test_y"] < hi)) ** 2))
                                     for s in seeds])
        rows.append(row)
    S["models"] = rows
    y0 = pooled[seeds[0]]["test_y"]
    S["flow_groups"] = {lab: int(((y0 >= lo) & (y0 < hi)).sum()) for lab, lo, hi in RANGES}
    S["flow_groups_sum_equals_total"] = sum(S["flow_groups"].values()) == n_test
    S["nonoverlap_windows"] = int(((pooled[seeds[0]]["test_t"] % 40) == 39).sum())

    # ---------------------------------------------------------------- per test file (mean over seeds)
    files = np.unique(pooled[seeds[0]]["test_file"])
    pf = []
    for f in files:
        row = {"file": f, "type": ftype(f), "windows": int((pooled[seeds[0]]["test_file"] == f).sum())}
        for m in MODELS:
            row[NAMES[m]] = float(np.mean([rmse(pooled[s][f"test_{m}"][pooled[s]["test_file"] == f],
                                                pooled[s]["test_y"][pooled[s]["test_file"] == f]) for s in seeds]))
        pf.append(row)
    pd.DataFrame(pf).round(4).to_csv(os.path.join(a.out, "per_file_rmse.csv"), index=False)

    # ---------------------------------------------------------------- uncertainty quality (items 5, 12)
    unc = []
    for r in runs:
        for part in ["val", "test"]:
            for mod in ["m1", "m2"]:
                err = np.abs(r[f"{part}_{mod}"] - r[f"{part}_y"]); u = r[f"{part}_{mod}_sd"]
                types = np.array([ftype(f) for f in r[f"{part}_file"]])
                row = {"fold": r["fold"], "seed": r["seed"], "part": part, "model": mod.upper(), "type": "all",
                       "spearman": spearman(u, err), "caught": caught(err, u)}
                unc.append(row)
                for t in np.unique(types):
                    k = types == t
                    unc.append({**row, "type": t, "spearman": spearman(u[k], err[k]), "caught": caught(err[k], u[k])})
    U = pd.DataFrame(unc); U.to_csv(os.path.join(a.out, "uncertainty_per_run.csv"), index=False)
    S["uncertainty"] = (U.groupby(["part", "model", "type"])[["spearman", "caught"]]
                        .agg(["mean", "std", "min", "max", "count"]).round(3).reset_index().pipe(flat))
    S["uncertainty_negative_spearman_runs"] = (U[(U.part == "test") & (U.type == "all")]
                                               .groupby("model")["spearman"].apply(lambda v: int((v < 0).sum())).to_dict())

    # ---------------------------------------------------------------- routing (items 7, 15, 17)
    route_rows, paired_rows, random_rows = [], [], []
    for cname, (base, helper, ukey) in CASCADES.items():
        for r in runs:
            # pressure direction chosen on the validation fold (escalate low or high pressure first)
            dirs = {}
            for d in ["low", "high"]:
                sc = pressure_score(r, "val", d); thr = np.percentile(sc, 80)
                dirs[d] = rmse(route(r[f"val_{base}"], r[f"val_{helper}"], sc > thr), r["val_y"])
            pdir = min(dirs, key=dirs.get)
            scores = {"uncertainty": (r[f"val_{ukey}"], r[f"test_{ukey}"]),
                      "feed pressure": (pressure_score(r, "val", pdir), pressure_score(r, "test", pdir))}
            yt, bt, ht = r["test_y"], r[f"test_{base}"], r[f"test_{helper}"]
            ft = r["test_file"]
            # (a) deployed: tau = validation percentile -> realised test rate
            for q in QS:
                for rule, (sv, st) in scores.items():
                    tau = np.percentile(sv, q); esc = st > tau
                    route_rows.append({"cascade": cname, "mode": f"tau = val P{q}", "rule": rule, "fold": r["fold"],
                                       "seed": r["seed"], "rate_target": 1 - q / 100, "rate_test": float(esc.mean()),
                                       "rmse": rmse(route(bt, ht, esc), yt), "pressure_dir": pdir if rule == "feed pressure" else ""})
            # (b) matched: exactly the same share of test windows for every rule
            for rate in RATES:
                k = int(round(rate * len(yt)))
                esc_by = {}
                for rule, (_, st) in scores.items():
                    e = np.zeros(len(yt), bool); e[np.argsort(-st)[:k]] = True; esc_by[rule] = e
                # fast random draws: RMSE from sums of squared errors (base everywhere, helper on drawn windows)
                fid = np.unique(ft, return_inverse=True)[1]; fnames = np.unique(ft)
                se_b, se_d = (bt - yt) ** 2, (ht - yt) ** 2 - (bt - yt) ** 2
                tot_b, n_f = se_b.sum(), np.bincount(fid)
                base_f = np.bincount(fid, weights=se_b)
                rand_rmse, rand_file = np.empty(N_RANDOM), np.empty((N_RANDOM, len(fnames)))
                for i in range(N_RANDOM):
                    idx = rng.choice(len(yt), k, replace=False)
                    rand_rmse[i] = np.sqrt((tot_b + se_d[idx].sum()) / len(yt))
                    rand_file[i] = np.sqrt((base_f + np.bincount(fid[idx], weights=se_d[idx], minlength=len(fnames))) / n_f)
                rand_file = {f: rand_file[:, j] for j, f in enumerate(fnames)}
                rand_rmse = np.array(rand_rmse)
                for rule, e in esc_by.items():
                    p = route(bt, ht, e); v = rmse(p, yt)
                    route_rows.append({"cascade": cname, "mode": f"matched {int(rate * 100)}%", "rule": rule,
                                       "fold": r["fold"], "seed": r["seed"], "rate_target": rate, "rate_test": rate,
                                       "rmse": v, "pressure_dir": pdir if rule == "feed pressure" else "",
                                       "random_percentile": float((rand_rmse < v).mean() * 100)})
                    for f in rand_file:
                        m = ft == f
                        paired_rows.append({"cascade": cname, "rate": rate, "rule": rule, "file": f, "type": ftype(f),
                                            "seed": r["seed"], "rmse_rule": rmse(p[m], yt[m]),
                                            "rmse_random_mean": float(np.mean(rand_file[f]))})
                route_rows.append({"cascade": cname, "mode": f"matched {int(rate * 100)}%", "rule": "random (mean of 1000)",
                                   "fold": r["fold"], "seed": r["seed"], "rate_target": rate, "rate_test": rate,
                                   "rmse": float(rand_rmse.mean())})
                random_rows.append({"cascade": cname, "rate": rate, "fold": r["fold"], "seed": r["seed"],
                                    "mean": float(rand_rmse.mean()), "p2_5": float(np.percentile(rand_rmse, 2.5)),
                                    "p97_5": float(np.percentile(rand_rmse, 97.5))})
    R = pd.DataFrame(route_rows); R.to_csv(os.path.join(a.out, "routing_per_run.csv"), index=False)
    pd.DataFrame(random_rows).to_csv(os.path.join(a.out, "random_draws_per_run.csv"), index=False)
    S["routing"] = (R.groupby(["cascade", "mode", "rule"])[["rate_test", "rmse"]]
                    .agg(["mean", "std"]).round(4).reset_index().pipe(flat))
    S["escalation_rate_test_vs_target"] = (R[(R["mode"].str.startswith("tau")) & (R.rule == "uncertainty")]
                                           .groupby(["cascade", "mode"])["rate_test"].agg(["mean", "std", "min", "max"])
                                           .round(3).reset_index().to_dict(orient="records"))
    # paired Wilcoxon test by file (each file's RMSE averaged over the 3 seeds first)
    P = pd.DataFrame(paired_rows)
    tests = []
    for (cname, rate, rule), g in P.groupby(["cascade", "rate", "rule"]):
        per_file = g.groupby("file")[["rmse_rule", "rmse_random_mean"]].mean()
        d = per_file["rmse_random_mean"] - per_file["rmse_rule"]          # > 0: the rule beats random
        try:
            w = stats.wilcoxon(per_file["rmse_rule"], per_file["rmse_random_mean"])
            pval = float(w.pvalue)
        except ValueError:
            pval = float("nan")
        tests.append({"cascade": cname, "rate": rate, "rule": rule, "files": int(len(d)),
                      "files_rule_better": int((d > 0).sum()), "median_gain": float(np.median(d)),
                      "mean_gain": float(np.mean(d)), "wilcoxon_p": pval})
    T = pd.DataFrame(tests); T.round(5).to_csv(os.path.join(a.out, "paired_test_by_file.csv"), index=False)
    S["paired_test_by_file"] = T.round(5).to_dict(orient="records")

    # ---------------------------------------------------------------- tables
    pd.DataFrame([{"model": r["model"], **{f"{k} mean": r[k]["mean"] for k in r if k != "model"},
                   **{f"{k} std": r[k]["std"] for k in r if k != "model"}} for r in rows]).round(4) \
        .to_csv(os.path.join(a.out, "models_test.csv"), index=False)
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=2, default=float)
    print(pd.DataFrame([{"model": r["model"], "RMSE": f"{r['rmse']['mean']:.3f} ± {r['rmse']['std']:.3f}",
                         "non-overlap": f"{r['rmse_nonoverlap']['mean']:.3f}",
                         "WEC": f"{r['rmse_wec_sim']['mean']:.3f}", "<1": f"{r['rmse_< 1 L/min']['mean']:.3f}"}
                        for r in rows]).to_string(index=False))
    print("flow groups", S["flow_groups"], "sum ok:", S["flow_groups_sum_equals_total"])
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/cv")
    p.add_argument("--out", default="results/cv_summary")
    main(p.parse_args())
