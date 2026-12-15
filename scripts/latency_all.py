"""IMACS revision, item 10 - One latency measure for every model, in ONE session on ONE CPU.

Uses the models trained on CV fold 0, seed 42 (cv_train.py --save-weights). Every method gets the
same treatment: batch size 1, one CPU thread, 30 warm-up windows, then N real test windows processed
one by one, end to end (for the cascades this includes the routing decision and, when needed, the
second model). We report mean, median, 95th percentile and IQR in milliseconds.
tau for the cascades = 80th percentile of the routing score on the validation fold.

Usage: python scripts/latency_all.py --data data/raw --results results/cv --out results/cv_summary
"""
import argparse, json, os, platform, sys, tempfile, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from dataset import prepare, WINDOW, FEATURES
from models import LSTMRegressor, CONFIGS, mc_predict

PRESSURE = FEATURES.index("Feed Pressure (psi)")


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if "model name" in line:
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def stats(t):
    t = np.asarray(t)
    return {"mean": float(t.mean()), "median": float(np.median(t)), "p95": float(np.percentile(t, 95)),
            "iqr": float(np.percentile(t, 75) - np.percentile(t, 25)), "n": int(len(t))}


def main(a):
    torch.set_num_threads(1); torch.manual_seed(0)
    cv = json.load(open(a.folds_file))
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(cv["splits"][a.fold], fh); sp = fh.name
    files, index, sc = prepare(a.data, sp)
    wdir = os.path.join(a.results, f"fold{a.fold}", f"seed{a.seed}")
    M = {}
    for n in ["m0", "m1", "m2"]:
        M[n] = LSTMRegressor(**CONFIGS[n]); M[n].load_state_dict(torch.load(os.path.join(wdir, f"{n}.pt"), map_location="cpu"))
        M[n].eval()
    w = np.load(os.path.join(wdir, "linear_w.npy"))
    import lightgbm as lgb
    gbm = lgb.Booster(model_file=os.path.join(wdir, "lightgbm.txt"))
    pred = np.load(os.path.join(wdir, "preds.npz"))
    tau_unc = float(np.percentile(pred["val_m2_sd"], 80)) / sc.ys            # in scaled units
    tau_p_low = float(np.percentile(-pred["val_pressure"], 80))               # escalate the lowest 20% pressure
    p_mean, p_std = sc.xm[PRESSURE], sc.xs[PRESSURE]

    rng = np.random.default_rng(0)
    idx = index["test"][rng.choice(len(index["test"]), a.n + 30, replace=False)]
    X = [torch.from_numpy(files["test"][k][1][t - WINDOW + 1:t + 1]).unsqueeze(0) for k, t in idx]

    def m2_mc(x):
        return mc_predict(M["m2"], x, a.mc_runs)

    methods = {
        "M0": lambda x: M["m0"](x),
        "M1 (MC 10)": lambda x: mc_predict(M["m1"], x, a.mc_runs),
        "M2 (MC 10)": m2_mc,
        "M2 dropout off": lambda x: M["m2"](x),
        "Linear (10 s window)": lambda x: float(np.r_[x.numpy().reshape(-1), 1.0] @ w),
        "LightGBM (10 s window)": lambda x: gbm.predict(x.numpy().reshape(1, -1)),
    }

    def labeeb(x):                       # M2 (MC) -> M1 (MC) if M2 is unsure
        mu, sd = m2_mc(x)
        return mc_predict(M["m1"], x, a.mc_runs)[0] if float(sd) > tau_unc else mu

    def cheap_unc(x):                    # M2 off -> M0, routed by M2's MC uncertainty
        _, sd = m2_mc(x)
        return M["m0"](x) if float(sd) > tau_unc else M["m2"](x)

    def cheap_pressure(x):               # M2 off -> M0, routed by low feed pressure (no extra passes)
        p = float(x[0, -1, PRESSURE]) * p_std + p_mean
        return M["m0"](x) if -p > tau_p_low else M["m2"](x)

    methods.update({"LABEEB (M2 MC -> M1, uncertainty)": labeeb,
                    "Cheap cascade (M2 off -> M0, uncertainty)": cheap_unc,
                    "Cheap cascade (M2 off -> M0, feed pressure)": cheap_pressure})
    out = {"cpu": cpu_name(), "torch": torch.__version__, "threads": 1, "batch": 1, "warmup": 30,
           "windows": a.n, "fold": a.fold, "seed": a.seed, "methods": {}}
    with torch.no_grad():
        for name, f in methods.items():
            torch.manual_seed(1234)
            for x in X[:30]:
                f(x)
            t = []
            for x in X[30:]:
                t0 = time.perf_counter(); f(x); t.append((time.perf_counter() - t0) * 1000)
            out["methods"][name] = stats(t)
            print(f"{name:45s} mean {np.mean(t):.3f}  median {np.median(t):.3f}  p95 {np.percentile(t, 95):.3f} ms")
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "latency_all.json"), "w"), indent=2)
    print("CPU:", out["cpu"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw")
    p.add_argument("--folds-file", default="splits/cv_folds.json")
    p.add_argument("--results", default="results/cv")
    p.add_argument("--out", default="results/cv_summary")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--mc-runs", type=int, default=10)
    main(p.parse_args())
