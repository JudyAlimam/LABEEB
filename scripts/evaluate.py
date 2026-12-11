"""Item 3, Step 3 - Evaluate M0, M1, M2 and LABEEB under the SAME measurement conditions (validation data).

1. Cost of each model, measured on ONE CPU in ONE session: parameters, size (MB), MACs (ptflops),
   latency (batch 1, 1 thread, 30 warm-up runs, median and IQR of 300 runs) and peak inference memory
   (weights + largest working memory, from the PyTorch profiler).
2. LABEEB (E5): M2 answers; if its uncertainty is above tau, M1 answers instead. tau = 70th, 80th, 90th
   percentile of M2's uncertainty on validation. Also:
   - LABEEB with a faster M2 (5 MC runs instead of 10),
   - the same escalation rate but choosing inputs at RANDOM (shows whether uncertainty is what helps).
3. Real end-to-end LABEEB latency: 1,000 validation windows one by one on the CPU, with the real if/else.

Accuracy uses the trained weights (results/m1|m2/seedXX/weights.pt), mean +/- std over seeds 42, 43, 44.
M0's accuracy comes from results/m0/summary.json (M0 weights were not saved; timing does not depend on weights).
The test set is NOT used.

Usage: python scripts/evaluate.py --data data/raw --results results
Writes results/final/: main_table.csv, labeeb.csv, profile.json, summary.json, fig_accuracy_vs_latency.png
"""
import argparse, io, json, os, platform, sys, time
import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(__file__))
from dataset import prepare, WINDOW
from models import LSTMRegressor, CONFIGS, count_params, mc_predict
from train import Windows, MC_SEED, uncertainty_quality

SEEDS = [42, 43, 44]


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if "model name" in line:
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def load(name, results, seed):
    m = LSTMRegressor(**CONFIGS[name])
    p = os.path.join(results, name, f"seed{seed}", "weights.pt")
    if os.path.exists(p):
        m.load_state_dict(torch.load(p, map_location="cpu"))
    elif name != "m0":
        raise SystemExit(f"missing {p}: upload m1_results.zip and m2_results.zip first")
    return m.eval()


def runner(model, runs):
    return (lambda x: model(x)) if runs == 1 else (lambda x: mc_predict(model, x, runs))


# ---------- 1. cost ----------
def macs_ptflops(model):
    from ptflops import get_model_complexity_info
    macs, _ = get_model_complexity_info(model, (WINDOW, 7), as_strings=False,
                                        print_per_layer_stat=False, verbose=False)
    return int(macs)


def latency(f, n=300, warm=30):
    x = torch.randn(1, WINDOW, 7); t = []
    with torch.no_grad():
        for _ in range(warm):
            f(x)
        for _ in range(n):
            t0 = time.perf_counter(); f(x); t.append((time.perf_counter() - t0) * 1000)
    q25, q50, q75 = np.percentile(t, [25, 50, 75])
    return {"median_ms": float(q50), "iqr_ms": float(q75 - q25), "q25_ms": float(q25), "q75_ms": float(q75),
            "mean_ms": float(np.mean(t))}


def peak_work_memory_kb(f):
    """Largest working memory (activations) during one prediction, from the PyTorch profiler."""
    x = torch.randn(1, WINDOW, 7)
    with torch.no_grad():
        f(x)
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as p:
            f(x)
    ev = sorted((e.time_range.start, e.cpu_memory_usage) for e in p.events()
                if e.cpu_memory_usage != 0 and (e.name == "[memory]" or len(e.cpu_children) == 0))
    cur = peak = 0
    for _, b in ev:
        cur += b; peak = max(peak, cur)
    return peak / 1024


def size_mb(model):
    buf = io.BytesIO(); torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1024 ** 2


def profile_models(results, mc, fast):
    torch.set_num_threads(1); torch.manual_seed(0)
    rows = {}
    for key, name, runs in [("M0", "m0", 1), ("M1", "m1", mc), ("M2", "m2", mc), (f"M2 ({fast} runs)", "m2", fast)]:
        m = load(name, results, SEEDS[0]); f = runner(m, runs)
        work = peak_work_memory_kb(f)
        rows[key] = {"params": count_params(m), "size_mb": size_mb(m), "runs": runs,
                     "macs_per_run": macs_ptflops(m), "macs": macs_ptflops(m) * runs,
                     "latency": latency(f), "work_memory_kb": work,
                     "peak_memory_mb": count_params(m) * 4 / 1024 ** 2 + work / 1024}
        print(key, {k: v for k, v in rows[key].items() if k != "latency"}, rows[key]["latency"])
    return rows


# ---------- 2. accuracy and LABEEB ----------
@torch.no_grad()
def mc_val(model, files, index, runs, device):
    model.to(device); torch.manual_seed(MC_SEED)
    mus, sds, ys = [], [], []
    for x, y in DataLoader(Windows(files, index), batch_size=1024):
        mu, sd = mc_predict(model, x.to(device), runs)
        mus.append(mu.cpu()); sds.append(sd.cpu()); ys.append(y)
    return torch.cat(mus).numpy(), torch.cat(sds).numpy(), torch.cat(ys).numpy()


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def labeeb_eval(results, data, mc, fast, taus, device):
    files, index, sc = prepare(data)
    vf, vi = files["val"], index["val"]
    to_l = lambda a: a * sc.ys + sc.ym
    per_seed = []
    for s in SEEDS:
        m1, m2 = load("m1", results, s), load("m2", results, s)
        mu1, sd1, y = mc_val(m1, vf, vi, mc, device)
        mu2, sd2, _ = mc_val(m2, vf, vi, mc, device)
        mu2f, sd2f, _ = mc_val(m2, vf, vi, fast, device)
        mu1, mu2, mu2f, y = map(to_l, (mu1, mu2, mu2f, y))
        r = {"seed": s, "M1": {"rmse": rmse(mu1, y), "mae": float(np.mean(np.abs(mu1 - y))),
                               "unc": uncertainty_quality(np.abs(mu1 - y), sd1)},
             "M2": {"rmse": rmse(mu2, y), "mae": float(np.mean(np.abs(mu2 - y))),
                    "unc": uncertainty_quality(np.abs(mu2 - y), sd2)}}
        rng = np.random.RandomState(s)
        for q in taus:
            for tag, m_, s_ in [("", mu2, sd2), (f" ({fast} runs)", mu2f, sd2f)]:
                if tag and q != 80:
                    continue
                tau = float(np.percentile(s_, q)); esc = s_ > tau
                pred = np.where(esc, mu1, m_)
                r[f"LABEEB{tag} tau{q}"] = {"rmse": rmse(pred, y), "mae": float(np.mean(np.abs(pred - y))),
                                            "escalation": float(esc.mean()), "tau_scaled": tau}
            rand = np.zeros(len(y), bool); rand[rng.choice(len(y), int(round((1 - q / 100) * len(y))), False)] = True
            pr = np.where(rand, mu1, mu2)
            r[f"Random routing {100 - q}%"] = {"rmse": rmse(pr, y), "mae": float(np.mean(np.abs(pr - y))),
                                               "escalation": float(rand.mean())}
        per_seed.append(r); print(s, {k: round(v["rmse"], 4) for k, v in r.items() if k != "seed"})
    return per_seed, files, index


def e2e_latency(results, files, index, mc, q, n=1000):
    """Real LABEEB on the CPU: one window at a time, M2 first, M1 only if M2 is unsure."""
    torch.set_num_threads(1)
    m1, m2 = load("m1", results, SEEDS[0]).cpu(), load("m2", results, SEEDS[0]).cpu()
    vf, vi = files["val"], index["val"]
    torch.manual_seed(MC_SEED)
    sd_all = mc_val(m2, vf, vi, mc, "cpu")[1]
    tau = float(np.percentile(sd_all, q))
    pick = np.random.RandomState(0).choice(len(vi), min(n, len(vi)), replace=False)
    xs = [torch.from_numpy(vf[k][1][t - WINDOW + 1:t + 1]).unsqueeze(0) for k, t in vi[pick]]
    t_all, esc = [], 0
    with torch.no_grad():
        for x in xs[:30]:
            mc_predict(m2, x, mc); mc_predict(m1, x, mc)
        for x in xs:
            t0 = time.perf_counter()
            mu, sd = mc_predict(m2, x, mc)
            if sd.item() > tau:
                mu, _ = mc_predict(m1, x, mc); esc += 1
            t_all.append((time.perf_counter() - t0) * 1000)
    q25, q50, q75 = np.percentile(t_all, [25, 50, 75])
    return {"tau_percentile": q, "windows": len(xs), "escalation": esc / len(xs), "mean_ms": float(np.mean(t_all)),
            "median_ms": float(q50), "iqr_ms": float(q75 - q25)}


def agg(v):
    return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(a.results, "final"); os.makedirs(out, exist_ok=True)
    m0 = json.load(open(os.path.join(a.results, "m0", "summary.json")))

    prof = profile_models(a.results, a.mc_runs, a.fast_runs)
    per_seed, files, index = labeeb_eval(a.results, a.data, a.mc_runs, a.fast_runs, a.taus, device)
    e2e = e2e_latency(a.results, files, index, a.mc_runs, 80)
    print("end-to-end LABEEB:", e2e)
    torch.set_num_threads(1)

    keys = [k for k in per_seed[0] if k != "seed"]
    acc = {k: {"rmse": agg([r[k]["rmse"] for r in per_seed]), "mae": agg([r[k]["mae"] for r in per_seed]),
               **({"escalation": agg([r[k]["escalation"] for r in per_seed])} if "escalation" in per_seed[0][k] else {}),
               **({"caught": agg([r[k]["unc"]["top10_errors_in_top20_uncertain"] for r in per_seed])}
                  if "unc" in per_seed[0][k] else {})} for k in keys}

    L1, L2, L2f = (prof[k]["latency"]["median_ms"] for k in ["M1", "M2", f"M2 ({a.fast_runs} runs)"])
    C1, C2, C2f = (prof[k]["macs"] for k in ["M1", "M2", f"M2 ({a.fast_runs} runs)"])
    for k in keys:   # expected cost of routing = M2 always + M1 for the escalated share
        if "escalation" in acc[k]:
            e = acc[k]["escalation"]["mean"]
            lf, cf = (L2f, C2f) if f"({a.fast_runs} runs)" in k else (L2, C2)
            acc[k]["latency_ms"] = lf + e * L1; acc[k]["macs"] = cf + e * C1

    # ---- main table (course format, RMSE replaces accuracy because this is regression) ----
    def row(name, rm, ma, p, lat, iqr, mem, macs, esc="", caught=""):
        return (f"{name},{rm},{ma},{p['params'] / 1e6:.4f},{p['size_mb']:.3f},{macs / 1e9:.4f},"
                f"{lat:.2f},{iqr},{mem},{esc},{caught}")
    pm = lambda d: f"{d['mean']:.3f} ± {d['std']:.3f}"
    head = ("model,val_rmse_L_per_min,val_mae_L_per_min,params_M,size_MB,MACs_G,latency_median_ms,latency_IQR_ms,"
            "peak_memory_MB,share_sent_to_M1,largest_errors_caught")
    P = prof
    lines = [head,
             row("M0 - Baseline", pm(m0["val_rmse"]), pm(m0["val_mae"]), P["M0"], P["M0"]["latency"]["median_ms"],
                 f"{P['M0']['latency']['iqr_ms']:.2f}", f"{P['M0']['peak_memory_mb']:.3f}", P["M0"]["macs"],
                 caught="n/a"),
             row("M1 - Improved (MC Dropout)", pm(acc["M1"]["rmse"]), pm(acc["M1"]["mae"]), P["M1"], L1,
                 f"{P['M1']['latency']['iqr_ms']:.2f}", f"{P['M1']['peak_memory_mb']:.3f}", C1,
                 caught=pm(acc["M1"]["caught"])),
             row("M2 - Efficient (distilled)", pm(acc["M2"]["rmse"]), pm(acc["M2"]["mae"]), P["M2"], L2,
                 f"{P['M2']['latency']['iqr_ms']:.2f}", f"{P['M2']['peak_memory_mb']:.3f}", C2,
                 caught=pm(acc["M2"]["caught"]))]
    lab = acc["LABEEB tau80"]
    lines.append(f"LABEEB (M2 + M1 when unsure; tau 80th pct),{pm(lab['rmse'])},{pm(lab['mae'])},"
                 f"{(P['M1']['params'] + P['M2']['params']) / 1e6:.4f},{P['M1']['size_mb'] + P['M2']['size_mb']:.3f},"
                 f"{lab['macs'] / 1e9:.4f},{e2e['median_ms']:.2f} (mean {e2e['mean_ms']:.2f}),{e2e['iqr_ms']:.2f},"
                 f"{max(P['M1']['peak_memory_mb'], P['M2']['peak_memory_mb']) + P['M2']['params'] * 4 / 1024 ** 2:.3f},"
                 f"{lab['escalation']['mean']:.2f},")
    open(os.path.join(out, "main_table.csv"), "w").write("\n".join(lines) + "\n")

    lt = ["setting,val_rmse,val_mae,share_sent_to_M1,expected_latency_ms,MACs_M"]
    for k in keys:
        v = acc[k]
        lt.append(f"{k},{pm(v['rmse'])},{pm(v['mae'])},{v['escalation']['mean']:.2f}," if "escalation" in v
                  else f"{k},{pm(v['rmse'])},{pm(v['mae'])},{1.0 if k == 'M1' else 0.0},")
        lt[-1] += (f"{v['latency_ms']:.2f},{v['macs'] / 1e6:.2f}" if "latency_ms" in v
                   else f"{(L1 if k == 'M1' else L2):.2f},{(C1 if k == 'M1' else C2) / 1e6:.2f}")
    open(os.path.join(out, "labeeb.csv"), "w").write("\n".join(lt) + "\n")

    r1 = acc["M1"]["rmse"]["mean"]
    h2 = {"labeeb_rmse_change_vs_always_M1_pct": round(100 * (lab["rmse"]["mean"] / r1 - 1), 1),
          "within_5pct_of_M1": lab["rmse"]["mean"] <= 1.05 * r1,
          "share_sent_to_M1": round(lab["escalation"]["mean"], 3),
          "measured_time_saving_vs_always_M1_pct": round(100 * (1 - e2e["mean_ms"] / L1), 1),
          "at_least_30pct_time_saving": e2e["mean_ms"] <= 0.7 * L1,
          "measured_mean_ms_vs_M0_ms": [round(e2e["mean_ms"], 2), round(P["M0"]["latency"]["median_ms"], 2)]}
    summary = {"cpu": cpu_name(), "torch": torch.__version__, "threads": 1, "device_for_accuracy": device,
               "profile": prof, "accuracy": acc, "labeeb_end_to_end": e2e, "h2_labeeb_check": h2,
               "m0_from": "results/m0/summary.json", "per_seed": per_seed}
    json.dump(prof, open(os.path.join(out, "profile.json"), "w"), indent=2)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2, default=float)

    plot(out, m0, P, acc, e2e, a.fast_runs, L1, L2)
    print(open(os.path.join(out, "main_table.csv")).read()); print(open(os.path.join(out, "labeeb.csv")).read())
    print(json.dumps(h2, indent=2))


def plot(out, m0, P, acc, e2e, fast, L1, L2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_m1 import style, BLUE, ORANGE, GREY, INK
    GREEN = "#2a9d5c"
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    pts = [("M0", P["M0"]["latency"]["median_ms"], m0["val_rmse"], GREY, "s"),
           ("M1", L1, acc["M1"]["rmse"], ORANGE, "s"),
           ("M2", L2, acc["M2"]["rmse"], BLUE, "s")]
    offs = {"LABEEB tau90": (0, 12), "LABEEB tau80": (10, 12), "LABEEB tau70": (0, 12),
            f"LABEEB ({fast} runs) tau80": (-8, -20)}
    labels = {"LABEEB tau90": "τ90", "LABEEB tau80": "τ80", "LABEEB tau70": "τ70",
              f"LABEEB ({fast} runs) tau80": f"τ80, M2×{fast}"}
    for name, x, r, c, mk in pts:
        ax.errorbar(x, r["mean"], yerr=r["std"], color=c, marker=mk, ms=7, capsize=3, lw=0, elinewidth=1)
        ax.annotate(name, (x, r["mean"]), textcoords="offset points", xytext=(7, 4), fontsize=7, color=INK)
    for k in labels:
        if k in acc:
            x, r = acc[k]["latency_ms"], acc[k]["rmse"]
            ax.errorbar(x, r["mean"], yerr=r["std"], color=GREEN, marker="o", ms=6, capsize=3, lw=0, elinewidth=1)
            ax.annotate(labels[k], (x, r["mean"]), textcoords="offset points", xytext=offs[k], fontsize=7,
                        color=GREEN, ha="center")
    ax.plot([], [], "o", color=GREEN, label="LABEEB (expected cost)")
    ax.plot([], [], "*", color=GREEN, ms=10, label="LABEEB τ80 (measured)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.plot(e2e["mean_ms"], acc["LABEEB tau80"]["rmse"]["mean"], "*", color=GREEN, ms=12)
    ax.set_xlabel("CPU latency per prediction (ms, batch 1)", fontsize=8)
    ax.set_ylabel("Validation RMSE (L/min, lower is better)", fontsize=8)
    ax.set_title("Accuracy vs latency", fontsize=9, color=INK); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_accuracy_vs_latency.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw")
    p.add_argument("--results", default="results")
    p.add_argument("--mc-runs", type=int, default=10)
    p.add_argument("--fast-runs", type=int, default=5)
    p.add_argument("--taus", type=int, nargs="+", default=[70, 80, 90])
    main(p.parse_args())
