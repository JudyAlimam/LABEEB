"""Milestone 2 fix - Profile M0, M1, M2 with a tool and measure CPU latency on the SAME machine.

- MACs and parameters are counted with ptflops (a profiling tool) and compared with our formula.
- Latency: one input (batch 1), CPU, 1 thread, median of 300 runs, after 30 warm-up runs.
  M1 and M2 use MC Dropout with 10 runs done as ONE batch (see models.mc_predict).
- The CPU model is recorded, because Colab CPUs can change between sessions.
Timing does not depend on the learned weights, so untrained models are used here.

Usage: python scripts/profile_models.py
"""
import json, os, platform, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from models import LSTMRegressor, CONFIGS, count_params, mc_predict
from dataset import WINDOW

RUNS = {"m0": 1, "m1": 10, "m2": 10}


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if "model name" in line:
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def tool_macs(model):
    from ptflops import get_model_complexity_info
    macs, params = get_model_complexity_info(model, (WINDOW, 7), as_strings=False,
                                             print_per_layer_stat=False, verbose=False)
    return int(macs), int(params)


def latency_ms(model, runs, n=300):
    torch.set_num_threads(1); model.eval()
    x = torch.randn(1, WINDOW, 7)
    f = (lambda: model(x)) if runs == 1 else (lambda: mc_predict(model, x, runs))
    with torch.no_grad():
        for _ in range(30):
            f()
        t = []
        for _ in range(n):
            t0 = time.perf_counter(); f(); t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def main():
    torch.manual_seed(0)
    formula = json.load(open("results/model_cost/model_costs.json"))
    out = {"cpu": cpu_name(), "torch": torch.__version__, "threads": 1, "models": {}}
    for name, cfg in CONFIGS.items():
        m = LSTMRegressor(**cfg)
        macs, params = tool_macs(m)
        out["models"][name] = {
            "params": count_params(m), "params_ptflops": params,
            "macs_per_run_ptflops": macs, "runs": RUNS[name],
            "macs_per_prediction_ptflops": macs * RUNS[name],
            "macs_per_run_formula": formula[name.upper()]["total"]["macs"],
            "cpu_latency_ms": latency_ms(m, RUNS[name]),
        }
        print(name, out["models"][name])
    m0, m1, m2 = (out["models"][k]["cpu_latency_ms"] for k in ["m0", "m1", "m2"])
    out["labeeb_expected_latency_ms_20pct"] = m2 + 0.2 * m1
    print("CPU:", out["cpu"]); print("LABEEB expected latency at 20% escalation:", round(m2 + 0.2 * m1, 3), "ms")
    os.makedirs("results/model_cost", exist_ok=True)
    json.dump(out, open("results/model_cost/profile.json", "w"), indent=2)


if __name__ == "__main__":
    main()
