"""Milestone 2, Step 1 - Count parameters and MACs of the LSTM models (by formula).

LSTM layer (PyTorch style, two bias vectors):
  params = 4 * (H*I + H*H + 2*H)
  MACs per time step = 4 * H * (I + H)        (matrix multiplies only)
Linear layer: params = in*out + out, MACs = in*out

Usage: python scripts/model_cost.py
"""
import json, os

WINDOW, N_FEATURES = 40, 7          # 10 s of history (40 x 0.25 s), 7 sensor inputs


def lstm(i, h):
    return {"params": 4 * (h * i + h * h + 2 * h), "macs": 4 * h * (i + h) * WINDOW}


def linear(i, o):
    return {"params": i * o + o, "macs": i * o}


def model(hidden=(128, 32), dense=16):
    """M0 layer sizes follow Zhu & Laptev (2017): LSTM 128 -> 32, small dense head."""
    blocks, i = {}, N_FEATURES
    for k, h in enumerate(hidden):
        blocks[f"LSTM layer {k+1} ({i}->{h})"] = lstm(i, h); i = h
    blocks[f"Dense {i}->{dense} + ReLU"] = linear(i, dense)
    blocks[f"Output {dense}->1"] = linear(dense, 1)
    total = {"params": sum(b["params"] for b in blocks.values()),
             "macs": sum(b["macs"] for b in blocks.values())}
    total["size_kb_fp32"] = round(total["params"] * 4 / 1024, 1)
    return {"blocks": blocks, "total": total}


MC_PASSES = 10   # MC Dropout: number of runs per prediction (M1 and M2)


if __name__ == "__main__":
    models = {
        "M0": model(hidden=(128, 32), dense=16),          # baseline, 1 run
        "M1": model(hidden=(128, 32), dense=16),          # same as M0 + dropout, 10 runs
        "M2": model(hidden=(32,), dense=16),              # small student, 10 runs
    }
    runs = {"M0": 1, "M1": MC_PASSES, "M2": MC_PASSES}
    out = {}
    for name, m in models.items():
        m["total"]["runs_per_prediction"] = runs[name]
        m["total"]["macs_per_prediction"] = m["total"]["macs"] * runs[name]
        out[name] = m
        print(f"== {name} ==")
        for b, v in m["blocks"].items():
            print(f"  {b:28s} params={v['params']:>7,}  MACs={v['macs']:>10,}")
        t = m["total"]
        print(f"  TOTAL params={t['params']:,}  size={t['size_kb_fp32']} KB  "
              f"MACs/run={t['macs']:,}  runs={runs[name]}  MACs/prediction={t['macs_per_prediction']:,}")
    p1, p2 = out["M1"]["total"]["params"], out["M2"]["total"]["params"]
    print(f"M2 has {p1 / p2:.1f}x fewer parameters than M1")
    os.makedirs("results/model_cost", exist_ok=True)
    json.dump(out, open("results/model_cost/model_costs.json", "w"), indent=2)
