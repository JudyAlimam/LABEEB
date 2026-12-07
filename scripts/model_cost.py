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


if __name__ == "__main__":
    m0 = model()
    for name, b in m0["blocks"].items():
        print(f"{name:28s} params={b['params']:>7,}  MACs={b['macs']:>10,}")
    print(f"{'TOTAL':28s} params={m0['total']['params']:>7,}  MACs={m0['total']['macs']:>10,}  size={m0['total']['size_kb_fp32']} KB")
    os.makedirs("results/model_cost", exist_ok=True)
    json.dump({"M0": m0}, open("results/model_cost/m0_cost.json", "w"), indent=2)
