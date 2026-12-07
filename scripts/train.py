"""Milestone 2, Step 2 - Train and evaluate an LSTM model (M0 for now).

What it does, in order:
 1. Load data, scale with training stats only, build 10 s windows.
 2. Overfit-one-batch test: train a fresh model on 64 windows only; the loss must go near 0.
 3. Train on the training files; check validation RMSE after every epoch; keep the best epoch
    (early stopping, patience 5).
 4. Save loss curves, validation RMSE/MAE (in L/min), parameters, model size, training time,
    and CPU latency for one prediction.
 The TEST set is NOT used here (only with --eval-test, for the final results).

Usage: python scripts/train.py --model m0 --seed 42 --data data/raw
"""
import argparse, io, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
sys.path.insert(0, os.path.dirname(__file__))
from dataset import prepare, WINDOW
from models import LSTMRegressor, count_params

CONFIGS = {"m0": dict(hidden=(128, 32), dense=16, dropout=0.0)}


class Windows(Dataset):
    def __init__(self, files, index):
        self.files, self.index = files, index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        k, t = self.index[i]
        _, x, y = self.files[k]
        return torch.from_numpy(x[t - WINDOW + 1:t + 1]), torch.tensor(y[t])


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, loader, sc, device):
    model.eval(); preds, trues = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).cpu()); trues.append(y)
    p = torch.cat(preds).numpy() * sc.ys + sc.ym; t = torch.cat(trues).numpy() * sc.ys + sc.ym
    mse_scaled = float(np.mean(((p - t) / sc.ys) ** 2))
    return {"rmse": float(np.sqrt(np.mean((p - t) ** 2))), "mae": float(np.mean(np.abs(p - t))),
            "loss": mse_scaled}


def overfit_one_batch(cfg, files, index, device, steps=500):
    """Sanity check: a correct model + training loop can memorise 64 windows."""
    sub = Windows(files, index[np.random.RandomState(0).choice(len(index), 64, replace=False)])
    x, y = next(iter(DataLoader(sub, batch_size=64)))
    x, y = x.to(device), y.to(device)
    m = LSTMRegressor(**cfg).to(device); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    losses = []
    for _ in range(steps):
        opt.zero_grad(); loss = nn.functional.mse_loss(m(x), y); loss.backward(); opt.step()
        losses.append(loss.item())
    return {"start_loss": losses[0], "final_loss": losses[-1], "passed": losses[-1] < 0.01,
            "curve": losses[::10]}


def cpu_latency_ms(model, runs=300):
    """Median time for ONE prediction (batch 1) on CPU, single thread."""
    m = model.to("cpu").eval(); torch.set_num_threads(1)
    x = torch.randn(1, WINDOW, 7); times = []
    with torch.no_grad():
        for _ in range(30):
            m(x)
        for _ in range(runs):
            t0 = time.perf_counter(); m(x); times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main(a):
    set_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = CONFIGS[a.model]
    out = os.path.join(a.out, a.model, f"seed{a.seed}"); os.makedirs(out, exist_ok=True)

    files, index, sc = prepare(a.data, a.splits)
    g = torch.Generator().manual_seed(a.seed)
    train_dl = DataLoader(Windows(files["train"], index["train"]), batch_size=a.batch, shuffle=True,
                          generator=g, num_workers=2, drop_last=True)
    val_dl = DataLoader(Windows(files["val"], index["val"]), batch_size=1024)

    # 1) overfit-one-batch test
    ob = overfit_one_batch(cfg, files["train"], index["train"], device)
    print(f"overfit-one-batch: loss {ob['start_loss']:.4f} -> {ob['final_loss']:.6f}  passed={ob['passed']}")

    # 2) training
    set_seed(a.seed)
    model = LSTMRegressor(**cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    history, best, best_state, bad = [], float("inf"), None, 0
    t_start = time.time()
    for epoch in range(1, a.epochs + 1):
        model.train(); total, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = nn.functional.mse_loss(model(x), y); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            total += loss.item() * len(y); n += len(y)
        v = evaluate(model, val_dl, sc, device)
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": v["loss"],
                        "val_rmse": v["rmse"], "val_mae": v["mae"]})
        print(f"epoch {epoch:2d}  train_loss {total / n:.4f}  val_loss {v['loss']:.4f}  val_RMSE {v['rmse']:.4f} L/min")
        if v["rmse"] < best:
            best, bad = v["rmse"], 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping"); break
    train_minutes = (time.time() - t_start) / 60

    # 3) final numbers with the best epoch
    model.load_state_dict(best_state)
    val = evaluate(model, val_dl, sc, device)
    buf = io.BytesIO(); torch.save(best_state, buf)
    result = {
        "model": a.model, "seed": a.seed, "config": {**cfg, "hidden": list(cfg["hidden"])},
        "setup": {"window": WINDOW, "batch": a.batch, "lr": a.lr, "optimizer": "Adam", "loss": "MSE",
                  "max_epochs": a.epochs, "patience": a.patience, "device": device,
                  "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                  "torch": torch.__version__, "pretrained": False},
        "best_epoch": int(min(history, key=lambda h: h["val_rmse"])["epoch"]),
        "val": val, "params": count_params(model),
        "size_kb": round(buf.getbuffer().nbytes / 1024, 1),
        "train_minutes": round(train_minutes, 2),
        "cpu_latency_ms_batch1": cpu_latency_ms(model),
        "overfit_one_batch": {k: v for k, v in ob.items() if k != "curve"},
        "scaler": sc.to_dict(),
    }
    if a.eval_test:
        test_dl = DataLoader(Windows(files["test"], index["test"]), batch_size=1024)
        result["test"] = evaluate(model.to(device), test_dl, sc, device)
    json.dump(result, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    json.dump(history, open(os.path.join(out, "history.json"), "w"), indent=2)
    json.dump(ob["curve"], open(os.path.join(out, "overfit_curve.json"), "w"))
    if a.save_weights:
        torch.save(best_state, os.path.join(out, "weights.pt"))   # *.pt is git-ignored
    print(json.dumps({k: result[k] for k in ["best_epoch", "val", "params", "size_kb", "train_minutes",
                                             "cpu_latency_ms_batch1"]}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="m0", choices=list(CONFIGS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data", default="data/raw")
    p.add_argument("--splits", default="splits/splits.json")
    p.add_argument("--out", default="results")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--save-weights", action="store_true")
    main(p.parse_args())
