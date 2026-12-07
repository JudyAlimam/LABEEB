"""Milestone 2, Step 2 - Simple reference models that M0 must beat.

1. Mean predictor: always predicts the average permeate flow of the training data.
2. Linear regression: a straight-line formula on the 7 sensors at the last reading.
3. Check: linear regression without permeate conductivity (is that input important?).

Both use the same windows and validation files as M0 (first 39 readings of each file are
skipped, exactly like the LSTM). Results are reported on the VALIDATION set only.

Usage: python scripts/baselines.py --data data/raw
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from dataset import prepare, WINDOW, FEATURES


def metrics(pred, true):
    err = pred - true
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err)))}


def last_step(files, index):
    X = np.stack([files[k][1][t] for k, t in index]); y = np.array([files[k][2][t] for k, t in index])
    return X, y


def main(a):
    files, index, sc = prepare(a.data, a.splits)
    Xtr, ytr = last_step(files["train"], index["train"])
    Xva, yva = last_step(files["val"], index["val"])
    to_lmin = lambda v: v * sc.ys + sc.ym

    res = {}
    res["mean_predictor"] = metrics(np.full(len(yva), to_lmin(ytr.mean())), to_lmin(yva))
    A = np.c_[Xtr, np.ones(len(Xtr))]
    w = np.linalg.lstsq(A, ytr, rcond=None)[0]
    res["linear_regression"] = metrics(to_lmin(np.c_[Xva, np.ones(len(Xva))] @ w), to_lmin(yva))
    # check: is permeate conductivity (measured on the output water) important? -> refit without it
    keep = [i for i, f in enumerate(FEATURES) if f != "Permeate 1 Conductivity (uS/cm)"]
    w2 = np.linalg.lstsq(np.c_[Xtr[:, keep], np.ones(len(Xtr))], ytr, rcond=None)[0]
    res["linear_regression_without_permeate_conductivity"] = metrics(
        to_lmin(np.c_[Xva[:, keep], np.ones(len(Xva))] @ w2), to_lmin(yva))
    res["n_val_windows"] = int(len(yva)); res["n_train_windows"] = int(len(ytr))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "baselines_val.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw")
    p.add_argument("--splits", default="splits/splits.json")
    p.add_argument("--out", default="results/m0")
    main(p.parse_args())
