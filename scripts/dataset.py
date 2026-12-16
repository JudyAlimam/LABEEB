"""Shared data code for all models (M0, M1, M2).

- Reads the files listed in a split JSON (train / val / test file lists; cv_train.py writes one per fold)
- Keeps the 7 input sensors (leaking / useless columns are dropped)
- Scales inputs and target with mean/std from the TRAINING files only
- Builds sliding windows: the last WINDOW readings -> permeate flow at the last reading
  (windows never cross from one file into another)
"""
import json, os
import numpy as np
import pandas as pd

FEATURES = ["Feed Pressure (psi)", "Feed Flowrate (L/min)", "Feed Conductivity (mS/cm)",
            "Feed Temperature (C)", "Reject Pressure (psi)", "Reject Conductivity (mS/cm)",
            "Permeate 1 Conductivity (uS/cm)"]
TARGET = "Permeate 1 Flowrate (L/min)"
WINDOW = 40  # 40 x 0.25 s = 10 s


def load_split_files(data_dir, splits_path="splits/splits.json"):
    """Return {split: [(file_name, X array, y array), ...]} with raw (unscaled) values."""
    split = json.load(open(splits_path))
    out = {}
    for s in ["train", "val", "test"]:
        out[s] = []
        for f in split[s]:
            d = pd.read_csv(os.path.join(data_dir, f))
            out[s].append((f, d[FEATURES].to_numpy(np.float32), d[TARGET].to_numpy(np.float32)))
    return out


class Scaler:
    """Mean/std scaling fitted on training data only."""
    def fit(self, files):
        X = np.concatenate([x for _, x, _ in files]); y = np.concatenate([t for _, _, t in files])
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-8
        self.ym, self.ys = float(y.mean()), float(y.std())
        return self

    def apply(self, files):
        return [(f, (x - self.xm) / self.xs, (t - self.ym) / self.ys) for f, x, t in files]

    def to_dict(self):
        return {"x_mean": self.xm.tolist(), "x_std": self.xs.tolist(), "y_mean": self.ym, "y_std": self.ys}


def window_index(files, window=WINDOW, stride=1):
    """List of (file_number, end_row) for every full window inside each file."""
    idx = [(k, t) for k, (_, x, _) in enumerate(files) for t in range(window - 1, len(x), stride)]
    return np.array(idx, dtype=np.int64)


def get_window(files, k, t, window=WINDOW):
    _, x, y = files[k]
    return x[t - window + 1:t + 1], y[t]


def prepare(data_dir, splits_path="splits/splits.json"):
    """Load, scale (train stats only) and index all three splits."""
    raw = load_split_files(data_dir, splits_path)
    sc = Scaler().fit(raw["train"])
    scaled = {s: sc.apply(raw[s]) for s in raw}
    index = {s: window_index(scaled[s]) for s in scaled}
    return scaled, index, sc
