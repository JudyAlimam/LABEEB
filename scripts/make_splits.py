"""Step 4 - Split the NREL dataset into train / validation / test BY FILE.

Rules
- Whole files go to one split only (no random rows -> no leakage between nearby readings).
- Steady-state + all ramp files -> train.
- Sine files (23) -> shuffled with a fixed seed: 13 train, 5 validation, 5 test.
- Both WEC-Sim files (realistic ocean waves) -> test only (never seen in training).

Usage:  python scripts/make_splits.py --data data/raw --out splits --seed 42
Output: splits/splits.json (file lists) and splits/split_summary.csv (rows per split)
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

TARGET = "Permeate 1 Flowrate (L/min)"


def main(a):
    files = {t: sorted(os.path.basename(f) for f in glob.glob(os.path.join(a.data, t, "*.csv")))
             for t in ["steady_state", "ramp", "sine", "wec_sim"]}
    rng = np.random.default_rng(a.seed)
    sine = list(rng.permutation(files["sine"]))
    split = {
        "train": [f"steady_state/{f}" for f in files["steady_state"]]
                 + [f"ramp/{f}" for f in files["ramp"]]
                 + [f"sine/{f}" for f in sorted(sine[:13])],
        "val": [f"sine/{f}" for f in sorted(sine[13:18])],
        "test": [f"sine/{f}" for f in sorted(sine[18:])] + [f"wec_sim/{f}" for f in files["wec_sim"]],
    }
    # safety check: no file in two splits
    allf = sum(split.values(), [])
    assert len(allf) == len(set(allf)) == sum(len(v) for v in files.values())

    rows = []
    for s, fl in split.items():
        for f in fl:
            d = pd.read_csv(os.path.join(a.data, f))
            rows.append({"split": s, "file": f, "type": f.split("/")[0], "rows": len(d),
                         "target_mean": d[TARGET].mean(), "target_min": d[TARGET].min(),
                         "target_max": d[TARGET].max(), "min_pressure": d["Feed Pressure (psi)"].min()})
    r = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "splits.json"), "w") as fh:
        json.dump({"seed": a.seed, "rule": "split by whole file", **split}, fh, indent=2)
    r.to_csv(os.path.join(a.out, "split_files.csv"), index=False)
    summ = r.groupby("split").agg(files=("file", "count"), rows=("rows", "sum"),
                                  target_min=("target_min", "min"), target_max=("target_max", "max"))
    summ["share_%"] = (100 * summ["rows"] / summ["rows"].sum()).round(1)
    summ = summ.loc[["train", "val", "test"]]
    summ.to_csv(os.path.join(a.out, "split_summary.csv"))
    print(summ.to_string()); print(); print(r[r.type == "sine"][["split", "file", "rows", "min_pressure"]].to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw")
    p.add_argument("--out", default="splits")
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
