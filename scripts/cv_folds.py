"""IMACS revision, item 14 - Grouped 5-fold cross-validation BY FILE.

Rules
- Every file is in exactly one fold (no window ever appears in two folds).
- The two WEC-Sim (ocean-wave) files are in DIFFERENT folds.
- The four ramp files are spread over four folds; the steady-state file is in the fifth.
- The 23 sine files are shuffled with seed 42 and dealt to the folds in turn.
- For test fold k, the NEXT fold, (k + 1) % 5, is the validation fold (model selection, early stopping
  and the routing threshold); the other three folds are used for training.

Usage:  python scripts/cv_folds.py --data data/raw --out splits/cv_folds.json
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

K = 5


def make_folds(data_dir, seed=42):
    files = {t: sorted(os.path.basename(f) for f in glob.glob(os.path.join(data_dir, t, "*.csv")))
             for t in ["steady_state", "ramp", "sine", "wec_sim"]}
    folds = [[] for _ in range(K)]
    for k, f in enumerate(files["ramp"]):                       # ramp -> folds 0..3
        folds[k].append(f"ramp/{f}")
    folds[4].append(f"steady_state/{files['steady_state'][0]}")  # steady -> fold 4
    wec = files["wec_sim"]                                       # WEC-Sim -> folds 4 and 2
    folds[4].append(f"wec_sim/{wec[0]}"); folds[2].append(f"wec_sim/{wec[1]}")
    sine = list(np.random.default_rng(seed).permutation(files["sine"]))
    for i, f in enumerate(sine):                                 # sine -> dealt in turn
        folds[(4 - i) % K].append(f"sine/{f}")
    allf = sum(folds, [])
    assert len(allf) == len(set(allf)) == sum(len(v) for v in files.values())
    return folds


def split_for(folds, k):
    """Train / validation / test file lists when fold k is the test fold."""
    v = (k + 1) % K
    return {"train": sorted(sum((folds[j] for j in range(K) if j not in (k, v)), [])),
            "val": sorted(folds[v]), "test": sorted(folds[k])}


def main(a):
    folds = make_folds(a.data, a.seed)
    out = {"seed": a.seed, "k": K, "rule": "grouped by file; validation fold = (test fold + 1) % 5",
           "folds": folds, "splits": [split_for(folds, k) for k in range(K)]}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    rows = []
    for k, fl in enumerate(folds):
        n = sum(len(pd.read_csv(os.path.join(a.data, f), usecols=[0])) for f in fl)
        types = pd.Series([f.split("/")[0] for f in fl]).value_counts().to_dict()
        rows.append({"fold": k, "files": len(fl), "rows": n, **types})
    print(pd.DataFrame(rows).fillna(0).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw")
    p.add_argument("--out", default="splits/cv_folds.json")
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
