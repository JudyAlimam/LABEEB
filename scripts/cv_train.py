"""IMACS revision, items 4, 14, 16 - Train every model on every fold and save its predictions.

For test fold k and seed s (folds from splits/cv_folds.json):
  M0  LSTM 128-32, no dropout                    (same settings as before)
  M1  M0 + dropout 0.2, MC Dropout, 10 passes    (early stopping on the MC-mean validation RMSE)
  M2  LSTM 32 + dropout 0.2, distilled from the M1 of the SAME fold and seed (alpha = 0.5)
  Linear regression on the full 10 s window (280 inputs) and LightGBM on the same 280 inputs
  (trained once per fold, with the seed of the run, early stopping on the validation fold).
Saved for the validation fold AND the test fold, one row per window (results/cv/fold{k}/seed{s}/preds.npz):
  true flow, file name, feed pressure at the last reading, M0, M1 (MC mean + std + single pass),
  M2 (MC mean + std + single pass with dropout off), linear, LightGBM.
All analysis is then done from these files by scripts/cv_analyze.py (no GPU needed).
A run that already has preds.npz is skipped, so the notebook can be restarted.

Usage: python scripts/cv_train.py --data data/raw --folds 0 1 2 3 4 --seeds 42 43 44
"""
import argparse, io, json, os, sys, tempfile, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(__file__))
from dataset import prepare, WINDOW, FEATURES
from models import LSTMRegressor, CONFIGS, mc_predict
from train import Windows, set_seed, evaluate, predict_mc, MC_SEED

PRESSURE = FEATURES.index("Feed Pressure (psi)")


@torch.no_grad()
def single_pass(model, loader, sc, device):
    model.eval(); out = []
    for x, _ in loader:
        out.append(model(x.to(device)).cpu())
    return torch.cat(out).numpy() * sc.ys + sc.ym


def fit(cfg, files, index, sc, device, seed, a, teacher=None, alpha=0.0):
    """Same training loop as scripts/train.py: Adam, batch 256, <= 30 epochs, patience 5.
    Models with dropout are selected on the MC-mean validation RMSE."""
    use_mc = cfg["dropout"] > 0
    set_seed(seed)
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(Windows(files["train"], index["train"], teacher), batch_size=a.batch, shuffle=True,
                          generator=g, num_workers=2, drop_last=True)
    val_dl = DataLoader(Windows(files["val"], index["val"]), batch_size=2048)
    model = LSTMRegressor(**cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    best, best_state, bad, hist = float("inf"), None, 0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        for batch in train_dl:
            x, y = batch[0].to(device), batch[1].to(device)
            opt.zero_grad(); pred = model(x); loss = nn.functional.mse_loss(pred, y)
            if teacher is not None:
                loss = (1 - alpha) * loss + alpha * nn.functional.mse_loss(pred, batch[2].to(device))
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if use_mc:
            mu, _, t = predict_mc(model, val_dl, sc, device, a.mc_runs)
            rmse = float(np.sqrt(np.mean((mu - t) ** 2)))
        else:
            rmse = evaluate(model, val_dl, sc, device)["rmse"]
        hist.append(rmse)
        if rmse < best:
            best, bad = rmse, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_epoch": int(np.argmin(hist)) + 1, "epochs_run": len(hist), "val_rmse_history": hist}


@torch.no_grad()
def teacher_targets(model, files, index, device, runs):
    torch.manual_seed(MC_SEED)
    dl = DataLoader(Windows(files, index), batch_size=2048)
    return torch.cat([mc_predict(model, x.to(device), runs)[0].cpu() for x, _ in dl]).numpy().astype(np.float32)


def flat_windows(files, index):
    """(n, 280) matrix: the 40 x 7 scaled readings of each window, for the linear model and LightGBM."""
    return np.stack([files[k][1][t - WINDOW + 1:t + 1].reshape(-1) for k, t in index]).astype(np.float32)


def run(fold, seed, a, cv, device):
    out = os.path.join(a.out, f"fold{fold}", f"seed{seed}")
    if os.path.exists(os.path.join(out, "preds.npz")):
        print(f"fold {fold} seed {seed}: already done"); return
    os.makedirs(out, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(cv["splits"][fold], fh); split_path = fh.name
    files, index, sc = prepare(a.data, split_path)
    t0 = time.time(); info = {"fold": fold, "seed": seed, "files": cv["splits"][fold]}

    m0, info["m0"] = fit(CONFIGS["m0"], files, index, sc, device, seed, a)
    m1, info["m1"] = fit(CONFIGS["m1"], files, index, sc, device, seed, a)
    teach = teacher_targets(m1, files["train"], index["train"], device, a.mc_runs)
    m2, info["m2"] = fit(CONFIGS["m2"], files, index, sc, device, seed, a, teacher=teach, alpha=a.alpha)

    # baselines on the full 10 s window
    Xtr, Xva = flat_windows(files["train"], index["train"]), flat_windows(files["val"], index["val"])
    ytr = np.array([files["train"][k][2][t] for k, t in index["train"]], np.float32)
    yva = np.array([files["val"][k][2][t] for k, t in index["val"]], np.float32)
    A = np.c_[Xtr, np.ones(len(Xtr), np.float32)]
    w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ ytr)    # ridge with a tiny penalty
    import lightgbm as lgb
    gbm = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.05, num_leaves=63, subsample=0.8,
                            subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
    gbm.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
    info["lightgbm_best_iteration"] = int(gbm.best_iteration_)
    del Xtr, A

    arrays = {}
    for part in ["val", "test"]:
        dl = DataLoader(Windows(files[part], index[part]), batch_size=2048)
        X = flat_windows(files[part], index[part])
        y = np.array([files[part][k][2][t] for k, t in index[part]]) * sc.ys + sc.ym
        raw_p = np.array([files[part][k][1][t, PRESSURE] for k, t in index[part]]) * sc.xs[PRESSURE] + sc.xm[PRESSURE]
        m1_mu, m1_sd, _ = predict_mc(m1, dl, sc, device, a.mc_runs)
        m2_mu, m2_sd, _ = predict_mc(m2, dl, sc, device, a.mc_runs)
        arrays.update({
            f"{part}_y": y, f"{part}_file": np.array([files[part][k][0] for k, _ in index[part]]),
            f"{part}_t": index[part][:, 1], f"{part}_pressure": raw_p,
            f"{part}_m0": single_pass(m0, dl, sc, device),
            f"{part}_m1": m1_mu, f"{part}_m1_sd": m1_sd, f"{part}_m1_off": single_pass(m1, dl, sc, device),
            f"{part}_m2": m2_mu, f"{part}_m2_sd": m2_sd, f"{part}_m2_off": single_pass(m2, dl, sc, device),
            f"{part}_linear": np.c_[X, np.ones(len(X), np.float32)] @ w * sc.ys + sc.ym,
            f"{part}_lightgbm": gbm.predict(X, num_iteration=gbm.best_iteration_) * sc.ys + sc.ym,
        })
    np.savez_compressed(os.path.join(out, "preds.npz"), **arrays)
    info["minutes"] = round((time.time() - t0) / 60, 2)
    info["scaler"] = sc.to_dict()
    json.dump(info, open(os.path.join(out, "info.json"), "w"), indent=2)
    if a.save_weights and fold == a.weights_fold and seed == a.weights_seed:   # for the latency script
        for n, m in [("m0", m0), ("m1", m1), ("m2", m2)]:
            torch.save(m.state_dict(), os.path.join(out, f"{n}.pt"))
        np.save(os.path.join(out, "linear_w.npy"), w); gbm.booster_.save_model(os.path.join(out, "lightgbm.txt"))
    print(f"fold {fold} seed {seed}: done in {info['minutes']} min | val RMSE "
          f"M0 {np.sqrt(np.mean((arrays['val_m0'] - arrays['val_y']) ** 2)):.3f} "
          f"M1 {np.sqrt(np.mean((arrays['val_m1'] - arrays['val_y']) ** 2)):.3f} "
          f"M2 {np.sqrt(np.mean((arrays['val_m2'] - arrays['val_y']) ** 2)):.3f}")


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cv = json.load(open(a.folds_file))
    for fold in a.folds:
        for seed in a.seeds:
            run(fold, seed, a, cv, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw")
    p.add_argument("--folds-file", default="splits/cv_folds.json")
    p.add_argument("--out", default="results/cv")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--mc-runs", type=int, default=10)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--save-weights", action="store_true")
    p.add_argument("--weights-fold", type=int, default=0)
    p.add_argument("--weights-seed", type=int, default=42)
    main(p.parse_args())
