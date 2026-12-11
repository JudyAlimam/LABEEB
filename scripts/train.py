"""Train and evaluate an LSTM model: M0 (Milestone 2), M1 = M0 + MC Dropout (Item 3, Step 1),
or M2 = small student distilled from M1 (Item 3, Step 2).

M2 (knowledge distillation, Hinton et al. 2015): the student learns from
  loss = (1 - alpha) * MSE(student, true value) + alpha * MSE(student, M1 teacher's MC-mean prediction)
with alpha = 0.5. The teacher is the trained M1 of the SAME seed (results/m1/seedXX/weights.pt).
Ablation E4: the same student with alpha = 0 (no teacher), saved as results/m2_no_kd/.

What it does, in order:
 1. Load data, scale with training stats only, build 10 s windows.
 2. Overfit-one-batch test: train a fresh model on 64 windows only; the loss must go near 0.
 3. Train on the training files; check validation RMSE after every epoch; keep the best epoch
    (early stopping, patience 5).
 4. Save loss curves, validation RMSE/MAE (in L/min), parameters, model size, training time,
    and CPU latency for one prediction.
 For M1 (dropout > 0) the prediction is the mean of T = 10 MC Dropout runs, so model selection
 (early stopping) uses that MC prediction, and we also save:
   - uncertainty quality (H1): share of the 10% largest errors found in the 20% most uncertain
     predictions (random choice would find about 20%), and the rank correlation of uncertainty vs error;
   - ablation E1b: the same trained M1 with dropout OFF (1 pass) and with T = 1, 3, 5, 10, 20 MC runs.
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
from models import LSTMRegressor, count_params, CONFIGS, mc_predict

MC_SEED = 1234          # fixed seed for the random dropout masks at prediction time



class Windows(Dataset):
    def __init__(self, files, index, teacher=None):
        self.files, self.index, self.teacher = files, index, teacher

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        k, t = self.index[i]
        _, x, y = self.files[k]
        if self.teacher is None:
            return torch.from_numpy(x[t - WINDOW + 1:t + 1]), torch.tensor(y[t])
        return torch.from_numpy(x[t - WINDOW + 1:t + 1]), torch.tensor(y[t]), torch.tensor(self.teacher[i])


@torch.no_grad()
def teacher_predictions(teacher_dir, seed, files, index, device, runs):
    """M1's MC-mean prediction (scaled units) for every training window, computed once."""
    path = os.path.join(teacher_dir, f"seed{seed}", "weights.pt")
    if not os.path.exists(path):
        raise SystemExit(f"teacher weights not found: {path} (train M1 with --save-weights first)")
    teacher = LSTMRegressor(**CONFIGS["m1"]).to(device)
    teacher.load_state_dict(torch.load(path, map_location=device))
    torch.manual_seed(MC_SEED)
    dl = DataLoader(Windows(files, index), batch_size=2048)
    out = [mc_predict(teacher, x.to(device), runs)[0].cpu() for x, _ in dl]
    return torch.cat(out).numpy().astype(np.float32)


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


@torch.no_grad()
def predict_mc(model, loader, sc, device, runs):
    """MC Dropout predictions in L/min: (mean, std, true). Dropout masks use a fixed seed."""
    torch.manual_seed(MC_SEED)
    mus, sds, trues = [], [], []
    for x, y in loader:
        mu, sd = mc_predict(model, x.to(device), runs)
        mus.append(mu.cpu()); sds.append(sd.cpu()); trues.append(y)
    mu = torch.cat(mus).numpy() * sc.ys + sc.ym
    sd = torch.cat(sds).numpy() * sc.ys
    t = torch.cat(trues).numpy() * sc.ys + sc.ym
    return mu, sd, t


def rankdata(a):
    r = np.empty(len(a)); r[np.argsort(a, kind="stable")] = np.arange(len(a)); return r


def uncertainty_quality(err, unc, top_err=0.10, top_unc=0.20):
    """H1: of the `top_err` largest errors, which share is inside the `top_unc` most uncertain?"""
    n = len(err)
    big = np.argsort(-err)[:int(round(top_err * n))]
    unsure = np.zeros(n, bool); unsure[np.argsort(-unc)[:int(round(top_unc * n))]] = True
    rho = float(np.corrcoef(rankdata(err), rankdata(unc))[0, 1])   # Spearman rank correlation
    rmse_sure = float(np.sqrt(np.mean(err[~unsure] ** 2)))
    rmse_unsure = float(np.sqrt(np.mean(err[unsure] ** 2)))
    return {"top10_errors_in_top20_uncertain": float(unsure[big].mean()), "random_baseline": top_unc,
            "spearman_unc_vs_abs_error": rho, "mean_uncertainty": float(unc.mean()),
            "rmse_80pct_most_sure": rmse_sure, "rmse_20pct_most_unsure": rmse_unsure}


def mc_metrics(model, loader, sc, device, runs):
    mu, sd, t = predict_mc(model, loader, sc, device, runs)
    err = np.abs(mu - t)
    out = {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(err.mean()), "runs": runs}
    if runs > 1:
        out["uncertainty"] = uncertainty_quality(err, sd)
    return out


def overfit_one_batch(cfg, files, index, device, steps=500):
    """Sanity check: a correct model + training loop can memorise 64 windows."""
    sub = Windows(files, index[np.random.RandomState(0).choice(len(index), 64, replace=False)])
    x, y = next(iter(DataLoader(sub, batch_size=64)))
    x, y = x.to(device), y.to(device)
    m = LSTMRegressor(**cfg).to(device); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    losses = []
    for _ in range(steps):
        m.train(); opt.zero_grad(); loss = nn.functional.mse_loss(m(x), y); loss.backward(); opt.step()
        losses.append(loss.item())
    # final check with dropout OFF, so the dropout noise of M1 does not hide whether it learned
    m.eval()
    with torch.no_grad():
        final = nn.functional.mse_loss(m(x), y).item()
    return {"start_loss": losses[0], "final_loss": final, "passed": final < 0.01,
            "curve": losses[::10]}


def cpu_latency_ms(model, runs=300, mc_runs=1):
    """Median time for ONE prediction (batch 1) on CPU, single thread (MC runs done as one batch)."""
    m = model.to("cpu").eval(); torch.set_num_threads(1)
    x = torch.randn(1, WINDOW, 7); times = []
    f = (lambda: m(x)) if mc_runs == 1 else (lambda: mc_predict(m, x, mc_runs))
    with torch.no_grad():
        for _ in range(30):
            f()
        for _ in range(runs):
            t0 = time.perf_counter(); f(); times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main(a):
    set_seed(a.seed)
    use_mc = CONFIGS[a.model]["dropout"] > 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = CONFIGS[a.model]
    name = a.model if not (a.model == "m2" and a.alpha == 0) else "m2_no_kd"
    out = os.path.join(a.out, name, f"seed{a.seed}"); os.makedirs(out, exist_ok=True)

    files, index, sc = prepare(a.data, a.splits)
    distill = a.model == "m2" and a.alpha > 0
    teacher = None
    if distill:
        t0 = time.time()
        teacher = teacher_predictions(a.teacher_dir, a.seed, files["train"], index["train"], device, a.mc_runs)
        print(f"teacher (M1 seed {a.seed}) predictions for {len(teacher)} training windows "
              f"in {time.time() - t0:.0f} s")
    g = torch.Generator().manual_seed(a.seed)
    train_dl = DataLoader(Windows(files["train"], index["train"], teacher), batch_size=a.batch, shuffle=True,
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
        for batch in train_dl:
            x, y = batch[0].to(device), batch[1].to(device)
            opt.zero_grad(); pred = model(x); loss = nn.functional.mse_loss(pred, y)
            if distill:   # knowledge distillation: also copy the teacher (M1)
                loss = (1 - a.alpha) * loss + a.alpha * nn.functional.mse_loss(pred, batch[2].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            total += loss.item() * len(y); n += len(y)
        v = evaluate(model, val_dl, sc, device)          # dropout OFF (single pass)
        if use_mc:                                        # M1: the real prediction is the MC mean
            m = mc_metrics(model, val_dl, sc, device, a.mc_runs)
            v = {**v, "rmse": m["rmse"], "mae": m["mae"], "rmse_single_pass": v["rmse"]}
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
    val = mc_metrics(model, val_dl, sc, device, a.mc_runs) if use_mc else evaluate(model, val_dl, sc, device)
    buf = io.BytesIO(); torch.save(best_state, buf)
    result = {
        "model": name, "seed": a.seed,
        "distillation": {"alpha": a.alpha, "teacher": f"m1/seed{a.seed}"} if a.model == "m2" else None, "config": {**cfg, "hidden": list(cfg["hidden"])},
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
    if use_mc:
        # ablation E1b: is a change caused by training with dropout, or by the MC runs?
        model.to(device)
        single = evaluate(model, val_dl, sc, device)
        result["ablation_e1b"] = {"dropout_off_1_pass": {"rmse": single["rmse"], "mae": single["mae"]},
                                  **{f"mc_{r}_runs": mc_metrics(model, val_dl, sc, device, r)
                                     for r in a.ablation_runs}}
        result["cpu_latency_ms_mc"] = cpu_latency_ms(model, mc_runs=a.mc_runs)
        result["mc_runs"] = a.mc_runs
    if a.eval_test:
        test_dl = DataLoader(Windows(files["test"], index["test"]), batch_size=1024)
        model.to(device)
        result["test"] = (mc_metrics(model, test_dl, sc, device, a.mc_runs) if use_mc
                          else evaluate(model, test_dl, sc, device))
    json.dump(result, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    json.dump(history, open(os.path.join(out, "history.json"), "w"), indent=2)
    json.dump(ob["curve"], open(os.path.join(out, "overfit_curve.json"), "w"))
    if a.save_weights:
        torch.save(best_state, os.path.join(out, "weights.pt"))   # *.pt is git-ignored
    print(json.dumps({k: result[k] for k in ["best_epoch", "val", "params", "size_kb", "train_minutes",
                                             "cpu_latency_ms_batch1", "ablation_e1b", "cpu_latency_ms_mc"]
                      if k in result}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="m0", choices=["m0", "m1", "m2"])
    p.add_argument("--alpha", type=float, default=0.5, help="M2 only: weight of the teacher loss (0 = no teacher)")
    p.add_argument("--teacher-dir", default="results/m1")
    p.add_argument("--mc-runs", type=int, default=10)
    p.add_argument("--ablation-runs", type=int, nargs="+", default=[1, 3, 5, 10, 20])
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
