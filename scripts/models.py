"""LSTM regressor used for M0, M1 and M2.

M0: LSTM 128 -> LSTM 32 -> Dense 16 + ReLU -> 1   (sizes follow Zhu & Laptev, 2017), no dropout.
M1: same as M0 with dropout 0.2, used with MC Dropout (10 runs).
M2: LSTM 32 -> Dense 16 + ReLU -> 1 with dropout 0.2, distilled from M1, MC Dropout (10 runs).
"""
import torch
import torch.nn as nn


class LSTMRegressor(nn.Module):
    def __init__(self, n_features=7, hidden=(128, 32), dense=16, dropout=0.0):
        super().__init__()
        self.lstms = nn.ModuleList()
        i = n_features
        for h in hidden:
            self.lstms.append(nn.LSTM(i, h, batch_first=True)); i = h
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(i, dense), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dense, 1))

    def forward(self, x):                 # x: (batch, window, features)
        for lstm in self.lstms:
            x, _ = lstm(x)
            x = self.drop(x)
        return self.head(x[:, -1]).squeeze(-1)   # last time step -> one number


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


CONFIGS = {
    "m0": dict(hidden=(128, 32), dense=16, dropout=0.0),
    "m1": dict(hidden=(128, 32), dense=16, dropout=0.2),
    "m2": dict(hidden=(32,), dense=16, dropout=0.2),
}


@torch.no_grad()
def mc_predict(model, x, runs=10):
    """MC Dropout done as ONE batch: copy each input `runs` times, keep dropout on,
    run the model once, then take mean (prediction) and std (uncertainty)."""
    was_training = model.training
    model.train()                                  # dropout ON (the model has no batch-norm)
    b = x.shape[0]
    y = model(x.repeat(runs, 1, 1)).view(runs, b)  # (runs, batch)
    model.train(was_training)
    return y.mean(0), y.std(0)
