"""LSTM regressor used for M0 (and later M1/M2 with other settings).

M0: LSTM 128 -> LSTM 32 -> Dense 16 + ReLU -> 1   (sizes follow Zhu & Laptev, 2017), no dropout.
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
