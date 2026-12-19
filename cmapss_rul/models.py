"""CPU estimators for the RUL benchmark."""
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Candidate:
    kind: str
    mode: str = "regime"
    window: int = 30
    cap: int | None = None

    @property
    def name(self):
        return f"{self.kind}:{self.mode}:{self.window}:{self.cap or 'raw'}"

    @property
    def neural(self):
        return self.kind in {"lstm", "tcn"}


class ResidualConv(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.padding = 2 * dilation
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)
        self.dropout = nn.Dropout(0.10)

    def forward(self, history):
        return history + self.dropout(F.gelu(self.conv(F.pad(history, (self.padding, 0)))))


class SequenceRegressor(nn.Module):
    def __init__(self, kind, channels):
        super().__init__()
        self.kind = kind
        width = 24 if kind == "lstm" else 16
        if kind == "lstm":
            self.encoder = nn.LSTM(channels, width, batch_first=True)
        else:
            self.encoder = nn.Sequential(
                nn.Conv1d(channels, width, 1),
                *(ResidualConv(width, dilation) for dilation in (1, 2, 4, 8, 16)),
            )
        self.head = nn.Sequential(nn.Linear(width + 1, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, history, age):
        if self.kind == "lstm":
            encoded = self.encoder(history)[0][:, -1, :]
        else:
            encoded = self.encoder(history.transpose(1, 2))[:, :, -1]
        return self.head(torch.cat((encoded, age), dim=1)).ravel()


def fit(candidate, examples, lifetimes, seed):
    if candidate.kind == "age":
        return lifetimes
    y = examples.frame.rul_cycles.to_numpy()
    if candidate.cap is not None:
        y = np.minimum(y, candidate.cap)
    if candidate.neural:
        return fit_sequence(candidate, examples, y, seed)
    if candidate.kind == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=30))
    elif candidate.kind == "forest":
        model = RandomForestRegressor(
            n_estimators=110, max_features=0.55, min_samples_leaf=4, n_jobs=2, random_state=seed,
        )
    else:
        model = HistGradientBoostingRegressor(
            max_iter=160, max_leaf_nodes=19, learning_rate=0.07, min_samples_leaf=15,
            l2_regularization=5, early_stopping=False, random_state=seed,
        )
    return model.fit(examples.features, y)


def fit_sequence(candidate, examples, y, seed):
    torch.manual_seed(seed)
    sequences = torch.from_numpy(examples.sequence)
    age = torch.from_numpy(examples.ages)
    target = torch.tensor(y / 100, dtype=torch.float32)
    model = SequenceRegressor(candidate.kind, sequences.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15, eta_min=0.00035)
    for _ in range(15):
        for batch in torch.randperm(len(target)).split(192):
            optimizer.zero_grad(set_to_none=True)
            point = model(sequences[batch], age[batch])
            loss = F.smooth_l1_loss(point, target[batch], beta=0.20)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def infer(candidate, fitted, examples):
    if candidate.kind == "age":
        result = []
        for cycle in examples.frame.cycle:
            survivors = fitted[fitted >= cycle]
            result.append(np.mean(survivors - cycle) if len(survivors) else 0.0)
    elif candidate.neural:
        model = SequenceRegressor(candidate.kind, examples.sequence.shape[-1])
        model.load_state_dict(fitted)
        model.eval()
        x = torch.from_numpy(examples.sequence)
        age = torch.from_numpy(examples.ages)
        with torch.inference_mode():
            result = torch.cat([model(a, b) for a, b in zip(x.split(256), age.split(256))]).numpy() * 100
    else:
        result = fitted.predict(examples.features)
    upper = candidate.cap if candidate.cap is not None else np.inf
    return np.clip(result, 0, upper)
