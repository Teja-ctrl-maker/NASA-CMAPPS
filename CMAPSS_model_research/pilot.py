"""CPU pilot. Uses only the four NASA training files."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 30
COLS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"sensor_{i:02}" for i in range(1, 22)]
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
BANDS = [(0, 30), (31, 60), (61, 100), (101, 150)]
MODELS = ("Age prior", "Boosted trees", "LSTM", "TCN", "Trees + LSTM", "Trees + TCN")


class TemporalModel(nn.Module):
    def __init__(self, kind, channels):
        super().__init__()
        self.kind = kind
        if kind == "LSTM":
            self.sequence = nn.LSTM(channels, 32, batch_first=True)
        else:
            self.sequence = nn.Sequential(
                nn.Conv1d(channels, 32, 3, dilation=1, padding=2), nn.GELU(),
                nn.Conv1d(32, 32, 3, dilation=2, padding=4), nn.GELU(),
                nn.Conv1d(32, 32, 3, dilation=4, padding=8), nn.GELU(),
                nn.Conv1d(32, 32, 3, dilation=8, padding=16), nn.GELU(),
            )
        self.predict = nn.Sequential(nn.Linear(33, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, sequence, age):
        if self.kind == "LSTM":
            history = self.sequence(sequence)[0][:, -1]
        else:
            history = self.sequence(sequence.transpose(1, 2))[:, :, WINDOW - 1]
        return self.predict(torch.cat([history, age], dim=1)).squeeze(1)


def condition_adjust(frame, train_mask, n_conditions):
    settings = frame[COLS].to_numpy()
    sensors = frame[SENSORS].to_numpy()
    setting_mean = settings[train_mask].mean(axis=0)
    setting_sd = settings[train_mask].std(axis=0)
    scaled = (settings - setting_mean) / np.where(setting_sd > 1e-8, setting_sd, 1)
    if n_conditions == 1:
        regimes = np.zeros(len(settings), dtype=int)
    else:
        cluster = KMeans(n_clusters=n_conditions, random_state=7, n_init=5)
        cluster.fit(scaled[train_mask])
        regimes = cluster.predict(scaled)
    adjusted = np.empty_like(sensors)
    for regime in range(n_conditions):
        in_regime = regimes == regime
        reference = sensors[in_regime & train_mask]
        center = reference.mean(axis=0)
        scale = reference.std(axis=0)
        adjusted[in_regime] = (sensors[in_regime] - center) / np.where(scale > 1e-7, scale, 1)
    return np.column_stack([np.clip(adjusted, -10, 10), np.eye(n_conditions)[regimes]])


def build_examples(frame, values, training):
    sequences, features, targets, ages, engines = [], [], [], [], []
    for engine, group in frame.groupby("engine_id", sort=True):
        rul = group["rul_cycles"].to_numpy()
        signal = values[group.index]
        if training:
            endpoints = np.unique(np.linspace(14, len(group) - 1, 32, dtype=int))
        else:
            rng = np.random.default_rng(4000 + int(engine))
            candidates = [
                np.flatnonzero((rul >= low) & (rul <= high) & (np.arange(len(group)) >= 14))
                for low, high in BANDS
            ]
            endpoints = [rng.choice(choices) for choices in candidates if len(choices)]
        for end in endpoints:
            observed = signal[max(0, end - WINDOW + 1):end + 1]
            sequence = np.zeros((WINDOW, signal.shape[1] + 1), dtype=np.float32)
            sequence[-len(observed):, :-1] = observed
            sequence[-len(observed):, -1] = 1
            recent = observed[-10:]
            earlier = signal[:min(10, end + 1), :len(SENSORS)]
            features.append(np.r_[
                (end + 1) / 200, observed[-1], recent.mean(0), observed.mean(0),
                recent.mean(0) - observed.mean(0), observed.std(0),
                observed[:, :len(SENSORS)].mean(0) - earlier.mean(0),
            ])
            sequences.append(sequence)
            targets.append(rul[end])
            ages.append((end + 1) / 200)
            engines.append(engine)
    return (
        np.asarray(sequences), np.asarray(features), np.asarray(targets),
        np.asarray(ages, dtype=np.float32).reshape(-1, 1), np.asarray(engines),
    )


def fit_temporal(kind, train, valid, seed):
    torch.manual_seed(seed)
    x, _, y, age, _ = train
    xv, _, _, av, _ = valid
    x, age = torch.from_numpy(x), torch.from_numpy(age)
    y = torch.tensor(y / 100, dtype=torch.float32)
    model = TemporalModel(kind, x.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = nn.SmoothL1Loss(beta=0.20)
    for _ in range(12):
        for batch in torch.randperm(len(x)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss(model(x[batch], age[batch]), y[batch]).backward()
            optimizer.step()
    with torch.no_grad():
        return np.maximum(0, 100 * model(torch.from_numpy(xv), torch.from_numpy(av)).numpy())


def run_subset(subset):
    frame = pd.read_csv(ROOT / "CMAPSS_clean" / f"train_{subset}.csv")
    engine_ids = frame["engine_id"].unique()
    predictions = []
    for fold, (ti, vi) in enumerate(GroupKFold(n_splits=3).split(engine_ids, groups=engine_ids), 1):
        train_mask = frame["engine_id"].isin(engine_ids[ti]).to_numpy()
        values = condition_adjust(frame, train_mask, 6 if subset in {"FD002", "FD004"} else 1)
        train = build_examples(frame[train_mask], values, training=True)
        valid = build_examples(frame[~train_mask], values, training=False)
        _, xt, yt, _, _ = train
        _, xv, yv, age, ids = valid
        heights = frame.loc[train_mask].groupby("engine_id")["cycle"].max().to_numpy()
        prior = np.array([
            np.mean(heights[heights >= c] - c) if np.any(heights >= c) else 0
            for c in np.rint(age.ravel() * 200).astype(int)
        ])
        tree = HistGradientBoostingRegressor(
            learning_rate=0.08, max_iter=140, max_leaf_nodes=15,
            l2_regularization=1, early_stopping=False, random_state=7,
        ).fit(xt, yt)
        boosted = np.maximum(0, tree.predict(xv))
        lstm = fit_temporal("LSTM", train, valid, 300 + fold)
        tcn = fit_temporal("TCN", train, valid, 300 + fold)
        predictions.append(pd.DataFrame({
            "subset": subset, "fold": fold, "engine_id": ids,
            "cycle": np.rint(age.ravel() * 200).astype(int), "actual_rul": yv,
            **dict(zip(MODELS, [prior, boosted, lstm, tcn, (boosted + lstm) / 2, (boosted + tcn) / 2])),
        }))
        print(f"{subset} fold {fold} complete", flush=True)
    return pd.concat(predictions, ignore_index=True)


def summarize(predictions):
    rows = []
    for subset, group in predictions.groupby("subset"):
        actual = group["actual_rul"].to_numpy()
        for model in MODELS:
            error = group[model].to_numpy() - actual
            close = actual <= 30
            score = np.expm1(np.where(error > 0, error / 10, -error / 13))
            rows.append({
                "subset": subset, "model": model, "engines": group["engine_id"].nunique(),
                "landmarks": len(actual), "rmse": np.sqrt(np.mean(error**2)),
                "mae": np.mean(np.abs(error)), "mean_nasa_penalty": score.mean(),
                "mae_rul_at_most_30": np.abs(error[close]).mean(),
                "late_rul_at_most_30": (error[close] > 0).mean(),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        parts = [run_subset(subset) for subset in (sys.argv[1:] or SUBSETS)]
    predictions = pd.concat(parts, ignore_index=True)
    output = Path(__file__).resolve().parent
    metrics = summarize(predictions)
    predictions.to_csv(output / "pilot_predictions.csv", index=False)
    metrics.to_csv(output / "pilot_metrics.csv", index=False)
    print(metrics.round(2).to_string(index=False))
