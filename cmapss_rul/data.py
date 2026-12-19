"""Causal feature construction for NASA turbofan cycle histories."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

SUBSETS = {"FD001": (100, 100), "FD002": (260, 259), "FD003": (100, 100), "FD004": (249, 248)}
SETTINGS = [f"setting_{index}" for index in range(1, 4)]
SENSORS = [f"sensor_{index:02}" for index in range(1, 22)]
KEYS = ["engine_id", "cycle"]
INPUTS = KEYS + SETTINGS + SENSORS
TARGET = "rul_cycles"
BANDS = ((0, 30), (31, 60), (61, 100), (101, 125), (126, None))
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "CMAPSS_clean"


def read_histories(path, training=False, expected=None):
    return validate_histories(pd.read_csv(path), path, training, expected)


def validate_histories(frame, path, training=False, expected=None):
    required = INPUTS + ([TARGET] if training else [])
    if frame.empty or not set(required).issubset(frame):
        raise ValueError(f"{path}: expected nonempty data with {required}")
    frame = frame[required].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{path}: nonfinite observations")
    for key in KEYS:
        if not ((frame[key] >= 1) & (frame[key] % 1 == 0)).all():
            raise ValueError(f"{path}: {key} must contain positive integers")
        frame[key] = frame[key].astype("int64")
    frame = frame.sort_values(KEYS, ignore_index=True)
    if not frame["cycle"].eq(frame.groupby("engine_id").cumcount() + 1).all():
        raise ValueError(f"{path}: each engine must have one row per cycle starting at 1")
    if expected is not None and not np.array_equal(frame.engine_id.unique(), np.arange(1, expected + 1)):
        raise ValueError(f"{path}: unexpected engine IDs")
    if training:
        last = frame.groupby("engine_id")["cycle"].transform("max")
        if not frame[TARGET].eq(last - frame.cycle).all():
            raise ValueError(f"{path}: training RUL must equal final cycle minus current cycle")
    return frame


def stable_scale(values):
    std = values.std(axis=0)
    return np.where(std > 1e-7, std, 1.0)


def fit_preprocessing(frame, subset, *, settings_columns=SETTINGS, sensor_columns=SENSORS, n_regimes=None):
    settings = frame[list(settings_columns)].to_numpy()
    sensors = frame[list(sensor_columns)].to_numpy()
    center, scale = settings.mean(axis=0), stable_scale(settings)
    scaled = (settings - center) / scale
    if n_regimes is None:
        n_regimes = 6 if subset in {"FD002", "FD004"} else 1
    if n_regimes == 1:
        centers = np.zeros((1, len(settings_columns)))
    else:
        centers = KMeans(n_clusters=n_regimes, random_state=17, n_init=3).fit(scaled).cluster_centers_
    regimes = nearest(scaled, centers)
    return {
        "setting_center": center, "setting_scale": scale, "centers": centers,
        "sensor_center": sensors.mean(axis=0), "sensor_scale": stable_scale(sensors),
        "regime_center": np.array([sensors[regimes == i].mean(axis=0) for i in range(n_regimes)]),
        "regime_scale": np.array([stable_scale(sensors[regimes == i]) for i in range(n_regimes)]),
    }


def nearest(settings, centers):
    return np.square(settings[:, None, :] - centers).sum(axis=2).argmin(axis=1)


@dataclass
class Examples:
    frame: pd.DataFrame
    features: np.ndarray
    sequence: np.ndarray | None

    @property
    def ages(self):
        return self.frame.cycle.to_numpy(dtype=np.float32)[:, None] / 200


def endpoint_indices(length, engine_id, role, seed):
    rng = np.random.default_rng(seed + engine_id)
    if role == "train":
        return np.unique(np.linspace(0, length - 1, min(length, 32), dtype=int))
    if role == "calibration":
        return [rng.integers(0, length)]
    if role == "latest":
        return [length - 1]
    if role == "all":
        return range(length)
    rul = length - 1 - np.arange(length)
    endpoints = []
    for low, high in BANDS:
        choices = np.flatnonzero((rul >= low) & (rul <= (high if high is not None else length)))
        if choices.size:
            endpoints.append(rng.choice(choices))
    return sorted(endpoints)


def build_examples(frame, prep, mode, window, role, seed=23, sequences=True):
    output, features, histories = [], [], []
    centers = prep["centers"]
    one_hot = np.eye(len(centers))
    for engine, group in frame.groupby("engine_id", sort=True):
        raw_settings = group[SETTINGS].to_numpy()
        settings = (raw_settings - prep["setting_center"]) / prep["setting_scale"]
        regimes = nearest(settings, centers)
        sensors = group[SENSORS].to_numpy()
        if mode == "regime":
            signal = (sensors - prep["regime_center"][regimes]) / prep["regime_scale"][regimes]
        else:
            signal = (sensors - prep["sensor_center"]) / prep["sensor_scale"]
        signal = np.clip(signal, -12, 12)
        values = np.column_stack([signal, settings, one_hot[regimes]])
        target = group[TARGET].to_numpy() if TARGET in group else np.full(len(group), np.nan)
        for end in endpoint_indices(len(group), int(engine), role, seed):
            observed = values[max(0, end - window + 1):end + 1]
            recent = observed[-10:]
            early = signal[:min(10, end + 1)]
            level = observed.mean(axis=0)
            same = np.flatnonzero(regimes[:end + 1] == regimes[end])
            matched_recent = signal[same[-10:]].mean(axis=0)
            matched_early = signal[same[:min(5, len(same))]].mean(axis=0)
            features.append(np.concatenate((
                [(end + 1) / 200, np.log1p(len(same))], raw_settings[end],
                observed[-1], recent.mean(axis=0), level, observed.std(axis=0),
                recent.mean(axis=0) - level, level[:len(SENSORS)] - early.mean(axis=0),
                matched_recent, matched_recent - matched_early,
            )))
            if sequences:
                sequence = np.zeros((window, values.shape[1] + 1), dtype=np.float32)
                sequence[-len(observed):, :-1] = observed
                sequence[-len(observed):, -1] = 1
                histories.append(sequence)
            output.append((engine, end + 1, target[end]))
    return Examples(
        pd.DataFrame(output, columns=KEYS + [TARGET]),
        np.asarray(features, dtype=np.float32),
        np.asarray(histories, dtype=np.float32) if sequences else None,
    )
