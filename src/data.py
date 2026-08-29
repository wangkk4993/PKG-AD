"""Data preparation utilities for PKG-AD.

Manuscript correspondence:
- Section 5.3: chronological 80:20 split before windowing;
- feature-wise min-max scaling fitted only on the normal training subset;
- sliding windows with default L=64 and stride=1;
- Eq. (16): overlap-based point-level score aggregation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


@dataclass
class PreparedData:
    feature_names: list[str]
    train_sequence: np.ndarray
    val_sequence: np.ndarray
    test_sequence: np.ndarray
    test_labels: np.ndarray | None
    scaler: MinMaxScaler


def read_csv_features(path: str, label_col: str | None = None) -> tuple[np.ndarray, list[str], np.ndarray | None]:
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    for c in ["ID", "id", "Index", "index", "Timestamp", "timestamp"]:
        if c in df.columns:
            df = df.drop(columns=[c])

    labels = None
    if label_col is not None and label_col in df.columns:
        labels = df[label_col].astype(int).to_numpy()
        df = df.drop(columns=[label_col])

    df = df.apply(pd.to_numeric, errors="coerce")
    if df.shape[1] == 0:
        raise ValueError("no numeric process variables found")
    if df.isna().any().any():
        raise ValueError("NaN/non-numeric values detected; clean or impute data before running PKG-AD")

    return df.to_numpy(dtype=np.float32), list(df.columns), labels


def chronological_normal_split(sequence: np.ndarray, train_ratio: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Chronologically split the normal sequence before window construction."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be in (0, 1)")
    cut = int(np.floor(len(sequence) * train_ratio))
    if cut < 2 or len(sequence) - cut < 2:
        raise ValueError("normal sequence is too short for the requested split")
    return sequence[:cut], sequence[cut:]


def scale_normal_train_val_test(
    train_raw: np.ndarray,
    val_raw: np.ndarray,
    test_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]:
    """Fit min-max parameters on the normal training subset only."""
    scaler = MinMaxScaler()
    train = scaler.fit_transform(train_raw).astype(np.float32)
    val = scaler.transform(val_raw).astype(np.float32)
    test = scaler.transform(test_raw).astype(np.float32)
    return train, val, test, scaler


def prepare_data(
    normal_csv: str,
    test_csv: str,
    label_col: str = "label",
    train_ratio: float = 0.8,
) -> PreparedData:
    normal, names, _ = read_csv_features(normal_csv, label_col=None)
    test, test_names, test_labels = read_csv_features(test_csv, label_col=label_col)
    if names != test_names:
        raise ValueError("normal/test feature columns must match and remain in the same order")

    train_raw, val_raw = chronological_normal_split(normal, train_ratio=train_ratio)
    train, val, test, scaler = scale_normal_train_val_test(train_raw, val_raw, test)
    if test_labels is not None:
        test_labels = test_labels.astype(np.int64)
    return PreparedData(names, train, val, test, test_labels, scaler)


def make_windows(sequence: np.ndarray, window_length: int = 64, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Construct sliding windows and return their start indices."""
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.ndim != 2:
        raise ValueError("sequence must have shape [T, D]")
    if window_length <= 1 or stride <= 0:
        raise ValueError("invalid window_length or stride")
    if len(sequence) < window_length:
        raise ValueError("sequence is shorter than the window length")
    starts = np.arange(0, len(sequence) - window_length + 1, stride, dtype=np.int64)
    windows = np.stack([sequence[s:s + window_length] for s in starts]).astype(np.float32)
    return windows, starts


def point_scores_from_window_scores(
    window_scores: np.ndarray,
    starts: Iterable[int],
    sequence_length: int,
    window_length: int,
) -> np.ndarray:
    """Eq. (16): average all window-level scores covering each time point."""
    sums = np.zeros(sequence_length, dtype=np.float64)
    counts = np.zeros(sequence_length, dtype=np.int64)
    for score, start in zip(np.asarray(window_scores).reshape(-1), starts):
        start = int(start)
        end = min(start + window_length, sequence_length)
        sums[start:end] += float(score)
        counts[start:end] += 1

    out = np.full(sequence_length, np.nan, dtype=np.float64)
    mask = counts > 0
    out[mask] = sums[mask] / counts[mask]
    return out
