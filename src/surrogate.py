"""Illustrative auxiliary abnormal-response generation for workflow demonstration.

The paper uses representative abnormal responses as an offline source of process knowledge.
For public benchmark demonstrations, this module provides configurable examples of three
perturbation families discussed in the manuscript. No test labels are used here.

The example parameters distributed with this repository are illustrative and are not claimed
to be the dataset-specific settings used for the numerical manuscript tables.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Scenario:
    name: str
    kind: str
    start: int
    duration: int
    feature_indices: tuple[int, ...]
    magnitude: float


def _validate_scenario(s: Scenario, T: int, D: int) -> None:
    if s.kind not in {"constant_bias", "gradual_drift", "structured_false_data"}:
        raise ValueError(f"unsupported scenario kind: {s.kind}")
    if s.start < 0 or s.duration <= 1 or s.start + s.duration > T:
        raise ValueError(f"scenario {s.name!r} has invalid start/duration")
    if not s.feature_indices:
        raise ValueError(f"scenario {s.name!r} must select at least one variable")
    if min(s.feature_indices) < 0 or max(s.feature_indices) >= D:
        raise ValueError(f"scenario {s.name!r} has an out-of-range feature index")


def apply_scenario(normal_reference: np.ndarray, scenario: Scenario) -> np.ndarray:
    """Apply one predefined perturbation to a normalized normal reference trajectory."""
    x = np.asarray(normal_reference, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("normal_reference must have shape [T, D]")
    T, D = x.shape
    _validate_scenario(scenario, T, D)

    y = x.copy()
    sl = slice(scenario.start, scenario.start + scenario.duration)
    idx = np.asarray(scenario.feature_indices, dtype=np.int64)
    mag = float(scenario.magnitude)

    if scenario.kind == "constant_bias":
        y[sl, idx] += mag

    elif scenario.kind == "gradual_drift":
        ramp = np.linspace(0.0, mag, scenario.duration, dtype=np.float32)[:, None]
        y[sl, idx] += ramp

    elif scenario.kind == "structured_false_data":
        signs = np.where(np.arange(len(idx)) % 2 == 0, 1.0, -1.0).astype(np.float32)
        profile = np.sin(np.linspace(0.0, np.pi, scenario.duration, dtype=np.float32))[:, None]
        y[sl, idx] += mag * profile * signs[None, :]

    return y.astype(np.float32)


def build_surrogate_pairs(
    normal_train_sequence: np.ndarray,
    scenarios: list[Scenario],
) -> list[tuple[np.ndarray, np.ndarray, Scenario]]:
    """Return aligned (normal reference, abnormal response, scenario) triplets."""
    return [
        (normal_train_sequence.copy(), apply_scenario(normal_train_sequence, s), s)
        for s in scenarios
    ]
