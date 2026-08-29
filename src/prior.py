"""Process-informed prior construction for PKG-AD.

Manuscript correspondence:
- RF relevance and Fisher discriminability: Section 4.1.2;
- temporal consistency: Eqs. (6)-(7);
- multi-criterion fusion: Eq. (8);
- importance stratification and prior-weight assignment: Section 4.1.2.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .data import make_windows

EPS = 1e-8


@dataclass
class PriorResult:
    prior: np.ndarray
    table: pd.DataFrame


def _minmax(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    lo, hi = float(np.min(v)), float(np.max(v))
    if hi - lo < EPS:
        return np.zeros_like(v)
    return (v - lo) / (hi - lo)


def _window_means(windows: np.ndarray) -> np.ndarray:
    return np.asarray(windows, dtype=np.float64).mean(axis=1)


def temporal_consistency_from_pairs(
    pairs: list[tuple[np.ndarray, np.ndarray, object]],
    lam: float = 1.0,
) -> np.ndarray:
    """Eqs. (6)-(7): first-order transition discrepancy averaged across scenarios."""
    if not pairs:
        raise ValueError("at least one aligned normal/abnormal response pair is required")

    discrepancies = []
    for normal, abnormal, _ in pairs:
        normal = np.asarray(normal, dtype=np.float64)
        abnormal = np.asarray(abnormal, dtype=np.float64)
        if normal.shape != abnormal.shape:
            raise ValueError("normal and abnormal trajectories must be aligned and have identical shape")
        dn = np.diff(normal, axis=0)
        da = np.diff(abnormal, axis=0)
        discrepancies.append(np.mean(np.abs(dn - da), axis=0))

    D = np.mean(np.stack(discrepancies, axis=0), axis=0)
    return np.exp(-float(lam) * D)


def stratify_prior(
    fused_mean_normalized: np.ndarray,
    proportions=(0.20, 0.25, 0.25, 0.15, 0.15),
    multipliers=(1.6, 1.2, 0.8, 0.4, 0.1),
) -> tuple[np.ndarray, np.ndarray]:
    """Assign all variables to five importance levels; no variable is dropped."""
    scores = np.asarray(fused_mean_normalized, dtype=np.float64)
    D = len(scores)
    p = np.asarray(proportions, dtype=np.float64)
    if len(p) != len(multipliers):
        raise ValueError("proportions and multipliers must have equal length")
    p = p / p.sum()

    raw = p * D
    counts = np.floor(raw).astype(int)
    remainder = D - int(counts.sum())
    if remainder > 0:
        order_rem = np.argsort(-(raw - counts))
        counts[order_rem[:remainder]] += 1

    order = np.argsort(-scores, kind="stable")
    level = np.zeros(D, dtype=np.int64)
    prior = np.zeros(D, dtype=np.float32)
    cursor = 0
    for k, (count, multiplier) in enumerate(zip(counts, multipliers), start=1):
        chosen = order[cursor:cursor + int(count)]
        level[chosen] = k
        prior[chosen] = float(multiplier)
        cursor += int(count)

    if cursor != D:
        raise RuntimeError("importance stratification failed to assign all variables")
    return prior, level


def construct_prior(
    normal_reference: np.ndarray,
    abnormal_pairs: list[tuple[np.ndarray, np.ndarray, object]],
    feature_names: list[str],
    window_length: int = 64,
    stride: int = 1,
    rf_trees: int = 200,
    fusion=(0.3, 0.5, 0.2),
    tc_lambda: float = 1.0,
    proportions=(0.20, 0.25, 0.25, 0.15, 0.15),
    multipliers=(1.6, 1.2, 0.8, 0.4, 0.1),
    random_state: int = 42,
) -> PriorResult:
    """Construct the variable-level process-informed prior.

    RF and Fisher use the temporal mean of each window. Temporal consistency compares
    first-order transitions between aligned normal references and auxiliary abnormal responses.
    """
    normal_windows, _ = make_windows(normal_reference, window_length, stride)
    abnormal_windows_all = []
    for _, abnormal, _ in abnormal_pairs:
        w, _ = make_windows(abnormal, window_length, stride)
        abnormal_windows_all.append(w)
    if not abnormal_windows_all:
        raise ValueError("abnormal_pairs must contain at least one scenario")
    abnormal_windows = np.concatenate(abnormal_windows_all, axis=0)

    zn = _window_means(normal_windows)
    za = _window_means(abnormal_windows)
    Z = np.concatenate([zn, za], axis=0)
    y = np.concatenate([
        np.zeros(len(zn), dtype=np.int64),
        np.ones(len(za), dtype=np.int64),
    ])

    rf = RandomForestClassifier(
        n_estimators=int(rf_trees),
        class_weight="balanced",
        random_state=int(random_state),
        n_jobs=-1,
    )
    rf.fit(Z, y)
    s_rf = _minmax(rf.feature_importances_)

    mu0, mu1 = zn.mean(axis=0), za.mean(axis=0)
    var0, var1 = zn.var(axis=0), za.var(axis=0)
    fisher = (mu0 - mu1) ** 2 / (var0 + var1 + EPS)
    s_fisher = _minmax(fisher)

    s_tc = _minmax(temporal_consistency_from_pairs(abnormal_pairs, lam=tc_lambda))

    alpha, beta, gamma = map(float, fusion)
    if not np.isclose(alpha + beta + gamma, 1.0):
        raise ValueError("fusion coefficients must sum to 1")

    # Eq. (8): multi-criterion fusion.
    fused = alpha * s_rf + beta * s_fisher + gamma * s_tc
    fused_mean = fused / (float(np.mean(fused)) + EPS)

    prior, levels = stratify_prior(
        fused_mean,
        proportions=proportions,
        multipliers=multipliers,
    )

    table = pd.DataFrame({
        "feature": feature_names,
        "rf": s_rf,
        "fisher": s_fisher,
        "tc": s_tc,
        "fused": fused,
        "fused_mean_normalized": fused_mean,
        "importance_level": levels,
        "prior_weight": prior,
    }).sort_values("fused_mean_normalized", ascending=False).reset_index(drop=True)
    return PriorResult(prior=prior, table=table)


def save_prior(result: PriorResult, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "process_informed_prior.npy"), result.prior)
    result.table.to_csv(os.path.join(out_dir, "prior_construction.csv"), index=False)
    meta = {
        "fusion": [0.3, 0.5, 0.2],
        "importance_proportions": [0.20, 0.25, 0.25, 0.15, 0.15],
        "importance_multipliers": [1.6, 1.2, 0.8, 0.4, 0.1],
        "variables_are_dropped": False,
    }
    with open(os.path.join(out_dir, "prior_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
