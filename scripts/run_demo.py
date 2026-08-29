"""Run a self-contained synthetic PKG-AD workflow demonstration.

No external dataset is required. This script is intended to demonstrate the method flow,
not to reproduce the numerical tables reported in the manuscript.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import chronological_normal_split, scale_normal_train_val_test
from src.surrogate import Scenario, build_surrogate_pairs
from src.prior import construct_prior, save_prior
from src.model import PKGAD
from src.train_eval import (
    calibrate_threshold,
    interval_variable_contributions,
    score_sequence,
    set_seed,
    strict_point_metrics,
    train_normal_only,
)


def generate_synthetic_process(seed: int = 42, T_normal: int = 1600, T_test: int = 900, D: int = 8):
    rng = np.random.default_rng(seed)

    # Correlated smooth multivariate normal process.
    latent_n = np.zeros(T_normal + T_test, dtype=np.float32)
    noise = rng.normal(0, 0.04, size=T_normal + T_test).astype(np.float32)
    for t in range(1, len(latent_n)):
        latent_n[t] = 0.97 * latent_n[t - 1] + noise[t]

    X = np.zeros((len(latent_n), D), dtype=np.float32)
    for d in range(D):
        local = rng.normal(0, 0.025 + 0.003 * d, size=len(latent_n)).astype(np.float32)
        X[:, d] = 0.45 + (0.08 + 0.01 * d) * latent_n + local

    normal_raw = X[:T_normal]
    test_raw = X[T_normal:].copy()
    labels = np.zeros(T_test, dtype=np.int64)

    # Independent test anomalies for demonstration only.
    test_raw[180:290, [0, 1]] += 0.16
    labels[180:290] = 1
    drift = np.linspace(0, 0.20, 120, dtype=np.float32)[:, None]
    test_raw[470:590, [2, 3]] += drift
    labels[470:590] = 1
    return normal_raw, test_raw, labels, [f"v{i}" for i in range(D)]


def main():
    ap = argparse.ArgumentParser(description="Run a self-contained PKG-AD workflow demonstration.")
    ap.add_argument("--out_dir", default="runs/demo")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="Use 3 epochs for a fast workflow check.")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    normal_raw, test_raw, test_labels, feature_names = generate_synthetic_process(seed=args.seed)
    train_raw, val_raw = chronological_normal_split(normal_raw, train_ratio=0.8)
    train, val, test, _ = scale_normal_train_val_test(train_raw, val_raw, test_raw)

    scenarios = [
        Scenario("demo_bias", "constant_bias", 220, 180, (0, 1), 0.10),
        Scenario("demo_drift", "gradual_drift", 620, 180, (2, 3), 0.12),
        Scenario("demo_fdi", "structured_false_data", 900, 180, (0, 2, 4), 0.10),
    ]
    pairs = build_surrogate_pairs(train, scenarios)

    prior_result = construct_prior(
        normal_reference=train,
        abnormal_pairs=pairs,
        feature_names=feature_names,
        window_length=64,
        stride=1,
        rf_trees=200,
        fusion=(0.3, 0.5, 0.2),
        tc_lambda=1.0,
        random_state=args.seed,
    )
    save_prior(prior_result, args.out_dir)

    model = PKGAD(
        n_variables=len(feature_names),
        base_prior=prior_result.prior,
        hidden_dim=128,
        n_heads=4,
        ff_dim=512,
        n_encoder_layers=2,
        dropout=0.1,
    )

    model, train_info = train_normal_only(
        model,
        train,
        val,
        window_length=64,
        stride=1,
        batch_size=64,
        lr=1e-4,
        max_epochs=3 if args.quick else 200,
        patience=8,
    )

    threshold, val_scores = calibrate_threshold(
        model,
        val,
        rho=0.995,
        kappa=1.0,
        window_length=64,
        stride=1,
    )
    _, _, test_scores = score_sequence(model, test, window_length=64, stride=1)
    metrics = strict_point_metrics(test_labels, test_scores, threshold)
    contrib = interval_variable_contributions(model, test, (180, 290), window_length=64, stride=1)

    torch.save(
        {"model_state": model.state_dict(), "feature_names": feature_names, "prior": prior_result.prior},
        os.path.join(args.out_dir, "pkg_ad_demo_model.pt"),
    )
    np.save(os.path.join(args.out_dir, "validation_point_scores.npy"), val_scores)
    np.save(os.path.join(args.out_dir, "test_point_scores.npy"), test_scores)
    pd.DataFrame({"feature": feature_names, "contribution": contrib}).sort_values(
        "contribution", ascending=False
    ).to_csv(os.path.join(args.out_dir, "demo_interval_contributions.csv"), index=False)

    summary = {
        "purpose": "workflow demonstration only",
        "seed": args.seed,
        "threshold": threshold,
        "metrics_percent": {
            k: (100.0 * v if k in {"F1", "Recall", "AUPRC", "FAR"} else v)
            for k, v in metrics.items()
        },
        "training": {k: v for k, v in train_info.items() if k != "history"},
    }
    with open(os.path.join(args.out_dir, "demo_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
