"""Run the PKG-AD reference workflow on user-provided CSV files.

No dataset is distributed with this repository. The script demonstrates how the workflow can
be connected to compatible multivariate time-series data. If the test file contains a label
column, strict point-level metrics are reported; otherwise only anomaly scores are saved.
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

from src.data import prepare_data
from src.surrogate import Scenario, build_surrogate_pairs
from src.prior import construct_prior, save_prior
from src.model import PKGAD
from src.train_eval import calibrate_threshold, score_sequence, set_seed, strict_point_metrics, train_normal_only


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for key in ["window_length", "stride", "surrogate_scenarios"]:
        if key not in cfg:
            raise ValueError(f"missing config field: {key}")
    return cfg


def parse_scenarios(items: list[dict]) -> list[Scenario]:
    return [
        Scenario(
            name=str(item["name"]),
            kind=str(item["kind"]),
            start=int(item["start"]),
            duration=int(item["duration"]),
            feature_indices=tuple(int(v) for v in item["feature_indices"]),
            magnitude=float(item["magnitude"]),
        )
        for item in items
    ]


def main():
    ap = argparse.ArgumentParser(description="Reference implementation of the PKG-AD workflow for user-provided data.")
    ap.add_argument("--normal_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--label_col", default="label")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    data = prepare_data(args.normal_csv, args.test_csv, args.label_col, train_ratio=0.8)
    scenarios = parse_scenarios(cfg["surrogate_scenarios"])
    pairs = build_surrogate_pairs(data.train_sequence, scenarios)

    L = int(cfg.get("window_length", 64))
    stride = int(cfg.get("stride", 1))

    prior_result = construct_prior(
        normal_reference=data.train_sequence,
        abnormal_pairs=pairs,
        feature_names=data.feature_names,
        window_length=L,
        stride=stride,
        rf_trees=200,
        fusion=(0.3, 0.5, 0.2),
        tc_lambda=1.0,
        random_state=args.seed,
    )
    save_prior(prior_result, args.out_dir)

    model = PKGAD(
        n_variables=len(data.feature_names),
        base_prior=prior_result.prior,
        hidden_dim=128,
        n_heads=4,
        ff_dim=512,
        n_encoder_layers=2,
        dropout=0.1,
    )
    model, train_info = train_normal_only(
        model,
        data.train_sequence,
        data.val_sequence,
        window_length=L,
        stride=stride,
        batch_size=64,
        lr=1e-4,
        max_epochs=int(cfg.get("max_epochs", 200)),
        patience=8,
        device=cfg.get("device"),
    )

    threshold, val_point = calibrate_threshold(
        model,
        data.val_sequence,
        rho=0.995,
        kappa=1.0,
        window_length=L,
        stride=stride,
    )
    _, _, test_point = score_sequence(model, data.test_sequence, window_length=L, stride=stride)

    torch.save(
        {"model_state": model.state_dict(), "feature_names": data.feature_names, "prior": prior_result.prior},
        os.path.join(args.out_dir, "pkg_ad_reference_model.pt"),
    )
    np.save(os.path.join(args.out_dir, "validation_point_scores.npy"), val_point)
    np.save(os.path.join(args.out_dir, "test_point_scores.npy"), test_point)

    score_df = pd.DataFrame({"score": test_point})
    if data.test_labels is not None:
        score_df["label"] = data.test_labels
    score_df.to_csv(os.path.join(args.out_dir, "test_point_scores.csv"), index=False)

    summary = {
        "seed": args.seed,
        "threshold": threshold,
        "training": {k: v for k, v in train_info.items() if k != "history"},
    }
    if data.test_labels is not None:
        metrics = strict_point_metrics(data.test_labels, test_point, threshold)
        summary["metrics_percent"] = {
            k: (100.0 * v if k in {"F1", "Recall", "AUPRC", "FAR"} else v)
            for k, v in metrics.items()
        }

    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
