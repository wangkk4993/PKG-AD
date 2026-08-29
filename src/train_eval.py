"""Normal-only training, threshold calibration, scoring, and evaluation for PKG-AD."""
from __future__ import annotations

import copy
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, recall_score

from .data import make_windows, point_scores_from_window_scores
from .model import PKGAD, prior_weighted_reconstruction_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_normal_only(
    model: PKGAD,
    train_sequence: np.ndarray,
    val_sequence: np.ndarray,
    window_length: int = 64,
    stride: int = 1,
    batch_size: int = 64,
    lr: float = 1e-4,
    max_epochs: int = 200,
    patience: int = 8,
    device: str | None = None,
) -> tuple[PKGAD, dict]:
    """Train the detector exclusively on normal training windows."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    tr, _ = make_windows(train_sequence, window_length, stride)
    va, _ = make_windows(val_sequence, window_length, stride)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(tr)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(va)), batch_size=batch_size, shuffle=False)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_state = None
    best_val = float("inf")
    bad_epochs = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_losses = []
        for (xb,) in train_loader:
            xb = xb.to(device)
            recon, _ = model(xb)
            loss = prior_weighted_reconstruction_loss(xb, recon, model.base_prior).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_losses.append(float(loss.detach().cpu()))

        model.eval()
        va_losses = []
        with torch.no_grad():
            for (xb,) in val_loader:
                xb = xb.to(device)
                recon, _ = model(xb)
                va_losses.extend(
                    prior_weighted_reconstruction_loss(xb, recon, model.base_prior).cpu().numpy().tolist()
                )

        val_loss = float(np.mean(va_losses))
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(tr_losses)),
            "val_loss": val_loss,
        })

        if val_loss < best_val - 1e-10:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, {
        "best_val_loss": best_val,
        "epochs": len(history),
        "history": history,
        "device": device,
    }


def score_sequence(
    model: PKGAD,
    sequence: np.ndarray,
    window_length: int = 64,
    stride: int = 1,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute window scores and Eq. (16) point-level scores."""
    device = next(model.parameters()).device
    windows, starts = make_windows(sequence, window_length, stride)
    loader = DataLoader(TensorDataset(torch.from_numpy(windows)), batch_size=batch_size, shuffle=False)

    scores = []
    model.eval()
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            recon, _ = model(xb)
            scores.extend(
                prior_weighted_reconstruction_loss(xb, recon, model.base_prior).cpu().numpy().tolist()
            )

    window_scores = np.asarray(scores, dtype=np.float64)
    point_scores = point_scores_from_window_scores(
        window_scores,
        starts,
        len(sequence),
        window_length,
    )
    return window_scores, starts, point_scores


def calibrate_threshold(
    model: PKGAD,
    val_sequence: np.ndarray,
    rho: float = 0.995,
    kappa: float = 1.0,
    **score_kwargs,
) -> tuple[float, np.ndarray]:
    """Eq. (17): calibrate the threshold using normal validation data only."""
    _, _, point = score_sequence(model, val_sequence, **score_kwargs)
    valid = point[np.isfinite(point)]
    if len(valid) == 0:
        raise RuntimeError("no validation point scores were produced")
    q = float(np.quantile(valid, rho))
    return float(kappa) * q, point


def strict_point_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Strict point-level metrics without point adjustment."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(scores)
    y = labels[mask]
    s = scores[mask]
    pred = (s > threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    far = fp / max(fp + tn, 1)
    return {
        "F1": float(f1_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "AUPRC": float(average_precision_score(y, s)),
        "FAR": float(far),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "n_points": int(len(y)),
    }


def interval_variable_contributions(
    model: PKGAD,
    sequence: np.ndarray,
    interval: tuple[int, int],
    window_length: int = 64,
    stride: int = 1,
    batch_size: int = 256,
) -> np.ndarray:
    """Eq. (18): auxiliary variable contribution for interval [start, end)."""
    device = next(model.parameters()).device
    windows, starts = make_windows(sequence, window_length, stride)
    loader = DataLoader(TensorDataset(torch.from_numpy(windows)), batch_size=batch_size, shuffle=False)

    all_e2 = []
    model.eval()
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            recon, _ = model(xb)
            all_e2.append(((xb - recon) ** 2).cpu().numpy())

    e2 = np.concatenate(all_e2, axis=0)
    a, b = map(int, interval)
    numerator = np.zeros(model.n_variables, dtype=np.float64)
    prior = model.base_prior.detach().cpu().numpy()

    for wi, start in enumerate(starts):
        positions = np.arange(start, start + window_length)
        local = np.where((positions >= a) & (positions < b))[0]
        if len(local):
            numerator += (e2[wi, local] * prior[None, :]).sum(axis=0)

    return numerator / (float(numerator.sum()) + 1e-8)
