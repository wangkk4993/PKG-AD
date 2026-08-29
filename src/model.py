"""PKG-AD multi-stage process-knowledge-guided reconstruction detector.

Manuscript correspondence:
- Eq. (9): input-level prior weighting (IW);
- Eqs. (10)-(13): representation-level prior-guided attention weighting (AW);
- Eq. (14): objective-level prior-weighted reconstruction loss (EW).
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(1)].unsqueeze(0).to(dtype=x.dtype, device=x.device)


class PriorGuidedMultiheadAttention(nn.Module):
    """Multi-head self-attention with process-prior-guided head-output modulation."""
    def __init__(self, d_model: int, n_heads: int, n_variables: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Eq. (10): learnable D x N_h prior-to-head projection.
        self.P = nn.Parameter(torch.zeros(n_variables, n_heads))
        nn.init.normal_(self.P, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, base_prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head), dim=-1)
        heads = torch.matmul(self.dropout(attn), v)

        # Eq. (11): normalized prior -> attention-head guidance.
        w_bar = base_prior / (base_prior.sum() + 1e-12)
        P_tilde = torch.softmax(self.P, dim=1)
        omega_att = self.n_heads * torch.softmax(P_tilde.transpose(0, 1) @ w_bar, dim=0)

        # Eq. (12): modulate head outputs; Eq. (13): concatenate/project.
        heads = heads * omega_att.view(1, self.n_heads, 1, 1)
        merged = heads.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.out(merged), omega_att


class PriorGuidedEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_variables: int, ff_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.attn = PriorGuidedMultiheadAttention(d_model, n_heads, n_variables, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, omega = self.attn(x, prior)
        x = self.norm1(x + self.drop(a))
        x = self.norm2(x + self.ff(x))
        return x, omega


class PKGAD(nn.Module):
    def __init__(
        self,
        n_variables: int,
        base_prior,
        hidden_dim: int = 128,
        n_heads: int = 4,
        ff_dim: int = 512,
        n_encoder_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        prior = torch.as_tensor(base_prior, dtype=torch.float32)
        if prior.ndim != 1 or prior.numel() != n_variables:
            raise ValueError("base_prior must contain one value per process variable")
        self.register_buffer("base_prior", prior)
        self.n_variables = n_variables

        # Local feature extraction: Conv1D(64) -> pool -> Conv1D(128) -> pool.
        self.local = nn.Sequential(
            nn.Conv1d(n_variables, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),
        )

        self.embed = nn.Linear(128, hidden_dim)
        self.pos = SinusoidalPositionalEncoding(hidden_dim)
        self.encoders = nn.ModuleList([
            PriorGuidedEncoderLayer(hidden_dim, n_heads, n_variables, ff_dim, dropout)
            for _ in range(n_encoder_layers)
        ])

        # Reconstruction learning: temporal upsampling L/4 -> L/2 -> L.
        self.dec1 = nn.Conv1d(hidden_dim, 128, kernel_size=3, padding=1)
        self.dec2 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
        self.out = nn.Conv1d(64, n_variables, kernel_size=1)

    def input_guidance(self) -> torch.Tensor:
        """Eq. (9): unit-mean input guidance weights."""
        return self.base_prior / (self.base_prior.mean() + 1e-12)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # Input-level guidance (IW).
        x_weighted = x * self.input_guidance().view(1, 1, -1)

        # Local feature extraction.
        h = self.local(x_weighted.transpose(1, 2)).transpose(1, 2)
        h = self.pos(self.embed(h))

        # Representation-level prior-guided attention (AW).
        omegas = []
        for layer in self.encoders:
            h, omega = layer(h, self.base_prior)
            omegas.append(omega)

        # Reconstruction learning.
        h = h.transpose(1, 2)
        h = F.interpolate(h, scale_factor=2, mode="linear", align_corners=False)
        h = F.relu(self.dec1(h))
        h = F.interpolate(h, scale_factor=2, mode="linear", align_corners=False)
        h = F.relu(self.dec2(h))
        recon = self.out(h).transpose(1, 2)
        recon = recon[:, :x.size(1), :]
        return recon, omegas


def prior_weighted_reconstruction_loss(
    x: torch.Tensor,
    recon: torch.Tensor,
    base_prior: torch.Tensor,
) -> torch.Tensor:
    """Eq. (14): prior-weighted reconstruction loss for each window."""
    e2 = (x - recon) ** 2
    omega = base_prior.view(1, 1, -1)
    L = x.size(1)
    Omega = base_prior.sum() + 1e-12
    return (e2 * omega).sum(dim=(1, 2)) / (L * Omega)
