from __future__ import annotations

import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 4096):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)

def gaussian_prior(L: int, sigma: float, device: torch.device) -> torch.Tensor:
    idx = torch.arange(L, device=device)
    dist2 = (idx[:, None] - idx[None, :]).float() ** 2
    prior = torch.exp(-dist2 / (2 * sigma ** 2))
    prior = prior / (prior.sum(dim=-1, keepdim=True) + 1e-12)
    return prior

class EncoderLayerWithAttn(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.gelu

    def forward(self, src: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_w = self.self_attn(src, src, src, need_weights=True, average_attn_weights=False)
        src2 = self.dropout1(attn_out)
        x = self.norm1(src + src2)
        ff = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x2 = self.dropout2(ff)
        out = self.norm2(x + x2)
        return out, attn_w  # attn_w: (B, H, L, L)

class TransformerAutoEncoder(nn.Module):
    def __init__(self, n_features: int, d_model: int, nhead: int, num_layers: int,
                 dim_feedforward: int, dropout: float):
        super().__init__()
        self.in_proj = nn.Linear(n_features, d_model)
        self.pos = PositionalEncoding(d_model, dropout)
        self.layers = nn.ModuleList([
            EncoderLayerWithAttn(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)
        ])
        self.out_proj = nn.Linear(d_model, n_features)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.pos(self.in_proj(x))
        attn_stack = []
        for layer in self.layers:
            h, attn = layer(h)
            attn_stack.append(attn)
        recon = self.out_proj(h)
        attn_all = torch.stack(attn_stack, dim=0)  # (Lyr,B,H,L,L)
        return recon, attn_all

def prior_kl(attn: torch.Tensor, sigma: float) -> torch.Tensor:
    num_layers, B, H, L, _ = attn.shape
    device = attn.device
    prior = gaussian_prior(L, sigma=sigma, device=device)  # (L,L)
    prior = prior.unsqueeze(0).unsqueeze(0).expand(B, H, L, L)
    P = attn.clamp_min(1e-9)
    Q = prior.clamp_min(1e-9)
    kl = (P * (P.log() - Q.log())).sum(dim=-1).mean()
    return kl


def prior_kl_per_sample(attn: torch.Tensor, sigma: float) -> torch.Tensor:
    """Compute KL(attn || GaussianPrior) per sample.

    This is useful at scoring time (anomaly score component).

    Parameters
    ----------
    attn:
        Attention weights with shape (num_layers, B, H, L, L).
    sigma:
        Gaussian prior width.

    Returns
    -------
    torch.Tensor
        Shape (B,) KL values.
    """
    if attn.dim() != 5:
        raise ValueError(f"Expected attn shape (layers,B,H,L,L); got {tuple(attn.shape)}")
    num_layers, B, H, L, _ = attn.shape
    device = attn.device

    prior = gaussian_prior(L, sigma=sigma, device=device)  # (L,L)
    # Broadcast to (layers,B,H,L,L)
    Q = prior.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(num_layers, B, H, L, L).clamp_min(1e-9)
    P = attn.clamp_min(1e-9)

    # KL over key dimension, then average over layers, heads, and query positions.
    kl = (P * (P.log() - Q.log())).sum(dim=-1)  # (layers,B,H,L)
    kl = kl.mean(dim=(0, 2, 3))  # (B,)
    return kl
