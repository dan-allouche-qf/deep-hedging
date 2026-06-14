"""Fully recurrent hedging strategy (extension).

The semi-recurrent architecture of the paper has disjoint parameters at each
time-step; this module implements a *true* recurrent counterpart - either
LSTM- or GRU-cell based - with **shared parameters across time**.  This is
used in the extension comparing classical RNNs to the paper's design.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RecurrentHedgingStrategy(nn.Module):
    """LSTM/GRU-cell hedging strategy with shared weights across time."""

    def __init__(
        self,
        n_steps: int,
        feature_dim: int,
        d: int,
        hidden_size: int = 32,
        cell_type: str = "lstm",
    ) -> None:
        super().__init__()
        if cell_type not in {"lstm", "gru"}:
            raise ValueError(f"Unknown cell_type '{cell_type}'")
        self.n_steps = n_steps
        self.feature_dim = feature_dim
        self.d = d
        self.hidden_size = hidden_size
        self.cell_type = cell_type

        in_dim = feature_dim + d  # feeds previous delta as well
        if cell_type == "lstm":
            self.cell = nn.LSTMCell(in_dim, hidden_size)
        else:
            self.cell = nn.GRUCell(in_dim, hidden_size)
        self.head = nn.Linear(hidden_size, d)

    def forward(
        self, features: torch.Tensor, batch_first: bool = True
    ) -> torch.Tensor:
        if not batch_first:
            features = features.transpose(0, 1)
        n_paths, n_steps, _ = features.shape
        if n_steps != self.n_steps:
            raise ValueError(
                f"feature tensor has {n_steps} time-steps, expected {self.n_steps}"
            )

        h = features.new_zeros((n_paths, self.hidden_size))
        c = features.new_zeros((n_paths, self.hidden_size)) if self.cell_type == "lstm" else None
        prev_delta = features.new_zeros((n_paths, self.d))
        out = features.new_zeros((n_paths, n_steps, self.d))
        for k in range(n_steps):
            x = torch.cat([features[:, k, :], prev_delta], dim=-1)
            if self.cell_type == "lstm":
                h, c = self.cell(x, (h, c))
            else:
                h = self.cell(x, h)
            delta_k = self.head(h)
            out[:, k, :] = delta_k
            prev_delta = delta_k
        return out


__all__ = ["RecurrentHedgingStrategy"]
