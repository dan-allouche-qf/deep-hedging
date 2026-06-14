"""Causal-attention hedging strategy (extension).

A third point in the architecture-design space of Extension 1, between
the article's per-step networks (disjoint parameters, no cross-time
information flow except through ``delta_{k-1}``) and the LSTM/GRU cells
(shared parameters, sequential hidden state): a Transformer encoder with
a causal attention mask shares parameters across time *and* lets step
``k`` attend directly to every earlier observation, with no recurrent
bottleneck and no previous-holding input.

The causal mask is essential: holdings at step ``k`` may only depend on
information available at ``t_k`` (the strategy must remain adapted to
the filtration), so attention is restricted to positions ``<= k``.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AttentionHedgingStrategy(nn.Module):
    """Causal Transformer-encoder hedging strategy, shared across time."""

    def __init__(
        self,
        n_steps: int,
        feature_dim: int,
        d: int,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_feedforward: int = 64,
    ) -> None:
        super().__init__()
        self.n_steps = n_steps
        self.feature_dim = feature_dim
        self.d = d
        self.d_model = d_model

        self.embed = nn.Linear(feature_dim, d_model)
        # Learned positional embedding: the trading date k is genuine
        # information (time-to-maturity drives the optimal hedge).
        self.pos = nn.Parameter(torch.zeros(n_steps, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, d)
        # Upper-triangular -inf mask: position k attends to positions <= k.
        self.register_buffer(
            "causal_mask",
            nn.Transformer.generate_square_subsequent_mask(n_steps),
            persistent=False,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        n_paths, n_steps, _ = features.shape
        if n_steps != self.n_steps:
            raise ValueError(
                f"feature tensor has {n_steps} time-steps, expected {self.n_steps}"
            )
        x = self.embed(features) + self.pos.unsqueeze(0)
        x = self.encoder(x, mask=self.causal_mask, is_causal=True)
        return self.head(x)


__all__ = ["AttentionHedgingStrategy"]
