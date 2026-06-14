"""Per-time-step feed-forward block.

Section 5.1 of Buehler et al. (2019): each network ``F^{theta_k}`` is a
feed-forward net with ``L = 3`` (two hidden layers and an output layer),
``N_0 = 2d`` (input is ``(I_k, delta_{k-1})`` for the semi-recurrent variant),
``N_1 = N_2 = d + 15`` for the Heston examples (``= 20`` for the S&P500
experiment), ``N_3 = d``, ReLU activation and **batch normalisation applied
right before each activation**.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


class FeedForwardBlock(nn.Module):
    """Stack ``Linear -> Norm -> Activation`` blocks ending in a plain Linear.

    Parameters
    ----------
    in_dim : input feature dimension.
    out_dim : output dimension (=d, the number of hedging instruments).
    hidden_dims : widths of the hidden layers.
    normalisation : one of ``"batch"``, ``"layer"`` or ``"none"``.  ``"batch"``
        reproduces the article; ``"layer"`` is provided for sensitivity checks.
    activation : the non-linearity to apply after each normalisation.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: Sequence[int],
        normalisation: str = "batch",
        activation: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        if normalisation not in {"batch", "layer", "none"}:
            raise ValueError(f"Unknown normalisation '{normalisation}'")

        layers: list[nn.Module] = []
        prev = in_dim
        for width in hidden_dims:
            layers.append(nn.Linear(prev, width))
            if normalisation == "batch":
                # BatchNorm with ``track_running_stats=False`` so the same
                # batch-statistic normalisation is used in train and eval mode.
                # This is essential for the semi-recurrent architecture, where
                # the cascade of per-step networks makes the running statistics
                # an unreliable proxy of the true converged distribution.
                layers.append(
                    nn.BatchNorm1d(width, track_running_stats=False)
                )
            elif normalisation == "layer":
                layers.append(nn.LayerNorm(width))
            layers.append(activation())
            prev = width
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.0, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


__all__ = ["FeedForwardBlock"]
