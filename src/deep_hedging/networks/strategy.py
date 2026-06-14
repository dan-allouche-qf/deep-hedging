"""Hedging strategy parametrised by a list of per-time-step networks.

Equation (9) of Buehler et al. (2019):

    H_M = {(delta_k)_{k=0..n-1} in H^u : delta_k = F_k(I_0, ..., I_k, delta_{k-1})
                                          for some F_k in NN_{M, r(k+1)+d, d}}

In practice, the article exploits the Markov property of the state and feeds
only the current feature vector ``I_k`` (Section 5.2).  We implement two
variants:

* ``"simpler"``: ``delta_k = F_k(I_k)``
* ``"semi_recurrent"``: ``delta_k = F_k(I_k, delta_{k-1})``

In both cases the n networks have **disjoint parameters**; we wrap them in an
``nn.ModuleList``.  The time-loop runs in Python, while the path dimension is
fully vectorised inside each step.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from deep_hedging.networks.feedforward import FeedForwardBlock


class HedgingStrategy(nn.Module):
    """Sequence of per-step hedging networks.

    Parameters
    ----------
    n_steps : number of trading dates (``n`` in the paper).
    feature_dim : dimension ``r`` of the feature vector ``I_k`` per step.
    d : number of hedging instruments.
    hidden_dims : sizes of the two hidden layers in each step's network.
        The paper uses ``[d + 15, d + 15]`` for the Heston examples and
        ``[20, 20]`` for the S&P500 experiment.
    variant : ``"simpler"`` or ``"semi_recurrent"``.
    normalisation : ``"batch"`` (default, as in the paper), ``"layer"`` or
        ``"none"``.
    """

    def __init__(
        self,
        n_steps: int,
        feature_dim: int,
        d: int,
        hidden_dims: tuple[int, int] = (None, None),  # type: ignore[assignment]
        variant: str = "semi_recurrent",
        normalisation: str = "batch",
    ) -> None:
        super().__init__()
        if variant not in {"simpler", "semi_recurrent"}:
            raise ValueError(f"Unknown variant '{variant}'")
        if hidden_dims == (None, None):
            hidden_dims = (d + 15, d + 15)

        self.n_steps = n_steps
        self.feature_dim = feature_dim
        self.d = d
        self.variant = variant

        in_dim = feature_dim + (d if variant == "semi_recurrent" else 0)
        self.blocks = nn.ModuleList(
            [
                FeedForwardBlock(
                    in_dim=in_dim,
                    out_dim=d,
                    hidden_dims=hidden_dims,
                    normalisation=normalisation,
                )
                for _ in range(n_steps)
            ]
        )

    def forward(
        self, features: torch.Tensor, batch_first: bool = True
    ) -> torch.Tensor:
        """Compute the holdings (delta_k)_{k=0..n-1}.

        Parameters
        ----------
        features : tensor of shape ``(n_paths, n_steps, feature_dim)``
            (or ``(n_steps, n_paths, feature_dim)`` if ``batch_first=False``).
        Returns
        -------
        Tensor of shape ``(n_paths, n_steps, d)`` containing the per-step
        holdings.  ``delta_{-1}`` is fixed to zero (boundary condition).
        """
        if not batch_first:
            features = features.transpose(0, 1)
        n_paths, n_steps, _ = features.shape
        if n_steps != self.n_steps:
            raise ValueError(
                f"feature tensor has {n_steps} time-steps, expected {self.n_steps}"
            )

        out = features.new_zeros((n_paths, n_steps, self.d))
        prev_delta = features.new_zeros((n_paths, self.d))
        for k in range(n_steps):
            i_k = features[:, k, :]
            if self.variant == "semi_recurrent":
                x = torch.cat([i_k, prev_delta], dim=-1)
            else:
                x = i_k
            delta_k = self.blocks[k](x)
            out[:, k, :] = delta_k
            prev_delta = delta_k
        return out


__all__ = ["HedgingStrategy"]
