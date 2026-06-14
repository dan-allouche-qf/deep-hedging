"""Tests for the hedging-strategy networks.

These cover the shape contracts and gradient-flow properties of the three
network families: ``FeedForwardBlock``, ``HedgingStrategy`` (simpler and
semi-recurrent), and ``RecurrentHedgingStrategy`` (LSTM and GRU cells).
"""
from __future__ import annotations

import pytest
import torch

from deep_hedging.networks import (
    AttentionHedgingStrategy,
    FeedForwardBlock,
    HedgingStrategy,
    RecurrentHedgingStrategy,
)


def test_feedforward_block_output_shape():
    """FFN maps (batch, in_dim) to (batch, out_dim)."""
    block = FeedForwardBlock(in_dim=3, out_dim=2, hidden_dims=(8, 8))
    x = torch.randn(16, 3)
    y = block(x)
    assert y.shape == (16, 2)


def test_feedforward_block_supports_layer_norm():
    """``normalisation='layer'`` is a valid alternative to BatchNorm."""
    block = FeedForwardBlock(in_dim=3, out_dim=2, hidden_dims=(8,), normalisation="layer")
    y = block(torch.randn(4, 3))
    assert y.shape == (4, 2)


def test_feedforward_block_rejects_unknown_normalisation():
    with pytest.raises(ValueError):
        FeedForwardBlock(in_dim=2, out_dim=1, hidden_dims=(4,), normalisation="batchish")


def test_simpler_strategy_shapes_and_gradients():
    """Simpler strategy output is (N, T, d); every block has non-zero grads."""
    n_paths, n_steps, feature_dim, d = 64, 6, 2, 2
    torch.manual_seed(0)
    strat = HedgingStrategy(n_steps=n_steps, feature_dim=feature_dim, d=d, variant="simpler")
    features = torch.randn(n_paths, n_steps, feature_dim)
    out = strat(features)
    assert out.shape == (n_paths, n_steps, d)
    loss = (out**2).sum()
    loss.backward()
    for k, block in enumerate(strat.blocks):
        grads = [p.grad.abs().sum().item() for p in block.parameters() if p.grad is not None]
        assert all(g >= 0 for g in grads)
        # At least one parameter in each block has received a gradient
        assert any(g > 0 for g in grads), f"block {k} has zero gradient"


def test_semi_recurrent_propagates_through_time():
    """Semi-recurrent: gradient on the final-step delta should reach block 0."""
    n_paths, n_steps, feature_dim, d = 32, 4, 1, 1
    torch.manual_seed(0)
    strat = HedgingStrategy(n_steps=n_steps, feature_dim=feature_dim, d=d, variant="semi_recurrent")
    features = torch.randn(n_paths, n_steps, feature_dim)
    out = strat(features)
    # Only the final-step holding is differentiated
    final_loss = (out[:, -1, :]**2).sum()
    final_loss.backward()
    grad_block0 = sum(
        p.grad.abs().sum().item() for p in strat.blocks[0].parameters() if p.grad is not None
    )
    # Through the recurrent chain, block 0 must contribute non-zero grads
    assert grad_block0 > 0, "semi-recurrent chain failed to propagate gradient"


def test_recurrent_lstm_shape():
    """LSTM-cell strategy returns (N, T, d) with shared weights."""
    n_paths, n_steps, feature_dim, d = 32, 5, 2, 2
    torch.manual_seed(0)
    strat = RecurrentHedgingStrategy(
        n_steps=n_steps, feature_dim=feature_dim, d=d, hidden_size=8, cell_type="lstm"
    )
    out = strat(torch.randn(n_paths, n_steps, feature_dim))
    assert out.shape == (n_paths, n_steps, d)


def test_recurrent_gru_shape():
    n_paths, n_steps, feature_dim, d = 32, 5, 2, 2
    torch.manual_seed(0)
    strat = RecurrentHedgingStrategy(
        n_steps=n_steps, feature_dim=feature_dim, d=d, hidden_size=8, cell_type="gru"
    )
    out = strat(torch.randn(n_paths, n_steps, feature_dim))
    assert out.shape == (n_paths, n_steps, d)


def test_hedging_strategy_rejects_wrong_n_steps():
    """Strategy errors out if the feature tensor has the wrong number of steps."""
    strat = HedgingStrategy(n_steps=5, feature_dim=2, d=1, variant="simpler")
    with pytest.raises(ValueError):
        strat(torch.randn(4, 3, 2))   # 3 steps instead of 5


def test_attention_strategy_shape():
    """Causal-attention strategy returns (N, T, d)."""
    torch.manual_seed(0)
    strat = AttentionHedgingStrategy(n_steps=7, feature_dim=2, d=2)
    out = strat(torch.randn(16, 7, 2))
    assert out.shape == (16, 7, 2)


def test_attention_strategy_is_causal():
    """Holdings at step k must not depend on features at steps > k
    (the strategy must remain adapted to the filtration)."""
    torch.manual_seed(0)
    strat = AttentionHedgingStrategy(n_steps=10, feature_dim=2, d=1)
    strat.eval()
    x = torch.randn(32, 10, 2)
    x_pert = x.clone()
    x_pert[:, 6:, :] += 5.0   # perturb the future only
    with torch.no_grad():
        a, b = strat(x), strat(x_pert)
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-5)
    assert not torch.allclose(a[:, 6:], b[:, 6:])


def test_attention_strategy_rejects_wrong_n_steps():
    strat = AttentionHedgingStrategy(n_steps=5, feature_dim=2, d=1)
    with pytest.raises(ValueError):
        strat(torch.randn(4, 3, 2))
