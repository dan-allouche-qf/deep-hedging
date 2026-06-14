"""Tests for the trainer.

We use the smallest possible synthetic setting that exercises the full
``Trainer`` path: a 1-step, 1-asset, frictionless market with a known optimal
hedge. Under MSE loss the optimal holding is the regression slope of the
payoff on the price increment; the trained network should approach the
no-hedge MSE upper bound.
"""
from __future__ import annotations

from pathlib import Path

import torch

from deep_hedging.costs import NoCost
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR, MeanVariance
from deep_hedging.training import TrainConfig, Trainer


def _toy_market(n_paths: int = 2048, seed: int = 0):
    """One-step, one-asset frictionless market with a noisy linear payoff."""
    g = torch.Generator().manual_seed(seed)
    s0 = torch.full((n_paths, 1, 1), 100.0)
    delta_s = torch.randn(n_paths, 1, 1, generator=g)
    s1 = s0 + delta_s
    prices = torch.cat([s0, s1], dim=1)                        # (N, 2, 1)
    payoff = (delta_s.squeeze(-1).squeeze(-1) + 0.3 * torch.randn(n_paths, generator=g))
    features = torch.log(s0)                                    # (N, 1, 1) ~ log S_0
    return features, prices, payoff


def test_trainer_descends_under_mse():
    """Adam on a one-step linear hedge reduces MSE below the no-hedge baseline."""
    feats, prices, payoff = _toy_market(seed=42)
    no_hedge_mse = float((payoff**2).mean())

    torch.manual_seed(0)
    strat = HedgingStrategy(n_steps=1, feature_dim=1, d=1, variant="simpler")
    risk = MeanVariance()
    cfg = TrainConfig(n_epochs=12, batch_size=256, lr=1e-2, device="cpu",
                      seed=0, progress=False, log_every=0)
    trainer = Trainer(strat, risk, NoCost(), cfg)
    history = trainer.fit(feats, prices, payoff)

    final = history["loss"][-1]
    assert final < no_hedge_mse * 0.5, (final, no_hedge_mse)
    # Loss should monotonically decrease on average
    assert history["loss"][-1] < history["loss"][0]


def test_trainer_optimises_cvar_w_jointly():
    """Joint OCE optimisation: w drifts from 0 towards the empirical alpha-VaR."""
    feats, prices, payoff = _toy_market(seed=11)
    torch.manual_seed(0)
    strat = HedgingStrategy(n_steps=1, feature_dim=1, d=1, variant="simpler")
    risk = CVaR(alpha=0.95)
    cfg = TrainConfig(n_epochs=20, batch_size=256, lr=5e-3, device="cpu",
                      seed=0, progress=False, log_every=0)
    trainer = Trainer(strat, risk, NoCost(), cfg)
    history = trainer.fit(feats, prices, payoff)
    w_initial = history["w"][0]
    w_final = history["w"][-1]
    assert abs(w_initial) < 0.2, w_initial
    assert abs(w_final) > 0.2, (w_initial, w_final)


def test_trainer_grad_clip_does_not_diverge():
    """With ``grad_clip`` set, Adam stays finite even on a very aggressive lr."""
    feats, prices, payoff = _toy_market(seed=3)
    torch.manual_seed(0)
    strat = HedgingStrategy(n_steps=1, feature_dim=1, d=1, variant="simpler")
    risk = MeanVariance()
    cfg = TrainConfig(n_epochs=5, batch_size=256, lr=5e-1, grad_clip=0.1,
                      device="cpu", seed=0, progress=False, log_every=0)
    trainer = Trainer(strat, risk, NoCost(), cfg)
    history = trainer.fit(feats, prices, payoff)
    for loss in history["loss"]:
        assert torch.isfinite(torch.tensor(loss)), history["loss"]


def test_trainer_checkpoint_roundtrip(tmp_path: Path):
    """Saved checkpoint restores strategy weights bit-for-bit."""
    feats, prices, payoff = _toy_market(seed=5)
    torch.manual_seed(0)
    strat = HedgingStrategy(n_steps=1, feature_dim=1, d=1, variant="simpler")
    risk = MeanVariance()
    cfg = TrainConfig(n_epochs=3, batch_size=256, lr=5e-3, save_every=3,
                      checkpoint_dir=str(tmp_path), device="cpu", seed=0,
                      progress=False, log_every=0)
    trainer = Trainer(strat, risk, NoCost(), cfg)
    trainer.fit(feats, prices, payoff)
    ckpt_files = sorted(tmp_path.glob("strategy_epoch_*.pt"))
    assert ckpt_files, "no checkpoint was saved"
    state = torch.load(ckpt_files[-1], weights_only=False)
    for k, v in strat.state_dict().items():
        assert torch.equal(state["strategy"][k], v), k


def test_validate_returns_scalar_loss():
    """``Trainer.validate`` returns a finite scalar on an OOS batch."""
    feats, prices, payoff = _toy_market(seed=9)
    torch.manual_seed(0)
    strat = HedgingStrategy(n_steps=1, feature_dim=1, d=1, variant="simpler")
    risk = MeanVariance()
    cfg = TrainConfig(n_epochs=2, batch_size=256, lr=5e-3, device="cpu",
                      seed=0, progress=False, log_every=0)
    trainer = Trainer(strat, risk, NoCost(), cfg)
    trainer.fit(feats[:1024], prices[:1024], payoff[:1024])
    val = trainer.validate({"features": feats[1024:], "prices": prices[1024:], "payoff": payoff[1024:]})
    assert isinstance(val, float)
    assert torch.isfinite(torch.tensor(val))
