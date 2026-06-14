"""Training loop for the deep-hedging objective.

Implements Section 4.3 of Buehler et al. (2019): minimise the OCE-form
objective

    J(theta, w) = w + E[ ell( -X - w ) ],
    X = -Z + p_0 + (delta^theta . S)_T - C_T(delta^theta)

by stochastic gradient descent (Adam, Kingma & Ba 2015) over a finite sample
``omega_1, ..., omega_N`` with mini-batches of size ``N_batch``.

The auxiliary parameter ``w`` (when applicable) is part of the risk-measure
module and is therefore included automatically in the optimiser's parameter
list.  This is critical: the OCE form is gradient-consistent only when
``w`` moves alongside ``theta``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from tqdm.auto import tqdm


def _select_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


@dataclass
class TrainConfig:
    n_epochs: int = 100
    batch_size: int = 256
    lr: float = 5e-3
    weight_decay: float = 0.0
    device: str = "auto"
    seed: int | None = None
    grad_clip: float | None = None
    log_every: int = 10
    save_every: int = 0                  # 0 = no checkpointing
    checkpoint_dir: str | None = None
    progress: bool = True
    p0: float = 0.0                      # constant cash injection (eq 1)


class Trainer:
    """SGD trainer for a deep-hedging strategy under a chosen risk measure."""

    def __init__(
        self,
        strategy: nn.Module,
        risk_measure: nn.Module,
        cost_fn: nn.Module,
        config: TrainConfig,
    ):
        self.strategy = strategy
        self.risk_measure = risk_measure
        self.cost_fn = cost_fn
        self.config = config
        self.device = _select_device(config.device)

        self.strategy = self.strategy.to(self.device)
        self.risk_measure = self.risk_measure.to(self.device)
        self.cost_fn = self.cost_fn.to(self.device)

        params = (
            list(self.strategy.parameters())
            + list(self.risk_measure.parameters())
        )
        # Risk measure may have no parameters (e.g. EntropicRisk, MeanVariance)
        params = [p for p in params if p.requires_grad]
        self.optimizer = torch.optim.Adam(
            params, lr=config.lr, weight_decay=config.weight_decay
        )

        if config.seed is not None:
            torch.manual_seed(config.seed)

    # ----- core P&L computation ------------------------------------------------

    def terminal_pnl(
        self,
        features: torch.Tensor,
        prices: torch.Tensor,
        payoff: torch.Tensor,
        holdings: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``-Z + p0 + (delta . S)_T - C_T(delta)`` per path.

        Returns ``(pnl, holdings, cost)``.
        """
        if holdings is None:
            holdings = self.strategy(features)
        # trading gains: sum_k delta_k . (S_{k+1} - S_k)
        s_diff = prices[:, 1:, :] - prices[:, :-1, :]
        gains = (holdings * s_diff).sum(dim=(1, 2))
        cost = self.cost_fn.total_cost(holdings, prices)
        pnl = -payoff + self.config.p0 + gains - cost
        return pnl, holdings, cost

    # ----- training loop -------------------------------------------------------

    def fit(
        self,
        features: torch.Tensor,
        prices: torch.Tensor,
        payoff: torch.Tensor,
        validation: dict | None = None,
    ) -> dict:
        cfg = self.config
        N = features.shape[0]
        features = features.to(self.device)
        prices = prices.to(self.device)
        payoff = payoff.to(self.device)
        n_batches = max(1, N // cfg.batch_size)
        history = {"epoch": [], "loss": [], "w": []}
        if validation is not None:
            history["val_loss"] = []

        gen = torch.Generator(device="cpu")
        if cfg.seed is not None:
            gen.manual_seed(cfg.seed)

        if cfg.progress:
            bar = tqdm(range(cfg.n_epochs), desc="train", leave=False)
        else:
            bar = range(cfg.n_epochs)
        for epoch in bar:
            self.strategy.train()
            perm = torch.randperm(N, generator=gen)
            running = 0.0
            for b in range(n_batches):
                idx = perm[b * cfg.batch_size: (b + 1) * cfg.batch_size]
                fb = features[idx]
                pb = prices[idx]
                zb = payoff[idx]
                self.optimizer.zero_grad()
                pnl, _, _ = self.terminal_pnl(fb, pb, zb)
                loss = self.risk_measure(pnl)
                loss.backward()
                if cfg.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        list(self.strategy.parameters())
                        + list(self.risk_measure.parameters()),
                        cfg.grad_clip,
                    )
                self.optimizer.step()
                running += loss.item()
            mean_loss = running / n_batches
            history["epoch"].append(epoch)
            history["loss"].append(mean_loss)
            w_param = getattr(self.risk_measure, "w", None)
            history["w"].append(float(w_param.detach().cpu()) if isinstance(w_param, nn.Parameter) else float("nan"))
            if validation is not None:
                vloss = self.validate(validation)
                history["val_loss"].append(vloss)
                if cfg.progress:
                    bar.set_postfix(loss=mean_loss, val=vloss)
            else:
                if cfg.progress:
                    bar.set_postfix(loss=mean_loss)

            if not cfg.progress and cfg.log_every and (epoch % cfg.log_every == 0 or epoch + 1 == cfg.n_epochs):
                w_val = history["w"][-1]
                print(
                    f"  epoch {epoch+1:3d}/{cfg.n_epochs}  loss={mean_loss:.5f}  w={w_val:.4f}",
                    flush=True,
                )

            if cfg.save_every and (epoch + 1) % cfg.save_every == 0:
                self.save_checkpoint(epoch)
        return history

    @torch.no_grad()
    def validate(self, validation: dict) -> float:
        self.strategy.eval()
        f = validation["features"].to(self.device)
        p = validation["prices"].to(self.device)
        z = validation["payoff"].to(self.device)
        pnl, _, _ = self.terminal_pnl(f, p, z)
        return float(self.risk_measure(pnl).detach().cpu())

    def save_checkpoint(self, epoch: int) -> Path:
        if self.config.checkpoint_dir is None:
            raise ValueError("config.checkpoint_dir must be set to save checkpoints")
        d = Path(self.config.checkpoint_dir)
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"strategy_epoch_{epoch:05d}.pt"
        torch.save(
            {
                "strategy": self.strategy.state_dict(),
                "risk_measure": self.risk_measure.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epoch": epoch,
            },
            path,
        )
        return path


__all__ = ["Trainer", "TrainConfig"]
