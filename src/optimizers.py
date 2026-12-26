"""First-order optimizers implemented from scratch in float64.

Supports 7 canonical first-order methods:
  1. gd       : Gradient Descent / SGD
  2. polyak   : Polyak Heavy-Ball Momentum
  3. nag      : Nesterov Accelerated Gradient (PyTorch / Sutskever lookahead equivalent;
                strictly 1 gradient evaluation per step)
  4. adagrad  : AdaGrad (Duchi et al., 2011)
  5. rmsprop  : RMSProp (Tieleman & Hinton, 2012)
  6. adam     : Adam with initialization bias correction (Kingma & Ba, 2015)
  7. adamw    : Adam with decoupled weight decay (Loshchilov & Hutter, 2019)

Mathematical note on NAG equivalence:
  With lookahead iterate y_t = x_t - lr * beta * v_t (and v_0 = 0 => y_0 = x_0),
  the classic Sutskever lookahead update:
      g_look = grad f(x_t - lr * beta * v_t)
      v_{t+1} = beta * v_t + g_look
      x_{t+1} = x_t - lr * v_{t+1}
  rewrites algebraically in terms of y_t as:
      v_{t+1} = beta * v_t + grad f(y_t)
      y_{t+1} = y_t - lr * (grad f(y_t) + beta * v_{t+1})
  which uses strictly ONE gradient evaluation per step, preserves exact rotational
  equivariance, and matches torch.optim.SGD(momentum=beta, nesterov=True) to ~1e-15.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
import numpy as np


@dataclass
class OptimizerConfig:
    """Hyperparameter specification for a single optimizer configuration."""

    name: str
    lr: float
    beta: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0
    config_id: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "optimizer": self.name,
            "config_id": int(self.config_id),
            "lr": float(self.lr),
            "beta1": float(self.beta if self.name in ("polyak", "nag") else self.beta1),
            "beta2": float(self.beta2),
            "eps": float(self.eps),
            "wd": float(self.weight_decay),
        }


class BaseOptimizer:
    """Minimal stateful float64 optimizer interface."""

    def __init__(self, dim: int, cfg: OptimizerConfig):
        self.dim = int(dim)
        self.cfg = cfg
        self.t = 0

    def step(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class GDOptimizer(BaseOptimizer):
    def step(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        self.t += 1
        return (x - self.cfg.lr * g).astype(np.float64)


class PolyakMomentumOptimizer(BaseOptimizer):
    def __init__(self, dim: int, cfg: OptimizerConfig):
        super().__init__(dim, cfg)
        self.v = np.zeros(self.dim, dtype=np.float64)

    def step(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        self.t += 1
        if self.t == 1:
            self.v = g.astype(np.float64).copy()
        else:
            self.v = self.cfg.beta * self.v + g
        return (x - self.cfg.lr * self.v).astype(np.float64)


class NesterovMomentumOptimizer(BaseOptimizer):
    """Sutskever/PyTorch lookahead-reparameterized NAG (1 grad eval / step)."""

    def __init__(self, dim: int, cfg: OptimizerConfig):
        super().__init__(dim, cfg)
        self.v = np.zeros(self.dim, dtype=np.float64)

    def step(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        self.t += 1
        if self.t == 1:
            self.v = g.astype(np.float64).copy()
        else:
            self.v = self.cfg.beta * self.v + g
        d_p = g + self.cfg.beta * self.v
        return (x - self.cfg.lr * d_p).astype(np.float64)


class AdaGradOptimizer(BaseOptimizer):
    def __init__(self, dim: int, cfg: OptimizerConfig):
        super().__init__(dim, cfg)
        self.G = np.zeros(self.dim, dtype=np.float64)

    def step(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        self.t += 1
        self.G = self.G + g * g
        return (x - self.cfg.lr * g / (np.sqrt(self.G) + self.cfg.eps)).astype(
            np.float64
        )


class RMSPropOptimizer(BaseOptimizer):
    def __init__(self, dim: int, cfg: OptimizerConfig):
        super().__init__(dim, cfg)
        self.s = np.zeros(self.dim, dtype=np.float64)

    def step(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        self.t += 1
        b2 = self.cfg.beta2
        self.s = b2 * self.s + (1.0 - b2) * (g * g)
        return (x - self.cfg.lr * g / (np.sqrt(self.s) + self.cfg.eps)).astype(
            np.float64
        )


class AdamOptimizer(BaseOptimizer):
    def __init__(self, dim: int, cfg: OptimizerConfig):
        super().__init__(dim, cfg)
        self.m = np.zeros(self.dim, dtype=np.float64)
        self.s = np.zeros(self.dim, dtype=np.float64)

    def step(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        self.t += 1
        b1, b2 = self.cfg.beta1, self.cfg.beta2
        self.m = b1 * self.m + (1.0 - b1) * g
        self.s = b2 * self.s + (1.0 - b2) * (g * g)
        m_hat = self.m / (1.0 - (b1 ** self.t))
        s_hat = self.s / (1.0 - (b2 ** self.t))
        return (x - self.cfg.lr * m_hat / (np.sqrt(s_hat) + self.cfg.eps)).astype(
            np.float64
        )


class AdamWOptimizer(BaseOptimizer):
    """Adam with decoupled weight decay (Loshchilov & Hutter, ICLR 2019)."""

    def __init__(self, dim: int, cfg: OptimizerConfig):
        super().__init__(dim, cfg)
        self.m = np.zeros(self.dim, dtype=np.float64)
        self.s = np.zeros(self.dim, dtype=np.float64)

    def step(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        self.t += 1
        b1, b2 = self.cfg.beta1, self.cfg.beta2
        x_decayed = x * (1.0 - self.cfg.lr * self.cfg.weight_decay)
        self.m = b1 * self.m + (1.0 - b1) * g
        self.s = b2 * self.s + (1.0 - b2) * (g * g)
        m_hat = self.m / (1.0 - (b1 ** self.t))
        s_hat = self.s / (1.0 - (b2 ** self.t))
        return (
            x_decayed - self.cfg.lr * m_hat / (np.sqrt(s_hat) + self.cfg.eps)
        ).astype(np.float64)


OPTIMIZER_REGISTRY = {
    "gd": GDOptimizer,
    "polyak": PolyakMomentumOptimizer,
    "nag": NesterovMomentumOptimizer,
    "adagrad": AdaGradOptimizer,
    "rmsprop": RMSPropOptimizer,
    "adam": AdamOptimizer,
    "adamw": AdamWOptimizer,
}


def make_optimizer(dim: int, cfg: OptimizerConfig) -> BaseOptimizer:
    key = cfg.name.strip().lower()
    if key not in OPTIMIZER_REGISTRY:
        raise ValueError(f"Unknown optimizer: {cfg.name!r}")
    return OPTIMIZER_REGISTRY[key](dim=dim, cfg=cfg)
