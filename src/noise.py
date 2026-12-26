"""Controlled synthetic isotropic Gaussian gradient noise (Block 2).

Model:
    g_tilde_t = grad f(x_t) + xi_t,    xi_t ~ N(0, sigma^2 I_d)
    sigma = rho * ||grad f(x_0)||_2 / sqrt(d)

Guarantees sqrt(E[||xi_t||_2^2]) = rho * ||grad f(x_0)||_2 independently of dimension d.
NOTE: Explicitly distinct from state-dependent / anisotropic / heavy-tailed mini-batch
noise observed in real ML workloads (Block 4).
"""

from __future__ import annotations

from typing import Optional
import numpy as np


class IsotropicGaussianNoise:
    """Dimension-normalized isotropic Gaussian gradient noise generator."""

    def __init__(
        self,
        dim: int,
        rho: float,
        grad_x0_norm: float,
        seed: int = 0,
        rotation_matrix: Optional[np.ndarray] = None,
    ):
        self.dim = int(dim)
        self.rho = float(rho)
        self.grad_x0_norm = float(grad_x0_norm)
        self.seed = int(seed)
        self.sigma = (
            (self.rho * self.grad_x0_norm) / np.sqrt(float(self.dim))
            if self.rho > 0.0
            else 0.0
        )
        self.rng = np.random.default_rng(self.seed)
        self.rotation_matrix = (
            np.asarray(rotation_matrix, dtype=np.float64)
            if rotation_matrix is not None
            else None
        )

    def sample(self) -> np.ndarray:
        """Draw one float64 noise vector xi_t ~ N(0, sigma^2 I_d)."""
        if self.sigma == 0.0:
            return np.zeros(self.dim, dtype=np.float64)
        xi = self.rng.normal(loc=0.0, scale=self.sigma, size=self.dim).astype(
            np.float64
        )
        if self.rotation_matrix is not None:
            xi = self.rotation_matrix @ xi
        return xi
