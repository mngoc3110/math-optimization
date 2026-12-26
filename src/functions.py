"""Objective functions with exact analytical gradients and Hessians (float64).

Includes:
  - RotatedQuadratic2D (Block 1: exact 2D orthogonal rotation R_theta)
  - HighDimQuadratic (Block 2: log-spaced spectrum + Haar-random orthogonal Q via QR)
  - Rosenbrock, Rastrigin, Ackley, StyblinskiTang (Block 3: 4 non-convex benchmarks in R^d)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple
import numpy as np


def rotation_matrix_2d(theta_deg: float) -> np.ndarray:
    """Return exact 2x2 orthogonal rotation matrix R_theta in float64."""
    rad = np.deg2rad(float(theta_deg))
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def haar_orthogonal_matrix(dim: int, seed: int) -> np.ndarray:
    """Sample a Haar-uniform random orthogonal matrix Q in O(d) via sign-corrected QR.

    Reference: Mezzadri (2007), 'How to generate random matrices from the classical
    compact groups', Notices of the AMS.
    """
    rng = np.random.default_rng(int(seed))
    G = rng.standard_normal((dim, dim)).astype(np.float64)
    Q, R = np.linalg.qr(G)
    diag_r = np.diag(R)
    signs = np.where(diag_r >= 0.0, 1.0, -1.0)
    Q = Q * signs[np.newaxis, :]
    return Q.astype(np.float64)


def log_spaced_eigenvalues(dim: int, kappa: float) -> np.ndarray:
    """Return log-spaced eigenvalues lambda_i = kappa^((i-1)/(d-1)) for i=1..d."""
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if kappa < 1.0:
        raise ValueError(f"kappa must be >= 1.0, got {kappa}")
    if dim == 1:
        return np.array([1.0], dtype=np.float64)
    exponents = np.arange(dim, dtype=np.float64) / float(dim - 1)
    return (float(kappa) ** exponents).astype(np.float64)


def sample_unit_inits(dim: int, n_inits: int, seed: int, norm: float = 1.0) -> np.ndarray:
    """Sample n_inits initial points on the sphere ||x_0||_2 = norm."""
    rng = np.random.default_rng(int(seed))
    X = rng.standard_normal((n_inits, dim)).astype(np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (X / norms) * float(norm)


def sample_box_inits(
    bounds: Tuple[float, float], dim: int, n_inits: int, seed: int
) -> np.ndarray:
    """Sample n_inits uniform initial points inside [low, high]^dim."""
    rng = np.random.default_rng(int(seed))
    low, high = float(bounds[0]), float(bounds[1])
    return rng.uniform(low, high, size=(n_inits, dim)).astype(np.float64)


@dataclass
class ObjectiveFunction:
    """Abstract base class for float64 objective functions."""

    name: str
    dim: int
    x_star: np.ndarray
    f_star: float
    bounds: Tuple[float, float]
    is_convex: bool
    metadata: Dict[str, Any] = field(default_factory=dict)

    def value(self, x: np.ndarray) -> float:
        raise NotImplementedError

    def grad(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def hessian(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def relative_gap(self, f_val: float) -> float:
        """Compute normalized relative objective gap: (f(x) - f*) / max(1, |f*|)."""
        denom = max(1.0, abs(self.f_star))
        return float((f_val - self.f_star) / denom)


class RotatedQuadratic2D(ObjectiveFunction):
    """f_{kappa, theta}(x) = 0.5 * x^T A_{kappa, theta} x, A = R_theta diag(1, kappa) R_theta^T."""

    def __init__(self, kappa: float = 10.0, theta_deg: float = 0.0):
        self.kappa = float(kappa)
        self.theta_deg = float(theta_deg)
        self.R = rotation_matrix_2d(self.theta_deg)
        self.eigs = np.array([1.0, self.kappa], dtype=np.float64)
        A = self.R @ np.diag(self.eigs) @ self.R.T
        self.A = 0.5 * (A + A.T)
        super().__init__(
            name="rotated_quadratic_2d",
            dim=2,
            x_star=np.zeros(2, dtype=np.float64),
            f_star=0.0,
            bounds=(-2.0, 2.0),
            is_convex=True,
            metadata={
                "kappa": self.kappa,
                "theta_deg": self.theta_deg,
                "rotated": abs(self.theta_deg % 90.0) > 1e-12,
                "lambda_min": 1.0,
                "lambda_max": self.kappa,
            },
        )

    def value(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        return float(0.5 * x @ (self.A @ x))

    def grad(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return (self.A @ x).astype(np.float64)

    def hessian(self, x: np.ndarray) -> np.ndarray:
        return self.A.copy()

    def analytical_gd_lr(self) -> float:
        """Optimal fixed GD step size: 2 / (lambda_min + lambda_max)."""
        return 2.0 / (1.0 + self.kappa)

    def analytical_polyak_params(self) -> Tuple[float, float]:
        """Optimal Heavy-Ball Momentum params (Polyak 1964) for strong quadratic."""
        sqrt_k = np.sqrt(self.kappa)
        lr = 4.0 / ((sqrt_k + 1.0) ** 2)
        beta = ((sqrt_k - 1.0) / (sqrt_k + 1.0)) ** 2
        return float(lr), float(beta)


class HighDimQuadratic(ObjectiveFunction):
    """f(x) = 0.5 * x^T (Q Lambda Q^T) x with log-spaced spectrum in R^d."""

    def __init__(
        self,
        dim: int = 10,
        kappa: float = 100.0,
        rotated: bool = False,
        rot_seed: int = 0,
    ):
        self.kappa = float(kappa)
        self.rotated = bool(rotated)
        self.rot_seed = int(rot_seed)
        self.eigs = log_spaced_eigenvalues(dim, self.kappa)
        if self.rotated:
            self.Q = haar_orthogonal_matrix(dim, seed=self.rot_seed)
        else:
            self.Q = np.eye(dim, dtype=np.float64)
        A = (self.Q * self.eigs[np.newaxis, :]) @ self.Q.T
        self.A = 0.5 * (A + A.T)
        super().__init__(
            name="highd_quadratic",
            dim=int(dim),
            x_star=np.zeros(dim, dtype=np.float64),
            f_star=0.0,
            bounds=(-2.0, 2.0),
            is_convex=True,
            metadata={
                "kappa": self.kappa,
                "theta_deg": np.nan,
                "rotated": self.rotated,
                "rot_seed": self.rot_seed,
                "lambda_min": float(self.eigs[0]),
                "lambda_max": float(self.eigs[-1]),
            },
        )

    def value(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        return float(0.5 * x @ (self.A @ x))

    def grad(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return (self.A @ x).astype(np.float64)

    def hessian(self, x: np.ndarray) -> np.ndarray:
        return self.A.copy()

    def analytical_gd_lr(self) -> float:
        return 2.0 / (float(self.eigs[0]) + float(self.eigs[-1]))

    def analytical_polyak_params(self) -> Tuple[float, float]:
        lmin, lmax = float(self.eigs[0]), float(self.eigs[-1])
        smin, smax = np.sqrt(lmin), np.sqrt(lmax)
        lr = 4.0 / ((smax + smin) ** 2)
        beta = ((smax - smin) / (smax + smin)) ** 2
        return float(lr), float(beta)


class Rosenbrock(ObjectiveFunction):
    """Rosenbrock (1960): sum_{i=1}^{d-1} [100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2]."""

    def __init__(self, dim: int = 2):
        if dim < 2:
            raise ValueError("Rosenbrock requires dim >= 2")
        super().__init__(
            name="rosenbrock",
            dim=int(dim),
            x_star=np.ones(dim, dtype=np.float64),
            f_star=0.0,
            bounds=(-2.0, 2.0),
            is_convex=False,
            metadata={"kappa": np.nan, "theta_deg": np.nan, "rotated": False},
        )

    def value(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))

    def grad(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        g = np.zeros_like(x, dtype=np.float64)
        diff = x[1:] - x[:-1] ** 2
        g[:-1] += -400.0 * x[:-1] * diff - 2.0 * (1.0 - x[:-1])
        g[1:] += 200.0 * diff
        return g

    def hessian(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        d = self.dim
        H = np.zeros((d, d), dtype=np.float64)
        for i in range(d - 1):
            H[i, i] += 1200.0 * x[i] ** 2 - 400.0 * x[i + 1] + 2.0
            H[i, i + 1] += -400.0 * x[i]
            H[i + 1, i] += -400.0 * x[i]
            H[i + 1, i + 1] += 200.0
        return H


class Rastrigin(ObjectiveFunction):
    """Rastrigin (1974 / Muhlenbein et al. 1991): 10d + sum(x_i^2 - 10 cos(2 pi x_i))."""

    def __init__(self, dim: int = 2):
        super().__init__(
            name="rastrigin",
            dim=int(dim),
            x_star=np.zeros(dim, dtype=np.float64),
            f_star=0.0,
            bounds=(-5.12, 5.12),
            is_convex=False,
            metadata={"kappa": np.nan, "theta_deg": np.nan, "rotated": False},
        )

    def value(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        return float(10.0 * self.dim + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))

    def grad(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return (2.0 * x + 20.0 * np.pi * np.sin(2.0 * np.pi * x)).astype(np.float64)

    def hessian(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        diag = 2.0 + 40.0 * (np.pi ** 2) * np.cos(2.0 * np.pi * x)
        return np.diag(diag.astype(np.float64))


class Ackley(ObjectiveFunction):
    """Ackley (1987) with exact standard constants a=20, b=0.2, c=2*pi."""

    def __init__(self, dim: int = 2, a: float = 20.0, b: float = 0.2):
        self.a = float(a)
        self.b = float(b)
        self.c = 2.0 * np.pi
        super().__init__(
            name="ackley",
            dim=int(dim),
            x_star=np.zeros(dim, dtype=np.float64),
            f_star=0.0,
            bounds=(-5.0, 5.0),
            is_convex=False,
            metadata={"kappa": np.nan, "theta_deg": np.nan, "rotated": False},
        )

    def value(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        d = float(self.dim)
        r = np.sqrt(np.sum(x ** 2) / d)
        u = np.sum(np.cos(self.c * x)) / d
        return float(-self.a * np.exp(-self.b * r) - np.exp(u) + self.a + np.e)

    def grad(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        d = float(self.dim)
        r = np.sqrt(np.sum(x ** 2) / d)
        u = np.sum(np.cos(self.c * x)) / d
        if r > 1e-15:
            term1 = (self.a * self.b * np.exp(-self.b * r) / (d * r)) * x
        else:
            term1 = np.zeros_like(x, dtype=np.float64)
        term2 = (self.c / d) * np.exp(u) * np.sin(self.c * x)
        return (term1 + term2).astype(np.float64)

    def hessian(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        d = float(self.dim)
        r = np.sqrt(np.sum(x ** 2) / d)
        u = np.sum(np.cos(self.c * x)) / d
        exp_u = np.exp(u)
        sin_cx = np.sin(self.c * x)
        cos_cx = np.cos(self.c * x)

        H2 = np.diag((self.c ** 2 / d) * exp_u * cos_cx) - (
            (self.c ** 2 / (d ** 2)) * exp_u * np.outer(sin_cx, sin_cx)
        )
        if r > 1e-12:
            exp_br = np.exp(-self.b * r)
            coeff_diag = (self.a * self.b * exp_br) / (d * r)
            coeff_outer = (self.a * self.b * exp_br / ((d ** 2) * (r ** 2))) * (
                self.b + 1.0 / r
            )
            H1 = coeff_diag * np.eye(self.dim, dtype=np.float64) - coeff_outer * np.outer(
                x, x
            )
        else:
            # At the exact non-smooth cusp x = 0, return large positive curvature sentinel
            H1 = 1e6 * np.eye(self.dim, dtype=np.float64)
        H = H1 + H2
        return (0.5 * (H + H.T)).astype(np.float64)


class StyblinskiTang(ObjectiveFunction):
    """Styblinski-Tang (1990): 0.5 * sum_{i=1}^d (x_i^4 - 16 x_i^2 + 5 x_i)."""

    # Exact negative root of 2 r^3 - 16 r + 2.5 = 0 in float64
    GLOBAL_ROOT: float = -2.903534027771177

    def __init__(self, dim: int = 2):
        r1 = self.GLOBAL_ROOT
        f_single = 0.5 * (r1 ** 4 - 16.0 * (r1 ** 2) + 5.0 * r1)
        super().__init__(
            name="styblinski_tang",
            dim=int(dim),
            x_star=np.full(dim, r1, dtype=np.float64),
            f_star=float(dim * f_single),
            bounds=(-5.0, 5.0),
            is_convex=False,
            metadata={"kappa": np.nan, "theta_deg": np.nan, "rotated": False},
        )

    def value(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        return float(0.5 * np.sum(x ** 4 - 16.0 * (x ** 2) + 5.0 * x))

    def grad(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return (2.0 * (x ** 3) - 16.0 * x + 2.5).astype(np.float64)

    def hessian(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return np.diag((6.0 * (x ** 2) - 16.0).astype(np.float64))


def make_nonconvex_function(name: str, dim: int) -> ObjectiveFunction:
    """Factory for the 4 standard Block-3 non-convex benchmarks."""
    key = name.strip().lower()
    if key == "rosenbrock":
        return Rosenbrock(dim=dim)
    if key == "rastrigin":
        return Rastrigin(dim=dim)
    if key == "ackley":
        return Ackley(dim=dim)
    if key in ("styblinski_tang", "styblinski-tang", "st"):
        return StyblinskiTang(dim=dim)
    raise ValueError(f"Unknown non-convex benchmark function: {name!r}")
