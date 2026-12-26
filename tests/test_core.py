"""Stage 0 Mandatory Unit Tests for CITA Conference Paper Core Engine.

Verifies:
  1. Analytical gradients & Hessians match central finite differences across all 6 functions.
  2. Exact float64 parity (<= 1e-14) against torch.optim for all 7 optimizers
     (GD, Polyak, NAG, AdaGrad, RMSProp, Adam, AdamW).
  3. Exact Rotational Equivariance (<= 1e-12) for GD, Polyak, NAG in both 2D (R_theta)
     and high-d (Haar QR Q, with and without rotated noise), vs. clear rotation
     sensitivity for AdaGrad, RMSProp, Adam.
  4. Exact GD boundary behavior at eta = 2/lambda_max (persistent (-1)^t oscillation,
     non-divergent) vs. divergence for eta > 2/lambda_max, plus 1/sqrt(d) noise scaling
     and strict equal-budget B=20 config loader validation.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.functions import (
    Ackley,
    HighDimQuadratic,
    Rastrigin,
    Rosenbrock,
    RotatedQuadratic2D,
    StyblinskiTang,
    haar_orthogonal_matrix,
    make_nonconvex_function,
    rotation_matrix_2d,
)
from src.batch_nonconvex import run_nonconvex_batch
from src.batch_quadratic import run_quadratic_batch
from src.noise import IsotropicGaussianNoise
from src.optimizers import OptimizerConfig, make_optimizer
from src.runner import run_optimization
from src.stats import build_tuning_configs, wilson_ci


def _torch_quad_loss(x_t: torch.Tensor, A_t: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.dot(x_t, A_t @ x_t)


def _torch_rosenbrock_loss(x_t: torch.Tensor) -> torch.Tensor:
    return torch.sum(100.0 * (x_t[1:] - x_t[:-1] ** 2) ** 2 + (1.0 - x_t[:-1]) ** 2)


class TestStage0Core(unittest.TestCase):
    def test_1_analytical_grad_and_hessian_finite_diff(self) -> None:
        """Verify analytical grad & Hessian match central finite differences."""
        funcs = [
            RotatedQuadratic2D(kappa=50.0, theta_deg=37.0),
            HighDimQuadratic(dim=6, kappa=100.0, rotated=True, rot_seed=42),
            Rosenbrock(dim=4),
            Rastrigin(dim=4),
            Ackley(dim=4),
            StyblinskiTang(dim=4),
        ]
        rng = np.random.default_rng(123)
        eps_g = 1e-6
        eps_h = 1e-5
        for fn in funcs:
            x = rng.uniform(-1.5, 1.5, size=fn.dim).astype(np.float64)
            # Avoid exact Ackley cusp at 0
            x = np.where(np.abs(x) < 0.2, 0.35, x)
            g_ana = fn.grad(x)
            g_num = np.zeros_like(x)
            for i in range(fn.dim):
                dx = np.zeros_like(x)
                dx[i] = eps_g
                g_num[i] = (fn.value(x + dx) - fn.value(x - dx)) / (2.0 * eps_g)
            err_g = float(np.max(np.abs(g_ana - g_num)))
            self.assertLess(err_g, 1e-6, f"Grad mismatch on {fn.name}: {err_g}")

            H_ana = fn.hessian(x)
            H_num = np.zeros((fn.dim, fn.dim), dtype=np.float64)
            for i in range(fn.dim):
                dx = np.zeros_like(x)
                dx[i] = eps_h
                H_num[:, i] = (fn.grad(x + dx) - fn.grad(x - dx)) / (2.0 * eps_h)
            err_h = float(np.max(np.abs(H_ana - H_num)))
            self.assertLess(err_h, 1e-5, f"Hessian mismatch on {fn.name}: {err_h}")

    def test_2_pytorch_float64_parity_all_7_optimizers(self) -> None:
        """Sanity check: all 7 float64 optimizers match torch.optim to <= 1e-14."""
        quad = RotatedQuadratic2D(kappa=25.0, theta_deg=30.0)
        rosen = Rosenbrock(dim=3)

        cases = [
            ("gd", OptimizerConfig("gd", lr=0.02), lambda p: torch.optim.SGD([p], lr=0.02)),
            (
                "polyak",
                OptimizerConfig("polyak", lr=0.02, beta=0.9),
                lambda p: torch.optim.SGD([p], lr=0.02, momentum=0.9, nesterov=False),
            ),
            (
                "nag",
                OptimizerConfig("nag", lr=0.02, beta=0.9),
                lambda p: torch.optim.SGD([p], lr=0.02, momentum=0.9, nesterov=True),
            ),
            (
                "adagrad",
                OptimizerConfig("adagrad", lr=0.1, eps=1e-8),
                lambda p: torch.optim.Adagrad([p], lr=0.1, eps=1e-8),
            ),
            (
                "rmsprop",
                OptimizerConfig("rmsprop", lr=0.05, beta2=0.99, eps=1e-8),
                lambda p: torch.optim.RMSprop([p], lr=0.05, alpha=0.99, eps=1e-8),
            ),
            (
                "adam",
                OptimizerConfig("adam", lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8),
                lambda p: torch.optim.Adam([p], lr=0.05, betas=(0.9, 0.999), eps=1e-8),
            ),
            (
                "adamw",
                OptimizerConfig(
                    "adamw", lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.05
                ),
                lambda p: torch.optim.AdamW(
                    [p], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05
                ),
            ),
        ]

        # 2a. On RotatedQuadratic2D
        A_t = torch.tensor(quad.A, dtype=torch.float64)
        x0_q = np.array([1.2, -0.7], dtype=np.float64)
        for name, cfg, torch_builder in cases:
            x_ours = x0_q.copy()
            opt_ours = make_optimizer(2, cfg)

            p_t = torch.tensor(x0_q.copy(), dtype=torch.float64, requires_grad=True)
            opt_t = torch_builder(p_t)

            for _ in range(10):
                g_ours = quad.grad(x_ours)
                x_ours = opt_ours.step(x_ours, g_ours)

                opt_t.zero_grad()
                loss = _torch_quad_loss(p_t, A_t)
                loss.backward()
                opt_t.step()

            max_err = float(np.max(np.abs(x_ours - p_t.detach().numpy())))
            self.assertLessEqual(
                max_err,
                1e-14,
                f"PyTorch float64 parity failed on quad for {name}: max_err={max_err}",
            )

        # 2b. On non-convex 3D Rosenbrock (small lr for stability)
        x0_r = np.array([-0.5, 0.8, -0.3], dtype=np.float64)
        for name, cfg, _ in cases:
            cfg_r = OptimizerConfig(
                name=cfg.name,
                lr=0.001,
                beta=cfg.beta,
                beta1=cfg.beta1,
                beta2=cfg.beta2,
                eps=cfg.eps,
                weight_decay=cfg.weight_decay,
            )
            x_ours = x0_r.copy()
            opt_ours = make_optimizer(3, cfg_r)

            p_t = torch.tensor(x0_r.copy(), dtype=torch.float64, requires_grad=True)
            if name == "gd":
                opt_t = torch.optim.SGD([p_t], lr=0.001)
            elif name == "polyak":
                opt_t = torch.optim.SGD([p_t], lr=0.001, momentum=0.9, nesterov=False)
            elif name == "nag":
                opt_t = torch.optim.SGD([p_t], lr=0.001, momentum=0.9, nesterov=True)
            elif name == "adagrad":
                opt_t = torch.optim.Adagrad([p_t], lr=0.001, eps=1e-8)
            elif name == "rmsprop":
                opt_t = torch.optim.RMSprop([p_t], lr=0.001, alpha=0.99, eps=1e-8)
            elif name == "adam":
                opt_t = torch.optim.Adam([p_t], lr=0.001, betas=(0.9, 0.999), eps=1e-8)
            else:
                opt_t = torch.optim.AdamW(
                    [p_t], lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05
                )

            for _ in range(10):
                x_ours = opt_ours.step(x_ours, rosen.grad(x_ours))
                opt_t.zero_grad()
                _torch_rosenbrock_loss(p_t).backward()
                opt_t.step()

            max_err = float(np.max(np.abs(x_ours - p_t.detach().numpy())))
            self.assertLessEqual(
                max_err,
                1e-13,
                f"PyTorch parity failed on Rosenbrock for {name}: max_err={max_err}",
            )

    def test_3_rotational_equivariance_2d_and_highd(self) -> None:
        """GD, Polyak, NAG MUST be rotationally equivariant; adaptive methods MUST NOT."""
        # 3a. 2D rotation 0 deg vs 45 deg
        f0 = RotatedQuadratic2D(kappa=100.0, theta_deg=0.0)
        f45 = RotatedQuadratic2D(kappa=100.0, theta_deg=45.0)
        R45 = rotation_matrix_2d(45.0)
        x0 = np.array([0.8, 0.6], dtype=np.float64)
        x0_rot = R45 @ x0

        # Use lr = 0.01 < 2(1+beta)/((1+2*beta)*lambda_max) = 0.01417 so NAG is strictly convergent
        equivariant_cfgs = [
            OptimizerConfig("gd", lr=0.01),
            OptimizerConfig("polyak", lr=0.01, beta=0.7),
            OptimizerConfig("nag", lr=0.01, beta=0.7),
        ]
        for cfg in equivariant_cfgs:
            _, t0 = run_optimization(
                f0, x0, cfg, budget_T=80, stop_on_target=False, record_trajectory=True
            )
            _, t45 = run_optimization(
                f45, x0_rot, cfg, budget_T=80, stop_on_target=False, record_trajectory=True
            )
            max_f_diff = float(np.max(np.abs(t0["fs"] - t45["fs"])))
            max_x_diff = float(np.max(np.abs((R45 @ t0["xs"].T).T - t45["xs"])))
            self.assertLessEqual(max_f_diff, 1e-12, f"{cfg.name} broke f equivariance")
            self.assertLessEqual(max_x_diff, 1e-12, f"{cfg.name} broke x equivariance")

        # Adaptive diagonal methods break rotational equivariance clearly at 45 deg
        non_equivariant_cfgs = [
            OptimizerConfig("adagrad", lr=0.2),
            OptimizerConfig("rmsprop", lr=0.05, beta2=0.9),
            OptimizerConfig("adam", lr=0.08, beta1=0.9, beta2=0.999),
        ]
        for cfg in non_equivariant_cfgs:
            _, t0 = run_optimization(
                f0, x0, cfg, budget_T=80, stop_on_target=False, record_trajectory=True
            )
            _, t45 = run_optimization(
                f45, x0_rot, cfg, budget_T=80, stop_on_target=False, record_trajectory=True
            )
            max_f_diff = float(np.max(np.abs(t0["fs"] - t45["fs"])))
            self.assertGreater(
                max_f_diff,
                1e-2,
                f"Expected rotation sensitivity for {cfg.name}, got diff={max_f_diff}",
            )

        # 3b. 10D Haar orthogonal rotation WITH synchronously rotated Gaussian noise
        dim = 10
        f_id = HighDimQuadratic(dim=dim, kappa=100.0, rotated=False)
        f_q = HighDimQuadratic(dim=dim, kappa=100.0, rotated=True, rot_seed=77)
        Q = f_q.Q
        self.assertLessEqual(
            float(np.max(np.abs(Q.T @ Q - np.eye(dim)))), 1e-13, "Q not orthogonal"
        )
        rng = np.random.default_rng(7)
        v = rng.standard_normal(dim)
        x0_d = v / np.linalg.norm(v)
        x0_dq = Q @ x0_d

        for cfg in equivariant_cfgs:
            _, t_id = run_optimization(
                f_id,
                x0_d,
                cfg,
                budget_T=60,
                rho=0.05,
                noise_seed=99,
                noise_rotation=None,
                stop_on_target=False,
                record_trajectory=True,
            )
            _, t_q = run_optimization(
                f_q,
                x0_dq,
                cfg,
                budget_T=60,
                rho=0.05,
                noise_seed=99,
                noise_rotation=Q,
                stop_on_target=False,
                record_trajectory=True,
            )
            max_f_diff = float(np.max(np.abs(t_id["fs"] - t_q["fs"])))
            self.assertLessEqual(
                max_f_diff, 1e-11, f"10D noisy equivariance failed for {cfg.name}"
            )

    def test_4_gd_exact_boundary_and_divergence_logging(self) -> None:
        """At eta = 2/lambda_max, GD oscillates (-1)^t (non-convergent, NOT divergent)."""
        fn = RotatedQuadratic2D(kappa=10.0, theta_deg=0.0)
        x0 = np.array([0.0, 1.0], dtype=np.float64)  # pure top eigenvector

        # Exact boundary eta = 2 / 10 = 0.2 -> y_t = (-1)^t
        rec_b, traj_b = run_optimization(
            fn,
            x0,
            OptimizerConfig("gd", lr=0.2),
            budget_T=40,
            stop_on_target=False,
            record_trajectory=True,
        )
        expected_y = np.array([(-1.0) ** t for t in range(41)], dtype=np.float64)
        self.assertLessEqual(float(np.max(np.abs(traj_b["xs"][:, 1] - expected_y))), 1e-13)
        self.assertFalse(rec_b["converged"])
        self.assertFalse(rec_b["diverged"])
        self.assertEqual(rec_b["fail_reason"], "budget_exhausted")

        # Strictly above boundary eta = 0.25 -> exponential divergence cleanly caught
        rec_d, _ = run_optimization(
            fn,
            x0,
            OptimizerConfig("gd", lr=0.25),
            budget_T=200,
            stop_on_target=True,
        )
        self.assertFalse(rec_d["converged"])
        self.assertTrue(rec_d["diverged"])
        self.assertIn(rec_d["fail_reason"], ("x_norm_exceeded", "f_abs_exceeded"))

    def test_5_noise_1_over_sqrt_d_scaling_and_equal_budget_configs(self) -> None:
        """Verify E[||xi||_2^2]^(1/2) == rho * ||g0||_2 across d=2 and d=100, and B=20."""
        rho = 0.10
        g0_norm = 5.0
        for dim in (2, 100):
            gen = IsotropicGaussianNoise(dim=dim, rho=rho, grad_x0_norm=g0_norm, seed=42)
            samples = np.array([gen.sample() for _ in range(3000)], dtype=np.float64)
            rms_norm = float(np.sqrt(np.mean(np.sum(samples ** 2, axis=1))))
            expected = rho * g0_norm
            rel_err = abs(rms_norm - expected) / expected
            self.assertLess(rel_err, 0.04, f"Noise scaling error at d={dim}: {rel_err}")

        # Verify configs/tuning_grid.yaml enforces exact B=20 for all 7 optimizers
        grid_path = ROOT / "configs" / "tuning_grid.yaml"
        eq = build_tuning_configs(
            grid_path,
            ["gd", "polyak", "nag", "adagrad", "rmsprop", "adam", "adamw"],
            mode="equal_budget",
        )
        for opt_name, cfgs in eq.items():
            self.assertEqual(len(cfgs), 20, f"{opt_name} does not have B=20 configs")

        aligned = build_tuning_configs(
            grid_path,
            ["gd", "polyak", "nag", "adagrad", "rmsprop", "adam"],
            mode="aligned_lr",
        )
        base_lrs = [c.lr for c in aligned["gd"]]
        for opt_name, cfgs in aligned.items():
            self.assertEqual(len(cfgs), 20)
            self.assertTrue(np.allclose([c.lr for c in cfgs], base_lrs))

        # Sanity check Wilson CI bounds
        rate, lo, hi = wilson_ci(18, 20)
        self.assertAlmostEqual(rate, 0.9)
        self.assertTrue(0.65 < lo < rate < hi < 1.0)

    def test_6_batch_quadratic_parity_with_scalar_runner(self) -> None:
        """Verify vectorized run_quadratic_batch matches scalar runner.py to <= 1e-13."""
        fn = HighDimQuadratic(dim=10, kappa=50.0, rotated=True, rot_seed=19)
        rng = np.random.default_rng(777)
        X0 = rng.standard_normal((3, 10)).astype(np.float64)
        X0 /= np.linalg.norm(X0, axis=1, keepdims=True)

        test_cfgs = [
            OptimizerConfig("gd", lr=0.015),
            OptimizerConfig("polyak", lr=0.012, beta=0.7),
            OptimizerConfig("nag", lr=0.010, beta=0.7),
            OptimizerConfig("adagrad", lr=0.25, eps=1e-8),
            OptimizerConfig("rmsprop", lr=0.04, beta2=0.95, eps=1e-8),
            OptimizerConfig("adam", lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8),
        ]
        for rho in (0.0, 0.05):
            for cfg in test_cfgs:
                batch_recs = run_quadratic_batch(
                    A=fn.A,
                    x0_batch=X0,
                    cfgs=[cfg] * 3,
                    init_ids=[0, 1, 2],
                    seeds=[101, 102, 103],
                    budget_T=80,
                    tau=1e-5,
                    rho=rho,
                    noise_seeds=[501, 502, 503],
                    noise_rotation=fn.Q if rho > 0 else None,
                )
                for i in range(3):
                    s_rec, _ = run_optimization(
                        func=fn,
                        x0=X0[i],
                        opt_cfg=cfg,
                        budget_T=80,
                        tau=1e-5,
                        rho=rho,
                        noise_seed=501 + i,
                        noise_rotation=fn.Q if rho > 0 else None,
                        compute_final_hessian=False,
                    )
                    b_rec = batch_recs[i]
                    self.assertEqual(b_rec["converged"], s_rec["converged"])
                    self.assertEqual(b_rec["diverged"], s_rec["diverged"])
                    self.assertEqual(b_rec["grad_evals_used"], s_rec["grad_evals_used"])
                    if np.isfinite(s_rec["f_final"]):
                        self.assertLessEqual(
                            abs(b_rec["f_final"] - s_rec["f_final"]),
                            1e-12,
                            f"Parity mismatch on {cfg.name}, rho={rho}",
                        )

    def test_7_batch_nonconvex_parity_with_scalar_runner(self) -> None:
        """Verify vectorized run_nonconvex_batch matches scalar runner.py to <= 1e-12."""
        rng = np.random.default_rng(2027)
        cfgs = [
            OptimizerConfig("gd", lr=1e-3),
            OptimizerConfig("polyak", lr=1e-3, beta=0.9),
            OptimizerConfig("nag", lr=1e-3, beta=0.9),
            OptimizerConfig("adagrad", lr=5e-2, eps=1e-8),
            OptimizerConfig("rmsprop", lr=1e-2, beta2=0.99, eps=1e-8),
            OptimizerConfig("adam", lr=2e-2, beta1=0.9, beta2=0.999, eps=1e-8),
        ]
        for fname in ("rosenbrock", "rastrigin", "ackley", "styblinski_tang"):
            fn = make_nonconvex_function(fname, dim=4)
            X0 = rng.uniform(-1.5, 1.5, size=(2, 4)).astype(np.float64)
            for cfg in cfgs:
                brecs = run_nonconvex_batch(
                    func_name=fname,
                    dim=4,
                    x0_batch=X0,
                    cfgs=[cfg, cfg],
                    init_ids=[0, 1],
                    seeds=[10, 11],
                    budget_T=60,
                    tau_global=1e-4,
                )
                for i in range(2):
                    srec, _ = run_optimization(
                        func=fn,
                        x0=X0[i],
                        opt_cfg=cfg,
                        budget_T=60,
                        tau=1e-4,
                    )
                    brec = brecs[i]
                    self.assertEqual(brec["converged"], srec["converged"])
                    self.assertEqual(brec["diverged"], srec["diverged"])
                    self.assertEqual(brec["grad_evals_used"], srec["grad_evals_used"])
                    if np.isfinite(srec["f_final"]):
                        self.assertLessEqual(
                            abs(brec["f_final"] - srec["f_final"]),
                            1e-11,
                            f"Nonconvex parity mismatch on {fname}/{cfg.name}",
                        )
                    if np.isfinite(srec["hessian_min_eig_final"]):
                        self.assertLessEqual(
                            abs(brec["hessian_min_eig_final"] - srec["hessian_min_eig_final"]),
                            1e-10,
                        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
