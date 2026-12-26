"""Unified optimization runner with exact metric evaluation and failure retention.

Key advisor-mandated safeguards implemented here:
  1. Counts exact `grad_evals` and wall-clock time (`time.perf_counter()`).
  2. Never terminates or judges convergence from a noisy gradient: always evaluates
     exact f(x_t), exact relative objective gap Delta_rel, exact ||grad f(x_t)||_2,
     distance to x*, and Hessian minimum eigenvalue at termination.
  3. Retains 100% of failed / diverged / NaN / budget-capped runs with explicit flags.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .functions import ObjectiveFunction
from .noise import IsotropicGaussianNoise
from .optimizers import OptimizerConfig, make_optimizer


def run_optimization(
    func: ObjectiveFunction,
    x0: np.ndarray,
    opt_cfg: OptimizerConfig,
    budget_T: int = 2000,
    tau: float = 1e-6,
    rho: float = 0.0,
    noise_seed: int = 0,
    noise_rotation: Optional[np.ndarray] = None,
    grad_stationary_tol: float = 1e-4,
    diverge_x_norm: float = 1e6,
    diverge_f_abs: float = 1e12,
    stop_on_target: bool = True,
    record_trajectory: bool = False,
    compute_final_hessian: bool = True,
    run_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, np.ndarray]]]:
    """Run one optimization trajectory and return a full schema-compliant log dict."""
    x = np.asarray(x0, dtype=np.float64).copy()
    opt = make_optimizer(func.dim, opt_cfg)

    f_init = func.value(x)
    g0_exact = func.grad(x)
    g0_norm = float(np.linalg.norm(g0_exact))

    noise_gen = (
        IsotropicGaussianNoise(
            dim=func.dim,
            rho=rho,
            grad_x0_norm=g0_norm,
            seed=noise_seed,
            rotation_matrix=noise_rotation,
        )
        if rho > 0.0
        else None
    )

    xs_traj: List[np.ndarray] = [x.copy()] if record_trajectory else []
    fs_traj: List[float] = [f_init] if record_trajectory else []
    gaps_traj: List[float] = [func.relative_gap(f_init)] if record_trajectory else []

    grad_evals_used = 0
    grad_evals_to_target = np.nan
    converged = False
    diverged = False
    fail_reason = ""

    # Check if x0 already satisfies target
    if func.relative_gap(f_init) <= tau:
        converged = True
        grad_evals_to_target = 0.0

    t_start = time.perf_counter()

    if not (converged and stop_on_target):
        for step_idx in range(1, int(budget_T) + 1):
            g_exact = func.grad(x)
            grad_evals_used += 1

            if not np.all(np.isfinite(g_exact)):
                diverged = True
                fail_reason = "non_finite_grad"
                break

            g_obs = g_exact + noise_gen.sample() if noise_gen is not None else g_exact
            x_next = opt.step(x, g_obs)

            if not np.all(np.isfinite(x_next)):
                diverged = True
                fail_reason = "non_finite_x"
                break

            x_norm = float(np.linalg.norm(x_next))
            if x_norm > diverge_x_norm:
                x = x_next
                diverged = True
                fail_reason = "x_norm_exceeded"
                break

            f_val = func.value(x_next)
            if (not np.isfinite(f_val)) or (abs(f_val) > diverge_f_abs):
                x = x_next
                diverged = True
                fail_reason = "f_abs_exceeded"
                break

            x = x_next
            rel_gap = func.relative_gap(f_val)

            if record_trajectory:
                xs_traj.append(x.copy())
                fs_traj.append(f_val)
                gaps_traj.append(rel_gap)

            if (not converged) and (rel_gap <= tau):
                converged = True
                grad_evals_to_target = float(grad_evals_used)
                if stop_on_target:
                    break

    wall_time_sec = float(time.perf_counter() - t_start)

    # Exact final-state diagnostics (never computed from noisy gradient!)
    if diverged:
        f_final = float(func.value(x)) if np.all(np.isfinite(x)) else np.nan
        rel_gap_final = (
            func.relative_gap(f_final) if np.isfinite(f_final) else np.nan
        )
        grad_norm_exact_final = np.nan
        dist_to_xstar_final = (
            float(np.linalg.norm(x - func.x_star)) if np.all(np.isfinite(x)) else np.nan
        )
        hessian_min_eig_final = np.nan
        reached_stationary = False
        reached_global_min = False
    else:
        f_final = float(func.value(x))
        rel_gap_final = func.relative_gap(f_final)
        g_final_exact = func.grad(x)
        grad_norm_exact_final = float(np.linalg.norm(g_final_exact))
        dist_to_xstar_final = float(np.linalg.norm(x - func.x_star))
        if compute_final_hessian and func.dim <= 100:
            H_final = func.hessian(x)
            eigs = np.linalg.eigvalsh(H_final)
            hessian_min_eig_final = float(eigs[0])
        else:
            hessian_min_eig_final = np.nan
        reached_stationary = bool(grad_norm_exact_final <= grad_stationary_tol)
        reached_global_min = bool(rel_gap_final <= tau)
        if not converged:
            fail_reason = "budget_exhausted"

    record: Dict[str, Any] = {
        "func_name": func.name,
        "dim": int(func.dim),
        "kappa": func.metadata.get("kappa", np.nan),
        "theta_deg": func.metadata.get("theta_deg", np.nan),
        "rotated": bool(func.metadata.get("rotated", False)),
        "rho": float(rho),
        **opt_cfg.to_dict(),
        "budget_T": int(budget_T),
        "tau": float(tau),
        "grad_evals_used": int(grad_evals_used),
        "grad_evals_to_target": grad_evals_to_target,
        "wall_time_sec": wall_time_sec,
        "f_init": float(f_init),
        "f_final": f_final,
        "f_star": float(func.f_star),
        "rel_gap_final": rel_gap_final,
        "grad_norm_exact_final": grad_norm_exact_final,
        "dist_to_xstar_final": dist_to_xstar_final,
        "hessian_min_eig_final": hessian_min_eig_final,
        "converged": bool(converged),
        "reached_global_min": bool(reached_global_min),
        "reached_stationary": bool(reached_stationary),
        "diverged": bool(diverged),
        "fail_reason": fail_reason,
    }
    if run_meta:
        record.update(run_meta)

    traj = None
    if record_trajectory:
        traj = {
            "xs": np.array(xs_traj, dtype=np.float64),
            "fs": np.array(fs_traj, dtype=np.float64),
            "rel_gaps": np.array(gaps_traj, dtype=np.float64),
        }
    return record, traj
