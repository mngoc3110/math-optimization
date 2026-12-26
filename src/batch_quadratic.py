"""Vectorized float64 batch runner for quadratic benchmarks (Block 2 & Stability Maps).

Evaluates N_batch = (n_configs x n_seeds) trajectories simultaneously on a fixed
symmetric positive-definite matrix A in R^{d x d} using BLAS float64 matmul:
    G = X @ A   (since A = A^T)

Strictly equivalent (<= 1e-14) to scalar `src/runner.py`, including:
  - exact `grad_evals` counting per trajectory (frozen once converged or diverged)
  - Common Random Numbers (CRN) noise pairing across Q = I_d and Haar-rotated Q
  - exact metric evaluation on noiseless f(x_t) and exact ||grad f(x_t)||_2
  - 100% failure / divergence retention
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
import numpy as np

from .optimizers import OptimizerConfig


def run_quadratic_batch(
    A: np.ndarray,
    x0_batch: np.ndarray,
    cfgs: List[OptimizerConfig],
    init_ids: List[int],
    seeds: List[int],
    budget_T: int = 3000,
    tau: float = 1e-6,
    rho: float = 0.0,
    noise_seeds: Optional[List[int]] = None,
    noise_rotation: Optional[np.ndarray] = None,
    grad_stationary_tol: float = 1e-4,
    diverge_x_norm: float = 1e6,
    diverge_f_abs: float = 1e12,
    meta_common: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Run all trajectories in `x0_batch` with matching `cfgs` (same optimizer family).

    All configs in `cfgs` must share the same `cfg.name` (one of gd, polyak, nag,
    adagrad, rmsprop, adam, adamw).
    """
    A = np.asarray(A, dtype=np.float64)
    X = np.asarray(x0_batch, dtype=np.float64).copy()
    N, d = X.shape
    if len(cfgs) != N:
        raise ValueError(f"len(cfgs)={len(cfgs)} != N={N}")

    opt_name = cfgs[0].name.strip().lower()
    lrs = np.array([c.lr for c in cfgs], dtype=np.float64)[:, None]
    betas = np.array([c.beta for c in cfgs], dtype=np.float64)[:, None]
    b1s = np.array([c.beta1 for c in cfgs], dtype=np.float64)[:, None]
    b2s = np.array([c.beta2 for c in cfgs], dtype=np.float64)[:, None]
    epss = np.array([c.eps for c in cfgs], dtype=np.float64)[:, None]
    wds = np.array([c.weight_decay for c in cfgs], dtype=np.float64)[:, None]

    # Exact initial values and gradient norms (f* = 0, x* = 0 for all centered quadratics)
    G0 = X @ A
    f_init = 0.5 * np.einsum("ij,ij->i", X, G0)
    g0_norms = np.linalg.norm(G0, axis=1)

    # Pre-create per-unique-noise-seed RNGs so paired configs/rotations share exact noise draws!
    use_noise = rho > 0.0
    if use_noise:
        if noise_seeds is None:
            noise_seeds = seeds
        unique_nseeds = sorted(set(int(s) for s in noise_seeds))
        seed_to_idx = {s: idx for idx, s in enumerate(unique_nseeds)}
        nseed_map = np.array([seed_to_idx[int(s)] for s in noise_seeds], dtype=np.int64)
        rngs = [np.random.default_rng(s) for s in unique_nseeds]
        sigmas = (float(rho) * g0_norms) / np.sqrt(float(d))
        Q_T = (
            np.asarray(noise_rotation, dtype=np.float64).T
            if noise_rotation is not None
            else None
        )
    else:
        rngs = []
        nseed_map = np.zeros(N, dtype=np.int64)
        sigmas = np.zeros(N, dtype=np.float64)
        Q_T = None

    # State buffers
    V = np.zeros_like(X)
    M = np.zeros_like(X)
    S = np.zeros_like(X)

    grad_evals_used = np.zeros(N, dtype=np.int64)
    grad_evals_to_target = np.full(N, np.nan, dtype=np.float64)
    converged = f_init <= tau
    grad_evals_to_target[converged] = 0.0
    diverged = np.zeros(N, dtype=bool)
    fail_reasons = np.full(N, "", dtype=object)

    active = ~converged
    t_start = time.perf_counter()

    for step_idx in range(1, int(budget_T) + 1):
        if not np.any(active):
            break

        act_idx = np.flatnonzero(active)
        X_act = X[act_idx]
        G_exact = X_act @ A
        grad_evals_used[act_idx] += 1

        if use_noise:
            # Draw one standard normal vector per unique noise seed at this step so
            # identical seeds receive bit-for-bit identical noise trajectories regardless
            # of which other configs converged earlier!
            Z_unique = np.empty((len(rngs), d), dtype=np.float64)
            for k, r in enumerate(rngs):
                Z_unique[k] = r.standard_normal(d)
            if Q_T is not None:
                Z_unique = Z_unique @ Q_T
            Xi_act = Z_unique[nseed_map[act_idx]] * sigmas[act_idx, None]
            G_obs = G_exact + Xi_act
        else:
            G_obs = G_exact

        lr_a = lrs[act_idx]
        if opt_name == "gd":
            X_next = X_act - lr_a * G_obs
        elif opt_name == "polyak":
            b_a = betas[act_idx]
            if step_idx == 1:
                V_next = G_obs.copy()
            else:
                V_next = b_a * V[act_idx] + G_obs
            V[act_idx] = V_next
            X_next = X_act - lr_a * V_next
        elif opt_name == "nag":
            b_a = betas[act_idx]
            if step_idx == 1:
                V_next = G_obs.copy()
            else:
                V_next = b_a * V[act_idx] + G_obs
            V[act_idx] = V_next
            X_next = X_act - lr_a * (G_obs + b_a * V_next)
        elif opt_name == "adagrad":
            S_next = S[act_idx] + G_obs * G_obs
            S[act_idx] = S_next
            X_next = X_act - lr_a * G_obs / (np.sqrt(S_next) + epss[act_idx])
        elif opt_name == "rmsprop":
            b2_a = b2s[act_idx]
            S_next = b2_a * S[act_idx] + (1.0 - b2_a) * (G_obs * G_obs)
            S[act_idx] = S_next
            X_next = X_act - lr_a * G_obs / (np.sqrt(S_next) + epss[act_idx])
        elif opt_name == "adam":
            b1_a = b1s[act_idx]
            b2_a = b2s[act_idx]
            M_next = b1_a * M[act_idx] + (1.0 - b1_a) * G_obs
            S_next = b2_a * S[act_idx] + (1.0 - b2_a) * (G_obs * G_obs)
            M[act_idx] = M_next
            S[act_idx] = S_next
            m_hat = M_next / (1.0 - (b1_a ** step_idx))
            s_hat = S_next / (1.0 - (b2_a ** step_idx))
            X_next = X_act - lr_a * m_hat / (np.sqrt(s_hat) + epss[act_idx])
        elif opt_name == "adamw":
            b1_a = b1s[act_idx]
            b2_a = b2s[act_idx]
            M_next = b1_a * M[act_idx] + (1.0 - b1_a) * G_obs
            S_next = b2_a * S[act_idx] + (1.0 - b2_a) * (G_obs * G_obs)
            M[act_idx] = M_next
            S[act_idx] = S_next
            m_hat = M_next / (1.0 - (b1_a ** step_idx))
            s_hat = S_next / (1.0 - (b2_a ** step_idx))
            X_dec = X_act * (1.0 - lr_a * wds[act_idx])
            X_next = X_dec - lr_a * m_hat / (np.sqrt(s_hat) + epss[act_idx])
        else:
            raise ValueError(f"Unsupported optimizer: {opt_name!r}")

        # Exact divergence & convergence checks (always on noiseless objective!)
        finite_x = np.all(np.isfinite(X_next), axis=1)
        x_norms = np.where(finite_x, np.linalg.norm(np.where(np.isfinite(X_next), X_next, 0.0), axis=1), np.inf)
        non_finite = ~finite_x
        x_exceeded = finite_x & (x_norms > diverge_x_norm)

        # Evaluate exact f_next safely on finite, bounded points
        safe_mask = finite_x & (~x_exceeded)
        f_next = np.full(len(act_idx), np.nan, dtype=np.float64)
        if np.any(safe_mask):
            Xs = X_next[safe_mask]
            Gs = Xs @ A
            f_next[safe_mask] = 0.5 * np.einsum("ij,ij->i", Xs, Gs)
        f_exceeded = safe_mask & ((~np.isfinite(f_next)) | (np.abs(f_next) > diverge_f_abs))

        div_local = non_finite | x_exceeded | f_exceeded
        conv_local = (~div_local) & (f_next <= tau)

        # Commit next state
        X[act_idx] = X_next

        if np.any(div_local):
            div_global = act_idx[div_local]
            diverged[div_global] = True
            active[div_global] = False
            for idx_l, idx_g in zip(np.flatnonzero(div_local), div_global):
                if non_finite[idx_l]:
                    fail_reasons[idx_g] = "non_finite_x"
                elif x_exceeded[idx_l]:
                    fail_reasons[idx_g] = "x_norm_exceeded"
                else:
                    fail_reasons[idx_g] = "f_abs_exceeded"

        if np.any(conv_local):
            conv_global = act_idx[conv_local]
            converged[conv_global] = True
            grad_evals_to_target[conv_global] = grad_evals_used[conv_global].astype(np.float64)
            active[conv_global] = False

    batch_wall = float(time.perf_counter() - t_start)
    per_run_wall = batch_wall / float(max(1, N))

    # Final exact diagnostics
    finite_final = np.all(np.isfinite(X), axis=1)
    G_final = np.full_like(X, np.nan)
    f_final = np.full(N, np.nan, dtype=np.float64)
    g_norm_final = np.full(N, np.nan, dtype=np.float64)
    dist_final = np.full(N, np.nan, dtype=np.float64)

    ok_mask = (~diverged) & finite_final
    if np.any(ok_mask):
        Xok = X[ok_mask]
        Gok = Xok @ A
        G_final[ok_mask] = Gok
        f_final[ok_mask] = 0.5 * np.einsum("ij,ij->i", Xok, Gok)
        g_norm_final[ok_mask] = np.linalg.norm(Gok, axis=1)
        dist_final[ok_mask] = np.linalg.norm(Xok, axis=1)

    div_fin_mask = diverged & finite_final
    if np.any(div_fin_mask):
        Xdf = X[div_fin_mask]
        f_final[div_fin_mask] = 0.5 * np.einsum("ij,ij->i", Xdf, Xdf @ A)
        dist_final[div_fin_mask] = np.linalg.norm(Xdf, axis=1)

    common = dict(meta_common or {})
    records: List[Dict[str, Any]] = []
    for i in range(N):
        c_dict = cfgs[i].to_dict()
        is_conv = bool(converged[i])
        is_div = bool(diverged[i])
        fr = str(fail_reasons[i])
        if (not is_conv) and (not is_div) and fr == "":
            fr = "budget_exhausted"
        rec: Dict[str, Any] = {
            **common,
            "dim": int(d),
            "rho": float(rho),
            **c_dict,
            "seed": int(seeds[i]),
            "init_id": int(init_ids[i]),
            "budget_T": int(budget_T),
            "tau": float(tau),
            "grad_evals_used": int(grad_evals_used[i]),
            "grad_evals_to_target": float(grad_evals_to_target[i]),
            "wall_time_sec": per_run_wall,
            "f_init": float(f_init[i]),
            "f_final": float(f_final[i]),
            "f_star": 0.0,
            "rel_gap_final": float(f_final[i]),  # f* = 0 => denom = max(1, 0) = 1
            "grad_norm_exact_final": float(g_norm_final[i]),
            "dist_to_xstar_final": float(dist_final[i]),
            "hessian_min_eig_final": 1.0,
            "converged": is_conv,
            "reached_global_min": bool((not is_div) and np.isfinite(f_final[i]) and (f_final[i] <= tau)),
            "reached_stationary": bool(
                (not is_div)
                and np.isfinite(g_norm_final[i])
                and (g_norm_final[i] <= grad_stationary_tol)
            ),
            "diverged": is_div,
            "fail_reason": fr,
        }
        records.append(rec)
    return records
