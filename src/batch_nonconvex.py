"""Vectorized float64 batch runner for the 4 non-convex benchmarks (Block 3) and
general rotated non-convex held-out tasks (RQ3).

Supports exact vectorized value & gradient evaluation across N_batch trajectories for:
  - rosenbrock
  - rastrigin
  - ackley
  - styblinski_tang
with optional orthogonal rotation Q (f_rot(x) = f(Q^T x), grad = Q grad_f(Q^T x)).

Guarantees <= 1e-13 parity with scalar `src/runner.py`, counts exact `grad_evals`,
retains 100% of diverged/capped runs, and computes exact final Hessian minimum
eigenvalues to cleanly separate:
  - reached_global_min  (rel_gap <= tau_global)
  - reached_local_min   (||grad|| <= tol, lambda_min(H) > 0, not global)
  - stuck_at_saddle     (||grad|| <= tol, lambda_min(H) < -1e-6)
  - reached_stationary  (||grad|| <= tol)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .functions import StyblinskiTang, make_nonconvex_function
from .optimizers import OptimizerConfig


def _batch_val_grad(
    func_name: str, X: np.ndarray, Q: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact (f(X), grad f(X)) for shape (N, d) in float64."""
    Z = X @ Q if Q is not None else X  # Z_i = Q^T x_i since rows are x_i^T => x_i^T Q
    N, d = Z.shape
    key = func_name.strip().lower()

    if key == "rosenbrock":
        diff = Z[:, 1:] - (Z[:, :-1] ** 2)
        vals = np.sum(100.0 * (diff ** 2) + ((1.0 - Z[:, :-1]) ** 2), axis=1)
        G = np.zeros_like(Z, dtype=np.float64)
        G[:, :-1] += -400.0 * Z[:, :-1] * diff - 2.0 * (1.0 - Z[:, :-1])
        G[:, 1:] += 200.0 * diff
    elif key == "rastrigin":
        vals = 10.0 * d + np.sum(Z ** 2 - 10.0 * np.cos(2.0 * np.pi * Z), axis=1)
        G = 2.0 * Z + 20.0 * np.pi * np.sin(2.0 * np.pi * Z)
    elif key == "ackley":
        a, b, c = 20.0, 0.2, 2.0 * np.pi
        df = float(d)
        r = np.sqrt(np.sum(Z ** 2, axis=1) / df)
        u = np.sum(np.cos(c * Z), axis=1) / df
        exp_br = np.exp(-b * r)
        exp_u = np.exp(u)
        vals = -a * exp_br - exp_u + a + np.e
        safe_r = np.where(r > 1e-15, r, 1.0)
        coeff = np.where(r > 1e-15, (a * b * exp_br) / (df * safe_r), 0.0)
        G = coeff[:, None] * Z + ((c / df) * exp_u)[:, None] * np.sin(c * Z)
    elif key == "styblinski_tang":
        vals = 0.5 * np.sum(Z ** 4 - 16.0 * (Z ** 2) + 5.0 * Z, axis=1)
        G = 2.0 * (Z ** 3) - 16.0 * Z + 2.5
    else:
        raise ValueError(f"Unsupported non-convex benchmark: {func_name!r}")

    if Q is not None:
        G = G @ Q.T  # Q grad_f(Q^T x) in row-vector form is (grad_f(Q^T x))^T Q^T
    return vals.astype(np.float64), G.astype(np.float64)


def run_nonconvex_batch(
    func_name: str,
    dim: int,
    x0_batch: np.ndarray,
    cfgs: List[OptimizerConfig],
    init_ids: List[int],
    seeds: List[int],
    budget_T: int = 5000,
    tau_global: float = 1e-4,
    grad_stationary_tol: float = 1e-4,
    rho: float = 0.0,
    noise_seeds: Optional[List[int]] = None,
    Q: Optional[np.ndarray] = None,
    diverge_x_norm: float = 1e6,
    diverge_f_abs: float = 1e12,
    stop_on_target: bool = True,
    meta_common: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Run N_batch trajectories of one optimizer family on a non-convex benchmark."""
    fn_ref = make_nonconvex_function(func_name, dim=dim)
    f_star = float(fn_ref.f_star)
    denom = max(1.0, abs(f_star))
    x_star = (Q @ fn_ref.x_star) if Q is not None else fn_ref.x_star.copy()

    X = np.asarray(x0_batch, dtype=np.float64).copy()
    N, d = X.shape
    if d != dim or len(cfgs) != N:
        raise ValueError(f"Shape mismatch: X={X.shape}, dim={dim}, len(cfgs)={len(cfgs)}")

    opt_name = cfgs[0].name.strip().lower()
    lrs = np.array([c.lr for c in cfgs], dtype=np.float64)[:, None]
    betas = np.array([c.beta for c in cfgs], dtype=np.float64)[:, None]
    b1s = np.array([c.beta1 for c in cfgs], dtype=np.float64)[:, None]
    b2s = np.array([c.beta2 for c in cfgs], dtype=np.float64)[:, None]
    epss = np.array([c.eps for c in cfgs], dtype=np.float64)[:, None]
    wds = np.array([c.weight_decay for c in cfgs], dtype=np.float64)[:, None]

    f_init, G0 = _batch_val_grad(func_name, X, Q=Q)
    g0_norms = np.linalg.norm(G0, axis=1)
    init_rel_gap = (f_init - f_star) / denom

    use_noise = rho > 0.0
    if use_noise:
        if noise_seeds is None:
            noise_seeds = seeds
        unique_nseeds = sorted(set(int(s) for s in noise_seeds))
        seed_to_idx = {s: idx for idx, s in enumerate(unique_nseeds)}
        nseed_map = np.array([seed_to_idx[int(s)] for s in noise_seeds], dtype=np.int64)
        rngs = [np.random.default_rng(s) for s in unique_nseeds]
        sigmas = (float(rho) * g0_norms) / np.sqrt(float(d))
    else:
        rngs = []
        nseed_map = np.zeros(N, dtype=np.int64)
        sigmas = np.zeros(N, dtype=np.float64)

    V = np.zeros_like(X)
    M = np.zeros_like(X)
    S = np.zeros_like(X)

    grad_evals_used = np.zeros(N, dtype=np.int64)
    grad_evals_to_target = np.full(N, np.nan, dtype=np.float64)
    converged = init_rel_gap <= tau_global
    grad_evals_to_target[converged] = 0.0
    diverged = np.zeros(N, dtype=bool)
    fail_reasons = np.full(N, "", dtype=object)

    active = (~converged) if stop_on_target else np.ones(N, dtype=bool)
    t_start = time.perf_counter()

    for step_idx in range(1, int(budget_T) + 1):
        if not np.any(active):
            break

        act_idx = np.flatnonzero(active)
        X_act = X[act_idx]
        _, G_exact = _batch_val_grad(func_name, X_act, Q=Q)
        grad_evals_used[act_idx] += 1

        finite_g = np.all(np.isfinite(G_exact), axis=1)
        if not np.all(finite_g):
            bad_g = act_idx[~finite_g]
            diverged[bad_g] = True
            active[bad_g] = False
            fail_reasons[bad_g] = "non_finite_grad"
            act_idx = act_idx[finite_g]
            if act_idx.size == 0:
                continue
            X_act = X[act_idx]
            G_exact = G_exact[finite_g]

        if use_noise:
            Z_u = np.empty((len(rngs), d), dtype=np.float64)
            for k, r in enumerate(rngs):
                Z_u[k] = r.standard_normal(d)
            G_obs = G_exact + Z_u[nseed_map[act_idx]] * sigmas[act_idx, None]
        else:
            G_obs = G_exact

        lr_a = lrs[act_idx]
        if opt_name == "gd":
            X_next = X_act - lr_a * G_obs
        elif opt_name == "polyak":
            b_a = betas[act_idx]
            V_next = G_obs.copy() if step_idx == 1 else (b_a * V[act_idx] + G_obs)
            V[act_idx] = V_next
            X_next = X_act - lr_a * V_next
        elif opt_name == "nag":
            b_a = betas[act_idx]
            V_next = G_obs.copy() if step_idx == 1 else (b_a * V[act_idx] + G_obs)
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
            X_next = X_act * (1.0 - lr_a * wds[act_idx]) - lr_a * m_hat / (
                np.sqrt(s_hat) + epss[act_idx]
            )
        else:
            raise ValueError(f"Unsupported optimizer: {opt_name!r}")

        finite_x = np.all(np.isfinite(X_next), axis=1)
        x_norms = np.where(
            finite_x,
            np.linalg.norm(np.where(np.isfinite(X_next), X_next, 0.0), axis=1),
            np.inf,
        )
        non_finite = ~finite_x
        x_exceeded = finite_x & (x_norms > diverge_x_norm)
        safe_mask = finite_x & (~x_exceeded)

        f_next = np.full(len(act_idx), np.nan, dtype=np.float64)
        if np.any(safe_mask):
            f_s, _ = _batch_val_grad(func_name, X_next[safe_mask], Q=Q)
            f_next[safe_mask] = f_s
        f_exceeded = safe_mask & ((~np.isfinite(f_next)) | (np.abs(f_next) > diverge_f_abs))
        div_local = non_finite | x_exceeded | f_exceeded

        rel_gaps = (f_next - f_star) / denom
        hit_target = (~div_local) & (rel_gaps <= tau_global)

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

        if np.any(hit_target):
            newly = act_idx[hit_target & (~converged[act_idx])]
            if newly.size > 0:
                converged[newly] = True
                grad_evals_to_target[newly] = grad_evals_used[newly].astype(np.float64)
            if stop_on_target:
                active[act_idx[hit_target]] = False

    batch_wall = float(time.perf_counter() - t_start)
    per_run_wall = batch_wall / float(max(1, N))

    # Final exact diagnostics incl. Hessian minimum eigenvalue
    finite_final = np.all(np.isfinite(X), axis=1)
    ok_mask = (~diverged) & finite_final
    f_final = np.full(N, np.nan, dtype=np.float64)
    g_norm_final = np.full(N, np.nan, dtype=np.float64)
    dist_final = np.full(N, np.nan, dtype=np.float64)
    h_min_eig = np.full(N, np.nan, dtype=np.float64)

    if np.any(ok_mask):
        Xok = X[ok_mask]
        fok, gok = _batch_val_grad(func_name, Xok, Q=Q)
        f_final[ok_mask] = fok
        g_norm_final[ok_mask] = np.linalg.norm(gok, axis=1)
        dist_final[ok_mask] = np.linalg.norm(Xok - x_star[None, :], axis=1)
        # Eigenvalues of Q H(Q^T x) Q^T are identical to eigenvalues of H(Q^T x)!
        Zok = Xok @ Q if Q is not None else Xok
        ok_indices = np.flatnonzero(ok_mask)
        for idx_l, idx_g in enumerate(ok_indices):
            H_i = fn_ref.hessian(Zok[idx_l])
            h_min_eig[idx_g] = float(np.linalg.eigvalsh(H_i)[0])

    div_fin_mask = diverged & finite_final
    if np.any(div_fin_mask):
        Xdf = X[div_fin_mask]
        fdf, _ = _batch_val_grad(func_name, Xdf, Q=Q)
        f_final[div_fin_mask] = fdf
        dist_final[div_fin_mask] = np.linalg.norm(Xdf - x_star[None, :], axis=1)

    common = dict(meta_common or {})
    records: List[Dict[str, Any]] = []
    for i in range(N):
        is_conv = bool(converged[i])
        is_div = bool(diverged[i])
        fr = str(fail_reasons[i])
        if (not is_conv) and (not is_div) and fr == "":
            fr = "budget_exhausted"
        rel_gap = (
            float((f_final[i] - f_star) / denom) if np.isfinite(f_final[i]) else np.nan
        )
        is_stat = bool(
            (not is_div)
            and np.isfinite(g_norm_final[i])
            and (g_norm_final[i] <= grad_stationary_tol)
        )
        is_global = bool((not is_div) and np.isfinite(rel_gap) and (rel_gap <= tau_global))
        is_local = bool(
            is_stat
            and (not is_global)
            and np.isfinite(h_min_eig[i])
            and (h_min_eig[i] > 0.0)
        )
        is_saddle = bool(
            is_stat and np.isfinite(h_min_eig[i]) and (h_min_eig[i] < -1e-6)
        )
        records.append(
            {
                **common,
                "func_name": func_name,
                "dim": int(dim),
                "kappa": np.nan,
                "theta_deg": np.nan,
                "rotated": bool(Q is not None),
                "rho": float(rho),
                **cfgs[i].to_dict(),
                "seed": int(seeds[i]),
                "init_id": int(init_ids[i]),
                "budget_T": int(budget_T),
                "tau": float(tau_global),
                "grad_evals_used": int(grad_evals_used[i]),
                "grad_evals_to_target": float(grad_evals_to_target[i]),
                "wall_time_sec": per_run_wall,
                "f_init": float(f_init[i]),
                "f_final": float(f_final[i]),
                "f_star": f_star,
                "rel_gap_final": rel_gap,
                "grad_norm_exact_final": float(g_norm_final[i]),
                "dist_to_xstar_final": float(dist_final[i]),
                "hessian_min_eig_final": float(h_min_eig[i]),
                "converged": is_conv,
                "reached_global_min": is_global,
                "reached_local_min": is_local,
                "reached_stationary": is_stat,
                "stuck_at_saddle": is_saddle,
                "diverged": is_div,
                "fail_reason": fr,
            }
        )
    return records
