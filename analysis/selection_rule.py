"""RQ3: Geometry- and Noise-Aware Optimizer Selection Rule & Independent Held-Out Validation.

Design discipline (Kerschke et al., 2019; AlgoPerf fairness):
  1. Feature extraction uses ONLY cheap observable local probes (zero oracle access to
     true kappa, rho, or rotation angle).
  2. Decision thresholds are calibrated strictly from Dev splits of Blocks 1-3.
  3. Validation runs on 12 COMPLETELY UNSEEN synthetic tasks (intermediate dimensions,
     unseen condition numbers, unseen noise levels, and Haar-rotated non-convex landscapes)
     never observed during Dev analysis.
  4. Compares our Selection Rule head-to-head against:
       - Default Adam (lr=0.01, zero tuning, cost = 1 config)
       - Tuned Adam / Single Best Solver (B = 20 configs)
       - Full 6-Optimizer Grid Search (6 x 20 = 120 configs, 6x tuning cost)

Outputs:
  - results/raw_logs/rq3_heldout_runs.csv
  - results/tables/rq3_selection_validation.csv
  - results/tables/rq3_aggregate_summary.csv
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.batch_nonconvex import run_nonconvex_batch
from src.batch_quadratic import run_quadratic_batch
from src.functions import (
    HighDimQuadratic,
    RotatedQuadratic2D,
    haar_orthogonal_matrix,
    make_nonconvex_function,
    sample_box_inits,
    sample_unit_inits,
)
from src.noise import IsotropicGaussianNoise
from src.optimizers import OptimizerConfig
from src.stats import build_tuning_configs, load_yaml


@dataclass
class ProblemFeatures:
    """Observable problem diagnostics extracted strictly via cheap local probes."""

    rho_hat: float
    off_diag_ratio: float
    kappa_hat: float
    is_nonconvex: bool
    multimodal_score: float
    probe_grad_evals: int


def extract_problem_features(
    val_fn: Callable[[np.ndarray], float],
    grad_fn: Callable[[np.ndarray], np.ndarray],
    hess_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    bounds: Tuple[float, float],
    rho_true: float = 0.0,
    probe_seed: int = 999,
) -> ProblemFeatures:
    """Estimate (rho_hat, off_diag_ratio, kappa_hat, is_nonconvex, multimodal_score)
    using only local gradient/Hessian probes (zero oracle peeking!)."""
    dim = len(x0)
    rng = np.random.default_rng(probe_seed)

    # 1) Noise-to-signal probe: m = 5 repeated noisy gradient queries at x0
    g0_exact = grad_fn(x0)
    g0_norm = float(np.linalg.norm(g0_exact))
    m_queries = 5
    if rho_true > 0.0:
        ngen = IsotropicGaussianNoise(
            dim=dim, rho=rho_true, grad_x0_norm=g0_norm, seed=probe_seed
        )
        samples = np.array([g0_exact + ngen.sample() for _ in range(m_queries)])
    else:
        samples = np.repeat(g0_exact[None, :], m_queries, axis=0)

    g_mean = np.mean(samples, axis=0)
    var_sum = float(np.sum(np.var(samples, axis=0, ddof=1)))
    rho_hat = float(np.sqrt(max(0.0, var_sum)) / (np.linalg.norm(g_mean) + 1e-12))

    # 2) Curvature & coupling probe at x0 and a small perturbed point x1
    H0 = hess_fn(x0)
    H0_norm = float(np.linalg.norm(H0, ord="fro"))
    diag_H0 = np.diag(np.diag(H0))
    off_diag_ratio = float(np.linalg.norm(H0 - diag_H0, ord="fro") / (H0_norm + 1e-12))

    eigs0 = np.linalg.eigvalsh(H0)
    abs_eigs = np.abs(eigs0)
    kappa_hat = float(np.max(abs_eigs) / max(float(np.min(abs_eigs)), 1e-6))

    step = rng.standard_normal(dim)
    step = step / (np.linalg.norm(step) + 1e-12) * 0.25
    x1 = np.clip(x0 + step, bounds[0], bounds[1])
    H1 = hess_fn(x1)
    eigs1 = np.linalg.eigvalsh(H1)
    hess_change = float(np.linalg.norm(H1 - H0, ord="fro") / (H0_norm + 1e-12))

    is_nonconvex = bool(
        (np.min(eigs0) < -1e-6) or (np.min(eigs1) < -1e-6) or (hess_change > 1e-3)
    )

    # 3) Multimodality probe: check directional slope sign reversals across 4 random rays
    sign_flips = 0
    if is_nonconvex:
        lo, hi = float(bounds[0]), float(bounds[1])
        span = hi - lo
        for _ in range(4):
            u = rng.standard_normal(dim)
            u /= np.linalg.norm(u) + 1e-12
            ts = np.linspace(-0.35 * span, 0.35 * span, 9)
            slopes = []
            for t in ts:
                xt = np.clip(x0 + t * u, lo, hi)
                slopes.append(float(np.dot(grad_fn(xt), u)))
            s_arr = np.sign(slopes)
            flips = int(np.sum(s_arr[1:] * s_arr[:-1] < 0))
            sign_flips += flips
    multimodal_score = float(sign_flips) / 4.0  # avg slope reversals per ray

    return ProblemFeatures(
        rho_hat=rho_hat,
        off_diag_ratio=off_diag_ratio,
        kappa_hat=kappa_hat,
        is_nonconvex=is_nonconvex,
        multimodal_score=multimodal_score,
        probe_grad_evals=m_queries + (36 if is_nonconvex else 0),
    )


def select_optimizer_rule(
    feat: ProblemFeatures, mode: str = "balanced"
) -> Tuple[str, str]:
    """Interpretable Geometry- and Noise-Aware Optimizer Selection Rule (calibrated on Dev).

    Modes:
      - 'balanced'  : maximizes reliability (S_A) first, then convergence speed under B=20
      - 'stability' : prioritizes widest hyperparameter tolerance (low tuning effort)

    Returns (chosen_optimizer, rationale_tag).
    """
    # Branch 1: Significant gradient noise (calibrated from Block 2 Dev: Adam collapses >= 0.05)
    if feat.rho_hat >= 0.04:
        if feat.rho_hat >= 0.12 or mode == "stability":
            return "adagrad", "high_noise_auto_decay"
        return "gd", "moderate_noise_low_variance"

    # Branch 2: Non-convex landscapes (calibrated from Block 3 Dev splits)
    if feat.is_nonconvex:
        # High-frequency multimodal or rippled plateau (>= 3.0 slope reversals per ray)
        if feat.multimodal_score >= 3.0:
            return "adagrad", "nonconvex_multimodal_rippled"
        # Curved unimodal valley or smooth multi-basin landscape
        return "adam", "nonconvex_valley_or_smooth_basins"

    # Branch 3: Low-noise convex / locally quadratic landscapes (Blocks 1 & 2 Dev)
    if feat.off_diag_ratio < 0.15:
        # Axis-aligned: diagonal preconditioning shines
        if mode == "stability":
            return "adam", "convex_axis_aligned_stable"
        return "rmsprop", "convex_axis_aligned_fast"

    # Strongly rotated / coupled convex landscape (off_diag_ratio >= 0.15)
    if mode == "stability":
        return "adam", "convex_rotated_wide_stability"
    if feat.kappa_hat > 250.0:
        return "polyak", "convex_rotated_severe_kappa_equivariant"
    return "nag", "convex_rotated_moderate_kappa_equivariant"


def run_rq3_heldout_validation() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate Selection Rule on 12 completely unseen held-out synthetic tasks."""
    specs = load_yaml(ROOT / "configs" / "experiment_specs.yaml")
    gspec = specs["global"]
    master_seed = int(gspec["master_seed"])
    optimizers = ["gd", "polyak", "nag", "adagrad", "rmsprop", "adam"]
    tuning_map = build_tuning_configs(
        ROOT / "configs" / "tuning_grid.yaml", optimizers, mode="equal_budget"
    )
    default_adam_cfg = OptimizerConfig(
        "adam", lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, config_id=-2
    )

    # 12 COMPLETELY UNSEEN Held-Out Tasks (intermediate dims, kappas, angles, noises, rotated non-convex)
    tasks = [
        # Unseen axis-aligned quadratics
        {"id": "H01", "kind": "quad", "dim": 20, "kappa": 400.0, "rho": 0.0, "rot": False, "tau": 1e-6, "T": 3000},
        {"id": "H02", "kind": "quad", "dim": 60, "kappa": 200.0, "rho": 0.0, "rot": False, "tau": 1e-6, "T": 3000},
        # Unseen rotated quadratics
        {"id": "H03", "kind": "quad2d", "dim": 2, "kappa": 250.0, "theta": 22.5, "rho": 0.0, "rot": True, "tau": 1e-6, "T": 2000},
        {"id": "H04", "kind": "quad", "dim": 25, "kappa": 250.0, "rho": 0.0, "rot": True, "tau": 1e-6, "T": 3000},
        {"id": "H05", "kind": "quad", "dim": 75, "kappa": 500.0, "rho": 0.0, "rot": True, "tau": 1e-6, "T": 3000},
        {"id": "H06", "kind": "quad", "dim": 80, "kappa": 800.0, "rho": 0.0, "rot": True, "tau": 1e-6, "T": 3000},
        # Unseen noisy rotated quadratics
        {"id": "H07", "kind": "quad", "dim": 30, "kappa": 50.0, "rho": 0.08, "rot": True, "tau": 1e-2, "T": 3000},
        {"id": "H08", "kind": "quad", "dim": 60, "kappa": 300.0, "rho": 0.15, "rot": True, "tau": 1e-2, "T": 3000},
        {"id": "H09", "kind": "quad", "dim": 40, "kappa": 150.0, "rho": 0.18, "rot": True, "tau": 1e-2, "T": 3000},
        # Unseen non-convex tasks (unseen dim d=5 + Haar-rotated non-convex!)
        {"id": "H10", "kind": "nonconvex", "func": "rosenbrock", "dim": 5, "rho": 0.0, "rot": False, "tau": 1e-4, "T": 5000},
        {"id": "H11", "kind": "nonconvex", "func": "rastrigin", "dim": 5, "rho": 0.0, "rot": True, "tau": 1e-4, "T": 5000},
        {"id": "H12", "kind": "nonconvex", "func": "ackley", "dim": 5, "rho": 0.0, "rot": True, "tau": 1e-4, "T": 5000},
    ]

    n_inits = 20  # 6 dev inits (0..5) for inner tuning + 14 held-out test inits (6..19)
    dev_ids = set(range(0, 6))
    test_ids = set(range(6, 20))

    all_raw: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for tidx, t in enumerate(tasks):
        tid = t["id"]
        dim = int(t["dim"])
        rho = float(t["rho"])
        tau = float(t["tau"])
        T = int(t["T"])
        tseed = master_seed + 50000 + 1000 * tidx

        if t["kind"] == "quad2d":
            fn = RotatedQuadratic2D(kappa=float(t["kappa"]), theta_deg=float(t["theta"]))
            inits = sample_unit_inits(dim=2, n_inits=n_inits, seed=tseed, norm=1.0)
            feat = extract_problem_features(
                fn.value, fn.grad, fn.hessian, inits[0], fn.bounds, rho_true=rho, probe_seed=tseed + 7
            )
            Q_nc = None
            A_mat = fn.A
        elif t["kind"] == "quad":
            fn = HighDimQuadratic(dim=dim, kappa=float(t["kappa"]), rotated=bool(t["rot"]), rot_seed=tseed + 3)
            inits = sample_unit_inits(dim=dim, n_inits=n_inits, seed=tseed, norm=1.0)
            feat = extract_problem_features(
                fn.value, fn.grad, fn.hessian, inits[0], fn.bounds, rho_true=rho, probe_seed=tseed + 7
            )
            Q_nc = None
            A_mat = fn.A
        else:
            fname = str(t["func"])
            fn = make_nonconvex_function(fname, dim=dim)
            Q_nc = haar_orthogonal_matrix(dim, seed=tseed + 3) if t["rot"] else None
            base_inits = sample_box_inits(fn.bounds, dim=dim, n_inits=n_inits, seed=tseed)
            inits = (base_inits @ Q_nc.T) if Q_nc is not None else base_inits

            def _v(x, _f=fn, _Q=Q_nc):
                return _f.value(_Q.T @ x) if _Q is not None else _f.value(x)

            def _g(x, _f=fn, _Q=Q_nc):
                return (_Q @ _f.grad(_Q.T @ x)) if _Q is not None else _f.grad(x)

            def _h(x, _f=fn, _Q=Q_nc):
                return (_Q @ _f.hessian(_Q.T @ x) @ _Q.T) if _Q is not None else _f.hessian(x)

            feat = extract_problem_features(
                _v, _g, _h, inits[0], fn.bounds, rho_true=rho, probe_seed=tseed + 7
            )
            A_mat = None

        rec_opt_bal, tag_bal = select_optimizer_rule(feat, mode="balanced")
        rec_opt_stab, tag_stab = select_optimizer_rule(feat, mode="stability")

        # Run all 6 optimizers x B=20 configs + Default Adam across all 20 inits
        task_recs: List[Dict[str, Any]] = []
        for opt_name in optimizers:
            cfgs_o = list(tuning_map[opt_name])
            if opt_name == "adam":
                cfgs_o.append(default_adam_cfg)
            cfgs_all, iids, sds, nseeds, X0_list = [], [], [], [], []
            for cfg in cfgs_o:
                for iid in range(n_inits):
                    cfgs_all.append(cfg)
                    iids.append(iid)
                    sds.append(tseed + iid)
                    nseeds.append(tseed + 9000 + iid)
                    X0_list.append(inits[iid])
            X0_b = np.vstack(X0_list)

            if t["kind"] in ("quad", "quad2d"):
                recs = run_quadratic_batch(
                    A=A_mat,
                    x0_batch=X0_b,
                    cfgs=cfgs_all,
                    init_ids=iids,
                    seeds=sds,
                    budget_T=T,
                    tau=tau,
                    rho=rho,
                    noise_seeds=nseeds if rho > 0 else None,
                    meta_common={
                        "task_id": tid,
                        "func_name": fn.name,
                        "kappa": float(t["kappa"]),
                        "rotated": bool(t["rot"]),
                    },
                )
            else:
                recs = run_nonconvex_batch(
                    func_name=str(t["func"]),
                    dim=dim,
                    x0_batch=X0_b,
                    cfgs=cfgs_all,
                    init_ids=iids,
                    seeds=sds,
                    budget_T=T,
                    tau_global=tau,
                    rho=rho,
                    Q=Q_nc,
                    meta_common={"task_id": tid},
                )
            task_recs.extend(recs)

        all_raw.extend(task_recs)
        tdf = pd.DataFrame(task_recs)
        tdf["grad_evals_censored"] = np.where(
            tdf["converged"].to_numpy(dtype=bool),
            tdf["grad_evals_to_target"].to_numpy(dtype=np.float64),
            tdf["budget_T"].to_numpy(dtype=np.float64),
        )

        # Helper to select best config on dev (init 0..5) and score on held-out test (init 6..19)
        def _eval_opt(opt_n: str, forced_cid: Optional[int] = None) -> Dict[str, float]:
            sub = tdf[tdf["optimizer"] == opt_n]
            if forced_cid is not None:
                best_cid = forced_cid
                grid_sa = float(sub[sub["config_id"] == forced_cid]["converged"].mean())
            else:
                sub_eq = sub[sub["config_id"] >= 0]
                grid_sa = float(sub_eq["converged"].mean())
                dev = sub_eq[sub_eq["init_id"].isin(dev_ids)]
                agg = (
                    dev.groupby("config_id")
                    .agg(
                        s_a=("converged", "mean"),
                        div=("diverged", "mean"),
                        med_gap=(
                            "rel_gap_final",
                            lambda s: float(np.nanmedian(s)) if np.any(np.isfinite(s)) else np.inf,
                        ),
                        med_ev=("grad_evals_censored", "median"),
                    )
                    .sort_values(
                        ["s_a", "div", "med_ev", "med_gap"]
                        if t["kind"] in ("quad", "quad2d")
                        else ["s_a", "div", "med_gap", "med_ev"],
                        ascending=[False, True, True, True],
                    )
                )
                best_cid = int(agg.index[0])
            tst = sub[(sub["config_id"] == best_cid) & (sub["init_id"].isin(test_ids))]
            fg = tst["rel_gap_final"].to_numpy(dtype=np.float64)
            med_gap = float(np.nanmedian(fg)) if np.any(np.isfinite(fg)) else np.nan
            return {
                "opt": opt_n,
                "grid_S_A": grid_sa,
                "test_S_A": float(tst["converged"].mean()),
                "test_evals": float(tst["grad_evals_censored"].median()),
                "test_gap": med_gap,
                "test_div": float(tst["diverged"].mean()),
            }

        per_opt = {o: _eval_opt(o) for o in optimizers}
        def_adam = _eval_opt("adam", forced_cid=-2)
        tuned_adam = per_opt["adam"]
        rule_bal = per_opt[rec_opt_bal]
        rule_stab = per_opt[rec_opt_stab]

        # Full 6-optimizer Grid (select best (opt, config) on dev inits 0..5 -> eval on test 6..19)
        sub_all = tdf[tdf["config_id"] >= 0]
        dev_all = sub_all[sub_all["init_id"].isin(dev_ids)]
        agg_all = (
            dev_all.groupby(["optimizer", "config_id"])
            .agg(
                s_a=("converged", "mean"),
                div=("diverged", "mean"),
                med_gap=(
                    "rel_gap_final",
                    lambda s: float(np.nanmedian(s)) if np.any(np.isfinite(s)) else np.inf,
                ),
                med_ev=("grad_evals_censored", "median"),
            )
            .sort_values(
                ["s_a", "div", "med_ev", "med_gap"]
                if t["kind"] in ("quad", "quad2d")
                else ["s_a", "div", "med_gap", "med_ev"],
                ascending=[False, True, True, True],
            )
        )
        full_best_opt, full_best_cid = agg_all.index[0]
        full_tst = sub_all[
            (sub_all["optimizer"] == full_best_opt)
            & (sub_all["config_id"] == int(full_best_cid))
            & (sub_all["init_id"].isin(test_ids))
        ]
        full_fg = full_tst["rel_gap_final"].to_numpy(dtype=np.float64)
        full_grid = {
            "opt": str(full_best_opt),
            "test_S_A": float(full_tst["converged"].mean()),
            "test_evals": float(full_tst["grad_evals_censored"].median()),
            "test_gap": float(np.nanmedian(full_fg)) if np.any(np.isfinite(full_fg)) else np.nan,
        }

        val_rows.append(
            {
                "task_id": tid,
                "desc": (
                    f"Quad2D k={int(t['kappa'])} th={t['theta']}"
                    if t["kind"] == "quad2d"
                    else (
                        f"Quad d={dim} k={int(t['kappa'])} r={rho} {'Q' if t['rot'] else 'I'}"
                        if t["kind"] == "quad"
                        else f"{t['func']} d={dim} {'Q' if t['rot'] else 'I'}"
                    )
                ),
                "rho_hat": round(feat.rho_hat, 3),
                "off_diag": round(feat.off_diag_ratio, 3),
                "kappa_hat": round(feat.kappa_hat, 1),
                "nonconvex": feat.is_nonconvex,
                "mm_score": round(feat.multimodal_score, 2),
                "rule_bal_opt": rec_opt_bal,
                "rule_stab_opt": rec_opt_stab,
                "full_grid_opt": full_grid["opt"],
                "def_adam_S_A": def_adam["test_S_A"],
                "def_adam_evals": def_adam["test_evals"],
                "def_adam_gap": def_adam["test_gap"],
                "tuned_adam_S_A": tuned_adam["test_S_A"],
                "tuned_adam_evals": tuned_adam["test_evals"],
                "tuned_adam_gap": tuned_adam["test_gap"],
                "rule_bal_S_A": rule_bal["test_S_A"],
                "rule_bal_evals": rule_bal["test_evals"],
                "rule_bal_gap": rule_bal["test_gap"],
                "rule_stab_S_A": rule_stab["test_S_A"],
                "rule_stab_evals": rule_stab["test_evals"],
                "rule_stab_gap": rule_stab["test_gap"],
                "full_grid_S_A": full_grid["test_S_A"],
                "full_grid_evals": full_grid["test_evals"],
                "full_grid_gap": full_grid["test_gap"],
            }
        )

    elapsed = time.perf_counter() - t0
    raw_df = pd.DataFrame(all_raw)
    raw_df.insert(0, "run_id", np.arange(len(raw_df), dtype=np.int64))
    val_df = pd.DataFrame(val_rows)

    raw_dir = ROOT / "results" / "raw_logs"
    tab_dir = ROOT / "results" / "tables"
    raw_df.to_csv(raw_dir / "rq3_heldout_runs.csv", index=False)
    val_df.to_csv(tab_dir / "rq3_selection_validation.csv", index=False)

    # Aggregate comparison across all 12 completely unseen tasks
    agg_rows = []
    for label, sa_c, ev_c, gap_c, cost in [
        ("Default Adam (lr=0.01)", "def_adam_S_A", "def_adam_evals", "def_adam_gap", 1),
        ("Tuned Adam (SBS, B=20)", "tuned_adam_S_A", "tuned_adam_evals", "tuned_adam_gap", 20),
        ("Our Rule — Balanced (B=20)", "rule_bal_S_A", "rule_bal_evals", "rule_bal_gap", 20),
        ("Our Rule — Stability (B=20)", "rule_stab_S_A", "rule_stab_evals", "rule_stab_gap", 20),
        ("Full 6-Opt Grid (6xB=120)", "full_grid_S_A", "full_grid_evals", "full_grid_gap", 120),
    ]:
        # Speedup ratio vs Tuned Adam on tasks where either converges (or all 12 tasks)
        speedup_vs_adam = float(
            np.exp(
                np.mean(
                    np.log(
                        np.maximum(val_df["tuned_adam_evals"], 1.0)
                        / np.maximum(val_df[ev_c], 1.0)
                    )
                )
            )
        )
        # Gap reduction ratio vs Tuned Adam on non-convex tasks (H10-H12)
        nc = val_df[val_df["nonconvex"]]
        nc_gap_mean = float(nc[gap_c].mean())
        agg_rows.append(
            {
                "method": label,
                "tuning_configs_per_task": cost,
                "mean_test_S_A_all12": float(val_df[sa_c].mean()),
                "median_test_evals_all12": float(val_df[ev_c].median()),
                "mean_test_evals_all12": float(val_df[ev_c].mean()),
                "geomean_speedup_vs_tuned_adam": speedup_vs_adam,
                "nonconvex_mean_rel_gap": nc_gap_mean,
            }
        )

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(tab_dir / "rq3_aggregate_summary.csv", index=False)

    print(f"[RQ3] Completed 12 unseen held-out tasks ({len(raw_df):,} runs) in {elapsed:.2f}s!")
    print("\n=== RQ3 PER-TASK HELD-OUT VALIDATION (12 Completely Unseen Tasks) ===")
    show_cols = [
        "task_id",
        "desc",
        "rule_bal_opt",
        "full_grid_opt",
        "def_adam_S_A",
        "tuned_adam_S_A",
        "rule_bal_S_A",
        "full_grid_S_A",
        "tuned_adam_evals",
        "rule_bal_evals",
        "full_grid_evals",
        "tuned_adam_gap",
        "rule_bal_gap",
    ]
    print(val_df[show_cols].round(3).to_string(index=False))
    print("\n=== RQ3 AGGREGATE COMPARISON ACROSS ALL 12 UNSEEN TASKS ===")
    print(agg_df.round(3).to_string(index=False))
    return val_df, agg_df


if __name__ == "__main__":
    run_rq3_heldout_validation()
