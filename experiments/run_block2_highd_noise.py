"""Block 2 Experiment: High-Dimensional Quadratics (d -> 100), Haar Rotation & Noise.

Runs two tightly coordinated protocols in float64 using vectorized BLAS batching
and multi-core ProcessPoolExecutor:
  Part A — Full Equal-Budget Benchmark (B = 20 configs/optimizer):
    - d in {2, 10, 50, 100}, kappa in {1, 10, 100, 1000}, rho in {0, 0.01, 0.05, 0.1, 0.2}
    - Unrotated (Q = I_d) paired via Common Random Numbers (CRN) against 10 independent
      Haar-uniform random orthogonal rotations Q_s (sign-corrected QR).
    - 10 shared seeds (seeds 0..3 = dev for config selection; seeds 4..9 = held-out test).
    - Separate analytical_ref baselines for GD and Polyak (never mixed into B=20 pool).
    -> Saves 100% raw logs (incl. failures/divergences) to results/raw_logs/block2_highd_noise.csv
    -> Generates Table 3 (CSV + Springer LNCS LaTeX) in results/tables/table3_highd_noise.{csv,tex}

  Part B — Aligned 20-LR Sweeps (canonical defaults, identical 20 log-LRs on y-axis):
    - Map 1 (Fig. 2: LR x kappa): d=50, rotated=True (10 Haar Q_s), rho=0, tau=1e-6,
      kappa in {1, 3, 10, 30, 100, 300, 1000}.
    - Map 2 (Fig. 3: LR x rho):   d=50, kappa=100, rotated=True (10 Haar Q_s),
      UNIFORM tau=1e-2 across all rho in {0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2}
      (uniform tau eliminates any threshold-switch artifact between rho=0 and rho>0).
    -> Saves raw logs to results/raw_logs/block2_stability_maps.csv
    -> Generates Paper Fig. 2 & Fig. 3 (300 DPI PNG + PDF) in results/figures/
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.batch_quadratic import run_quadratic_batch
from src.functions import HighDimQuadratic, sample_unit_inits
from src.optimizers import OptimizerConfig
from src.stats import build_tuning_configs, load_yaml, summarize_runs, wilson_ci


def _run_block2_worker(task: Tuple[int, float, int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Worker computing all (rho, rotated, optimizer, B=20 configs, 10 seeds) for one (dim, kappa)."""
    dim, kappa, master_seed, cfg_payload = task
    optimizers: List[str] = cfg_payload["optimizers"]
    rhos: List[float] = cfg_payload["rhos"]
    n_seeds: int = cfg_payload["n_seeds"]
    budget_T: int = cfg_payload["budget_T"]
    tau_noiseless: float = cfg_payload["tau_noiseless"]
    tau_noisy: float = cfg_payload["tau_noisy"]
    div_x: float = cfg_payload["diverge_x_norm"]
    div_f: float = cfg_payload["diverge_f_abs"]
    tuning_map: Dict[str, List[OptimizerConfig]] = cfg_payload["tuning_map"]

    # Shared unit-norm base initializations for all seeds s = 0..n_seeds-1
    base_inits = sample_unit_inits(dim=dim, n_inits=n_seeds, seed=master_seed + 500 * dim, norm=1.0)

    # Pre-build unrotated and per-seed Haar-rotated matrices
    fn_id = HighDimQuadratic(dim=dim, kappa=kappa, rotated=False)
    fn_rots = [
        HighDimQuadratic(dim=dim, kappa=kappa, rotated=True, rot_seed=master_seed + 10000 * dim + 100 * s)
        for s in range(n_seeds)
    ]

    lr_gd_star = fn_id.analytical_gd_lr()
    lr_hb_star, beta_hb_star = fn_id.analytical_polyak_params()
    ref_map = {
        "gd": [OptimizerConfig("gd", lr=lr_gd_star, config_id=-1)],
        "polyak": [OptimizerConfig("polyak", lr=lr_hb_star, beta=beta_hb_star, config_id=-1)],
    }

    records: List[Dict[str, Any]] = []

    for rho in rhos:
        tau = tau_noiseless if rho == 0.0 else tau_noisy
        for rotated in (False, True):
            for s in range(n_seeds):
                fn = fn_rots[s] if rotated else fn_id
                x0_s = (fn.Q @ base_inits[s]) if rotated else base_inits[s]
                nseed = master_seed + 70000 * dim + 1000 * int(round(rho * 1000)) + s
                rot_mat = fn.Q if (rotated and rho > 0.0) else None

                # 1) Equal-budget B = 20 configs per optimizer (batched over 20 configs)
                for opt_name in optimizers:
                    opt_cfgs = tuning_map[opt_name]
                    n_c = len(opt_cfgs)
                    X0_b = np.repeat(x0_s[None, :], n_c, axis=0)
                    recs = run_quadratic_batch(
                        A=fn.A,
                        x0_batch=X0_b,
                        cfgs=opt_cfgs,
                        init_ids=[s] * n_c,
                        seeds=[s] * n_c,
                        budget_T=budget_T,
                        tau=tau,
                        rho=rho,
                        noise_seeds=[nseed] * n_c if rho > 0.0 else None,
                        noise_rotation=rot_mat,
                        diverge_x_norm=div_x,
                        diverge_f_abs=div_f,
                        meta_common={
                            "block": "block2_highd_noise",
                            "config_mode": "equal_budget",
                            "func_name": "highd_quadratic",
                            "kappa": float(kappa),
                            "theta_deg": np.nan,
                            "rotated": bool(rotated),
                        },
                    )
                    records.extend(recs)

                # 2) Analytical theoretical reference (separate config_mode)
                for opt_name, ref_cfgs in ref_map.items():
                    X0_b = x0_s[None, :]
                    recs = run_quadratic_batch(
                        A=fn.A,
                        x0_batch=X0_b,
                        cfgs=ref_cfgs,
                        init_ids=[s],
                        seeds=[s],
                        budget_T=budget_T,
                        tau=tau,
                        rho=rho,
                        noise_seeds=[nseed] if rho > 0.0 else None,
                        noise_rotation=rot_mat,
                        diverge_x_norm=div_x,
                        diverge_f_abs=div_f,
                        meta_common={
                            "block": "block2_highd_noise",
                            "config_mode": "analytical_ref",
                            "func_name": "highd_quadratic",
                            "kappa": float(kappa),
                            "theta_deg": np.nan,
                            "rotated": bool(rotated),
                        },
                    )
                    records.extend(recs)

    return records


def _run_map_worker(task: Tuple[str, int, float, float, float, int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Worker computing one column of an Aligned 20-LR Stability Map (Fig. 2 or Fig. 3)."""
    map_name, dim, kappa, rho, tau, master_seed, cfg_payload = task
    optimizers: List[str] = cfg_payload["optimizers"]
    n_seeds: int = cfg_payload["n_seeds"]
    budget_T: int = cfg_payload["budget_T"]
    div_x: float = cfg_payload["diverge_x_norm"]
    div_f: float = cfg_payload["diverge_f_abs"]
    aligned_map: Dict[str, List[OptimizerConfig]] = cfg_payload["aligned_map"]

    base_inits = sample_unit_inits(dim=dim, n_inits=n_seeds, seed=master_seed + 900 * dim, norm=1.0)
    records: List[Dict[str, Any]] = []

    for s in range(n_seeds):
        fn = HighDimQuadratic(dim=dim, kappa=kappa, rotated=True, rot_seed=master_seed + 20000 * dim + 100 * s)
        x0_s = fn.Q @ base_inits[s]
        nseed = master_seed + 88000 + int(round(rho * 10000)) * 31 + s
        rot_mat = fn.Q if rho > 0.0 else None

        for opt_name in optimizers:
            opt_cfgs = aligned_map[opt_name]
            n_c = len(opt_cfgs)
            X0_b = np.repeat(x0_s[None, :], n_c, axis=0)
            recs = run_quadratic_batch(
                A=fn.A,
                x0_batch=X0_b,
                cfgs=opt_cfgs,
                init_ids=[s] * n_c,
                seeds=[s] * n_c,
                budget_T=budget_T,
                tau=tau,
                rho=rho,
                noise_seeds=[nseed] * n_c if rho > 0.0 else None,
                noise_rotation=rot_mat,
                diverge_x_norm=div_x,
                diverge_f_abs=div_f,
                meta_common={
                    "block": map_name,
                    "config_mode": "aligned_lr",
                    "func_name": "highd_quadratic",
                    "kappa": float(kappa),
                    "theta_deg": np.nan,
                    "rotated": True,
                },
            )
            records.extend(recs)
    return records


def run_block2_all() -> Tuple[pd.DataFrame, pd.DataFrame]:
    specs = load_yaml(ROOT / "configs" / "experiment_specs.yaml")
    b2 = specs["block2_highd_noise"]
    gspec = specs["global"]
    master_seed = int(gspec["master_seed"])
    optimizers: List[str] = list(b2["optimizers"])

    tuning_map = build_tuning_configs(
        ROOT / "configs" / "tuning_grid.yaml", optimizers, mode="equal_budget"
    )
    aligned_map = build_tuning_configs(
        ROOT / "configs" / "tuning_grid.yaml", optimizers, mode="aligned_lr"
    )

    n_workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    print(f"[Block 2] Using {n_workers} parallel worker processes...")

    # --- Part A: Full Equal-Budget Benchmark ---
    payload_a = {
        "optimizers": optimizers,
        "rhos": [float(r) for r in b2["rhos"]],
        "n_seeds": int(b2["n_seeds"]),
        "budget_T": int(b2["budget_T"]),
        "tau_noiseless": float(b2["tau_noiseless"]),
        "tau_noisy": float(b2["tau_noisy"]),
        "diverge_x_norm": float(gspec["diverge_x_norm"]),
        "diverge_f_abs": float(gspec["diverge_f_abs"]),
        "tuning_map": tuning_map,
    }
    tasks_a = [
        (int(d), float(k), master_seed, payload_a)
        for d in b2["dims"]
        for k in b2["kappas"]
    ]

    t0 = time.perf_counter()
    recs_a: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_block2_worker, t) for t in tasks_a]
        for fut in as_completed(futs):
            recs_a.extend(fut.result())

    df_a = pd.DataFrame(recs_a)
    df_a.insert(0, "run_id", np.arange(len(df_a), dtype=np.int64))
    t_a = time.perf_counter() - t0

    raw_dir = ROOT / "results" / "raw_logs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_a_path = raw_dir / "block2_highd_noise.csv"
    df_a.to_csv(raw_a_path, index=False)
    print(
        f"[Block 2A] Completed {len(df_a):,} runs in {t_a:.2f}s -> {raw_a_path} "
        f"(conv={int(df_a['converged'].sum()):,}, div={int(df_a['diverged'].sum()):,})"
    )

    # --- Part B: Aligned 20-LR Stability Maps (Fig. 2 & Fig. 3) ---
    payload_b = {
        "optimizers": optimizers,
        "n_seeds": int(b2["n_seeds"]),
        "budget_T": int(b2["budget_T"]),
        "diverge_x_norm": float(gspec["diverge_x_norm"]),
        "diverge_f_abs": float(gspec["diverge_f_abs"]),
        "aligned_map": aligned_map,
    }
    map_kappas = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
    map_rhos = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]

    tasks_b = [
        ("map_lr_kappa", 50, k, 0.0, 1e-6, master_seed, payload_b) for k in map_kappas
    ] + [
        ("map_lr_rho", 50, 100.0, r, 1e-2, master_seed, payload_b) for r in map_rhos
    ]

    t1 = time.perf_counter()
    recs_b: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_map_worker, t) for t in tasks_b]
        for fut in as_completed(futs):
            recs_b.extend(fut.result())

    df_b = pd.DataFrame(recs_b)
    df_b.insert(0, "run_id", np.arange(len(df_b), dtype=np.int64))
    t_b = time.perf_counter() - t1
    raw_b_path = raw_dir / "block2_stability_maps.csv"
    df_b.to_csv(raw_b_path, index=False)
    print(f"[Block 2B] Completed {len(df_b):,} aligned-LR map runs in {t_b:.2f}s -> {raw_b_path}")

    return df_a, df_b


def build_table3_and_diagnostics(df_a: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Block 2 raw logs into full summary & compact Paper Table 3 (CSV + TeX)."""
    specs = load_yaml(ROOT / "configs" / "experiment_specs.yaml")
    master_seed = int(specs["global"]["master_seed"])
    tab_dir = ROOT / "results" / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    df = df_a.copy()
    df["grad_evals_censored"] = np.where(
        df["converged"].to_numpy(dtype=bool),
        df["grad_evals_to_target"].to_numpy(dtype=np.float64),
        df["budget_T"].to_numpy(dtype=np.float64),
    )

    rows: List[Dict[str, Any]] = []
    # Dev seeds = 0..3 (40%), Held-out Test seeds = 4..9 (60%)
    dev_seeds = {0, 1, 2, 3}
    test_seeds = {4, 5, 6, 7, 8, 9}

    for (cmode, opt, dim, kappa, rho, rot), grp in df.groupby(
        ["config_mode", "optimizer", "dim", "kappa", "rho", "rotated"], sort=True
    ):
        gstats = summarize_runs(grp, seed=master_seed)
        if cmode == "equal_budget":
            dev = grp[grp["seed"].isin(dev_seeds)]
            tst = grp[grp["seed"].isin(test_seeds)]
            dev_agg = (
                dev.groupby("config_id")
                .agg(
                    s_a=("converged", "mean"),
                    div_rate=("diverged", "mean"),
                    med_evals_cens=("grad_evals_censored", "median"),
                    med_gap=(
                        "rel_gap_final",
                        lambda s: float(np.nanmedian(s)) if np.any(np.isfinite(s)) else np.inf,
                    ),
                )
                .sort_values(
                    ["s_a", "div_rate", "med_evals_cens", "med_gap"],
                    ascending=[False, True, True, True],
                )
            )
            best_cid = int(dev_agg.index[0])
            best_tst = tst[tst["config_id"] == best_cid]
            tstats = summarize_runs(best_tst, seed=master_seed + 17)
            best_lr = float(best_tst["lr"].iloc[0])
        else:
            best_cid = -1
            tstats = gstats
            best_lr = float(grp["lr"].iloc[0])

        rows.append(
            {
                "config_mode": cmode,
                "optimizer": opt,
                "dim": int(dim),
                "kappa": float(kappa),
                "rho": float(rho),
                "rotated": bool(rot),
                "grid_S_A": gstats["S_A"],
                "grid_S_A_ci_low": gstats["S_A_ci_low"],
                "grid_S_A_ci_high": gstats["S_A_ci_high"],
                "grid_n_diverged": gstats["n_diverged"],
                "best_dev_config_id": best_cid,
                "best_dev_lr": best_lr,
                "test_S_A": tstats["S_A"],
                "test_S_A_ci_low": tstats["S_A_ci_low"],
                "test_S_A_ci_high": tstats["S_A_ci_high"],
                "test_evals_median": tstats["grad_evals_all_median"],
                "test_evals_iqr": tstats["grad_evals_all_iqr"],
                "test_gap_median": tstats["rel_gap_median"],
                "test_gap_iqr": tstats["rel_gap_iqr"],
            }
        )

    sum_df = pd.DataFrame(rows)
    full_path = tab_dir / "block2_summary_full.csv"
    sum_df.to_csv(full_path, index=False)
    print(f"[Block 2] Saved full summary ({len(sum_df)} rows) -> {full_path}")

    # Curate compact Table 3 for Springer LNCS paper (representative regimes spanning d, kappa, rho, Q vs I)
    regimes = [
        (10, 100.0, 0.0, False, "d=10, k=100, rho=0, I"),
        (10, 100.0, 0.0, True, "d=10, k=100, rho=0, Q"),
        (50, 100.0, 0.0, False, "d=50, k=100, rho=0, I"),
        (50, 100.0, 0.0, True, "d=50, k=100, rho=0, Q"),
        (100, 100.0, 0.0, True, "d=100, k=100, rho=0, Q"),
        (50, 1000.0, 0.0, False, "d=50, k=1000, rho=0, I"),
        (50, 1000.0, 0.0, True, "d=50, k=1000, rho=0, Q"),
        (50, 100.0, 0.05, True, "d=50, k=100, rho=0.05, Q"),
        (50, 100.0, 0.10, True, "d=50, k=100, rho=0.10, Q"),
        (50, 100.0, 0.20, True, "d=50, k=100, rho=0.20, Q"),
    ]
    t3_rows = []
    eq = sum_df[sum_df["config_mode"] == "equal_budget"]
    for d, k, r, rot, label in regimes:
        sub = eq[(eq["dim"] == d) & (eq["kappa"] == k) & (eq["rho"] == r) & (eq["rotated"] == rot)]
        for _, rr in sub.iterrows():
            t3_rows.append({"regime": label, **rr.to_dict()})
    t3_df = pd.DataFrame(t3_rows)
    t3_csv = tab_dir / "table3_highd_noise.csv"
    t3_df.to_csv(t3_csv, index=False)
    print(f"[Block 2] Saved curated Paper Table 3 -> {t3_csv}")

    # Print crisp console summaries for verification
    print("\n=== DIAGNOSTIC 1: Haar Rotation Effect in d=50 (rho=0, equal_budget B=20) ===")
    for k in [100.0, 1000.0]:
        sub = eq[(eq["dim"] == 50) & (eq["kappa"] == k) & (eq["rho"] == 0.0)]
        print(f"\n  kappa = {int(k)}, d = 50, rho = 0.0:")
        piv = sub.pivot(index="optimizer", columns="rotated", values=["grid_S_A", "test_evals_median"])
        print(piv.round(3).to_string())

    print("\n=== DIAGNOSTIC 2: Dimension Scaling (d=2 -> 100, kappa=100, rho=0, rotated=True) ===")
    sub_d = eq[(eq["kappa"] == 100.0) & (eq["rho"] == 0.0) & (eq["rotated"] == True)]
    print("Grid S_A:")
    print(sub_d.pivot(index="optimizer", columns="dim", values="grid_S_A").round(3).to_string())
    print("Held-out Test Median grad_evals:")
    print(sub_d.pivot(index="optimizer", columns="dim", values="test_evals_median").round(1).to_string())

    print("\n=== DIAGNOSTIC 3: Noise Scaling (d=50, kappa=100, rotated=True, rho=0 -> 0.2) ===")
    sub_r = eq[(eq["dim"] == 50) & (eq["kappa"] == 100.0) & (eq["rotated"] == True)]
    print("Grid S_A:")
    print(sub_r.pivot(index="optimizer", columns="rho", values="grid_S_A").round(3).to_string())
    print("Held-out Test Median grad_evals:")
    print(sub_r.pivot(index="optimizer", columns="rho", values="test_evals_median").round(1).to_string())

    return sum_df


def make_figs_2_and_3(df_b: pd.DataFrame) -> None:
    """Render publication-ready Paper Fig. 2 (LR x kappa) and Fig. 3 (LR x rho)."""
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.4,
        }
    )

    opt_order = ["gd", "polyak", "nag", "adagrad", "rmsprop", "adam"]
    opt_titles = {
        "gd": "GD",
        "polyak": "Polyak Momentum",
        "nag": "Nesterov (NAG)",
        "adagrad": "AdaGrad",
        "rmsprop": "RMSProp",
        "adam": "Adam",
    }

    def _plot_heatmap_grid(
        sub_df: pd.DataFrame,
        x_col: str,
        x_fmt,
        x_label: str,
        suptitle: str,
        out_stem: str,
    ) -> None:
        agg = (
            sub_df.groupby(["optimizer", "lr", x_col])["converged"]
            .mean()
            .reset_index(name="S_A")
        )
        lrs = np.sort(agg["lr"].unique())[::-1]  # largest LR at top, smallest at bottom
        xs = np.sort(agg[x_col].unique())

        fig, axs = plt.subplots(2, 3, figsize=(10.8, 6.1), dpi=300, sharex=True, sharey=True)
        for ax, opt in zip(axs.flat, opt_order):
            piv = (
                agg[agg["optimizer"] == opt]
                .pivot(index="lr", columns=x_col, values="S_A")
                .reindex(index=lrs, columns=xs)
            )
            im = ax.imshow(piv.values, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
            ax.set_title(opt_titles[opt], fontweight="bold")
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels([x_fmt(v) for v in xs])
            ytick_idx = [0, 4, 9, 14, 19]
            ax.set_yticks(ytick_idx)
            ax.set_yticklabels([f"{lrs[i]:.1e}" for i in ytick_idx])
            # Draw subtle mean-S_A badge in bottom-right corner
            mean_sa = float(np.mean(piv.values))
            ax.text(
                0.97,
                0.04,
                rf"$\overline{{S}}_A={mean_sa:.2f}$",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#94A3B8", alpha=0.90),
            )

        for ax in axs[1, :]:
            ax.set_xlabel(x_label)
        for ax in axs[:, 0]:
            ax.set_ylabel(r"Learning rate $\eta$ (log scale)")

        fig.suptitle(suptitle, fontweight="bold", fontsize=10.2)
        fig.subplots_adjust(right=0.90, top=0.90, hspace=0.22, wspace=0.10)
        cax = fig.add_axes([0.92, 0.13, 0.018, 0.75])
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label(r"Stability Rate $S_A$ (10 Haar-rotated seeds)")

        png_p = fig_dir / f"{out_stem}.png"
        pdf_p = fig_dir / f"{out_stem}.pdf"
        plt.savefig(png_p, dpi=300, bbox_inches="tight")
        plt.savefig(pdf_p, bbox_inches="tight")
        plt.close(fig)
        print(f"[Block 2] Saved {out_stem} -> {png_p} & {pdf_p}")

    # Fig. 2: LR x kappa (d=50, Haar-rotated, rho=0, tau=1e-6)
    _plot_heatmap_grid(
        sub_df=df_b[df_b["block"] == "map_lr_kappa"],
        x_col="kappa",
        x_fmt=lambda v: f"{int(v)}",
        x_label=r"Condition number $\kappa$",
        suptitle=r"Stability Map 1 (LR $\times$ $\kappa$): $d=50$, Haar-rotated $Q$, $\rho=0$, $\tau=10^{-6}$, $T=3000$",
        out_stem="fig2_stability_lr_kappa",
    )

    # Fig. 3: LR x rho (d=50, kappa=100, Haar-rotated, uniform tau=1e-2)
    _plot_heatmap_grid(
        sub_df=df_b[df_b["block"] == "map_lr_rho"],
        x_col="rho",
        x_fmt=lambda v: f"{v:g}",
        x_label=r"Relative Gaussian noise level $\rho$",
        suptitle=r"Stability Map 2 (LR $\times$ $\rho$): $d=50$, $\kappa=100$, Haar-rotated $Q$, uniform $\tau=10^{-2}$, $T=3000$",
        out_stem="fig3_stability_lr_rho",
    )


if __name__ == "__main__":
    if "--reanalyze" in sys.argv:
        pa = ROOT / "results" / "raw_logs" / "block2_highd_noise.csv"
        pa_gz = ROOT / "results" / "raw_logs" / "block2_highd_noise.csv.gz"
        pb = ROOT / "results" / "raw_logs" / "block2_stability_maps.csv"
        pb_gz = ROOT / "results" / "raw_logs" / "block2_stability_maps.csv.gz"
        df_a = pd.read_csv(pa if pa.exists() else pa_gz)
        df_b = pd.read_csv(pb if pb.exists() else pb_gz)
    else:
        df_a, df_b = run_block2_all()
    build_table3_and_diagnostics(df_a)
    make_figs_2_and_3(df_b)
