"""Block 1 Experiment: 2D Orthogonal Rotation Sensitivity (theta x kappa).

Runs 6 first-order optimizers (GD, Polyak, NAG, AdaGrad, RMSProp, Adam) with strict
equal tuning budget (B = 20 configs/optimizer from configs/tuning_grid.yaml) across:
  - theta in {0, 15, 30, 45, 60, 90} degrees
  - kappa in {1, 10, 100, 1000}
  - 5 shared unit-norm initializations rotated synchronously: x0_rot = R_theta @ x0

Also runs separate Analytical Reference baselines (optimal fixed GD & Polyak Heavy-Ball)
tagged as `config_mode='analytical_ref'` so they remain cleanly separated from tuned runs.

Outputs:
  - results/raw_logs/block1_rotation.csv       (100% of runs incl. failures/divergences)
  - results/tables/block1_summary.csv          (S_A + Wilson CI, Median/IQR + Bootstrap CI)
  - results/figures/fig1_rotation_2d.png/.pdf  (Paper Fig. 1: 0 deg vs 45 deg + curves)
  - results/figures/fig1b_theta_kappa_sa.png   (Preview of S_A across theta x kappa)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.functions import RotatedQuadratic2D, rotation_matrix_2d, sample_unit_inits
from src.optimizers import OptimizerConfig
from src.runner import run_optimization
from src.stats import build_tuning_configs, load_yaml, summarize_runs


def run_block1() -> pd.DataFrame:
    specs = load_yaml(ROOT / "configs" / "experiment_specs.yaml")
    b1 = specs["block1_rotation_2d"]
    gspec = specs["global"]
    master_seed = int(gspec["master_seed"])

    optimizers: List[str] = list(b1["optimizers"])
    thetas_deg: List[float] = [float(t) for t in b1["thetas_deg"]]
    kappas: List[float] = [float(k) for k in b1["kappas"]]
    n_inits = int(b1["n_inits"])
    init_norm = float(b1["init_norm"])
    budget_T = int(b1["budget_T"])
    tau = float(b1["tau"])

    tuning_map = build_tuning_configs(
        ROOT / "configs" / "tuning_grid.yaml", optimizers, mode="equal_budget"
    )

    # Fixed base unit-norm initializations at theta = 0; synchronously rotated for all theta
    # Include the canonical showcase vector (0.8, 0.6) as init_id=0 plus 4 diverse angles
    base_inits = sample_unit_inits(dim=2, n_inits=n_inits, seed=master_seed + 101, norm=init_norm)
    base_inits[0] = np.array([0.8, 0.6], dtype=np.float64) * init_norm

    records: List[Dict[str, Any]] = []
    run_id = 0
    t0 = time.perf_counter()

    for kappa in kappas:
        for theta in thetas_deg:
            fn = RotatedQuadratic2D(kappa=kappa, theta_deg=theta)
            R = rotation_matrix_2d(theta)

            # 1) Equal-budget 20-config sweep for all 6 optimizers
            for opt_name in optimizers:
                for cfg in tuning_map[opt_name]:
                    for init_id in range(n_inits):
                        x0_rot = R @ base_inits[init_id]
                        rec, _ = run_optimization(
                            func=fn,
                            x0=x0_rot,
                            opt_cfg=cfg,
                            budget_T=budget_T,
                            tau=tau,
                            rho=0.0,
                            diverge_x_norm=float(gspec["diverge_x_norm"]),
                            diverge_f_abs=float(gspec["diverge_f_abs"]),
                            stop_on_target=True,
                            record_trajectory=False,
                            compute_final_hessian=False,  # constant H = A_kappa_theta
                            run_meta={
                                "run_id": run_id,
                                "block": "block1_rotation_2d",
                                "config_mode": "equal_budget",
                                "seed": master_seed + 101,
                                "init_id": init_id,
                                "hessian_min_eig_final": 1.0,
                            },
                        )
                        records.append(rec)
                        run_id += 1

            # 2) Analytical theoretical references (strictly separated from tuning pool)
            lr_gd_star = fn.analytical_gd_lr()
            lr_hb_star, beta_hb_star = fn.analytical_polyak_params()
            ref_cfgs = [
                OptimizerConfig("gd", lr=lr_gd_star, config_id=-1),
                OptimizerConfig("polyak", lr=lr_hb_star, beta=beta_hb_star, config_id=-1),
            ]
            for cfg in ref_cfgs:
                for init_id in range(n_inits):
                    x0_rot = R @ base_inits[init_id]
                    rec, _ = run_optimization(
                        func=fn,
                        x0=x0_rot,
                        opt_cfg=cfg,
                        budget_T=budget_T,
                        tau=tau,
                        rho=0.0,
                        diverge_x_norm=float(gspec["diverge_x_norm"]),
                        diverge_f_abs=float(gspec["diverge_f_abs"]),
                        stop_on_target=True,
                        record_trajectory=False,
                        compute_final_hessian=False,
                        run_meta={
                            "run_id": run_id,
                            "block": "block1_rotation_2d",
                            "config_mode": "analytical_ref",
                            "seed": master_seed + 101,
                            "init_id": init_id,
                            "hessian_min_eig_final": 1.0,
                        },
                    )
                    records.append(rec)
                    run_id += 1

    elapsed = time.perf_counter() - t0
    df = pd.DataFrame(records)

    raw_dir = ROOT / "results" / "raw_logs"
    tab_dir = ROOT / "results" / "tables"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / "block1_rotation.csv"
    df.to_csv(raw_path, index=False)
    print(f"[Block 1] Completed {len(df):,} runs in {elapsed:.2f}s -> {raw_path}")
    sum_df = summarize_and_report(df)
    return df, sum_df

def summarize_and_report(df: pd.DataFrame) -> pd.DataFrame:
    specs = load_yaml(ROOT / "configs" / "experiment_specs.yaml")
    b1 = specs["block1_rotation_2d"]
    master_seed = int(specs["global"]["master_seed"])
    optimizers: List[str] = list(b1["optimizers"])

    # Censored grad_evals: failed/diverged runs are penalized at budget_T (never rewarded as 2 steps!)
    df = df.copy()
    df["grad_evals_censored"] = np.where(
        df["converged"].to_numpy(dtype=bool),
        df["grad_evals_to_target"].to_numpy(dtype=np.float64),
        df["budget_T"].to_numpy(dtype=np.float64),
    )

    tab_dir = ROOT / "results" / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    for (cmode, opt, kappa, theta), grp in df.groupby(
        ["config_mode", "optimizer", "kappa", "theta_deg"], sort=True
    ):
        stats = summarize_runs(grp, seed=master_seed)
        if cmode == "equal_budget":
            dev = grp[grp["init_id"].isin([0, 1])]
            tst = grp[grp["init_id"].isin([2, 3, 4])]
            dev_agg = (
                dev.groupby("config_id")
                .agg(
                    s_a=("converged", "mean"),
                    div_rate=("diverged", "mean"),
                    med_evals_cens=("grad_evals_censored", "median"),
                    med_gap=("rel_gap_final", lambda s: float(np.nanmedian(s)) if np.any(np.isfinite(s)) else np.inf),
                )
                .sort_values(
                    ["s_a", "div_rate", "med_evals_cens", "med_gap"],
                    ascending=[False, True, True, True],
                )
            )
            best_cid = int(dev_agg.index[0])
            best_tst = tst[tst["config_id"] == best_cid]
            best_s_a = float(best_tst["converged"].mean())
            best_med_evals = float(best_tst["grad_evals_censored"].median())
            finite_gaps = best_tst["rel_gap_final"].to_numpy(dtype=np.float64)
            best_med_gap = (
                float(np.nanmedian(finite_gaps)) if np.any(np.isfinite(finite_gaps)) else np.nan
            )
        else:
            best_cid = -1
            best_s_a = stats["S_A"]
            best_med_evals = stats["grad_evals_all_median"]
            best_med_gap = stats["rel_gap_median"]

        summary_rows.append(
            {
                "config_mode": cmode,
                "optimizer": opt,
                "kappa": kappa,
                "theta_deg": theta,
                **stats,
                "best_dev_config_id": best_cid,
                "best_test_S_A": best_s_a,
                "best_test_grad_evals_median": best_med_evals,
                "best_test_rel_gap_median": best_med_gap,
            }
        )

    sum_df = pd.DataFrame(summary_rows)
    sum_path = tab_dir / "block1_summary.csv"
    sum_df.to_csv(sum_path, index=False)
    print(f"[Block 1] Saved summary table ({len(sum_df)} rows) -> {sum_path}")

    for k in [100.0, 1000.0]:
        print(f"\n=== Block 1 Diagnostic (kappa = {int(k)}, equal_budget B=20) ===")
        sub = sum_df[(sum_df["config_mode"] == "equal_budget") & (sum_df["kappa"] == k)]
        piv_sa = sub.pivot(index="optimizer", columns="theta_deg", values="S_A")
        piv_ev = sub.pivot(
            index="optimizer", columns="theta_deg", values="best_test_grad_evals_median"
        )
        print("Grid Stability S_A:")
        print(piv_sa.round(3).to_string())
        print("Best-Tuned Test Censored Median grad_evals (2000 = budget cap / failed):")
        print(piv_ev.round(1).to_string())

    return sum_df


def make_fig1(df: pd.DataFrame, sum_df: pd.DataFrame) -> None:
    """Generate publication-ready Paper Fig. 1 (300 DPI PNG + PDF) & theta x kappa preview."""
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    specs = load_yaml(ROOT / "configs" / "experiment_specs.yaml")
    sc = specs["block1_rotation_2d"]["fig1_showcase"]
    kappa = float(sc["kappa"])
    x0_base = np.array(sc["x0_base"], dtype=np.float64)
    max_steps = 135

    # Pick each optimizer's fair best-tuned config on theta = 0 deg, kappa = 100
    # (from the 20-config equal_budget pool!) to test transfer under 45 deg rotation.
    tuning_map = build_tuning_configs(
        ROOT / "configs" / "tuning_grid.yaml",
        ["gd", "polyak", "nag", "rmsprop", "adam"],
        mode="equal_budget",
    )
    sub0 = sum_df[
        (sum_df["config_mode"] == "equal_budget")
        & (sum_df["kappa"] == kappa)
        & (sum_df["theta_deg"] == 0.0)
    ].set_index("optimizer")

    showcase_opts = ["gd", "polyak", "nag", "adam"]
    chosen_cfgs: Dict[str, OptimizerConfig] = {}
    for opt in showcase_opts:
        cid = int(sub0.loc[opt, "best_dev_config_id"])
        chosen_cfgs[opt] = tuning_map[opt][cid]

    f0 = RotatedQuadratic2D(kappa=kappa, theta_deg=0.0)
    f45 = RotatedQuadratic2D(kappa=kappa, theta_deg=45.0)
    R45 = rotation_matrix_2d(45.0)
    x0_45 = R45 @ x0_base

    trajs_0 = {}
    trajs_45 = {}
    for opt in showcase_opts:
        cfg = chosen_cfgs[opt]
        _, t0 = run_optimization(
            f0, x0_base, cfg, budget_T=max_steps, stop_on_target=False, record_trajectory=True
        )
        _, t45 = run_optimization(
            f45, x0_45, cfg, budget_T=max_steps, stop_on_target=False, record_trajectory=True
        )
        trajs_0[opt] = t0
        trajs_45[opt] = t45

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
        }
    )

    colors = {
        "gd": "#DC2626",
        "polyak": "#1D4ED8",
        "nag": "#7C3AED",
        "adam": "#059669",
    }
    labels = {
        "gd": "GD",
        "polyak": "Polyak",
        "nag": "NAG",
        "adam": "Adam",
    }

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65), dpi=300)

    # Contour grid for panels (a) and (b)
    gx = np.linspace(-1.05, 1.05, 220)
    gy = np.linspace(-1.05, 1.05, 220)
    GX, GY = np.meshgrid(gx, gy)
    Z0 = 0.5 * (f0.A[0, 0] * GX ** 2 + 2 * f0.A[0, 1] * GX * GY + f0.A[1, 1] * GY ** 2)
    Z45 = 0.5 * (
        f45.A[0, 0] * GX ** 2 + 2 * f45.A[0, 1] * GX * GY + f45.A[1, 1] * GY ** 2
    )
    levels = np.geomspace(1e-3, 40.0, 14)

    for ax, Z, trajs, x_start, title in [
        (axes[0], Z0, trajs_0, x0_base, r"(a) Axis-aligned ($\theta=0^\circ$, $\kappa=100$)"),
        (axes[1], Z45, trajs_45, x0_45, r"(b) Rotated ($\theta=45^\circ$, $\kappa=100$)"),
    ]:
        ax.contour(GX, GY, Z, levels=levels, cmap="coolwarm", alpha=0.50, linewidths=0.7)
        for opt in showcase_opts:
            xs = trajs[opt]["xs"]
            lw = 1.9 if opt == "adam" else 1.4
            ls = "-" if opt in ("gd", "adam") else "--"
            ax.plot(
                xs[:, 0],
                xs[:, 1],
                color=colors[opt],
                lw=lw,
                ls=ls,
                label=labels[opt],
                alpha=0.92,
            )
        ax.scatter(
            [x_start[0]], [x_start[1]], color="#0F172A", s=26, zorder=6, label=r"$\mathbf{x}_0$"
        )
        ax.scatter([0.0], [0.0], color="#16A34A", marker="*", s=65, zorder=7, label=r"$\mathbf{x}^*$")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, ls=":", alpha=0.35)
        ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2)

    # Panel (c): Log objective gap vs grad_evals (solid 0 deg vs dashed 45 deg)
    axc = axes[2]
    steps = np.arange(max_steps + 1)
    for opt in showcase_opts:
        f_vals_0 = np.maximum(trajs_0[opt]["fs"], 1e-16)
        f_vals_45 = np.maximum(trajs_45[opt]["fs"], 1e-16)
        axc.semilogy(
            steps,
            f_vals_0,
            color=colors[opt],
            lw=1.7,
            ls="-",
            label=rf"{labels[opt]} ($0^\circ$)",
        )
        axc.semilogy(
            steps,
            f_vals_45,
            color=colors[opt],
            lw=2.1,
            ls=":",
            label=rf"{labels[opt]} ($45^\circ$)",
        )
    axc.axhline(1e-6, color="#64748B", ls="--", lw=0.9, alpha=0.8)
    axc.text(
        4.0,
        2.6e-7,
        r"Target $\tau=10^{-6}$",
        fontsize=7.3,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", alpha=0.92),
    )
    axc.set_xlim(0, max_steps)
    axc.set_ylim(1e-9, 5e1)
    axc.set_xlabel("Gradient evaluations")
    axc.set_ylabel(r"Objective $f_{\kappa,\theta}(\mathbf{x}_t)$ (log)")
    axc.set_title(r"(c) Convergence: $0^\circ$ (solid) vs. $45^\circ$ (dotted)", fontweight="bold")
    axc.grid(True, which="both", ls=":", alpha=0.35)
    axc.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=2, fontsize=6.9)

    plt.tight_layout(pad=1.0)
    png_path = fig_dir / "fig1_rotation_2d.png"
    pdf_path = fig_dir / "fig1_rotation_2d.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Block 1] Saved Paper Fig. 1 -> {png_path} & {pdf_path}")

    # Bonus Preview: S_A Heatmap across theta x kappa for all 6 optimizers
    eq_df = sum_df[sum_df["config_mode"] == "equal_budget"]
    opt_order = ["gd", "polyak", "nag", "adagrad", "rmsprop", "adam"]
    opt_titles = {
        "gd": "GD",
        "polyak": "Polyak Momentum",
        "nag": "Nesterov (NAG)",
        "adagrad": "AdaGrad",
        "rmsprop": "RMSProp",
        "adam": "Adam",
    }
    fig2, axs = plt.subplots(2, 3, figsize=(10.6, 5.4), dpi=300, sharex=True, sharey=True)
    for ax, opt in zip(axs.flat, opt_order):
        piv = eq_df[eq_df["optimizer"] == opt].pivot(
            index="kappa", columns="theta_deg", values="S_A"
        )
        im = ax.imshow(piv.values, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
        ax.set_title(opt_titles[opt], fontweight="bold", fontsize=9.2)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{int(c)}°" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{int(r)}" for r in piv.index])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.values[i, j]
                txt_col = "white" if val < 0.55 else "#0F172A"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=7.5)
    for ax in axs[1, :]:
        ax.set_xlabel(r"Rotation angle $\theta$")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"Condition number $\kappa$")
    fig2.suptitle(
        r"Block 1 Stability Map ($S_A$ over $B=20$ configs $\times$ 5 inits, $\tau=10^{-6}$, $T=2000$)",
        fontweight="bold",
        fontsize=10.2,
    )
    fig2.subplots_adjust(right=0.90, top=0.89, hspace=0.25, wspace=0.12)
    cax = fig2.add_axes([0.92, 0.14, 0.018, 0.72])
    cbar = fig2.colorbar(im, cax=cax)
    cbar.set_label(r"Stability Rate $S_A$")
    prev_path = fig_dir / "fig1b_theta_kappa_sa.png"
    plt.savefig(prev_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"[Block 1] Saved theta x kappa S_A heatmap -> {prev_path}")


if __name__ == "__main__":
    if "--reanalyze" in sys.argv:
        p_csv = ROOT / "results" / "raw_logs" / "block1_rotation.csv"
        p_gz = ROOT / "results" / "raw_logs" / "block1_rotation.csv.gz"
        raw_df = pd.read_csv(p_csv if p_csv.exists() else p_gz)
        summary_df = summarize_and_report(raw_df)
    else:
        raw_df, summary_df = run_block1()
    make_fig1(raw_df, summary_df)
