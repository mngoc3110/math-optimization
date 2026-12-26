"""Block 3 Experiment: 4 Non-Convex Benchmarks (30 Shared Inits) + Tables 1, 2, 4 + Fig. 4.

Runs 6 optimizers x B = 20 equal-budget configs x 30 shared uniform random inits
on Rosenbrock, Rastrigin, Ackley, and Styblinski-Tang in d in {2, 10} (T = 5000).
  - Dev split  : init_id 0..9   (10 inits) -> fair hyperparameter selection
  - Test split : init_id 10..29 (20 inits) -> unbiased Table 4 reporting

Strictly separates:
  - Global minimum attainment   (rel_gap <= 1e-4)
  - Local minimum attainment    (||grad|| <= 1e-4, lambda_min(H) > 0, not global)
  - Stationary point attainment (||grad|| <= 1e-4)
  - Divergence rate             (retained 100% in raw logs)

Outputs:
  - results/raw_logs/block3_nonconvex.csv
  - results/tables/table1_benchmarks.csv
  - results/tables/table2_tuning_protocol.csv
  - results/tables/table4_nonconvex.csv
  - results/figures/fig4_rotation_theta_kappa.{png,pdf}
  - results/figures/fig4b_pareto_regimes.{png,pdf}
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

from src.batch_nonconvex import run_nonconvex_batch
from src.functions import make_nonconvex_function, sample_box_inits
from src.optimizers import OptimizerConfig
from src.stats import build_tuning_configs, load_yaml, summarize_runs, wilson_ci


def _run_block3_worker(
    task: Tuple[str, int, str, int, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    fname, dim, opt_name, master_seed, payload = task
    fn = make_nonconvex_function(fname, dim=dim)
    n_inits = int(payload["n_inits"])
    inits = sample_box_inits(
        fn.bounds, dim=dim, n_inits=n_inits, seed=master_seed + 3000 * dim + abs(hash(fname)) % 997
    )
    # Use deterministic per-function seed independent of Python hash randomization!
    f_idx = {"rosenbrock": 1, "rastrigin": 2, "ackley": 3, "styblinski_tang": 4}[fname]
    inits = sample_box_inits(
        fn.bounds, dim=dim, n_inits=n_inits, seed=master_seed + 3000 * dim + 100 * f_idx
    )

    opt_cfgs: List[OptimizerConfig] = payload["tuning_map"][opt_name]
    cfgs_all: List[OptimizerConfig] = []
    init_ids_all: List[int] = []
    seeds_all: List[int] = []
    X0_rows: List[np.ndarray] = []

    for cfg in opt_cfgs:
        for init_id in range(n_inits):
            cfgs_all.append(cfg)
            init_ids_all.append(init_id)
            seeds_all.append(master_seed + 3000 * dim + 100 * f_idx)
            X0_rows.append(inits[init_id])

    X0_batch = np.vstack(X0_rows)
    return run_nonconvex_batch(
        func_name=fname,
        dim=dim,
        x0_batch=X0_batch,
        cfgs=cfgs_all,
        init_ids=init_ids_all,
        seeds=seeds_all,
        budget_T=int(payload["budget_T"]),
        tau_global=float(payload["tau_global"]),
        grad_stationary_tol=float(payload["grad_stationary_tol"]),
        diverge_x_norm=float(payload["diverge_x_norm"]),
        diverge_f_abs=float(payload["diverge_f_abs"]),
        meta_common={"block": "block3_nonconvex", "config_mode": "equal_budget"},
    )


def run_block3() -> pd.DataFrame:
    specs = load_yaml(ROOT / "configs" / "experiment_specs.yaml")
    b3 = specs["block3_nonconvex"]
    gspec = specs["global"]
    master_seed = int(gspec["master_seed"])
    optimizers: List[str] = list(b3["optimizers"])
    functions: List[str] = list(b3["functions"])
    dims: List[int] = [int(d) for d in b3["dims"]]

    tuning_map = build_tuning_configs(
        ROOT / "configs" / "tuning_grid.yaml", optimizers, mode="equal_budget"
    )
    payload = {
        "n_inits": int(b3["n_inits"]),
        "budget_T": int(b3["budget_T"]),
        "tau_global": float(b3["tau_global"]),
        "grad_stationary_tol": float(b3["grad_stationary_tol"]),
        "diverge_x_norm": float(gspec["diverge_x_norm"]),
        "diverge_f_abs": float(gspec["diverge_f_abs"]),
        "tuning_map": tuning_map,
    }
    tasks = [
        (fname, dim, opt_name, master_seed, payload)
        for fname in functions
        for dim in dims
        for opt_name in optimizers
    ]

    n_workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    print(f"[Block 3] Running {len(tasks)} batches ({len(tasks)*600:,} runs) on {n_workers} workers...")
    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_block3_worker, t) for t in tasks]
        for fut in as_completed(futs):
            records.extend(fut.result())

    df = pd.DataFrame(records)
    df.insert(0, "run_id", np.arange(len(df), dtype=np.int64))
    elapsed = time.perf_counter() - t0

    raw_dir = ROOT / "results" / "raw_logs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / "block3_nonconvex.csv"
    df.to_csv(raw_path, index=False)
    print(
        f"[Block 3] Completed {len(df):,} runs in {elapsed:.2f}s -> {raw_path} "
        f"(global={int(df['reached_global_min'].sum()):,}, "
        f"stationary={int(df['reached_stationary'].sum()):,}, "
        f"local_only={int(df['reached_local_min'].sum()):,}, "
        f"diverged={int(df['diverged'].sum()):,})"
    )
    return df


def build_tables_1_2_4(df3: pd.DataFrame) -> pd.DataFrame:
    specs = load_yaml(ROOT / "configs" / "experiment_specs.yaml")
    tuning_spec = load_yaml(ROOT / "configs" / "tuning_grid.yaml")
    master_seed = int(specs["global"]["master_seed"])
    tab_dir = ROOT / "results" / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    # --- Table 1: Complete Synthetic Benchmark Function Suite ---
    t1_rows = [
        {
            "family": "Rotated Quadratic 2D (Block 1)",
            "dims": "2",
            "kappa_or_hessian": "kappa in {1, 10, 100, 1000}; theta in {0..90 deg}",
            "init_domain": "||x_0||_2 = 1 (5 rotated inits)",
            "x_star": "0",
            "f_star": "0",
            "convexity": "Strongly convex",
            "primary_challenge": "Exact coordinate rotation equivariance test",
        },
        {
            "family": "High-Dim Quadratic (Block 2)",
            "dims": "2, 10, 50, 100",
            "kappa_or_hessian": "log-spaced kappa in {1, 10, 100, 1000}; Q in {I, Haar}",
            "init_domain": "||x_0||_2 = 1 (10 paired CRN seeds)",
            "x_star": "0",
            "f_star": "0",
            "convexity": "Strongly convex",
            "primary_challenge": "High-d scaling, Haar mixing & isotropic noise rho",
        },
        {
            "family": "Rosenbrock (1960)",
            "dims": "2, 10",
            "kappa_or_hessian": "State-dependent H(x); kappa(H(x*))~2508 (d=2)",
            "init_domain": "[-2, 2]^d (30 shared uniform inits)",
            "x_star": "(1, ..., 1)",
            "f_star": "0",
            "convexity": "Non-convex",
            "primary_challenge": "Curved narrow banana valley (continuously rotating axes)",
        },
        {
            "family": "Rastrigin (1974 / 1991)",
            "dims": "2, 10",
            "kappa_or_hessian": "State-dependent H(x); H(0)=(2+40 pi^2)I",
            "init_domain": "[-5.12, 5.12]^d (30 shared uniform inits)",
            "x_star": "0",
            "f_star": "0",
            "convexity": "Non-convex",
            "primary_challenge": "Dense periodic local minima (stationary != global)",
        },
        {
            "family": "Ackley (1987)",
            "dims": "2, 10",
            "kappa_or_hessian": "Nearly flat outer plateau; sharp cusp at 0",
            "init_domain": "[-5, 5]^d (30 shared uniform inits)",
            "x_star": "0",
            "f_star": "0",
            "convexity": "Non-convex",
            "primary_challenge": "Flat outer gradient plateau + rippled funnel",
        },
        {
            "family": "Styblinski-Tang (1990)",
            "dims": "2, 10",
            "kappa_or_hessian": "Separable; 3^d stationary points, 2^d minima",
            "init_domain": "[-5, 5]^d (30 shared uniform inits)",
            "x_star": "(-2.9035, ..., -2.9035)",
            "f_star": "-39.1662 * d",
            "convexity": "Non-convex",
            "primary_challenge": "Asymmetric basins & saddle points (1 global / 2^d minima)",
        },
    ]
    pd.DataFrame(t1_rows).to_csv(tab_dir / "table1_benchmarks.csv", index=False)

    # --- Table 2: Fair B=20 Hyperparameter Tuning Specification ---
    eq_spec = tuning_spec["equal_budget_tuning"]
    t2_rows = []
    for opt_name, ospec in eq_spec["optimizers"].items():
        n_lr = int(ospec["n_lr"])
        secs = ospec["secondary_grid"]
        t2_rows.append(
            {
                "optimizer": opt_name,
                "lr_grid": f"{n_lr} log-spaced in [{eq_spec['lr_min_synthetic']:.0e}, {eq_spec['lr_max_synthetic']:.2f}]",
                "secondary_grid": str(secs),
                "total_configs_B": n_lr * len(secs),
                "selection_split": "Dev inits/seeds only (Test strictly held out)",
                "scope": "Blocks 1-4" if opt_name != "adamw" else "Block 4 (ML with weight decay)",
            }
        )
    pd.DataFrame(t2_rows).to_csv(tab_dir / "table2_tuning_protocol.csv", index=False)

    # --- Table 4: Block 3 Non-Convex Results (Dev 0..9 -> Held-out Test 10..29) ---
    df = df3.copy()
    df["grad_evals_censored"] = np.where(
        df["converged"].to_numpy(dtype=bool),
        df["grad_evals_to_target"].to_numpy(dtype=np.float64),
        df["budget_T"].to_numpy(dtype=np.float64),
    )

    dev_inits = set(range(0, 10))
    test_inits = set(range(10, 30))

    rows: List[Dict[str, Any]] = []
    for (fname, dim, opt), grp in df.groupby(["func_name", "dim", "optimizer"], sort=True):
        # Overall grid S_A across all 20 configs x 30 inits = 600 runs
        grid_sa, grid_lo, grid_hi = wilson_ci(int(grp["reached_global_min"].sum()), len(grp))
        grid_stat_rate = float(grp["reached_stationary"].mean())
        grid_div_rate = float(grp["diverged"].mean())

        # Fair dev selection on inits 0..9
        dev = grp[grp["init_id"].isin(dev_inits)]
        tst = grp[grp["init_id"].isin(test_inits)]

        dev_agg = (
            dev.groupby("config_id")
            .agg(
                glob_rate=("reached_global_min", "mean"),
                div_rate=("diverged", "mean"),
                med_gap=(
                    "rel_gap_final",
                    lambda s: float(np.nanmedian(s)) if np.any(np.isfinite(s)) else np.inf,
                ),
                med_evals_cens=("grad_evals_censored", "median"),
            )
            .sort_values(
                ["glob_rate", "div_rate", "med_gap", "med_evals_cens"],
                ascending=[False, True, True, True],
            )
        )
        best_cid = int(dev_agg.index[0])
        bt = tst[tst["config_id"] == best_cid]
        tstats = summarize_runs(bt, seed=master_seed + 31)
        best_lr = float(bt["lr"].iloc[0])

        rows.append(
            {
                "func_name": fname,
                "dim": int(dim),
                "optimizer": opt,
                "grid_global_S_A": grid_sa,
                "grid_global_S_A_ci_low": grid_lo,
                "grid_global_S_A_ci_high": grid_hi,
                "grid_stationary_rate": grid_stat_rate,
                "grid_diverge_rate": grid_div_rate,
                "best_dev_config_id": best_cid,
                "best_dev_lr": best_lr,
                "test_global_S_A": float(bt["reached_global_min"].mean()),
                "test_global_ci_low": tstats["S_A_ci_low"],
                "test_global_ci_high": tstats["S_A_ci_high"],
                "test_stationary_rate": float(bt["reached_stationary"].mean()),
                "test_local_only_rate": float(bt["reached_local_min"].mean()),
                "test_saddle_rate": float(bt["stuck_at_saddle"].mean()),
                "test_diverge_rate": float(bt["diverged"].mean()),
                "test_rel_gap_median": tstats["rel_gap_median"],
                "test_rel_gap_iqr": tstats["rel_gap_iqr"],
                "test_evals_median": tstats["grad_evals_all_median"],
                "test_evals_iqr": tstats["grad_evals_all_iqr"],
            }
        )

    t4 = pd.DataFrame(rows)
    t4.to_csv(tab_dir / "table4_nonconvex.csv", index=False)
    print(f"[Block 3] Saved Table 1, Table 2, and Table 4 ({len(t4)} rows) -> {tab_dir}")

    # Print crisp console diagnostic separating global min vs stationary vs local min
    for dim in [2, 10]:
        print(f"\n=== TABLE 4 DIAGNOSTIC (d = {dim}, Held-out 20 Test Inits, B=20 Dev-Selected) ===")
        sub = t4[t4["dim"] == dim]
        cols = [
            "func_name",
            "optimizer",
            "grid_global_S_A",
            "test_global_S_A",
            "test_stationary_rate",
            "test_local_only_rate",
            "test_diverge_rate",
            "test_rel_gap_median",
            "test_evals_median",
        ]
        print(sub[cols].round(4).to_string(index=False))

    return t4


def make_fig4_and_pareto(t4: pd.DataFrame) -> None:
    """Render publication-ready Paper Fig. 4 (theta x kappa) & Fig. 4b (Pareto 4 Regimes)."""
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.4,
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

    # --- Fig. 4: Publication-ready Rotation Stability Map (theta x kappa) ---
    b1 = pd.read_csv(ROOT / "results" / "tables" / "block1_summary.csv")
    eq1 = b1[b1["config_mode"] == "equal_budget"]
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.2), dpi=300, sharex=True, sharey=True)
    for ax, opt in zip(axs.flat, opt_order):
        piv = eq1[eq1["optimizer"] == opt].pivot(
            index="kappa", columns="theta_deg", values="S_A"
        )
        im = ax.imshow(piv.values, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
        ax.set_title(opt_titles[opt], fontweight="bold")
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
        ax.set_xlabel(r"Coordinate rotation angle $\theta$")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"Condition number $\kappa$")
    fig.suptitle(
        r"Stability Map 3 ($\theta \times \kappa$): $d=2$, Equal Budget $B=20$, $\tau=10^{-6}$, $T=2000$",
        fontweight="bold",
        fontsize=10.1,
    )
    fig.subplots_adjust(right=0.90, top=0.89, hspace=0.23, wspace=0.10)
    cax = fig.add_axes([0.92, 0.13, 0.018, 0.74])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"Stability Rate $S_A$")
    plt.savefig(fig_dir / "fig4_rotation_theta_kappa.png", dpi=300, bbox_inches="tight")
    plt.savefig(fig_dir / "fig4_rotation_theta_kappa.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Block 3] Saved Paper Fig. 4 -> {fig_dir / 'fig4_rotation_theta_kappa.png'}")

    # --- Fig. 4b: 4-Regime Pareto Tradeoff (Grid S_A vs Held-out Test Median grad_evals) ---
    b2 = pd.read_csv(ROOT / "results" / "tables" / "block2_summary_full.csv")
    eq2 = b2[b2["config_mode"] == "equal_budget"]

    regimes = [
        (
            r"(a) Axis-aligned ($d=50, \kappa=1000, \rho=0, I$)",
            eq2[(eq2["dim"] == 50) & (eq2["kappa"] == 1000.0) & (eq2["rho"] == 0.0) & (eq2["rotated"] == False)],
            "grid_S_A",
            "test_evals_median",
        ),
        (
            r"(b) Haar-rotated ($d=50, \kappa=1000, \rho=0, Q$)",
            eq2[(eq2["dim"] == 50) & (eq2["kappa"] == 1000.0) & (eq2["rho"] == 0.0) & (eq2["rotated"] == True)],
            "grid_S_A",
            "test_evals_median",
        ),
        (
            r"(c) Strong noise ($d=50, \kappa=100, \rho=0.10, Q$)",
            eq2[(eq2["dim"] == 50) & (eq2["kappa"] == 100.0) & (eq2["rho"] == 0.10) & (eq2["rotated"] == True)],
            "grid_S_A",
            "test_evals_median",
        ),
        (
            r"(d) Non-convex suite (4 funcs, $d \in \{2,10\}$ avg)",
            t4.groupby("optimizer", as_index=False).agg(
                grid_S_A=("grid_global_S_A", "mean"),
                test_evals_median=("test_evals_median", "mean"),
            ),
            "grid_S_A",
            "test_evals_median",
        ),
    ]

    colors = {
        "gd": "#DC2626",
        "polyak": "#1D4ED8",
        "nag": "#7C3AED",
        "adagrad": "#D97706",
        "rmsprop": "#0891B2",
        "adam": "#059669",
    }
    markers = {
        "gd": "o",
        "polyak": "s",
        "nag": "^",
        "adagrad": "D",
        "rmsprop": "v",
        "adam": "*",
    }

    # Per-panel hand-tuned clean offsets (dx, dy) in points so zero labels overlap or clip
    panel_offsets = [
        # (a) Axis-aligned (d=50, k=1000, I)
        {"gd": (-18, 9), "polyak": (7, 4), "nag": (7, 4), "adagrad": (7, 5), "rmsprop": (-2, -14), "adam": (7, 4)},
        # (b) Haar-rotated (d=50, k=1000, Q)
        {"gd": (-22, 6), "polyak": (7, 4), "nag": (7, 4), "adagrad": (-46, 5), "rmsprop": (-48, -11), "adam": (7, 4)},
        # (c) Strong noise (d=50, k=100, rho=0.10, Q)
        {"gd": (-18, 12), "polyak": (7, -15), "nag": (5, 14), "adagrad": (-16, 22), "rmsprop": (-16, -20), "adam": (-20, 12)},
        # (d) Non-convex suite avg
        {"gd": (10, -14), "polyak": (-28, -16), "nag": (-8, 22), "adagrad": (10, 14), "rmsprop": (10, 1), "adam": (7, 7)},
    ]

    figp, axsp = plt.subplots(1, 4, figsize=(12.4, 3.45), dpi=300)
    for pidx, (ax, (title, sdf, ycol, xcol)) in enumerate(zip(axsp, regimes)):
        xs_vals = []
        for opt in opt_order:
            row = sdf[sdf["optimizer"] == opt]
            if row.empty:
                continue
            xv = float(row[xcol].iloc[0])
            yv = float(row[ycol].iloc[0])
            xs_vals.append(xv)
            ms = 110 if opt == "adam" else 64
            ax.scatter(
                xv,
                yv,
                color=colors[opt],
                marker=markers[opt],
                s=ms,
                edgecolors="#0F172A",
                linewidths=0.6,
                zorder=5,
                label=opt_titles[opt],
            )
            dx, dy = panel_offsets[pidx][opt]
            use_arrow = pidx in (2, 3) and (abs(dx) > 12 or abs(dy) > 12)
            ax.annotate(
                opt.upper() if opt in ("gd", "nag") else opt_titles[opt].split()[0],
                (xv, yv),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=7.0,
                fontweight="medium",
                color="#1E293B",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6) if use_arrow else None,
            )
        ax.set_xscale("log")
        if xs_vals:
            lo_x, hi_x = min(xs_vals), max(xs_vals)
            ax.set_xlim(lo_x * 0.70, hi_x * 1.48)
        ax.set_ylim(-0.08, 0.80)
        ax.set_xlabel("Held-out median grad evals (log)")
        ax.set_title(title, fontweight="bold", fontsize=8.3)
        ax.grid(True, which="both", ls=":", alpha=0.38)
    axsp[0].set_ylabel(r"Stability Rate $S_A$ (higher=more stable)")
    handles, lbls = axsp[0].get_legend_handles_labels()
    figp.legend(
        handles,
        lbls,
        loc="lower center",
        ncol=6,
        frameon=True,
        bbox_to_anchor=(0.5, -0.06),
        fontsize=7.8,
    )
    figp.suptitle(
        r"Regime-Dependent Pareto Tradeoff: Stability ($S_A$) vs. Convergence Speed (Top-Left = Ideal)",
        fontweight="bold",
        fontsize=9.9,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    plt.savefig(fig_dir / "fig4b_pareto_regimes.png", dpi=300, bbox_inches="tight")
    plt.savefig(fig_dir / "fig4b_pareto_regimes.pdf", bbox_inches="tight")
    plt.close(figp)
    print(f"[Block 3] Saved Pareto Fig. 4b -> {fig_dir / 'fig4b_pareto_regimes.png'}")


if __name__ == "__main__":
    if "--reanalyze" in sys.argv:
        p3 = ROOT / "results" / "raw_logs" / "block3_nonconvex.csv"
        p3_gz = ROOT / "results" / "raw_logs" / "block3_nonconvex.csv.gz"
        df3 = pd.read_csv(p3 if p3.exists() else p3_gz)
    else:
        df3 = run_block3()
    t4 = build_tables_1_2_4(df3)
    make_fig4_and_pareto(t4)
