"""Block 4a Experiment: L2-Regularized Logistic Regression Under Orthogonal Feature Rotation.

Bridges synthetic Block 1/2 rotation theory to real ML datasets (UCI Breast Cancer p=30,
UCI Optical Digits p=64). Because L2 regularization ||W||_F^2 and linear logits X W + b
are strictly invariant under orthogonal feature rotation (X -> X Q, W_0 -> Q^T W_0, Q^T Q = I):
  - The underlying optimization problem is mathematically IDENTICAL before and after rotation.
  - Full-batch GD, Polyak, and NAG MUST produce identical loss/accuracy trajectories (<= 1e-11).
  - Coordinate-adaptive optimizers (AdaGrad, RMSProp, Adam, AdamW) break equivariance!

Protocol:
  - 2 UCI datasets (Breast Cancer binary, Optical Digits 10-class), stratified 60/20/20 split
  - Standardization fitted strictly on Train split only
  - 7 optimizers (GD, Polyak, NAG, AdaGrad, RMSProp, Adam, AdamW) x B=20 equal-budget configs
  - 5 shared seeds (synchronized weight init W_0 -> Q^T W_0, independent Haar Q per seed)
  - Best config selected strictly on Validation Loss; final metrics reported on held-out Test
  - Retains 100% of diverged / NaN runs in raw logs

Outputs:
  - results/raw_logs/block4a_logreg_rot.csv.gz
  - results/tables/block4a_logreg_summary.csv
  - results/figures/fig5a_logreg_rotation.{png,pdf}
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
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.functions import haar_orthogonal_matrix
from src.optimizers import OptimizerConfig, make_optimizer
from src.stats import load_yaml, wilson_ci


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _ce_loss_and_grad(
    X: np.ndarray,
    y_onehot: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    l2_reg: float,
    include_l2_in_grad: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact float64 Softmax Cross-Entropy (+ optional L2 in loss/grad)."""
    N = float(X.shape[0])
    logits = X @ W + b[None, :]
    # Numerically stable log-softmax
    z = logits - np.max(logits, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(z), axis=1, keepdims=True))
    log_probs = z - log_sum_exp
    ce = -float(np.sum(y_onehot * log_probs)) / N
    loss_total = ce + 0.5 * l2_reg * float(np.sum(W * W))

    probs = np.exp(log_probs)
    diff = (probs - y_onehot) / N
    gW = X.T @ diff
    if include_l2_in_grad:
        gW = gW + l2_reg * W
    gb = np.sum(diff, axis=0)
    return loss_total, gW, gb


def _accuracy(X: np.ndarray, y: np.ndarray, W: np.ndarray, b: np.ndarray) -> float:
    preds = np.argmax(X @ W + b[None, :], axis=1)
    return float(np.mean(preds == y))


def _load_uci_splits(
    dataset_name: str, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    if dataset_name == "breast_cancer":
        data = load_breast_cancer()
    elif dataset_name == "digits":
        data = load_digits()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name!r}")

    X = data.data.astype(np.float64)
    y = data.target.astype(np.int64)
    n_classes = int(len(np.unique(y)))

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.40, random_state=seed, stratify=y
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=seed + 1, stratify=y_tmp
    )

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float64)
    X_val = scaler.transform(X_val).astype(np.float64)
    X_te = scaler.transform(X_te).astype(np.float64)
    return X_tr, y_tr, X_val, y_val, X_te, y_te, n_classes


def _build_ml_20_configs(optimizers: List[str], l2_reg: float) -> Dict[str, List[OptimizerConfig]]:
    """Strict equal-budget B = 20 configs/optimizer for Logistic Regression."""
    lr_min, lr_max = 1e-4, 3.1622776601683795
    out: Dict[str, List[OptimizerConfig]] = {}
    for opt in optimizers:
        cfgs: List[OptimizerConfig] = []
        if opt in ("gd", "adagrad"):
            lrs = np.geomspace(lr_min, lr_max, 20)
            for cid, lr in enumerate(lrs):
                cfgs.append(OptimizerConfig(opt, lr=float(lr), eps=1e-8, config_id=cid))
        elif opt in ("polyak", "nag"):
            lrs = np.geomspace(lr_min, lr_max, 10)
            cid = 0
            for beta in (0.5, 0.9):
                for lr in lrs:
                    cfgs.append(OptimizerConfig(opt, lr=float(lr), beta=beta, config_id=cid))
                    cid += 1
        elif opt == "rmsprop":
            lrs = np.geomspace(lr_min, lr_max, 10)
            cid = 0
            for b2 in (0.9, 0.999):
                for lr in lrs:
                    cfgs.append(OptimizerConfig(opt, lr=float(lr), beta2=b2, eps=1e-8, config_id=cid))
                    cid += 1
        elif opt == "adam":
            lrs = np.geomspace(lr_min, lr_max, 10)
            cid = 0
            for b1, b2 in ((0.9, 0.999), (0.5, 0.99)):
                for lr in lrs:
                    cfgs.append(
                        OptimizerConfig(opt, lr=float(lr), beta1=b1, beta2=b2, eps=1e-8, config_id=cid)
                    )
                    cid += 1
        elif opt == "adamw":
            lrs = np.geomspace(lr_min, lr_max, 10)
            cid = 0
            # Decoupled weight decay matches L2 reg scale on W (no L2 added to CE grad for AdamW!)
            for b1, b2 in ((0.9, 0.999), (0.5, 0.99)):
                for lr in lrs:
                    cfgs.append(
                        OptimizerConfig(
                            opt,
                            lr=float(lr),
                            beta1=b1,
                            beta2=b2,
                            eps=1e-8,
                            weight_decay=l2_reg,
                            config_id=cid,
                        )
                    )
                    cid += 1
        assert len(cfgs) == 20, f"Expected 20 configs for {opt}, got {len(cfgs)}"
        out[opt] = cfgs
    return out


def _run_one_logreg(
    X_tr: np.ndarray,
    y_tr_oh: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val_oh: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    y_te_oh: np.ndarray,
    y_te: np.ndarray,
    W0: np.ndarray,
    b0: np.ndarray,
    cfg: OptimizerConfig,
    l2_reg: float,
    epochs: int,
    loss_target: float,
) -> Dict[str, Any]:
    p, C = W0.shape
    theta = np.concatenate([W0.ravel(), b0.ravel()]).astype(np.float64)
    # For AdamW, decouple weight decay on W only (not bias b); for all others include L2 in grad
    is_adamw = cfg.name == "adamw"
    opt = make_optimizer(len(theta), cfg)

    diverged = False
    fail_reason = ""
    grad_evals = 0
    evals_to_target = np.nan
    hit_target = False

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        W = theta[: p * C].reshape(p, C)
        b = theta[p * C :]
        tr_loss, gW, gb = _ce_loss_and_grad(
            X_tr, y_tr_oh, W, b, l2_reg=l2_reg, include_l2_in_grad=(not is_adamw)
        )
        grad_evals += 1

        if (not np.isfinite(tr_loss)) or (tr_loss > 1e6):
            diverged = True
            fail_reason = "loss_diverged"
            break

        if (not hit_target) and (tr_loss <= loss_target):
            hit_target = True
            evals_to_target = float(grad_evals)

        g_flat = np.concatenate([gW.ravel(), gb.ravel()])
        if not np.all(np.isfinite(g_flat)):
            diverged = True
            fail_reason = "non_finite_grad"
            break

        if is_adamw:
            # Apply decoupled weight decay to W only (bias b undecayed, standard ML practice)
            theta_prev_b = theta[p * C :].copy()
            theta_next = opt.step(theta, g_flat)
            # Undo tiny lr*wd decay on bias coordinates
            theta_next[p * C :] += cfg.lr * cfg.weight_decay * theta_prev_b
            theta = theta_next
        else:
            theta = opt.step(theta, g_flat)

        if (not np.all(np.isfinite(theta))) or (float(np.linalg.norm(theta)) > 1e5):
            diverged = True
            fail_reason = "param_diverged"
            break

    wall_time = float(time.perf_counter() - t0)

    if diverged:
        tr_loss_f = val_loss_f = te_loss_f = np.nan
        tr_acc = val_acc = te_acc = np.nan
    else:
        W = theta[: p * C].reshape(p, C)
        b = theta[p * C :]
        tr_loss_f, _, _ = _ce_loss_and_grad(X_tr, y_tr_oh, W, b, l2_reg=l2_reg)
        val_loss_f, _, _ = _ce_loss_and_grad(X_val, y_val_oh, W, b, l2_reg=l2_reg)
        te_loss_f, _, _ = _ce_loss_and_grad(X_te, y_te_oh, W, b, l2_reg=l2_reg)
        if (not hit_target) and np.isfinite(tr_loss_f) and (tr_loss_f <= loss_target):
            hit_target = True
            evals_to_target = float(grad_evals)
        tr_acc = _accuracy(X_tr, y_tr, W, b)
        val_acc = _accuracy(X_val, y_val, W, b)
        te_acc = _accuracy(X_te, y_te, W, b)
        if not np.isfinite(tr_loss_f) or tr_loss_f > 1e6:
            diverged = True
            fail_reason = "final_loss_diverged"
        elif not hit_target:
            fail_reason = "budget_exhausted"

    return {
        **cfg.to_dict(),
        "epochs_budget": int(epochs),
        "loss_target": float(loss_target),
        "grad_evals_used": int(grad_evals),
        "grad_evals_to_target": float(evals_to_target),
        "wall_time_sec": wall_time,
        "train_loss": float(tr_loss_f),
        "val_loss": float(val_loss_f),
        "test_loss": float(te_loss_f),
        "train_acc": float(tr_acc),
        "val_acc": float(val_acc),
        "test_acc": float(te_acc),
        "converged": bool(hit_target and (not diverged)),
        "diverged": bool(diverged),
        "fail_reason": fail_reason,
    }


def _worker_dataset_seed(task: Tuple[str, int, float, int, float]) -> List[Dict[str, Any]]:
    dname, seed, l2_reg, epochs, loss_target = task
    optimizers = ["gd", "polyak", "nag", "adagrad", "rmsprop", "adam", "adamw"]
    cfg_map = _build_ml_20_configs(optimizers, l2_reg=l2_reg)

    X_tr, y_tr, X_val, y_val, X_te, y_te, n_classes = _load_uci_splits(dname, seed=seed)
    p = X_tr.shape[1]
    y_tr_oh = np.eye(n_classes, dtype=np.float64)[y_tr]
    y_val_oh = np.eye(n_classes, dtype=np.float64)[y_val]
    y_te_oh = np.eye(n_classes, dtype=np.float64)[y_te]

    rng = np.random.default_rng(seed + 1000)
    W0 = rng.normal(0.0, 0.05, size=(p, n_classes)).astype(np.float64)
    b0 = np.zeros(n_classes, dtype=np.float64)

    Q = haar_orthogonal_matrix(p, seed=seed + 5000)
    X_tr_r = X_tr @ Q
    X_val_r = X_val @ Q
    X_te_r = X_te @ Q
    W0_r = Q.T @ W0

    # Strict L2 rotation isomorphism sanity check at t=0
    l0_orig, _, _ = _ce_loss_and_grad(X_tr, y_tr_oh, W0, b0, l2_reg=l2_reg)
    l0_rot, _, _ = _ce_loss_and_grad(X_tr_r, y_tr_oh, W0_r, b0, l2_reg=l2_reg)
    assert abs(l0_orig - l0_rot) <= 1e-12, f"L2 rotation isomorphism failed: {abs(l0_orig - l0_rot)}"

    # Measure empirical covariance off-diagonal ratio before vs after rotation Q
    cov_orig = (X_tr.T @ X_tr) / float(len(X_tr))
    cov_rot = (X_tr_r.T @ X_tr_r) / float(len(X_tr_r))
    off_orig = float(
        np.linalg.norm(cov_orig - np.diag(np.diag(cov_orig)), "fro") / np.linalg.norm(cov_orig, "fro")
    )
    off_rot = float(
        np.linalg.norm(cov_rot - np.diag(np.diag(cov_rot)), "fro") / np.linalg.norm(cov_rot, "fro")
    )

    recs: List[Dict[str, Any]] = []
    for rotated, (Xtr, Xva, Xte, Wi, off_r) in [
        (False, (X_tr, X_val, X_te, W0, off_orig)),
        (True, (X_tr_r, X_val_r, X_te_r, W0_r, off_rot)),
    ]:
        for opt_name in optimizers:
            for cfg in cfg_map[opt_name]:
                r = _run_one_logreg(
                    Xtr,
                    y_tr_oh,
                    y_tr,
                    Xva,
                    y_val_oh,
                    y_val,
                    Xte,
                    y_te_oh,
                    y_te,
                    Wi,
                    b0,
                    cfg,
                    l2_reg=l2_reg,
                    epochs=epochs,
                    loss_target=loss_target,
                )
                r.update(
                    {
                        "block": "block4a_logreg_rot",
                        "dataset": dname,
                        "dim": p,
                        "n_classes": n_classes,
                        "l2_reg": l2_reg,
                        "rotated": bool(rotated),
                        "seed": int(seed),
                        "cov_off_diag_ratio": off_r,
                    }
                )
                recs.append(r)
    return recs


def run_block4a() -> Tuple[pd.DataFrame, pd.DataFrame]:
    specs = load_yaml(ROOT / "configs" / "experiment_specs.yaml")
    master_seed = int(specs["global"]["master_seed"])
    seeds = [master_seed + i for i in range(5)]  # 5 independent stratified splits + Haar Q

    # Calibrated target train losses (reachable cleanly by optimal L2 solution on each dataset)
    dataset_specs = [
        ("breast_cancer", 1e-2, 400, 0.12),
        ("digits", 1e-2, 400, 0.28),
    ]

    tasks = [
        (dname, s, l2_reg, epochs, target)
        for (dname, l2_reg, epochs, target) in dataset_specs
        for s in seeds
    ]

    n_workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    print(f"[Block 4a] Running {len(tasks)} dataset-seed tasks ({len(tasks)*2*7*20:,} runs) on {n_workers} workers...")
    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_worker_dataset_seed, t) for t in tasks]
        for fut in as_completed(futs):
            records.extend(fut.result())

    df = pd.DataFrame(records)
    df.insert(0, "run_id", np.arange(len(df), dtype=np.int64))
    elapsed = time.perf_counter() - t0

    raw_dir = ROOT / "results" / "raw_logs"
    tab_dir = ROOT / "results" / "tables"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    raw_gz = raw_dir / "block4a_logreg_rot.csv.gz"
    df.to_csv(raw_gz, index=False, compression="gzip")
    print(
        f"[Block 4a] Completed {len(df):,} runs in {elapsed:.2f}s -> {raw_gz} "
        f"(conv={int(df['converged'].sum()):,}, div={int(df['diverged'].sum()):,})"
    )

    sum_df = summarize_and_plot_4a(df)
    return df, sum_df


def summarize_and_plot_4a(df: pd.DataFrame) -> pd.DataFrame:
    tab_dir = ROOT / "results" / "tables"
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["evals_censored"] = np.where(
        df["converged"].to_numpy(dtype=bool),
        df["grad_evals_to_target"].to_numpy(dtype=np.float64),
        df["epochs_budget"].to_numpy(dtype=np.float64),
    )

    # Strict exact-equivariance verification on GD/Polyak/NAG across ALL seeds & configs!
    print("\n=== Block 4a Exact L2 Rotation Equivariance Check (Original vs. X -> XQ) ===")
    for opt in ["gd", "polyak", "nag", "adagrad", "rmsprop", "adam", "adamw"]:
        sub = df[df["optimizer"] == opt]
        p_orig = sub[~sub["rotated"]].set_index(["dataset", "seed", "config_id"])
        p_rot = sub[sub["rotated"]].set_index(["dataset", "seed", "config_id"])
        common = p_orig.index.intersection(p_rot.index)
        tr_diff = np.abs(p_orig.loc[common, "train_loss"] - p_rot.loc[common, "train_loss"])
        va_diff = np.abs(p_orig.loc[common, "val_loss"] - p_rot.loc[common, "val_loss"])
        max_tr = float(np.nanmax(tr_diff)) if np.any(np.isfinite(tr_diff)) else np.nan
        med_va = float(np.nanmedian(va_diff)) if np.any(np.isfinite(va_diff)) else np.nan
        print(f"  {opt:8s} | max |Delta train_loss| = {max_tr:.3e} | median |Delta val_loss| = {med_va:.3e}")

    # Select best config strictly on VALIDATION LOSS per (dataset, rotated, optimizer, seed)
    # and report Mean +/- SD across the 5 independent seeds!
    rows: List[Dict[str, Any]] = []
    for (dname, rot, opt), grp in df.groupby(["dataset", "rotated", "optimizer"], sort=True):
        grid_sa, lo, hi = wilson_ci(int(grp["converged"].sum()), len(grp))
        grid_div = float(grp["diverged"].mean())

        # Per-seed validation-selected best config -> held-out test metrics
        seed_best = []
        for seed_val, sgrp in grp.groupby("seed"):
            ok = sgrp[~sgrp["diverged"] & np.isfinite(sgrp["val_loss"])]
            if ok.empty:
                chosen = sgrp.iloc[0]
            else:
                chosen = ok.sort_values(["val_loss", "evals_censored"], ascending=[True, True]).iloc[0]
            seed_best.append(chosen)
        sb = pd.DataFrame(seed_best)

        rows.append(
            {
                "dataset": dname,
                "rotated": bool(rot),
                "optimizer": opt,
                "grid_S_A": grid_sa,
                "grid_S_A_ci_low": lo,
                "grid_S_A_ci_high": hi,
                "grid_div_rate": grid_div,
                "test_acc_mean": float(sb["test_acc"].mean()),
                "test_acc_sd": float(sb["test_acc"].std(ddof=1)),
                "val_loss_mean": float(sb["val_loss"].mean()),
                "val_loss_sd": float(sb["val_loss"].std(ddof=1)),
                "train_loss_mean": float(sb["train_loss"].mean()),
                "evals_to_target_median": float(sb["evals_censored"].median()),
                "evals_to_target_mean": float(sb["evals_censored"].mean()),
                "wall_time_mean": float(sb["wall_time_sec"].mean()),
            }
        )

    sum_df = pd.DataFrame(rows)
    sum_path = tab_dir / "block4a_logreg_summary.csv"
    sum_df.to_csv(sum_path, index=False)
    print(f"\n[Block 4a] Saved summary -> {sum_path}")

    for dname in ["breast_cancer", "digits"]:
        print(f"\n=== Block 4a Summary: {dname} (Original vs. Haar-Rotated L2, 5 seeds) ===")
        sub = sum_df[sum_df["dataset"] == dname]
        piv = sub.pivot(
            index="optimizer",
            columns="rotated",
            values=["grid_S_A", "evals_to_target_median", "val_loss_mean", "test_acc_mean"],
        )
        print(piv.round(4).to_string())

    # Plot crisp 2x2 publication figure comparing Original vs Rotated (S_A & Speed) on both UCI datasets
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.4})
    opt_order = ["gd", "polyak", "nag", "adagrad", "rmsprop", "adam", "adamw"]
    opt_labels = ["GD", "Polyak", "NAG", "AdaGrad", "RMSProp", "Adam", "AdamW"]
    x = np.arange(len(opt_order))
    w = 0.36

    fig, axs = plt.subplots(2, 2, figsize=(11.0, 5.8), dpi=300)
    for row_idx, (dname, dtitle) in enumerate(
        [("breast_cancer", "UCI Breast Cancer ($p=30$)"), ("digits", "UCI Optical Digits ($p=64$)")]
    ):
        sub = sum_df[sum_df["dataset"] == dname]
        s_orig = sub[~sub["rotated"]].set_index("optimizer").reindex(opt_order)
        s_rot = sub[sub["rotated"]].set_index("optimizer").reindex(opt_order)

        # Left col: Grid Stability S_A
        ax = axs[row_idx, 0]
        ax.bar(x - w / 2, s_orig["grid_S_A"], w, label=r"Original $X$", color="#1D4ED8", alpha=0.88)
        ax.bar(x + w / 2, s_rot["grid_S_A"], w, label=r"Rotated $XQ$ ($L_2$-invariant)", color="#D97706", alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(opt_labels)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(r"Grid Stability $S_A$")
        ax.set_title(f"{dtitle} — Stability $S_A$ ($B=20$)", fontweight="bold")
        ax.grid(True, axis="y", ls=":", alpha=0.45)
        if row_idx == 0:
            ax.legend(loc="upper right", fontsize=7.6)

        # Right col: Median Epochs (grad_evals) to Target Train Loss
        ax2 = axs[row_idx, 1]
        ax2.bar(x - w / 2, s_orig["evals_to_target_median"], w, label=r"Original $X$", color="#059669", alpha=0.88)
        ax2.bar(x + w / 2, s_rot["evals_to_target_median"], w, label=r"Rotated $XQ$ ($L_2$-invariant)", color="#DC2626", alpha=0.88)
        ax2.set_xticks(x)
        ax2.set_xticklabels(opt_labels)
        ax2.set_ylabel("Median grad evals to target (lower=faster)")
        ax2.set_title(f"{dtitle} — Convergence Speed (Val-selected)", fontweight="bold")
        ax2.grid(True, axis="y", ls=":", alpha=0.45)
        if row_idx == 0:
            ax2.set_ylim(0, 175)
            ax2.legend(loc="upper left", fontsize=7.6)

    fig.suptitle(
        r"Block 4a: Real-Data Transfer of Coordinate Rotation Sensitivity ($L_2$ Logistic Regression, 5 seeds)",
        fontweight="bold",
        fontsize=10.2,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(fig_dir / "fig5a_logreg_rotation.png", dpi=300, bbox_inches="tight")
    plt.savefig(fig_dir / "fig5a_logreg_rotation.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Block 4a] Saved figure -> {fig_dir / 'fig5a_logreg_rotation.png'}")
    return sum_df


if __name__ == "__main__":
    if "--reanalyze" in sys.argv:
        df = pd.read_csv(ROOT / "results" / "raw_logs" / "block4a_logreg_rot.csv.gz")
        summarize_and_plot_4a(df)
    else:
        run_block4a()
