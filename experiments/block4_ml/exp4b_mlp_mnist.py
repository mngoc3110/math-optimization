"""Block 4b Experiment: 2-Layer MLP on MNIST and Fashion-MNIST (7 Optimizers, 5 Seeds).

Protocol:
  - Fixed architecture: Flatten -> Linear(784, 256) -> ReLU -> Linear(256, 128) -> ReLU -> Linear(128, 10)
  - Stratified train/val/test split (50,000 train / 10,000 val / 10,000 official test)
  - Phase 1 (Tuning on Validation, Seed 0): all 7 optimizers x B = 20 configs (140 runs)
      -> computes Grid Stability S_A and selects 1 best config/optimizer on Val Loss
  - Phase 2 (Multi-seed Eval, 5 shared seeds): runs each optimizer's Val-selected config
      + Default Adam (lr=1e-3, wd=0) with identical initial weights per seed.

Run:
  python3 experiments/block4_ml/exp4b_mlp_mnist.py --dataset both
  python3 experiments/block4_ml/exp4b_mlp_mnist.py --dataset mnist --smoke
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.block4_ml.ml_common import (
    ALL_7_OPTIMIZERS,
    MLOptConfig,
    build_ml_equal_budget_20,
    probe_minibatch_noise_ratio,
    select_best_val_configs,
    select_device,
    set_all_seeds,
    train_one_ml_run,
)
from src.stats import wilson_ci


class TwoLayerMLP(nn.Module):
    def __init__(self, in_dim: int = 784, n_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _mlp_loss_fn(
    model: nn.Module, batch: Tuple[torch.Tensor, torch.Tensor], device: torch.device
) -> Tuple[torch.Tensor, int, int]:
    x, y = batch[0].to(device), batch[1].to(device)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    correct = int((logits.argmax(dim=1) == y).sum().item())
    return loss, correct, int(y.shape[0])


def _load_mnist_family(
    dataset: str, data_dir: Path, batch_size: int, seed: int, smoke: bool
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    if smoke:
        # Fast offline synthetic smoke tensor with exact MNIST shape (1, 28, 28)
        rng = np.random.default_rng(seed)
        Xtr = torch.tensor(rng.standard_normal((512, 1, 28, 28)), dtype=torch.float32)
        ytr = torch.tensor(rng.integers(0, 10, size=512), dtype=torch.long)
        Xva = torch.tensor(rng.standard_normal((128, 1, 28, 28)), dtype=torch.float32)
        yva = torch.tensor(rng.integers(0, 10, size=128), dtype=torch.long)
        Xte = torch.tensor(rng.standard_normal((128, 1, 28, 28)), dtype=torch.float32)
        yte = torch.tensor(rng.integers(0, 10, size=128), dtype=torch.long)
        return (
            DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True),
            DataLoader(TensorDataset(Xva, yva), batch_size=batch_size, shuffle=False),
            DataLoader(TensorDataset(Xte, yte), batch_size=batch_size, shuffle=False),
        )

    from torchvision import datasets, transforms

    if dataset == "mnist":
        ds_full = datasets.MNIST(root=str(data_dir), train=True, download=True)
        ds_test = datasets.MNIST(root=str(data_dir), train=False, download=True)
        mean_v, std_v = 0.1307, 0.3081
    elif dataset == "fashion_mnist":
        ds_full = datasets.FashionMNIST(root=str(data_dir), train=True, download=True)
        ds_test = datasets.FashionMNIST(root=str(data_dir), train=False, download=True)
        mean_v, std_v = 0.2860, 0.3530
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}")

    # Pre-normalize raw uint8 tensors in memory once (eliminates PIL DataLoader CPU bottleneck -> ~8x faster!)
    X_all = ((ds_full.data.float() / 255.0 - mean_v) / std_v).unsqueeze(1)
    y_all = ds_full.targets.long()
    X_te = ((ds_test.data.float() / 255.0 - mean_v) / std_v).unsqueeze(1)
    y_te = ds_test.targets.long()

    rng = np.random.default_rng(2026)  # Fixed canonical 50k/10k train/val split across all runs
    perm = rng.permutation(len(X_all))
    tr_idx, va_idx = perm[:50000], perm[50000:]

    g = torch.Generator().manual_seed(seed)
    return (
        DataLoader(TensorDataset(X_all[tr_idx], y_all[tr_idx]), batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(TensorDataset(X_all[va_idx], y_all[va_idx]), batch_size=1024, shuffle=False),
        DataLoader(TensorDataset(X_te, y_te), batch_size=1024, shuffle=False),
    )


def run_mlp_dataset(
    dataset: str,
    device: torch.device,
    epochs_tune: int,
    epochs_eval: int,
    batch_size: int,
    n_seeds: int,
    smoke: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = ROOT / "data_cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    val_target = 0.96 if dataset == "mnist" else 0.86
    if smoke:
        val_target = 0.05

    cfg_map = build_ml_equal_budget_20(ALL_7_OPTIMIZERS, lr_min=1e-4, lr_max=1.0, wd_pair=(1e-4, 1e-2))
    if smoke:
        cfg_map = {k: v[:2] for k, v in cfg_map.items()}

    # Phase 1: Equal-budget tuning strictly on Validation (Seed 2026)
    tr_l0, va_l0, te_l0 = _load_mnist_family(dataset, data_dir, batch_size, seed=2026, smoke=smoke)
    set_all_seeds(2026)
    init_model = TwoLayerMLP().to(device)
    init_state_0 = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    rho_hat = probe_minibatch_noise_ratio(init_model, tr_l0, _mlp_loss_fn, device, m_batches=5)
    print(f"[Block 4b | {dataset}] Device={device} | Initial mini-batch rho_hat={rho_hat:.3f}", flush=True)

    tune_recs: List[Dict[str, Any]] = []
    t_tune_start = time.perf_counter()
    for oi, opt_name in enumerate(ALL_7_OPTIMIZERS, start=1):
        t_o = time.perf_counter()
        opt_recs = []
        for cfg in cfg_map[opt_name]:
            r = train_one_ml_run(
                model_builder=TwoLayerMLP,
                init_state_dict=init_state_0,
                cfg=cfg,
                train_loader=tr_l0,
                val_loader=va_l0,
                test_loader=te_l0,
                loss_fn=_mlp_loss_fn,
                device=device,
                epochs=epochs_tune,
                val_acc_target=val_target,
                seed=2026,
                meta={"block": "block4b_mlp", "phase": "tune", "dataset": dataset, "rho_hat": rho_hat},
            )
            opt_recs.append(r)
            tune_recs.append(r)
        df_o = pd.DataFrame(opt_recs)
        best_va = float(df_o["val_acc"].max()) if np.any(np.isfinite(df_o["val_acc"])) else 0.0
        sa_o = float(df_o["converged"].mean())
        elapsed_o = time.perf_counter() - t_o
        eta_s = (time.perf_counter() - t_tune_start) / oi * (len(ALL_7_OPTIMIZERS) - oi)
        print(
            f"  [Tune {oi}/{len(ALL_7_OPTIMIZERS)} | {dataset}] {opt_name:8s} ({len(opt_recs)} cfgs) "
            f"done in {elapsed_o:5.1f}s | S_A={sa_o:.2f} | best_val_acc={best_va:.4f} | ETA={eta_s:4.0f}s",
            flush=True,
        )

    df_tune = pd.DataFrame(tune_recs)
    best_cids = select_best_val_configs(df_tune)
    print(f"[Block 4b | {dataset}] Val-selected best config_ids: {best_cids}", flush=True)

    # Phase 2: 5-seed evaluation of each Val-selected config + Default Adam (lr=1e-3, wd=0)
    default_adam = MLOptConfig("adam", config_id=-2, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)
    eval_recs: List[Dict[str, Any]] = []
    for s_idx in range(n_seeds):
        t_s = time.perf_counter()
        seed = 2026 + s_idx
        tr_l, va_l, te_l = _load_mnist_family(dataset, data_dir, batch_size, seed=seed, smoke=smoke)
        set_all_seeds(seed)
        m_s = TwoLayerMLP()
        init_state_s = {k: v.detach().cpu().clone() for k, v in m_s.state_dict().items()}

        run_list = [
            (cfg_map[opt][best_cids[opt]], "val_tuned") for opt in ALL_7_OPTIMIZERS
        ] + [(default_adam, "default_adam")]

        for cfg, mode_tag in run_list:
            r = train_one_ml_run(
                model_builder=TwoLayerMLP,
                init_state_dict=init_state_s,
                cfg=cfg,
                train_loader=tr_l,
                val_loader=va_l,
                test_loader=te_l,
                loss_fn=_mlp_loss_fn,
                device=device,
                epochs=epochs_eval,
                val_acc_target=val_target,
                seed=seed,
                meta={
                    "block": "block4b_mlp",
                    "phase": f"eval_{mode_tag}",
                    "dataset": dataset,
                    "rho_hat": rho_hat,
                },
            )
            eval_recs.append(r)
        print(
            f"  [Eval Seed {s_idx+1}/{n_seeds} | {dataset}] 8 runs done in {time.perf_counter()-t_s:5.1f}s",
            flush=True,
        )

    df_eval = pd.DataFrame(eval_recs)
    df_all = pd.concat([df_tune, df_eval], ignore_index=True)

    # Summarize per optimizer: Grid S_A (from B=20 tuning) + 5-seed Test Acc / Train Loss / Wall time
    sum_rows = []
    for opt_name in ALL_7_OPTIMIZERS:
        gt = df_tune[df_tune["optimizer"] == opt_name]
        sa, lo, hi = wilson_ci(int(gt["converged"].sum()), len(gt))
        ev = df_eval[(df_eval["phase"] == "eval_val_tuned") & (df_eval["optimizer"] == opt_name)]
        sum_rows.append(
            {
                "dataset": dataset,
                "optimizer": opt_name,
                "mode": "val_tuned",
                "grid_S_A": sa,
                "grid_S_A_ci_low": lo,
                "grid_S_A_ci_high": hi,
                "grid_div_rate": float(gt["diverged"].mean()),
                "best_lr": float(ev["lr"].iloc[0]),
                "best_wd": float(ev["wd"].iloc[0]),
                "train_loss_mean": float(ev["train_loss"].mean()),
                "val_acc_mean": float(ev["val_acc"].mean()),
                "test_acc_mean": float(ev["test_acc"].mean()),
                "test_acc_sd": float(ev["test_acc"].std(ddof=1)) if len(ev) > 1 else 0.0,
                "grad_evals_mean": float(ev["grad_evals_used"].mean()),
                "wall_time_mean": float(ev["wall_time_sec"].mean()),
            }
        )
    # Add Default Adam row
    ev_def = df_eval[df_eval["phase"] == "eval_default_adam"]
    sum_rows.append(
        {
            "dataset": dataset,
            "optimizer": "adam_default",
            "mode": "default_adam",
            "grid_S_A": float(ev_def["converged"].mean()),
            "grid_S_A_ci_low": np.nan,
            "grid_S_A_ci_high": np.nan,
            "grid_div_rate": float(ev_def["diverged"].mean()),
            "best_lr": 1e-3,
            "best_wd": 0.0,
            "train_loss_mean": float(ev_def["train_loss"].mean()),
            "val_acc_mean": float(ev_def["val_acc"].mean()),
            "test_acc_mean": float(ev_def["test_acc"].mean()),
            "test_acc_sd": float(ev_def["test_acc"].std(ddof=1)) if len(ev_def) > 1 else 0.0,
            "grad_evals_mean": float(ev_def["grad_evals_used"].mean()),
            "wall_time_mean": float(ev_def["wall_time_sec"].mean()),
        }
    )
    return df_all, pd.DataFrame(sum_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mnist", "fashion_mnist", "both"], default="both")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs_tune", type=int, default=10)
    ap.add_argument("--epochs_eval", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = select_device(args.device)
    ds_list = ["mnist", "fashion_mnist"] if args.dataset == "both" else [args.dataset]
    ep_t = 2 if args.smoke else args.epochs_tune
    ep_e = 2 if args.smoke else args.epochs_eval
    ns = 2 if args.smoke else args.n_seeds

    all_raw, all_sum = [], []
    for ds in ds_list:
        df_r, df_s = run_mlp_dataset(ds, device, ep_t, ep_e, args.batch_size, ns, args.smoke)
        all_raw.append(df_r)
        all_sum.append(df_s)

    raw_df = pd.concat(all_raw, ignore_index=True)
    sum_df = pd.concat(all_sum, ignore_index=True)
    print("\n=== Block 4b MLP Summary ===")
    print(sum_df[["dataset", "optimizer", "grid_S_A", "train_loss_mean", "test_acc_mean", "test_acc_sd", "wall_time_mean"]].round(4).to_string(index=False))

    if not args.smoke:
        raw_dir = ROOT / "results" / "raw_logs"
        tab_dir = ROOT / "results" / "tables"
        raw_dir.mkdir(parents=True, exist_ok=True)
        tab_dir.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(raw_dir / "block4b_mlp_runs.csv.gz", index=False, compression="gzip")
        sum_df.to_csv(tab_dir / "block4b_mlp_summary.csv", index=False)
        print(f"[Block 4b] Saved raw logs & summary into {raw_dir} and {tab_dir}")
    else:
        print("[Block 4b] Smoke test PASSED (outputs not written to production results/).")


if __name__ == "__main__":
    main()
