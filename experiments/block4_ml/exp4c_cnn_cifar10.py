"""Block 4c Experiment: Small CNN on CIFAR-10 (7 Optimizers, 5 Seeds, GPU-ready).

Protocol:
  - Fixed lightweight CNN (3 conv blocks with BatchNorm + MaxPool + AdaptiveAvgPool + Linear)
  - 45,000 train / 5,000 val / 10,000 official test; identical CosineAnnealingLR for all optimizers
  - Phase 1 (Validation Tuning, Seed 0): 7 optimizers x B = 20 equal-budget configs
  - Phase 2 (5-Seed Held-Out Test Eval): Val-selected best config per optimizer + Default Adam (lr=1e-3)
  - Explicitly separates Training Loss vs. Stability S_A vs. Test Accuracy (generalization!)

Run on Kaggle / Colab GPU:
  python3 experiments/block4_ml/exp4c_cnn_cifar10.py
Smoke test locally:
  python3 experiments/block4_ml/exp4c_cnn_cifar10.py --smoke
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


class SmallCIFAR10CNN(nn.Module):
    def __init__(self, n_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(128, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).flatten(1))


def _cnn_loss_fn(
    model: nn.Module, batch: Tuple[torch.Tensor, torch.Tensor], device: torch.device
) -> Tuple[torch.Tensor, int, int]:
    x, y = batch[0].to(device), batch[1].to(device)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    correct = int((logits.argmax(dim=1) == y).sum().item())
    return loss, correct, int(y.shape[0])


def _load_cifar10(
    data_dir: Path, batch_size: int, seed: int, smoke: bool
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    if smoke:
        rng = np.random.default_rng(seed)
        Xtr = torch.tensor(rng.standard_normal((256, 3, 32, 32)), dtype=torch.float32)
        ytr = torch.tensor(rng.integers(0, 10, size=256), dtype=torch.long)
        Xva = torch.tensor(rng.standard_normal((64, 3, 32, 32)), dtype=torch.float32)
        yva = torch.tensor(rng.integers(0, 10, size=64), dtype=torch.long)
        Xte = torch.tensor(rng.standard_normal((64, 3, 32, 32)), dtype=torch.float32)
        yte = torch.tensor(rng.integers(0, 10, size=64), dtype=torch.long)
        return (
            DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True),
            DataLoader(TensorDataset(Xva, yva), batch_size=batch_size, shuffle=False),
            DataLoader(TensorDataset(Xte, yte), batch_size=batch_size, shuffle=False),
        )

    from torchvision import datasets, transforms

    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    tf_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    tf_eval = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    ds_train_aug = datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=tf_train)
    ds_train_clean = datasets.CIFAR10(root=str(data_dir), train=True, download=False, transform=tf_eval)
    ds_test = datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=tf_eval)

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(ds_train_aug))
    tr_idx, va_idx = perm[:45000].tolist(), perm[45000:].tolist()

    g = torch.Generator().manual_seed(seed)
    return (
        DataLoader(Subset(ds_train_aug, tr_idx), batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, generator=g),
        DataLoader(Subset(ds_train_clean, va_idx), batch_size=256, shuffle=False, num_workers=2, pin_memory=True),
        DataLoader(ds_test, batch_size=256, shuffle=False, num_workers=2, pin_memory=True),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs_tune", type=int, default=12)
    ap.add_argument("--epochs_eval", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = select_device(args.device)
    data_dir = ROOT / "data_cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    ep_t = 2 if args.smoke else args.epochs_tune
    ep_e = 2 if args.smoke else args.epochs_eval
    ns = 2 if args.smoke else args.n_seeds
    val_target = 0.05 if args.smoke else 0.72

    cfg_map = build_ml_equal_budget_20(ALL_7_OPTIMIZERS, lr_min=1e-4, lr_max=1.0, wd_pair=(1e-4, 1e-2))
    if args.smoke:
        cfg_map = {k: v[:2] for k, v in cfg_map.items()}

    tr_l0, va_l0, te_l0 = _load_cifar10(data_dir, args.batch_size, seed=2026, smoke=args.smoke)
    set_all_seeds(2026)
    m0 = SmallCIFAR10CNN().to(device)
    init_state_0 = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
    rho_hat = probe_minibatch_noise_ratio(m0, tr_l0, _cnn_loss_fn, device, m_batches=5)
    print(f"[Block 4c | CIFAR-10 CNN] Device={device} | Initial mini-batch rho_hat={rho_hat:.3f}", flush=True)

    tune_recs: List[Dict[str, Any]] = []
    t_tune_start = time.perf_counter()
    for oi, opt_name in enumerate(ALL_7_OPTIMIZERS, start=1):
        t_o = time.perf_counter()
        opt_recs = []
        for cfg in cfg_map[opt_name]:
            r = train_one_ml_run(
                model_builder=SmallCIFAR10CNN,
                init_state_dict=init_state_0,
                cfg=cfg,
                train_loader=tr_l0,
                val_loader=va_l0,
                test_loader=te_l0,
                loss_fn=_cnn_loss_fn,
                device=device,
                epochs=ep_t,
                val_acc_target=val_target,
                use_cosine_lr=True,
                seed=2026,
                meta={"block": "block4c_cnn", "phase": "tune", "dataset": "cifar10", "rho_hat": rho_hat},
            )
            opt_recs.append(r)
            tune_recs.append(r)
        df_o = pd.DataFrame(opt_recs)
        best_va = float(df_o["val_acc"].max()) if np.any(np.isfinite(df_o["val_acc"])) else 0.0
        sa_o = float(df_o["converged"].mean())
        elapsed_o = time.perf_counter() - t_o
        eta_s = (time.perf_counter() - t_tune_start) / oi * (len(ALL_7_OPTIMIZERS) - oi)
        print(
            f"  [Tune {oi}/{len(ALL_7_OPTIMIZERS)} | cifar10] {opt_name:8s} ({len(opt_recs)} cfgs) "
            f"done in {elapsed_o:5.1f}s | S_A={sa_o:.2f} | best_val_acc={best_va:.4f} | ETA={eta_s:4.0f}s",
            flush=True,
        )

    df_tune = pd.DataFrame(tune_recs)
    best_cids = select_best_val_configs(df_tune)
    print(f"[Block 4c | CIFAR-10] Val-selected best config_ids: {best_cids}", flush=True)

    default_adam = MLOptConfig("adam", config_id=-2, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)
    eval_recs: List[Dict[str, Any]] = []
    for s_idx in range(ns):
        t_s = time.perf_counter()
        seed = 2026 + s_idx
        tr_l, va_l, te_l = _load_cifar10(data_dir, args.batch_size, seed=seed, smoke=args.smoke)
        set_all_seeds(seed)
        ms = SmallCIFAR10CNN()
        init_state_s = {k: v.detach().cpu().clone() for k, v in ms.state_dict().items()}

        run_list = [(cfg_map[opt][best_cids[opt]], "val_tuned") for opt in ALL_7_OPTIMIZERS] + [
            (default_adam, "default_adam")
        ]
        for cfg, mode_tag in run_list:
            r = train_one_ml_run(
                model_builder=SmallCIFAR10CNN,
                init_state_dict=init_state_s,
                cfg=cfg,
                train_loader=tr_l,
                val_loader=va_l,
                test_loader=te_l,
                loss_fn=_cnn_loss_fn,
                device=device,
                epochs=ep_e,
                val_acc_target=val_target,
                use_cosine_lr=True,
                seed=seed,
                meta={"block": "block4c_cnn", "phase": f"eval_{mode_tag}", "dataset": "cifar10", "rho_hat": rho_hat},
            )
            eval_recs.append(r)
        print(
            f"  [Eval Seed {s_idx+1}/{ns} | cifar10] 8 runs done in {time.perf_counter()-t_s:5.1f}s",
            flush=True,
        )

    df_eval = pd.DataFrame(eval_recs)
    df_all = pd.concat([df_tune, df_eval], ignore_index=True)

    sum_rows = []
    for opt_name in ALL_7_OPTIMIZERS:
        gt = df_tune[df_tune["optimizer"] == opt_name]
        sa, lo, hi = wilson_ci(int(gt["converged"].sum()), len(gt))
        ev = df_eval[(df_eval["phase"] == "eval_val_tuned") & (df_eval["optimizer"] == opt_name)]
        sum_rows.append(
            {
                "dataset": "cifar10",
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
    ev_def = df_eval[df_eval["phase"] == "eval_default_adam"]
    sum_rows.append(
        {
            "dataset": "cifar10",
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
    sum_df = pd.DataFrame(sum_rows)
    print("\n=== Block 4c CIFAR-10 CNN Summary ===")
    print(sum_df[["optimizer", "grid_S_A", "train_loss_mean", "test_acc_mean", "test_acc_sd", "wall_time_mean"]].round(4).to_string(index=False))

    if not args.smoke:
        raw_dir = ROOT / "results" / "raw_logs"
        tab_dir = ROOT / "results" / "tables"
        raw_dir.mkdir(parents=True, exist_ok=True)
        tab_dir.mkdir(parents=True, exist_ok=True)
        df_all.to_csv(raw_dir / "block4c_cnn_cifar10.csv.gz", index=False, compression="gzip")
        sum_df.to_csv(tab_dir / "block4c_cnn_summary.csv", index=False)
        print(f"[Block 4c] Saved raw logs & summary into {raw_dir} and {tab_dir}")
    else:
        print("[Block 4c] Smoke test PASSED (outputs not written to production results/).")


if __name__ == "__main__":
    main()
