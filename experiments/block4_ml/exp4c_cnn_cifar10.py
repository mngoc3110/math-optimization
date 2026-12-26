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
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.block4_ml.ml_common import (
    ALL_7_OPTIMIZERS,
    GPUTensorLoader,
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
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    x, y = batch[0], batch[1]
    if x.device != device:
        x, y = x.to(device), y.to(device)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    correct = (logits.detach().argmax(dim=1) == y).sum()
    return loss, correct, int(y.shape[0])


def _load_cifar10(
    data_dir: Path, batch_size: int, seed: int, device: torch.device, smoke: bool
) -> Tuple[GPUTensorLoader, GPUTensorLoader, GPUTensorLoader]:
    if smoke:
        rng = np.random.default_rng(seed)
        Xtr = torch.tensor(rng.standard_normal((256, 3, 32, 32)), dtype=torch.float32)
        ytr = torch.tensor(rng.integers(0, 10, size=256), dtype=torch.long)
        Xva = torch.tensor(rng.standard_normal((64, 3, 32, 32)), dtype=torch.float32)
        yva = torch.tensor(rng.integers(0, 10, size=64), dtype=torch.long)
        Xte = torch.tensor(rng.standard_normal((64, 3, 32, 32)), dtype=torch.float32)
        yte = torch.tensor(rng.integers(0, 10, size=64), dtype=torch.long)
        return (
            GPUTensorLoader(Xtr, ytr, batch_size=batch_size, device=device, shuffle=True, seed=seed, augment_cifar=True),
            GPUTensorLoader(Xva, yva, batch_size=128, device=device, shuffle=False),
            GPUTensorLoader(Xte, yte, batch_size=128, device=device, shuffle=False),
        )

    from torchvision import datasets

    ds_tr = datasets.CIFAR10(root=str(data_dir), train=True, download=True)
    ds_te = datasets.CIFAR10(root=str(data_dir), train=False, download=True)

    mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], dtype=torch.float32).view(1, 3, 1, 1)

    # Pre-load normalized CIFAR-10 tensors directly to VRAM (~550 MB) + GPU-native augmentation!
    X_all = (torch.tensor(ds_tr.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 - mean) / std
    y_all = torch.tensor(ds_tr.targets, dtype=torch.long)
    X_te = (torch.tensor(ds_te.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 - mean) / std
    y_te = torch.tensor(ds_te.targets, dtype=torch.long)

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(X_all))
    tr_idx, va_idx = perm[:45000], perm[45000:]

    return (
        GPUTensorLoader(X_all[tr_idx], y_all[tr_idx], batch_size=batch_size, device=device, shuffle=True, seed=seed, augment_cifar=True),
        GPUTensorLoader(X_all[va_idx], y_all[va_idx], batch_size=512, device=device, shuffle=False),
        GPUTensorLoader(X_te, y_te, batch_size=512, device=device, shuffle=False),
    )


def _summarize_and_save(df_all: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    df_tune = df_all[df_all["phase"] == "tune"]
    df_eval = df_all[df_all["phase"].str.startswith("eval_")]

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
    print("\n=== Block 4c CIFAR-10 CNN Summary ===", flush=True)
    print(
        sum_df[["optimizer", "grid_S_A", "train_loss_mean", "test_acc_mean", "test_acc_sd", "wall_time_mean"]]
        .round(4)
        .to_string(index=False),
        flush=True,
    )

    if not smoke:
        raw_dir = ROOT / "results" / "raw_logs"
        tab_dir = ROOT / "results" / "tables"
        raw_dir.mkdir(parents=True, exist_ok=True)
        tab_dir.mkdir(parents=True, exist_ok=True)
        df_all.to_csv(raw_dir / "block4c_cnn_cifar10.csv.gz", index=False, compression="gzip")
        sum_df.to_csv(tab_dir / "block4c_cnn_summary.csv", index=False)
        print(f"[Block 4c] Saved raw logs & summary into {raw_dir} and {tab_dir}", flush=True)
    else:
        print("[Block 4c] Smoke test PASSED (outputs not written to production results/).", flush=True)
    return sum_df


def _run_dual_gpu_orchestrator(args: argparse.Namespace) -> None:
    """Launch 2 independent GPU workers on Kaggle T4 x2 and merge shards cleanly."""
    data_dir = ROOT / "data_cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        from torchvision import datasets

        print("[Block 4c | Dual-GPU] Pre-downloading CIFAR-10 once before launching 2 GPU workers...", flush=True)
        datasets.CIFAR10(root=str(data_dir), train=True, download=True)
        datasets.CIFAR10(root=str(data_dir), train=False, download=True)

    raw_dir = ROOT / "results" / "raw_logs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shard0 = raw_dir / "_shard0_block4c.csv.gz"
    shard1 = raw_dir / "_shard1_block4c.csv.gz"
    for p in (shard0, shard1):
        if p.exists():
            p.unlink()

    # Load-balanced split across 2 identical T4 GPUs:
    # GPU 0: gd, polyak, nag + adam_default (60 tune + 20 eval)
    # GPU 1: adagrad, rmsprop, adam, adamw  (80 tune + 20 eval)
    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--epochs_tune", str(args.epochs_tune),
        "--epochs_eval", str(args.epochs_eval),
        "--batch_size", str(args.batch_size),
        "--n_seeds", str(args.n_seeds),
        "--device", args.device,
    ]
    if args.no_amp:
        base_cmd.append("--no_amp")
    if args.smoke:
        base_cmd.append("--smoke")

    specs = [
        (0, "gd,polyak,nag", True, shard0),
        (1, "adagrad,rmsprop,adam,adamw", False, shard1),
    ]
    procs = []
    t_start = time.perf_counter()
    print(f"[Block 4c | Dual-GPU] Launching 2 parallel workers on {torch.cuda.device_count()} GPUs!", flush=True)
    for wid, opts_str, inc_def, out_shard in specs:
        cmd = base_cmd + [
            "--worker_id", str(wid),
            "--optimizers", opts_str,
            "--shard_out", str(out_shard),
        ]
        if inc_def:
            cmd.append("--include_default_adam")
        env = os.environ.copy()
        if torch.cuda.is_available():
            env["CUDA_VISIBLE_DEVICES"] = str(wid)
        env["PYTHONUNBUFFERED"] = "1"
        procs.append((wid, subprocess.Popen(cmd, env=env)))

    failed = []
    for wid, p in procs:
        rc = p.wait()
        if rc != 0:
            failed.append((wid, rc))
    if failed:
        raise RuntimeError(f"Dual-GPU worker(s) failed: {failed}")

    df0 = pd.read_csv(shard0)
    df1 = pd.read_csv(shard1)
    df_all = pd.concat([df0, df1], ignore_index=True)
    for p in (shard0, shard1):
        if p.exists():
            p.unlink()
    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"[Block 4c | Dual-GPU] Both GPU workers finished cleanly in {elapsed_min:.1f} min!", flush=True)
    _summarize_and_save(df_all, smoke=args.smoke)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs_tune", type=int, default=8)
    ap.add_argument("--epochs_eval", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--single_gpu", action="store_true")
    ap.add_argument("--force_dual_test", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker_id", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--optimizers", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--include_default_adam", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--shard_out", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    # Auto-enable Dual-GPU parallelism when >= 2 CUDA GPUs are available (e.g., Kaggle T4 x2)
    if args.worker_id is None and (not args.single_gpu):
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n_gpus >= 2 or args.force_dual_test:
            _run_dual_gpu_orchestrator(args)
            return

    opt_subset = [o.strip() for o in args.optimizers.split(",")] if args.optimizers else list(ALL_7_OPTIMIZERS)
    run_default_adam = args.include_default_adam or (args.worker_id is None)
    tag = f"GPU{args.worker_id}" if args.worker_id is not None else "4c"

    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    use_amp = (not args.no_amp) and (device.type == "cuda")
    data_dir = ROOT / "data_cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    ep_t = 2 if args.smoke else args.epochs_tune
    ep_e = 2 if args.smoke else args.epochs_eval
    ns = 2 if args.smoke else args.n_seeds
    val_target = 0.05 if args.smoke else 0.72

    cfg_map = build_ml_equal_budget_20(ALL_7_OPTIMIZERS, lr_min=1e-4, lr_max=1.0, wd_pair=(1e-4, 1e-2))
    if args.smoke:
        cfg_map = {k: v[:2] for k, v in cfg_map.items()}

    tr_l0, va_l0, te_l0 = _load_cifar10(data_dir, args.batch_size, seed=2026, device=device, smoke=args.smoke)
    set_all_seeds(2026)
    m0 = SmallCIFAR10CNN().to(device)
    init_state_0 = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
    rho_hat = probe_minibatch_noise_ratio(m0, tr_l0, _cnn_loss_fn, device, m_batches=5)
    print(
        f"[{tag} | CIFAR-10 CNN] Device={device} (AMP={use_amp}) | Opts={opt_subset} | rho_hat={rho_hat:.3f}",
        flush=True,
    )

    tune_recs: List[Dict[str, Any]] = []
    total_tune = sum(len(cfg_map[o]) for o in opt_subset)
    t_tune0 = time.perf_counter()
    use_pbar = args.worker_id is None
    pbar = tqdm(total=total_tune, desc="4c Tune [cifar10]", ncols=96) if use_pbar else None
    done_t = 0
    for opt_name in opt_subset:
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
                use_amp=use_amp,
                eval_train_and_test_end=False,
                seed=2026,
                meta={"block": "block4c_cnn", "phase": "tune", "dataset": "cifar10", "rho_hat": rho_hat},
            )
            tune_recs.append(r)
            done_t += 1
            if pbar is not None:
                pbar.set_postfix(opt=opt_name, lr=f"{cfg.lr:.1e}", val=f"{r['val_acc']:.3f}" if np.isfinite(r["val_acc"]) else "div")
                pbar.update(1)
            elif done_t % 5 == 0 or done_t == total_tune:
                el = time.perf_counter() - t_tune0
                eta = (el / done_t) * (total_tune - done_t)
                val_s = f"{r['val_acc']:.3f}" if np.isfinite(r["val_acc"]) else "div"
                print(
                    f"  [{tag} Tune {done_t:3d}/{total_tune}] opt={opt_name:<7s} lr={cfg.lr:.1e} val={val_s} | {el/60:.1f}m elapsed, ETA {eta/60:.1f}m",
                    flush=True,
                )
    if pbar is not None:
        pbar.close()

    df_tune = pd.DataFrame(tune_recs)
    best_cids = select_best_val_configs(df_tune)
    print(f"[{tag} | CIFAR-10] Val-selected best config_ids: {best_cids}", flush=True)

    default_adam = MLOptConfig("adam", config_id=-2, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)
    eval_recs: List[Dict[str, Any]] = []
    total_eval = ns * (len(opt_subset) + (1 if run_default_adam else 0))
    t_eval0 = time.perf_counter()
    pbar_e = tqdm(total=total_eval, desc="4c Eval [cifar10]", ncols=96) if use_pbar else None
    done_e = 0
    for s_idx in range(ns):
        seed = 2026 + s_idx
        tr_l, va_l, te_l = _load_cifar10(data_dir, args.batch_size, seed=seed, device=device, smoke=args.smoke)
        set_all_seeds(seed)
        ms = SmallCIFAR10CNN()
        init_state_s = {k: v.detach().cpu().clone() for k, v in ms.state_dict().items()}

        run_list = [(cfg_map[opt][best_cids[opt]], "val_tuned") for opt in opt_subset]
        if run_default_adam:
            run_list.append((default_adam, "default_adam"))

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
                use_amp=use_amp,
                eval_train_and_test_end=True,
                seed=seed,
                meta={"block": "block4c_cnn", "phase": f"eval_{mode_tag}", "dataset": "cifar10", "rho_hat": rho_hat},
            )
            eval_recs.append(r)
            done_e += 1
            if pbar_e is not None:
                pbar_e.set_postfix(seed=s_idx + 1, opt=cfg.optimizer, test=f"{r['test_acc']:.3f}" if np.isfinite(r["test_acc"]) else "div")
                pbar_e.update(1)
            else:
                el = time.perf_counter() - t_eval0
                eta = (el / done_e) * (total_eval - done_e)
                te_s = f"{r['test_acc']:.3f}" if np.isfinite(r["test_acc"]) else "div"
                lbl = "adam_def" if mode_tag == "default_adam" else cfg.optimizer
                print(
                    f"  [{tag} Eval {done_e:2d}/{total_eval}] seed={s_idx+1}/{ns} opt={lbl:<8s} test={te_s} | {el/60:.1f}m elapsed, ETA {eta/60:.1f}m",
                    flush=True,
                )
    if pbar_e is not None:
        pbar_e.close()

    df_eval = pd.DataFrame(eval_recs)
    df_all = pd.concat([df_tune, df_eval], ignore_index=True)

    if args.shard_out:
        out_p = Path(args.shard_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df_all.to_csv(out_p, index=False, compression="gzip")
        print(f"[{tag}] Saved shard ({len(df_all)} rows) -> {out_p}", flush=True)
        return

    _summarize_and_save(df_all, smoke=args.smoke)


if __name__ == "__main__":
    main()
