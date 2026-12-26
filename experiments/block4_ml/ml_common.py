"""Shared PyTorch training, fair B=20 tuning, local-probe RQ3 features, and logging utilities
for Block 4 (4b MLP MNIST/Fashion-MNIST, 4c Small CNN CIFAR-10, 4d EngageCLIP MoTIF).

Enforces strict benchmarking fairness:
  - Identical architecture, train/val/test split, batch order, and initial weights per seed.
  - Equal tuning budget B = 20 configs per optimizer (selected strictly on Validation split).
  - Separates Training Loss (optimization), S_A (stability), and Test Accuracy (generalization).
  - Retains 100% of diverged/NaN runs in raw CSV logs.
"""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


ALL_7_OPTIMIZERS = ["gd", "polyak", "nag", "adagrad", "rmsprop", "adam", "adamw"]


class GPUTensorLoader:
    """Zero-overhead in-VRAM mini-batch loader (eliminates Python per-sample DataLoader bottleneck).

    Moves the entire dataset tensor once to GPU VRAM (MNIST ~150MB, CIFAR-10 ~550MB)
    and slices shuffled mini-batches via a single vectorized index op (~20-30x faster!).
    Optionally applies fast vectorized random horizontal flip + pad-4 random crop for CIFAR-10.
    """

    def __init__(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        batch_size: int,
        device: torch.device,
        shuffle: bool = False,
        seed: int = 2026,
        augment_cifar: bool = False,
    ) -> None:
        self.X = X.contiguous().to(device)
        self.y = y.contiguous().to(device)
        self.n = int(self.X.shape[0])
        self.batch_size = int(batch_size)
        self.device = device
        self.shuffle = bool(shuffle)
        self.augment_cifar = bool(augment_cifar)
        self.gen = torch.Generator(device="cpu").manual_seed(int(seed))
        self.gpu_gen = (
            torch.Generator(device=device).manual_seed(int(seed) + 1337)
            if device.type == "cuda"
            else None
        )
        self.py_rng = random.Random(int(seed) + 7919)

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.shuffle:
            if self.gpu_gen is not None:
                perm = torch.randperm(self.n, generator=self.gpu_gen, device=self.device)
            else:
                perm = torch.randperm(self.n, generator=self.gen).to(self.device)
        else:
            perm = None
        for start in range(0, self.n, self.batch_size):
            end = min(start + self.batch_size, self.n)
            if perm is not None:
                idx = perm[start:end]
                xb, yb = self.X[idx], self.y[idx]
            else:
                xb, yb = self.X[start:end], self.y[start:end]
            if self.augment_cifar:
                # Zero-sync GPU RandomHorizontalFlip + Pad-4 RandomCrop
                b = xb.shape[0]
                if self.gpu_gen is not None:
                    flip_mask = torch.rand(b, generator=self.gpu_gen, device=self.device) < 0.5
                else:
                    flip_mask = (torch.rand(b, generator=self.gen) < 0.5).to(self.device)
                xb = torch.where(flip_mask[:, None, None, None], torch.flip(xb, dims=[3]), xb)
                xb_pad = torch.nn.functional.pad(xb, (4, 4, 4, 4), mode="reflect")
                ox = self.py_rng.randint(0, 8)
                oy = self.py_rng.randint(0, 8)
                xb = xb_pad[:, :, oy : oy + 32, ox : ox + 32]
            yield xb, yb


def select_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class MLOptConfig:
    optimizer: str
    config_id: int
    lr: float
    momentum: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "optimizer": self.optimizer,
            "config_id": int(self.config_id),
            "lr": float(self.lr),
            "beta1": float(self.momentum if self.optimizer in ("polyak", "nag") else self.beta1),
            "beta2": float(self.beta2),
            "eps": float(self.eps),
            "wd": float(self.weight_decay),
        }


def build_ml_equal_budget_20(
    optimizers: List[str] = ALL_7_OPTIMIZERS,
    lr_min: float = 1e-4,
    lr_max: float = 1.0,
    wd_pair: Tuple[float, float] = (1e-4, 1e-2),
) -> Dict[str, List[MLOptConfig]]:
    """Build exact B = 20 deterministic configs per optimizer for deep learning tasks."""
    out: Dict[str, List[MLOptConfig]] = {}
    for opt in optimizers:
        cfgs: List[MLOptConfig] = []
        if opt == "gd":
            lrs = np.geomspace(lr_min, lr_max, 10)
            cid = 0
            for wd in wd_pair:
                for lr in lrs:
                    cfgs.append(MLOptConfig(opt, cid, float(lr), weight_decay=wd))
                    cid += 1
        elif opt in ("polyak", "nag"):
            lrs = np.geomspace(lr_min, lr_max, 10)
            cid = 0
            for wd in wd_pair:
                for lr in lrs:
                    cfgs.append(MLOptConfig(opt, cid, float(lr), momentum=0.9, weight_decay=wd))
                    cid += 1
        elif opt == "adagrad":
            lrs = np.geomspace(lr_min, lr_max, 10)
            cid = 0
            for wd in wd_pair:
                for lr in lrs:
                    cfgs.append(MLOptConfig(opt, cid, float(lr), eps=1e-8, weight_decay=wd))
                    cid += 1
        elif opt == "rmsprop":
            lrs = np.geomspace(lr_min, lr_max, 10)
            cid = 0
            for b2 in (0.9, 0.99):
                for lr in lrs:
                    cfgs.append(MLOptConfig(opt, cid, float(lr), beta2=b2, eps=1e-8, weight_decay=wd_pair[0]))
                    cid += 1
        elif opt == "adam":
            lrs = np.geomspace(lr_min, lr_max, 10)
            cid = 0
            for wd in wd_pair:
                for lr in lrs:
                    cfgs.append(MLOptConfig(opt, cid, float(lr), beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=wd))
                    cid += 1
        elif opt == "adamw":
            lrs = np.geomspace(lr_min, lr_max, 10)
            cid = 0
            for wd in wd_pair:
                for lr in lrs:
                    cfgs.append(MLOptConfig(opt, cid, float(lr), beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=wd))
                    cid += 1
        else:
            raise ValueError(f"Unknown ML optimizer: {opt!r}")
        assert len(cfgs) == 20, f"{opt} expected 20 configs, got {len(cfgs)}"
        out[opt] = cfgs
    return out


def make_torch_optimizer(model: nn.Module, cfg: MLOptConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer == "gd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=0.0, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "polyak":
        return torch.optim.SGD(
            params, lr=cfg.lr, momentum=cfg.momentum, nesterov=False, weight_decay=cfg.weight_decay
        )
    if cfg.optimizer == "nag":
        return torch.optim.SGD(
            params, lr=cfg.lr, momentum=cfg.momentum, nesterov=True, weight_decay=cfg.weight_decay
        )
    if cfg.optimizer == "adagrad":
        return torch.optim.Adagrad(params, lr=cfg.lr, eps=cfg.eps, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "rmsprop":
        return torch.optim.RMSprop(
            params, lr=cfg.lr, alpha=cfg.beta2, eps=cfg.eps, weight_decay=cfg.weight_decay
        )
    if cfg.optimizer == "adam":
        return torch.optim.Adam(
            params, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps, weight_decay=cfg.weight_decay
        )
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(
            params, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps, weight_decay=cfg.weight_decay
        )
    raise ValueError(f"Unknown optimizer: {cfg.optimizer!r}")


def probe_minibatch_noise_ratio(
    model: nn.Module,
    train_loader: DataLoader,
    loss_fn: Callable[[nn.Module, Any, torch.device], Tuple[torch.Tensor, int, int]],
    device: torch.device,
    m_batches: int = 5,
) -> float:
    """Estimate empirical mini-batch gradient noise-to-signal ratio rho_hat at initialization.

    NOTE: Real mini-batch noise is state-dependent & anisotropic (distinct from Block 2
    synthetic isotropic Gaussian noise). We report rho_hat purely as an observable diagnostic.
    """
    model.eval()
    grads: List[np.ndarray] = []
    it = iter(train_loader)
    for _ in range(m_batches):
        try:
            batch = next(it)
        except StopIteration:
            break
        model.zero_grad(set_to_none=True)
        loss, _, _ = loss_fn(model, batch, device)
        loss.backward()
        vec = torch.cat(
            [p.grad.detach().reshape(-1).float().cpu() for p in model.parameters() if p.grad is not None]
        ).numpy()
        grads.append(vec)
    model.zero_grad(set_to_none=True)
    if len(grads) < 2:
        return 0.0
    G = np.stack(grads, axis=0)
    g_mean = np.mean(G, axis=0)
    var_sum = float(np.sum(np.var(G, axis=0, ddof=1)))
    return float(np.sqrt(max(0.0, var_sum)) / (float(np.linalg.norm(g_mean)) + 1e-12))


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: Callable[[nn.Module, Any, torch.device], Tuple[torch.Tensor, Any, int]],
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_correct = torch.zeros((), device=device, dtype=torch.long)
    total_samples = 0
    for batch in loader:
        loss, correct, n = loss_fn(model, batch, device)
        total_loss = total_loss + loss.detach().float() * n
        total_correct = total_correct + (correct if isinstance(correct, torch.Tensor) else int(correct))
        total_samples += n
    if total_samples == 0:
        return float("nan"), float("nan")
    val_loss = float((total_loss / total_samples).item())
    if not math.isfinite(val_loss):
        return float("nan"), float("nan")
    return val_loss, float(total_correct.item()) / float(total_samples)


def train_one_ml_run(
    model_builder: Callable[[], nn.Module],
    init_state_dict: Dict[str, torch.Tensor],
    cfg: MLOptConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    loss_fn: Callable[[nn.Module, Any, torch.device], Tuple[torch.Tensor, int, int]],
    device: torch.device,
    epochs: int,
    val_acc_target: float,
    use_cosine_lr: bool = False,
    use_amp: bool = False,
    eval_train_and_test_end: bool = True,
    seed: int = 2026,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train one model run with exact grad_evals, wall_time, divergence capture, and Val/Test metrics."""
    set_all_seeds(seed)
    model = model_builder().to(device)
    model.load_state_dict(copy.deepcopy(init_state_dict))
    opt = make_torch_optimizer(model, cfg)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        if use_cosine_lr
        else None
    )
    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    grad_evals = 0
    grad_evals_to_target = np.nan
    hit_target = False
    diverged = False
    fail_reason = ""

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = None
    last_train_loss = float("nan")

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        ep_n = 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                loss, _, n = loss_fn(model, batch, device)
            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            grad_evals += 1
            ep_loss_accum = ep_loss_accum + loss.detach().float() * n
            ep_n += n

        last_train_loss = float((ep_loss_accum / max(1, ep_n)).item())
        if (not math.isfinite(last_train_loss)) or (last_train_loss > 1e5):
            diverged = True
            fail_reason = "loss_diverged"
            break

        if sched is not None:
            sched.step()

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            val_loss, val_acc = evaluate_loader(model, val_loader, loss_fn, device)
        if not math.isfinite(val_loss):
            diverged = True
            fail_reason = "val_loss_nonfinite"
            break

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if (not hit_target) and (val_acc >= val_acc_target):
            hit_target = True
            grad_evals_to_target = float(grad_evals)

    wall_time = float(time.perf_counter() - t0)

    if diverged or best_state is None:
        tr_loss_f = last_train_loss if not diverged else float("nan")
        val_loss_f = float("nan")
        val_acc_f = float("nan")
        te_loss_f = float("nan")
        te_acc_f = float("nan")
    elif not eval_train_and_test_end:
        # Tuning phase: strictly validation-only (zero test-set peeking & saves 2 full passes)
        tr_loss_f = last_train_loss
        val_loss_f = best_val_loss
        val_acc_f = best_val_acc
        te_loss_f = float("nan")
        te_acc_f = float("nan")
        if not hit_target:
            fail_reason = "below_target_acc"
    else:
        model.load_state_dict(best_state)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            tr_loss_f, _ = evaluate_loader(model, train_loader, loss_fn, device)
            val_loss_f, val_acc_f = evaluate_loader(model, val_loader, loss_fn, device)
            te_loss_f, te_acc_f = evaluate_loader(model, test_loader, loss_fn, device)
        if not hit_target:
            fail_reason = "below_target_acc"

    rec: Dict[str, Any] = {
        **(meta or {}),
        **cfg.to_dict(),
        "seed": int(seed),
        "epochs": int(epochs),
        "val_acc_target": float(val_acc_target),
        "grad_evals_used": int(grad_evals),
        "grad_evals_to_target": float(grad_evals_to_target),
        "wall_time_sec": wall_time,
        "train_loss": float(tr_loss_f),
        "val_loss": float(val_loss_f),
        "val_acc": float(val_acc_f),
        "test_loss": float(te_loss_f),
        "test_acc": float(te_acc_f),
        "converged": bool(hit_target and (not diverged)),
        "diverged": bool(diverged),
        "fail_reason": fail_reason,
    }
    return rec


def select_best_val_configs(df_tune: pd.DataFrame) -> Dict[str, int]:
    """Select strictly ONE best config_id per optimizer based ONLY on Validation Loss."""
    best: Dict[str, int] = {}
    for opt, grp in df_tune.groupby("optimizer"):
        ok = grp[(~grp["diverged"]) & np.isfinite(grp["val_loss"])]
        if ok.empty:
            best[str(opt)] = int(grp.iloc[0]["config_id"])
        else:
            chosen = ok.sort_values(["val_loss", "val_acc"], ascending=[True, False]).iloc[0]
            best[str(opt)] = int(chosen["config_id"])
    return best
