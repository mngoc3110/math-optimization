"""Block 4d Case Study: EngageCLIP-Concept Stage-2 MoTIFTemporalHead (Attention + Ordinal EMD).

Faithfully reproduces the Stage-2 `DiagonalTemporalAttention` + `MoTIFTemporalHead` architecture
and composite objective (`CE + lambda_emd * Ordinal EMD + lambda_l1 * L1`) from:
    https://github.com/mngoc3110/EngageClip-Concept

Why this Case Study matters for our CITA paper:
  - Provides a clean, lightweight, REAL-WORLD attention-based temporal head with heterogeneous
    parameter scales (query/key/value channel gates, LayerNorm, affine Softplus, temperature tau,
    and sparse linear head) — directly testing whether our geometry/noise findings and RQ3
    selection rule transfer to an authentic student-engagement application!
  - Accepts user's cached Stage-2 concept file (`--cache_path path/to/stage2_concepts.npz` or `.pt`
    containing keys `X_train, y_train, X_val, y_val, X_test, y_test` with shape `(N, T, C)`).
  - Includes an explicit, clearly labeled `--public_temporal_fallback` mode (built from real UCI
    Optical Digits sliced into T=4 temporal frames of C=16 features, 4 ordinal-grouped classes)
    for immediate verification when private DAiSEE caches are not mounted.

Run with your real cached EngageCLIP-Concept Stage-2 features:
  python3 experiments/block4_ml/exp4d_motif_case.py --cache_path /kaggle/input/.../stage2_concepts.npz
Run smoke test:
  python3 experiments/block4_ml/exp4d_motif_case.py --smoke
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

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


class DiagonalTemporalAttention(nn.Module):
    """Exact MoTIF Eq. 2-3 per-channel temporal self-attention (from EngageCLIP-Concept)."""

    def __init__(self, num_concepts: int) -> None:
        super().__init__()
        self.num_concepts = int(num_concepts)
        self.theta_q = nn.Parameter(torch.ones(1, 1, self.num_concepts))
        self.theta_k = nn.Parameter(torch.ones(1, 1, self.num_concepts))
        self.theta_v = nn.Parameter(torch.ones(1, 1, self.num_concepts))
        self.norm = nn.LayerNorm(self.num_concepts)

    @staticmethod
    def sinusoidal_pe(t_len: int, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(t_len, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, channels, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / max(channels, 2))
        )
        pe = torch.zeros(t_len, channels, device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div[: (channels + 1) // 2])
        if channels > 1:
            pe[:, 1::2] = torch.cos(pos * div[: channels // 2])
        return pe.unsqueeze(0).to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        x_pos = x + self.sinusoidal_pe(T, C, x.device, x.dtype)
        q = x_pos * self.theta_q
        k = x_pos * self.theta_k
        v = x_pos * self.theta_v
        scores = torch.einsum("btc,buc->bctu", q, k)
        attn = F.softmax(scores, dim=-1)
        out = torch.einsum("bctu,buc->btc", attn, v)
        return self.norm(out + x)


class MoTIFTemporalHead(nn.Module):
    """Stage-2 MoTIF Head (Diagonal Attention + Affine Softplus + Sparse Linear + LSE)."""

    def __init__(self, num_concepts: int, num_classes: int = 4, init_tau: float = 1.0) -> None:
        super().__init__()
        self.num_concepts = int(num_concepts)
        self.num_classes = int(num_classes)
        self.attn = DiagonalTemporalAttention(self.num_concepts)
        self.gamma = nn.Parameter(torch.ones(1, 1, self.num_concepts))
        self.delta = nn.Parameter(torch.zeros(1, 1, self.num_concepts))
        self.cls_head = nn.Linear(self.num_concepts, self.num_classes)
        self.log_tau = nn.Parameter(torch.tensor(math.log(max(init_tau, 1e-3)), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attn(x)
        h = F.softplus(self.gamma * h + self.delta)
        frame_logits = self.cls_head(h)  # (B, T, K)
        tau = self.log_tau.exp().clamp(0.1, 10.0)
        # Temperature log-sum-exp temporal pooling (MoTIF Eq. 6)
        T = float(x.shape[1])
        logits = (torch.logsumexp(frame_logits * tau, dim=1) - math.log(T)) / tau
        return logits


def ordinal_emd_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Squared Earth Mover's Distance over ordinal classes 0 < 1 < ... < K-1."""
    probs = F.softmax(logits.float(), dim=-1)
    K = probs.shape[-1]
    target_oh = F.one_hot(targets.long(), num_classes=K).float()
    cdf_pred = torch.cumsum(probs, dim=-1)
    cdf_true = torch.cumsum(target_oh, dim=-1)
    return ((cdf_pred - cdf_true) ** 2).sum(dim=-1).mean()


def make_motif_loss_fn(lambda_emd: float = 0.5, lambda_l1: float = 1e-3):
    def _loss_fn(
        model: nn.Module, batch: Tuple[torch.Tensor, torch.Tensor], device: torch.device
    ) -> Tuple[torch.Tensor, int, int]:
        x, y = batch[0].to(device), batch[1].to(device)
        logits = model(x)
        ce = F.cross_entropy(logits, y)
        emd = ordinal_emd_loss(logits, y)
        l1 = model.cls_head.weight.abs().mean()
        loss = ce + lambda_emd * emd + lambda_l1 * l1
        correct = int((logits.argmax(dim=1) == y).sum().item())
        return loss, correct, int(y.shape[0])

    return _loss_fn


def _load_stage2_tensors(
    cache_path: str | None, batch_size: int, seed: int
) -> Tuple[DataLoader, DataLoader, DataLoader, int, int, str]:
    if cache_path:
        p = Path(cache_path)
        if p.suffix == ".pt":
            blob = torch.load(p, map_location="cpu", weights_only=False)
            Xtr, ytr = torch.as_tensor(blob["X_train"], dtype=torch.float32), torch.as_tensor(blob["y_train"], dtype=torch.long)
            Xva, yva = torch.as_tensor(blob["X_val"], dtype=torch.float32), torch.as_tensor(blob["y_val"], dtype=torch.long)
            Xte, yte = torch.as_tensor(blob["X_test"], dtype=torch.float32), torch.as_tensor(blob["y_test"], dtype=torch.long)
        else:
            d = np.load(p)
            Xtr, ytr = torch.tensor(d["X_train"], dtype=torch.float32), torch.tensor(d["y_train"], dtype=torch.long)
            Xva, yva = torch.tensor(d["X_val"], dtype=torch.float32), torch.tensor(d["y_val"], dtype=torch.long)
            Xte, yte = torch.tensor(d["X_test"], dtype=torch.float32), torch.tensor(d["y_test"], dtype=torch.long)
        dlabel = "engageclip_daisee_stage2"
    else:
        # Transparent real-data temporal proxy (UCI Digits 8x8 -> T=4 temporal slices x C=16 features,
        # grouped into 4 ordinal classes) for reproducible offline verification when DAiSEE cache is absent.
        digits = load_digits()
        X_raw = digits.data.astype(np.float32).reshape(-1, 4, 16)
        y_ord = np.clip(digits.target // 3, 0, 3).astype(np.int64)
        X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_raw, y_ord, test_size=0.40, random_state=2026, stratify=y_ord)
        X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=2027, stratify=y_tmp)
        mu = X_tr.mean(axis=(0, 1), keepdims=True)
        sd = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
        Xtr = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
        Xva = torch.tensor((X_va - mu) / sd, dtype=torch.float32)
        Xte = torch.tensor((X_te - mu) / sd, dtype=torch.float32)
        ytr, yva, yte = torch.tensor(y_tr), torch.tensor(y_va), torch.tensor(y_te)
        dlabel = "motif_temporal_uci_proxy"

    n_concepts = int(Xtr.shape[2])
    n_classes = int(torch.cat([ytr, yva, yte]).max().item()) + 1
    g = torch.Generator().manual_seed(seed)
    return (
        DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(TensorDataset(Xva, yva), batch_size=256, shuffle=False),
        DataLoader(TensorDataset(Xte, yte), batch_size=256, shuffle=False),
        n_concepts,
        n_classes,
        dlabel,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_path", type=str, default=None, help="Path to cached EngageCLIP Stage-2 .npz/.pt tensors")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs_tune", type=int, default=20)
    ap.add_argument("--epochs_eval", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = select_device(args.device)
    ep_t = 3 if args.smoke else args.epochs_tune
    ep_e = 3 if args.smoke else args.epochs_eval
    ns = 2 if args.smoke else args.n_seeds

    tr_l0, va_l0, te_l0, n_concepts, n_classes, dlabel = _load_stage2_tensors(
        args.cache_path, args.batch_size, seed=2026
    )
    loss_fn = make_motif_loss_fn(lambda_emd=0.5, lambda_l1=1e-3)
    val_target = 0.05 if args.smoke else (0.55 if dlabel == "engageclip_daisee_stage2" else 0.85)

    def _builder():
        return MoTIFTemporalHead(num_concepts=n_concepts, num_classes=n_classes)

    cfg_map = build_ml_equal_budget_20(ALL_7_OPTIMIZERS, lr_min=1e-4, lr_max=1.0, wd_pair=(1e-4, 1e-2))
    if args.smoke:
        cfg_map = {k: v[:2] for k, v in cfg_map.items()}

    set_all_seeds(2026)
    m0 = _builder().to(device)
    init_state_0 = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
    rho_hat = probe_minibatch_noise_ratio(m0, tr_l0, loss_fn, device, m_batches=5)
    print(f"[Block 4d | {dlabel}] C={n_concepts}, K={n_classes}, Device={device}, rho_hat={rho_hat:.3f}", flush=True)

    tune_recs: List[Dict[str, Any]] = []
    t_tune_start = time.perf_counter()
    for oi, opt_name in enumerate(ALL_7_OPTIMIZERS, start=1):
        t_o = time.perf_counter()
        opt_recs = []
        for cfg in cfg_map[opt_name]:
            r = train_one_ml_run(
                model_builder=_builder,
                init_state_dict=init_state_0,
                cfg=cfg,
                train_loader=tr_l0,
                val_loader=va_l0,
                test_loader=te_l0,
                loss_fn=loss_fn,
                device=device,
                epochs=ep_t,
                val_acc_target=val_target,
                seed=2026,
                meta={"block": "block4d_motif", "phase": "tune", "dataset": dlabel, "rho_hat": rho_hat},
            )
            opt_recs.append(r)
            tune_recs.append(r)
        df_o = pd.DataFrame(opt_recs)
        best_va = float(df_o["val_acc"].max()) if np.any(np.isfinite(df_o["val_acc"])) else 0.0
        sa_o = float(df_o["converged"].mean())
        elapsed_o = time.perf_counter() - t_o
        eta_s = (time.perf_counter() - t_tune_start) / oi * (len(ALL_7_OPTIMIZERS) - oi)
        print(
            f"  [Tune {oi}/{len(ALL_7_OPTIMIZERS)} | {dlabel}] {opt_name:8s} ({len(opt_recs)} cfgs) "
            f"done in {elapsed_o:5.1f}s | S_A={sa_o:.2f} | best_val_acc={best_va:.4f} | ETA={eta_s:4.0f}s",
            flush=True,
        )

    df_tune = pd.DataFrame(tune_recs)
    best_cids = select_best_val_configs(df_tune)
    print(f"[Block 4d | {dlabel}] Val-selected best config_ids: {best_cids}", flush=True)

    default_adam = MLOptConfig("adam", config_id=-2, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)
    eval_recs: List[Dict[str, Any]] = []
    for s_idx in range(ns):
        t_s = time.perf_counter()
        seed = 2026 + s_idx
        tr_l, va_l, te_l, _, _, _ = _load_stage2_tensors(args.cache_path, args.batch_size, seed=seed)
        set_all_seeds(seed)
        ms = _builder()
        init_state_s = {k: v.detach().cpu().clone() for k, v in ms.state_dict().items()}

        run_list = [(cfg_map[opt][best_cids[opt]], "val_tuned") for opt in ALL_7_OPTIMIZERS] + [
            (default_adam, "default_adam")
        ]
        for cfg, mode_tag in run_list:
            r = train_one_ml_run(
                model_builder=_builder,
                init_state_dict=init_state_s,
                cfg=cfg,
                train_loader=tr_l,
                val_loader=va_l,
                test_loader=te_l,
                loss_fn=loss_fn,
                device=device,
                epochs=ep_e,
                val_acc_target=val_target,
                seed=seed,
                meta={"block": "block4d_motif", "phase": f"eval_{mode_tag}", "dataset": dlabel, "rho_hat": rho_hat},
            )
            eval_recs.append(r)
        print(
            f"  [Eval Seed {s_idx+1}/{ns} | {dlabel}] 8 runs done in {time.perf_counter()-t_s:5.1f}s",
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
                "dataset": dlabel,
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
            "dataset": dlabel,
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
    print(f"\n=== Block 4d MoTIF Summary ({dlabel}) ===")
    print(sum_df[["optimizer", "grid_S_A", "train_loss_mean", "test_acc_mean", "test_acc_sd", "wall_time_mean"]].round(4).to_string(index=False))

    if not args.smoke:
        raw_dir = ROOT / "results" / "raw_logs"
        tab_dir = ROOT / "results" / "tables"
        raw_dir.mkdir(parents=True, exist_ok=True)
        tab_dir.mkdir(parents=True, exist_ok=True)
        df_all.to_csv(raw_dir / f"block4d_{dlabel}.csv.gz", index=False, compression="gzip")
        sum_df.to_csv(tab_dir / f"block4d_{dlabel}_summary.csv", index=False)
        print(f"[Block 4d] Saved raw logs & summary into {raw_dir} and {tab_dir}")
    else:
        print("[Block 4d] Smoke test PASSED (outputs not written to production results/).")


if __name__ == "__main__":
    main()
