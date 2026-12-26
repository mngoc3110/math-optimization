"""Consolidate Block 4a, 4b, 4c, and 4d summary CSVs into unified Paper Table 5 (CSV + LaTeX).

Run after completing any subset (or all) of Block 4 experiments locally or on Kaggle/Colab GPU:
  python3 analysis/make_table5.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB_DIR = ROOT / "results" / "tables"


def build_table5() -> pd.DataFrame:
    frames: List[pd.DataFrame] = []

    opt_order = ["gd", "polyak", "nag", "adagrad", "rmsprop", "adam", "adamw", "adam_default"]
    opt_rank = {o: i for i, o in enumerate(opt_order)}

    p4a = TAB_DIR / "block4a_logreg_summary.csv"
    if p4a.exists():
        df4a = pd.read_csv(p4a)
        ds_clean = {"breast_cancer": "Cancer", "digits": "Digits"}
        df4a["task_group"] = df4a.apply(
            lambda r: f"LogReg-{ds_clean.get(r['dataset'], r['dataset'])} ({'XQ' if r['rotated'] else 'X'})", axis=1
        )
        df4a["_orank"] = df4a["optimizer"].map(lambda o: opt_rank.get(o, 99))
        df4a = df4a.sort_values(["dataset", "rotated", "_orank"]).drop(columns=["_orank"])
        frames.append(
            df4a[
                [
                    "task_group",
                    "optimizer",
                    "grid_S_A",
                    "train_loss_mean",
                    "test_acc_mean",
                    "test_acc_sd",
                    "wall_time_mean",
                ]
            ].copy()
        )

    label_map = {
        ("MLP", "mnist"): "MLP-MNIST",
        ("MLP", "fashion_mnist"): "MLP-FashionMNIST",
        ("SmallCNN", "cifar10"): "SmallCNN-CIFAR10",
        ("MoTIF-DAiSEE", "engageclip_daisee_stage2"): "MoTIF-DAiSEE",
        ("MoTIF-Proxy", "motif_temporal_uci_proxy"): "MoTIF-Temporal (Proxy)",
    }

    for fname, prefix in [
        ("block4b_mlp_summary.csv", "MLP"),
        ("block4c_cnn_summary.csv", "SmallCNN"),
        ("block4d_engageclip_daisee_stage2_summary.csv", "MoTIF-DAiSEE"),
        ("block4d_motif_temporal_uci_proxy_summary.csv", "MoTIF-Proxy"),
    ]:
        p = TAB_DIR / fname
        if p.exists():
            d = pd.read_csv(p)
            d["task_group"] = d["dataset"].apply(lambda s: label_map.get((prefix, s), f"{prefix}-{s}"))
            frames.append(
                d[
                    [
                        "task_group",
                        "optimizer",
                        "grid_S_A",
                        "train_loss_mean",
                        "test_acc_mean",
                        "test_acc_sd",
                        "wall_time_mean",
                    ]
                ].copy()
            )

    if not frames:
        print("[Table 5] No Block 4 summary files found yet.")
        return pd.DataFrame()

    t5 = pd.concat(frames, ignore_index=True)
    out_csv = TAB_DIR / "table5_ml_consolidated.csv"
    t5.to_csv(out_csv, index=False)
    print(f"[Table 5] Consolidated {len(t5)} rows across {t5['task_group'].nunique()} ML tasks -> {out_csv}")
    print(t5.round(4).to_string(index=False))
    return t5


if __name__ == "__main__":
    build_table5()
