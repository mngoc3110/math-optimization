"""Statistical aggregation and YAML hyperparameter-grid loader for CITA paper.

Implements:
  - Stability index S_A + 95% Wilson Score Confidence Interval
  - Median, IQR (Q75 - Q25) + 95% Percentile Bootstrap Confidence Interval
  - Mean +/- SD (reported alongside Median/IQR; failed runs never silently dropped)
  - Single-source-of-truth config loader for tuning_grid.yaml
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import yaml

from .optimizers import OptimizerConfig


def wilson_ci(
    successes: int, total: int, z: float = 1.959963984540054
) -> Tuple[float, float, float]:
    """Return (rate, ci_low, ci_high) using the 95% Wilson score interval."""
    if total <= 0:
        return (np.nan, np.nan, np.nan)
    p = float(successes) / float(total)
    n = float(total)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z / denom) * np.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    return (p, max(0.0, center - margin), min(1.0, center + margin))


def bootstrap_median_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute Median, Q25, Q75, IQR, and 95% bootstrap CI for the median."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "median": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "iqr": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "mean": np.nan,
            "sd": np.nan,
        }
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return {
            "median": float(med),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": 0.0,
            "ci_low": float(med),
            "ci_high": float(med),
            "mean": mean_v,
            "sd": sd_v,
        }
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    boot_meds = np.median(arr[idx], axis=1)
    ci_low, ci_high = np.percentile(
        boot_meds, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )
    return {
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "mean": mean_v,
        "sd": sd_v,
    }


def summarize_runs(df: pd.DataFrame, seed: int = 2026) -> Dict[str, Any]:
    """Summarize a group of runs while strictly retaining all failed/diverged runs."""
    n_total = int(len(df))
    n_conv = int(df["converged"].sum()) if n_total > 0 else 0
    n_div = int(df["diverged"].sum()) if n_total > 0 else 0
    s_a, s_lo, s_hi = wilson_ci(n_conv, n_total)

    # Censored grad_evals: failed runs recorded at budget_T (never silently dropped)
    censored_evals = np.where(
        df["converged"].to_numpy(dtype=bool),
        df["grad_evals_to_target"].to_numpy(dtype=np.float64),
        df["budget_T"].to_numpy(dtype=np.float64),
    )
    eval_stats_all = bootstrap_median_ci(censored_evals, seed=seed)

    conv_df = df[df["converged"]]
    eval_stats_conv = bootstrap_median_ci(
        conv_df["grad_evals_to_target"].to_numpy(dtype=np.float64), seed=seed + 1
    )

    gap_stats = bootstrap_median_ci(
        df["rel_gap_final"].to_numpy(dtype=np.float64), seed=seed + 2
    )
    time_stats = bootstrap_median_ci(
        df["wall_time_sec"].to_numpy(dtype=np.float64), seed=seed + 3
    )

    return {
        "n_runs": n_total,
        "n_converged": n_conv,
        "n_diverged": n_div,
        "S_A": s_a,
        "S_A_ci_low": s_lo,
        "S_A_ci_high": s_hi,
        "grad_evals_all_median": eval_stats_all["median"],
        "grad_evals_all_iqr": eval_stats_all["iqr"],
        "grad_evals_all_ci_low": eval_stats_all["ci_low"],
        "grad_evals_all_ci_high": eval_stats_all["ci_high"],
        "grad_evals_conv_median": eval_stats_conv["median"],
        "grad_evals_conv_iqr": eval_stats_conv["iqr"],
        "rel_gap_median": gap_stats["median"],
        "rel_gap_iqr": gap_stats["iqr"],
        "wall_time_median": time_stats["median"],
    }


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_tuning_configs(
    tuning_yaml_path: str | Path,
    optimizer_names: List[str],
    mode: str = "equal_budget",
) -> Dict[str, List[OptimizerConfig]]:
    """Build deterministic configuration lists from configs/tuning_grid.yaml.

    mode:
      - 'equal_budget': strictly B = 20 configs per optimizer (Tables 2, 3, 4, 5)
      - 'aligned_lr':   same 20 log-spaced LRs with canonical defaults (Fig. 2, 3)
    """
    spec = load_yaml(tuning_yaml_path)
    out: Dict[str, List[OptimizerConfig]] = {}

    if mode == "aligned_lr":
        cfg = spec["aligned_lr_sweep"]
        lrs = np.geomspace(
            float(cfg["lr_min"]), float(cfg["lr_max"]), int(cfg["num_lrs"])
        )
        defaults = cfg["defaults"]
        for opt_name in optimizer_names:
            d = defaults.get(opt_name, {})
            out[opt_name] = [
                OptimizerConfig(
                    name=opt_name,
                    lr=float(lr),
                    beta=float(d.get("beta", 0.0)),
                    beta1=float(d.get("beta1", 0.9)),
                    beta2=float(d.get("beta2", 0.999)),
                    eps=float(d.get("eps", 1e-8)),
                    weight_decay=float(d.get("weight_decay", 0.0)),
                    config_id=idx,
                )
                for idx, lr in enumerate(lrs)
            ]
        return out

    if mode == "equal_budget":
        cfg = spec["equal_budget_tuning"]
        budget = int(cfg["budget_per_optimizer"])
        lr_min = float(cfg["lr_min_synthetic"])
        lr_max = float(cfg["lr_max_synthetic"])
        for opt_name in optimizer_names:
            ospec = cfg["optimizers"][opt_name]
            n_lr = int(ospec["n_lr"])
            sec_list = ospec["secondary_grid"]
            lrs = np.geomspace(lr_min, lr_max, n_lr)
            configs: List[OptimizerConfig] = []
            cid = 0
            for sec in sec_list:
                for lr in lrs:
                    configs.append(
                        OptimizerConfig(
                            name=opt_name,
                            lr=float(lr),
                            beta=float(sec.get("beta", 0.0)),
                            beta1=float(sec.get("beta1", 0.9)),
                            beta2=float(sec.get("beta2", 0.999)),
                            eps=float(sec.get("eps", 1e-8)),
                            weight_decay=float(sec.get("weight_decay", 0.0)),
                            config_id=cid,
                        )
                    )
                    cid += 1
            if len(configs) != budget:
                raise ValueError(
                    f"Optimizer {opt_name} produced {len(configs)} configs, expected {budget}"
                )
            out[opt_name] = configs
        return out

    raise ValueError(f"Unknown tuning mode: {mode!r}")
