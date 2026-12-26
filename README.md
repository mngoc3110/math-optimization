# Geometry and Noise-Aware Analysis of First-Order Optimization Methods for Machine Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Precision: float64](https://img.shields.io/badge/precision-float64-0D7377.svg)](#reproducibility-and-verification)
[![Tests: 7/7 Passing](https://img.shields.io/badge/unit%20tests-7%2F7%20passing-brightgreen.svg)](#reproducibility-and-verification)

Official code, configuration files, raw experimental logs (including 100% of failed and diverged runs), statistical aggregation scripts, and publication figures for our CITA (Springer LNCS/CCIS) research paper:

> **Geometry and Noise-Aware Analysis of First-Order Optimization Methods for Machine Learning**  
> Nguyễn Lê Minh Ngọc, Phạm Võ Phương Nam, Nguyễn Ngọc Diệu Hương — Ho Chi Minh City University of Education (HCMUE)

---

## Research Questions

- **RQ1 (Geometry):** How do condition number $\kappa$, dimensionality $d$, and non-convex terrain structure affect convergence speed and stability?
- **RQ2 (Rotation & Noise):** How do coordinate rotations ($R_\theta$, Haar-uniform orthogonal $Q$) and dimension-normalized isotropic Gaussian noise ($\rho$) alter optimizer stability and rankings?
- **RQ3 (Selection Rule):** Can we construct equal-budget stability maps ($S_A$) and an interpretable geometry- and noise-aware optimizer selection rule validated on independent held-out synthetic and real ML tasks against default Adam, tuned Adam, and full grid search?

---

## Repository Structure

```text
math-optimization/
├── configs/
│   ├── tuning_grid.yaml              # Equal-budget B=20 grids & aligned 20-LR sweep
│   └── experiment_specs.yaml         # Master seeds, budgets T, tolerances tau, domains
├── src/
│   ├── functions.py                  # Rotated 2D & high-d Haar quadratics + 4 non-convex benchmarks
│   ├── noise.py                      # Dimension-normalized 1/sqrt(d) Gaussian noise model
│   ├── optimizers.py                 # 7 float64 optimizers: GD, Polyak, NAG, AdaGrad, RMSProp, Adam, AdamW
│   ├── runner.py                     # Exact scalar runner (grad_evals, wall-time, failure retention)
│   ├── batch_quadratic.py            # Vectorized BLAS float64 runner (verified <= 1e-12 vs runner.py)
│   ├── batch_nonconvex.py            # Vectorized float64 non-convex runner + exact Hessian diagnostics
│   └── stats.py                      # Stability S_A + 95% Wilson CI, Median/IQR + 95% Bootstrap CI
├── tests/
│   └── test_core.py                  # 7 mandatory unit tests (PyTorch float64 parity, equivariance, boundary)
├── experiments/
│   ├── run_block1_rotation.py        # Block 1: 2D rotation (theta x kappa) -> Fig. 1 & Fig. 4
│   ├── run_block2_highd_noise.py     # Block 2: High-d (d->100), Haar Q, noise rho -> Table 3, Fig. 2–3
│   ├── run_block3_nonconvex.py       # Block 3: 4 non-convex benchmarks (30 inits) -> Tables 1, 2, 4, Fig. 4b
│   └── block4_ml/                    # Block 4: Real Machine Learning Benchmarks (-> Table 5)
│       ├── ml_common.py              #   Shared PyTorch B=20 trainer, local rho_hat probe, Val selection
│       ├── exp4a_logreg_rot.py       #   4a) UCI Breast Cancer & Digits L2 LogReg + Haar rotation X->XQ
│       ├── exp4b_mlp_mnist.py        #   4b) 2-Layer MLP on MNIST & Fashion-MNIST (7 opt, 5 seeds)
│       ├── exp4c_cnn_cifar10.py      #   4c) Small CNN on CIFAR-10 (7 opt, 5 seeds, CosineLR)
│       ├── exp4d_motif_case.py       #   4d) EngageCLIP-Concept Stage-2 MoTIFTemporalHead (CE+EMD+L1)
│       └── Run_Block4_GPU_Kaggle_Colab.ipynb  # Ready-to-run Kaggle / Google Colab GPU notebook
├── analysis/
│   ├── selection_rule.py             # RQ3: Local-probe selection rule + 12 unseen held-out tasks
│   └── make_table5.py                # Consolidates Block 4a–4d CSVs into Paper Table 5
├── results/
│   ├── raw_logs/*.csv.gz             # Complete lossless raw logs (~283k runs, incl. all failures)
│   ├── tables/                       # Curated Tables 1–4 + RQ3 held-out validation CSVs
│   └── figures/                      # 300 DPI PNG + vector PDF figures (Fig. 1, 2, 3, 4, 4b)
├── paper/
│   ├── related_work_draft.tex        # Springer LNCS Related Work draft
│   └── references.bib                # 39 verified primary-source BibTeX entries (splncs04)
└── docs/                             # Literature survey, mathematical handbook PDF, roadmap
```

---

## Quickstart & Reproducibility

### 1. Environment Setup (Local CPU or Kaggle / Google Colab)
```bash
git clone https://github.com/mngoc3110/math-optimization.git
cd math-optimization
pip install -r requirements.txt
```

### 2. Run Mandatory Unit Tests (Stage 0)
Verifies analytical gradients/Hessians, `float64` parity ($\le 10^{-14}$) against `torch.optim` for all 7 optimizers, exact rotational equivariance for GD/Polyak/NAG, exact GD boundary oscillation at $\eta = 2/\lambda_{\max}$, $1/\sqrt{d}$ noise scaling, and vectorized batch parity:
```bash
python3 -m unittest discover -s tests -v
```

### 3. Reproduce Experiments & Figures
```bash
# Block 1: 2D Rotation Equivariance (14,640 runs) -> Fig. 1
python3 experiments/run_block1_rotation.py

# Block 2: High-d Quadratics + Haar Rotation + Noise (212,000 runs) -> Table 3, Fig. 2, Fig. 3
python3 experiments/run_block2_highd_noise.py

# Block 3: 4 Non-Convex Benchmarks x 30 Shared Inits (28,800 runs) -> Tables 1, 2, 4 & Fig. 4/4b
python3 experiments/run_block3_nonconvex.py

# RQ3: Independent Held-Out Validation on 12 Unseen Synthetic Tasks (29,040 runs)
python3 analysis/selection_rule.py

# Block 4a: L2 Logistic Regression under Orthogonal Feature Rotation (2 UCI datasets, 2,800 runs, CPU)
python3 experiments/block4_ml/exp4a_logreg_rot.py

# Block 4b–4d (Run on Kaggle / Google Colab T4/P100 GPU — or open Run_Block4_GPU_Kaggle_Colab.ipynb):
python3 experiments/block4_ml/exp4b_mlp_mnist.py --dataset both
python3 experiments/block4_ml/exp4c_cnn_cifar10.py
python3 experiments/block4_ml/exp4d_motif_case.py --cache_path /path/to/stage2_concepts.npz  # or omit for UCI temporal proxy
python3 analysis/make_table5.py
```

*(Append `--reanalyze` to Block 1–3 and 4a scripts to regenerate tables and figures directly from archived `results/raw_logs/*.csv.gz` in seconds. Append `--smoke` to Block 4b–4d for a fast sanity run.)*

---

## Summary of Completed Results (Blocks 1–4a & RQ3)

| Experiment Block | Total Logged Runs | Key Headline Finding |
| :--- | :---: | :--- |
| **Block 1 (2D Rotation)** | 14,640 | GD/Polyak/NAG exhibit exact rotational equivariance ($\Delta S_A = 0.000$); AdaGrad/RMSProp collapse to $S_A = 0.00$ at $\kappa=1000, \theta \in [30^\circ, 60^\circ]$; Polyak beats Adam $3\times$ in speed at $45^\circ$ while Adam keeps widest $S_A$. |
| **Block 2 (High-$d$ & Noise)** | 212,000 | Under Gaussian noise ($\rho \ge 0.05$, $d=50$, Haar $Q$), Adam drops to **last place** in $S_A$ (`0.305` → `0.090`), while **AdaGrad** (`0.470` → `0.165`) and **GD** (`0.280` at $\rho=0.10$) dominate via automatic $1/\sqrt{t}$ damping and lower variance. |
| **Block 3 (4 Non-Convex)** | 28,800 | Separates stationary attainment from global attainment: GD/Polyak/NAG reach `100%` stationary points on Rastrigin with `0%` global optima; AdaGrad cuts Ackley/Rastrigin gap by `2.3x–80x`; Adam leads on Rosenbrock & 2D Styblinski–Tang. |
| **RQ3 (12 Unseen Tasks)** | 29,040 | Local-probe selection rule matches Full 6-Optimizer Grid (`120` configs) on **11/12 unseen tasks** at **$6\times$ lower tuning cost** (`20` configs): Mean $S_A = 0.786$ vs. Tuned Adam `0.685` (+10.1%), **$1.94\times$ faster** geomean, **$2.74\times$ lower** non-convex gap. |
| **Block 4a (UCI Rotated LogReg)** | 2,800 | Exact real-data $L_2$ rotation equivariance for GD/Polyak/NAG ($\max|\Delta\mathcal{L}| \le 8.88\times 10^{-16}$), while Adam (`32 -> 71` evals, $2.2\times$ slower) and RMSProp (`20 -> 53` evals, $2.65\times$ slower) degrade sharply on rotated Optical Digits ($p=64$). |
| **Block 4b–4d (Deep ML — GPU Ready)** | *Run via Notebook* | Scripts & Kaggle/Colab notebook (`Run_Block4_GPU_Kaggle_Colab.ipynb`) smoke-tested & ready for MNIST/Fashion-MNIST MLP, CIFAR-10 CNN, and `EngageCLIP-Concept` Stage-2 `MoTIFTemporalHead`. |
