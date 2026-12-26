# Literature Branch B: Fair Optimizer Benchmarking, Stability Metrics, Selection Rules & Non-Convex Testbeds

**Branch Owner:** `benchmark-select`  
**Target Paper:** *Geometry and Noise-Aware Analysis of First-Order Optimization Methods for Machine Learning* (CITA — Springer LNCS/CCIS, `llncs`, $\le 12$ pages)  
**Verification Standard:** Every bibliographic entry, author list, venue, volume/pages, DOI, and arXiv identifier below has been verified directly against primary publisher metadata (PMLR, OpenAlex, Crossref, arXiv API) and/or inspected primary PDFs.

---

## 1. Fair Optimizer Benchmarking & Hyperparameter Tuning Sensitivity (Mandatory Core)

### 1.1 Choi et al. (2019) — *On Empirical Comparisons of Optimizers for Deep Learning*

```bibtex
@misc{choi2019empirical,
  author        = {Choi, Dami and Shallue, Christopher J. and Nado, Zachary and Lee, Jaehoon and Maddison, Chris J. and Dahl, George E.},
  title         = {On Empirical Comparisons of Optimizers for Deep Learning},
  year          = {2019},
  eprint        = {1910.05446},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  note          = {arXiv:1910.05446v3 (revised June 2020)},
  url           = {https://arxiv.org/abs/1910.05446}
}
```

* **Summary (Primary-Source Verified from `B_Choi2019_EmpiricalComparisons.pdf`):**
  * Formalizes an **inclusion hierarchy** ($M \subseteq N$) among popular first-order optimizers: $\text{SGD} \subseteq \text{Momentum} \subseteq \text{RMSProp}$, $\text{SGD} \subseteq \text{Momentum} \subseteq \text{Adam}$, and $\text{SGD} \subseteq \text{Nesterov} \subseteq \text{NAdam}$ (e.g., Adam approximates Momentum when its denominator damping term $\epsilon$ is allowed to grow large and $\beta_1, \beta_2$ are tuned).
  * Demonstrates across seven vision and language workloads (Fashion-MNIST Simple CNN, CIFAR-10 ResNet-32/VGG-16, CIFAR-100 CNN, ImageNet ResNet-50, War & Peace LSTM, LM1B Transformer) that **hyperparameter search-space design is often the single dominant factor** behind published optimizer rankings—reversing earlier claims (e.g., Wilson et al. 2017; DeepOBS default-HP protocols) that adaptive methods systematically underperform SGD/Momentum.
  * Shows that fixing "nuisance" hyperparameters (especially Adam's $\epsilon$ or $\beta_1, \beta_2$) defines a **strictly narrower effective optimizer** ($\text{Adam}_{\eta}$ vs. $\text{Adam}_{\eta,\beta_1,\beta_2,\epsilon}$), which can break theoretical inclusion relationships.
  * Enforces selecting hyperparameters solely on **validation** performance while reporting final generalization on **test** sets (explicitly criticizing prior works that tuned on training loss), and recommends log-scale sampling of $\eta_0$, $1-\gamma$, $1-\beta_1$, and $1-\beta_2$.
* **Protocol/Method Takeaway for Our RQ2 & RQ3:**
  * Explicitly declare in Table 2 which hyperparameters are tuned vs. fixed (e.g., documenting $\epsilon = 10^{-8}$ fixed vs. tunable, and log-scale sampling for $\eta$ and $1-\beta$) so readers know the exact effective optimizer family being compared.
  * Never claim unconditional dominance of one optimizer family over another outside the declared tuning budget and search space; always select hyperparameters on dev/validation and report final metrics on held-out test sets.
* **Exact Gap Compared to Our Work:**
  * Choi et al. study **high-budget asymptotic rankings** (tens to hundreds of trials with expert-refined per-workload search spaces) on standard neural workloads, without systematically isolating condition number $\kappa$, controlled isotropic gradient noise $\rho$, or coordinate rotation $\theta$, and without producing stability maps $S_A$ or a validated problem-aware selection rule under a tight fixed budget.

---

### 1.2 Sivaprasad et al. (2020) — *Optimizer Benchmarking Needs to Account for Hyperparameter Tuning*

```bibtex
@inproceedings{sivaprasad2020optimizer,
  author    = {Sivaprasad, Prabhu Teja and Mai, Florian and Vogels, Thijs and Jaggi, Martin and Fleuret, Fran{\c{c}}ois},
  title     = {Optimizer Benchmarking Needs to Account for Hyperparameter Tuning},
  booktitle = {Proceedings of the 37th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {119},
  pages     = {9036--9045},
  year      = {2020},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v119/sivaprasad20a.html},
  eprint    = {1910.11758},
  archivePrefix = {arXiv}
}
```

* **Summary (Primary-Source Verified from `B_Sivaprasad2020_OptimizerBenchmarkingTuning.pdf`):**
  * Argues that comparing optimizers only at their peak, hand-tuned performance hides the real computational cost of hyperparameter optimization (HPO); formally defines an optimizer as a pair $M = (U_\Theta, p_\Theta)$ combining its update rule with a **cross-task hyperparameter prior distribution** $p_\Theta$.
  * Introduces the **Expected Validation Performance (EVP) at budget $B$** protocol (Procedure 1): pre-compute a large pool of random-search evaluations from a cross-task prior, repeatedly bootstrap $R$ random-search draws of size $B \in \{1, 4, 16, 64\}$, and report expected best performance as a function of tuning budget $B$.
  * Evaluates SGD, SGD+Momentum, AdaGrad, and Adam (with/without schedules) across 9 DeepOBS tasks (including Quadratic Deep, MNIST/F-MNIST VAEs, CIFAR-10/100, WideResNet, IMDb LSTM, Char-RNN).
  * Shows that while a narrow, sharp hyperparameter optimum (e.g., finely tuned SGD+Momentum) may win at large budgets, **Adam is substantially more practical and tunable under constrained tuning budgets**—reconciling the Wilson et al. (2017) vs. Choi et al. (2019) debate via budget-aware evaluation.
* **Protocol/Method Takeaway for Our RQ2 & RQ3:**
  * Justifies our **equal fixed tuning budget** (20 configurations per optimizer in Table 2) drawn from standardized, task-agnostic hyperparameter spaces rather than hand-crafted per-problem grids.
  * Motivates measuring not just the best single point $\theta^*$, but the **width of the stable hyperparameter region**—which our stability heatmaps $S_A$ (`LR × κ`, `LR × ρ`, `θ × κ`) make geometrically explicit.
* **Exact Gap Compared to Our Work:**
  * Sivaprasad et al. quantify scalar expected quality vs. HPO budget $B$ across 9 black-box deep learning workloads, but do **not** map how tunability and stability collapse as controlled functions of conditioning $\kappa$, dimension $d$, synthetic noise level $\rho$, and coordinate rotation angle $\theta$, nor do they derive a feature-conditioned optimizer selection rule validated across held-out synthetic and real ML regimes.

---

### 1.3 Schmidt, Schneider & Hennig (2021) — *Descending through a Crowded Valley — Benchmarking Deep Learning Optimizers*

```bibtex
@inproceedings{schmidt2021descending,
  author    = {Schmidt, Robin M. and Schneider, Frank and Hennig, Philipp},
  title     = {Descending through a Crowded Valley -- Benchmarking Deep Learning Optimizers},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {139},
  pages     = {9367--9376},
  year      = {2021},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v139/schmidt21a.html},
  eprint    = {2007.01547},
  archivePrefix = {arXiv}
}
```

* **Summary (Primary-Source Verified from `B_Schmidt2021_CrowdedValley.pdf`):**
  * Surveys over 100 proposed deep learning optimizers and conducts a standardized third-party benchmark of **15 popular first-order optimizers** (including SGD, Momentum, NAG, AdaGrad, RMSProp, Adam, NAdam, RAdam, AMSGrad, AdaBelief, Lookahead) across **8 DeepOBS problems** (including a noisy quadratic, VAEs, CNNs on F-MNIST/CIFAR-10/CIFAR-100, SVHN WideResNet, and War & Peace Char-RNN), totaling **>50,000 individual training runs**.
  * Evaluates **four explicit tuning budgets**—one-shot default (1 run), small (25 random-search runs), medium (50 runs), and large (75 runs, with the final 25 refined around the top 20% of medium)—combined with four learning-rate schedules, repeating the best configuration across **10 random seeds** to measure stability (mean and standard deviation) and tracking failing seeds (<0.5% of runs).
  * Core empirical findings: (i) optimizer performance varies strongly by task with no single universal winner; (ii) trying multiple optimizers with default hyperparameters performs roughly as well as tuning a single fixed optimizer; and (iii) **Adam remains a remarkably strong, competitive baseline** that newer adaptive variants rarely outperform consistently.
  * Releases open-source raw logs and tuned baselines (`Crowded-Valley---Results`) to eliminate weak-baseline bias in future optimizer papers.
* **Protocol/Method Takeaway for Our RQ2 & RQ3:**
  * Directly validates our protocol of (a) comparing a focused core set of canonical first-order families (GD/SGD, Polyak, NAG, AdaGrad, RMSProp, Adam, AdamW) under a standardized small-budget random/grid search (20 configs, comparable to Schmidt's 25-run small budget), (b) re-evaluating selected configs across multiple seeds (5–30 seeds/initializations) to quantify stability rather than lucky single seeds, and (c) releasing complete raw logs including failed runs.
* **Exact Gap Compared to Our Work:**
  * Schmidt et al. demonstrate empirically *that* optimizer rankings are strongly problem-dependent ("no single winner"), but their 8 DeepOBS tasks confound curvature, noise, non-convexity, and coordinate alignment simultaneously—so they cannot explain *which geometric or noise regime* favors each optimizer family, nor do they construct stability maps $S_A$ or test rotational equivariance ($R_\theta, Q$) and a quantitative selection rule.

---

### 1.4 Dahl et al. (2023) — *Benchmarking Neural Network Training Algorithms* (AlgoPerf)

```bibtex
@misc{dahl2023benchmarking,
  author        = {Dahl, George E. and Schneider, Frank and Nado, Zachary and Agarwal, Naman and Sastry, Chandramouli Shama and Hennig, Philipp and Medapati, Sourabh and Eschenhagen, Runa and Kasimbeg, Priya and Suo, Daniel and Bae, Juhan and Gilmer, Justin and Peirson, Abel L. and Khan, Bilal and Anil, Rohan and Rabbat, Mike and Krishnan, Shankar and Snider, Daniel and Amid, Ehsan and Chen, Kongtao and Maddison, Chris J. and Vasudev, Rakshith and Badura, Michal and Garg, Ankush and Mattson, Peter},
  title         = {Benchmarking Neural Network Training Algorithms},
  year          = {2023},
  eprint        = {2306.07179},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  note          = {MLCommons AlgoPerf: Training Algorithms Benchmark (arXiv:2306.07179v2, updated June 2025)},
  url           = {https://arxiv.org/abs/2306.07179}
}
```

* **Summary (Primary-Source Verified from `B_Dahl2023_AlgoPerf.pdf`):**
  * Identifies three structural flaws in empirical optimizer benchmarking: (1) ambiguous speed definitions (fixed steps vs. time-to-target), (2) extreme sensitivity to workload details, and (3) unfair hyperparameter tuning; introduces the standardized **MLCommons AlgoPerf** time-to-result benchmark on fixed hardware.
  * Defines two strict tuning rulesets: **External Tuning** (**20 quasirandom tuning trials** from a workload-agnostic search space per study, repeated across **5 independent studies**, selecting the fastest hyperparameter configuration to reach the **validation target** and scoring the **median** time to reach the **test target**), and **Self-Tuning** (single hyperparameter-free run on the clock with $3\times$ runtime budget).
  * Introduces **8 fixed workloads** paired with **8 held-out randomized workload variants** (drawn from 24 variants modifying activations, normalizations, depths/widths, or parameter scaling) to penalize brittle, over-tuned methods.
  * Handles failures rigorously without discarding runs: any algorithm failing to reach the target within budget—or failing on the corresponding held-out workload—receives $t_{s,w} = \infty$, and scores are aggregated via integrated **Dolan–Moré performance profiles** $B_{\bar{s}} = \frac{1}{r_{\max}-1}\int_1^{r_{\max}} \rho_{\bar{s}}(\tau)\,d\tau \in [0,1]$.
  * *(Verified follow-up context: Kasimbeg et al., ICLR 2025, `arXiv:2502.15015`, "Accelerating Neural Network Training: An Analysis of the AlgoPerf Competition", reports that **Distributed Shampoo**—a non-diagonal Kronecker preconditioner—won the External Tuning track and **Schedule-Free AdamW** won Self-Tuning, reinforcing the practical cost of purely diagonal preconditioning on coupled/rotated geometries.)*
* **Protocol/Method Takeaway for Our RQ2 & RQ3:**
  * Provides direct, gold-standard justification for **every core pillar** of our Evaluation Framework (Section III): (1) **20 tuning configs per optimizer** (matching AlgoPerf's exact 20-trial External Tuning budget), (2) **5 seeds + median aggregation**, (3) strict **validation selection vs. held-out test scoring**, (4) **explicit failure retention** ($t = \infty$ / `converged=False`) in success-rate and median metrics, and (5) **held-out workload validation** to verify that our optimizer selection rule generalizes beyond the dev set.
* **Exact Gap Compared to Our Work:**
  * AlgoPerf targets large-scale wall-clock training speedups across 8 heavyweight ML workloads (Criteo 1TB, ImageNet, WMT, LibriSpeech, etc.), treating each workload as a complex black box. It does **not** perform controlled, factorized diagnostics over $(\kappa, d, \rho, \theta)$ or multi-initialization non-convex landscapes, nor does it output interpretable **stability maps $S_A$** or a transparent, feature-driven selection rule linking mathematical problem structure to optimizer stability.

---

### 1.5 Supporting Benchmark Suite Context: Schneider, Balles & Hennig (2019) — *DeepOBS*

```bibtex
@inproceedings{schneider2019deepobs,
  author    = {Schneider, Frank and Balles, Lukas and Hennig, Philipp},
  title     = {{DeepOBS}: A Deep Learning Optimizer Benchmark Suite},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2019},
  eprint    = {1903.05499},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/1903.05499}
}
```

* **Summary:** Introduces the first standardized open-source benchmark suite specifically designed for deep learning optimizers, bundling fixed architectures, datasets, loss/accuracy logging, and a noisy quadratic testbed alongside realistic vision/NLP tasks; directly underpins both Sivaprasad et al. (2020) and Schmidt et al. (2021).
* **Takeaway & Gap:** Motivates standardized reproducible pipelines and fixed initializations/splits, while its original baseline evaluation tuned only the learning rate with fixed defaults and lacked controlled rotation, noise-sweep ($\rho$), or stability-map ($S_A$) analyses.

---

### Synthesis: Concrete Evaluation Protocol Guidelines Extracted for Section III

| Protocol Dimension | Literature Grounding | Concrete Implementation in Our CITA Paper |
| :--- | :--- | :--- |
| **Equal Tuning Budget** | Sivaprasad et al. (2020); Schmidt et al. (2021, small=25); Dahl et al. (2023, External Tuning=20) | Strictly **20 configurations per optimizer** sampled from declared, standardized search spaces (`Table 2`). |
| **Declared Search Space & Inclusion Awareness** | Choi et al. (2019); Schmidt et al. (2021) | Explicitly state tuned vs. fixed HPs (e.g., $\epsilon=10^{-8}$, log-spaced $\eta$), framing conclusions as conditional on the finite budget and search space. |
| **Dev/Val vs. Held-Out Test Split** | Choi et al. (2019); Dahl et al. (2023, fixed vs. held-out variants) | Tune HPs and construct the **Selection Rule** strictly on dev/val regimes; verify on held-out $(\kappa, d, \rho, \theta)$ combinations and independent ML test sets (`Table 5`, `EngageCLIP-Concept`). |
| **Cost Accounting (`grad_evals` + Wall-Time)** | Moré & Wild (2009); Hansen et al. (2021); Dahl et al. (2023) | Track exact oracle cost **`grad_evals`** (1 per step for GD/Polyak/NAG/AdaGrad/RMSProp/Adam/AdamW) alongside wall-clock runtime to ensure hardware-independent comparability. |
| **Failure Retention & Non-Parametric Stats** | Dolan & Moré (2002); Schmidt et al. (2021); Dahl et al. (2023) | Retain **100% of failed/diverged/budget-capped runs** (`converged=False`, `diverged=True/False`); report **$S_A$** (with 95% Wilson CI) and **Median / IQR** (with 95% bootstrap CI) alongside Mean $\pm$ SD, plus optional Pareto ($S_A$ vs. `grad_evals`) and performance profiles. |

---

## 2. Stability Metrics, Problem-Aware Optimizer Selection & Non-Convex Testbeds

### 2A. Performance/Data Profiles, Continuous Benchmarking & Algorithm Selection (3 Core Verified Papers)

#### 2A.1 Dolan & Moré (2002) — *Benchmarking Optimization Software with Performance Profiles*

```bibtex
@article{dolan2002benchmarking,
  author  = {Dolan, Elizabeth D. and Mor{\'e}, Jorge J.},
  title   = {Benchmarking optimization software with performance profiles},
  journal = {Mathematical Programming},
  volume  = {91},
  number  = {2},
  pages   = {201--213},
  year    = {2002},
  doi     = {10.1007/s101070100263}
}
```

* **Summary:**
  * Introduces **performance profiles** $\rho_s(\tau) = \frac{1}{|P|}|\{p \in P : r_{p,s} \le \tau\}|$, plotting the cumulative fraction of test problems solved by solver $s$ within a factor $\tau \ge 1$ of the best solver's cost.
  * Explicitly solves the statistical distortion caused by failed runs or extreme outliers in mean/sum cost tables by encoding failures as $r_{p,s} = \infty$ (so $\lim_{\tau\to\infty}\rho_s(\tau)$ directly equals the solver's **overall success rate / reliability**).
  * Separates **efficiency** ($\rho_s(1)$: fraction of problems where solver $s$ is fastest) from **robustness/stability** ($\rho_s(\tau)$ at large $\tau$: probability of solving any problem within budget).
  * Remains the canonical evaluation standard in numerical optimization and was directly adopted by MLCommons AlgoPerf (Dahl et al. 2023) for deep learning optimizer scoring.
* **Protocol/Method Takeaway for Our RQ2 & RQ3:**
  * Formally grounds our **Success Rate $S_A$** (which corresponds to the absolute target-reaching reliability $\lim_{\tau\to\infty}\rho_s(\tau)$ on each $(\eta, \kappa, \rho, \theta)$ cell) and justifies keeping failed runs in raw logs instead of computing conditional means over converged runs only.
  * Supports adding a **Pareto efficiency-vs.-stability panel** ($S_A$ vs. `grad_evals`, planned in `Fig. 4`) and complements **Moré & Wild (2009)** (*SIAM J. Optim.*, 20(1):172–191, DOI `10.1137/080724083`), who extended this idea to **data profiles** measuring fraction of problems solved as a function of evaluation budget.
* **Exact Gap Compared to Our Work:**
  * Dolan & Moré aggregate performance across heterogeneous problem suites into a 1D curve without decomposing reliability across explicit geometric/noise coordinates $(\eta, \kappa, \rho, \theta)$ or studying first-order ML optimizers under coordinate rotations and mini-batch transfer.

---

#### 2A.2 Hansen et al. (2021) — *COCO: A Platform for Comparing Continuous Optimizers in a Black-Box Setting*

```bibtex
@article{hansen2021coco,
  author  = {Hansen, Nikolaus and Auger, Anne and Ros, Raymond and Mersmann, Olaf and Tu{\v{s}}ar, Tea and Brockhoff, Dimo},
  title   = {{COCO}: A platform for comparing continuous optimizers in a black-box setting},
  journal = {Optimization Methods and Software},
  volume  = {36},
  number  = {1},
  pages   = {114--144},
  year    = {2021},
  doi     = {10.1080/10556788.2020.1808977},
  eprint  = {1603.08785},
  archivePrefix = {arXiv}
}
```

* **Summary:**
  * Presents **COCO** (Comparing Continuous Optimizers), the standard platform behind the BBOB benchmark suites, designed for rigorous quantitative comparison of continuous optimization algorithms across dimensions $d$.
  * Systematically structures synthetic testbeds along controlled mathematical axes: **separability vs. non-separability via random orthogonal rotations ($Q\Lambda Q^T$)**, **ill-conditioning ($\kappa$ up to $10^6$)**, **multimodality**, and **noise**.
  * Evaluates algorithms via target-reaching **runtime in function/oracle evaluations** (measuring empirical cumulative distribution functions, ECDFs, of solved problem-target pairs across fixed evaluation budgets, and Expected Running Time handling unsuccessful runs cleanly).
  * Emphasizes exact invariance tests (translation, rotation, scaling) and standardized multi-instance evaluation to prevent algorithms from exploiting axis-aligned benchmark artifacts.
* **Protocol/Method Takeaway for Our RQ1, RQ2 & RQ3:**
  * Directly validates our **Khối 1–3 experimental design**: applying Haar-uniform orthogonal rotations $Q \in O(d)$ via QR decomposition to log-spaced spectra $\Lambda$ to expose axis-aligned artifacts of diagonal preconditioners, evaluating via relative objective gap $\Delta_{\text{rel}} \le \tau$ within fixed oracle budget $T$ (`grad_evals`), and measuring empirical success fraction $S_A$.
* **Exact Gap Compared to Our Work:**
  * COCO targets **derivative-free / black-box** evolutionary and direct-search optimizers rather than gradient-based first-order ML optimizers (GD, Polyak, NAG, AdaGrad, RMSProp, Adam, AdamW), does not construct 2D hyperparameter stability heatmaps (`LR × κ`, `LR × ρ`, `θ × κ`), and does not validate transfer of a selection rule onto real deep learning workloads (Logistic Regression, MLP, CNN, `EngageCLIP-Concept`).

---

#### 2A.3 Kerschke, Hoos, Neumann & Trautmann (2019) — *Automated Algorithm Selection: Survey and Perspectives*

```bibtex
@article{kerschke2019automated,
  author  = {Kerschke, Pascal and Hoos, Holger H. and Neumann, Frank and Trautmann, Heike},
  title   = {Automated Algorithm Selection: Survey and Perspectives},
  journal = {Evolutionary Computation},
  volume  = {27},
  number  = {1},
  pages   = {3--45},
  year    = {2019},
  doi     = {10.1162/evco_a_00242}
}
```

* **Summary:**
  * Comprehensive survey of **per-instance Algorithm Selection (AS)** rooted in Rice's (1976) framework, mapping measurable problem-space features $\mathcal{F}(x)$ (such as conditioning, convexity, multimodality, separability, and noise) to the best-performing solver from a portfolio $\mathcal{A}$.
  * Reviews continuous optimization landscape characterization—notably **Exploratory Landscape Analysis (ELA)** introduced by Mersmann et al. (2011, GECCO, DOI `10.1145/2001576.2001690`)—which extracts numerical landscape features to predict optimizer performance and guide selection.
  * Establishes strict empirical validation standards for selection rules: selectors must be trained/designed on a **training/development instance set** and evaluated on **held-out test instances**, comparing against the **Single Best Solver (SBS)** baseline (in ML optimization, analogous to default/tuned Adam) and the **Virtual Best Solver (VBS / oracle)**.
  * Highlights key open challenges: interpretability of selection rules, sensitivity to feature-estimation overhead, and cross-domain transfer from synthetic benchmarks to real-world problems.
* **Protocol/Method Takeaway for Our RQ3:**
  * Directly frames our **RQ3 empirical hypothesis and validation benchmark**: in Table 5 and Khối 3 held-out testing, we should evaluate our **Geometry & Noise-Aware Selection Rule** strictly against the **Single Best Solver (default Adam / tuned Adam baseline)** and report how closely it approaches the **per-task tuned oracle** on held-out synthetic regimes and real ML tasks.
  * Reinforces our advisor's constraint: treat the selection rule as an **interpretable, low-overhead empirical hypothesis** built on dev regimes and accepted only if held-out validation outperforms or matches strong single-optimizer baselines at lower tuning cost.
* **Exact Gap Compared to Our Work:**
  * The AS/ELA literature focuses primarily on combinatorial solvers (SAT/TSP) and black-box evolutionary algorithms using black-box meta-learners over dozens of sampling features, rather than deriving **transparent, geometry- and noise-aware first-order optimizer selection rules** directly from stability maps $S_A(\eta, \kappa, \rho, \theta)$ and testing transfer to stochastic gradient-based ML training.

---

### 2B. Authoritative Citations for Table 1 Non-Convex Benchmark Functions

> **Primary-Source Audit Warning (from `B_JamilYang2013_BenchmarkFunctions.pdf`):**  
> Direct inspection of Jamil & Yang (2013) reveals two subtle traps if cited blindly: (1) their 175-function catalog includes **Ackley** (#1), **Rosenbrock** (#105), and **Styblinski–Tang** (#144), **but omits Rastrigin**; and (2) Ackley #1 prints `-0.02` instead of the canonical `-0.2` exponent constant (and mislabels Styblinski–Tang #144 as non-separable/non-scalable). Therefore, our Table 1 MUST cite the **primary origin papers below** for each function, citing Jamil & Yang (2013) as the overarching taxonomy survey of non-convex benchmark properties.

#### 2B.1 Rosenbrock (1960) — *Rosenbrock ("Banana") Valley Function*

```bibtex
@article{rosenbrock1960automatic,
  author  = {Rosenbrock, H. H.},
  title   = {An Automatic Method for Finding the Greatest or Least Value of a Function},
  journal = {The Computer Journal},
  volume  = {3},
  number  = {3},
  pages   = {175--184},
  year    = {1960},
  doi     = {10.1093/comjnl/3.3.175}
}
```

* **Summary:**
  * Introduces the classic curved narrow parabolic valley test function $f(x_1, x_2) = 100(x_2 - x_1^2)^2 + (1 - x_1)^2$ (generalized to $\mathbb{R}^d$ as $\sum_{i=1}^{d-1}[100(x_{i+1}-x_i^2)^2 + (1-x_i)^2]$ with global minimum $\mathbf{x}^* = (1,\dots,1)^T, f^*=0$).
  * Characterized by **strong nonlinear variable coupling (non-separability)** and a narrow curved canyon whose principal curvature directions rotate continuously along the valley floor.
  * Unimodal for $d \le 3$, and non-convex multimodal for $d \ge 4$ (with an additional local minimum near $(-1, 1, \dots, 1)$), posing a severe test for both step-size adaptation and diagonal preconditioners.
* **Takeaway for RQ1/RQ2 & Gap:** Directly tests how curved, non-axis-aligned ill-conditioning degrades vanilla GD and diagonal adaptive methods compared to momentum/tuned adaptive methods; classic 1960 work evaluated direct-search methods, not modern ML first-order optimizers under equal tuning budgets and noise.

#### 2B.2 Rastrigin (1974) & Mühlenbein, Schomisch & Born (1991) — *Rastrigin Multimodal Function*

```bibtex
@book{rastrigin1974systems,
  author    = {Rastrigin, L. A.},
  title     = {Systems of Extremal Control},
  publisher = {Nauka},
  address   = {Moscow},
  year      = {1974},
  note      = {In Russian (Sistemy ekstremalnogo upravleniya); original 2D formulation}
}

@article{muhlenbein1991parallel,
  author  = {M{\"u}hlenbein, Heinz and Schomisch, M. and Born, J.},
  title   = {The parallel genetic algorithm as function optimizer},
  journal = {Parallel Computing},
  volume  = {17},
  number  = {6--7},
  pages   = {619--632},
  year    = {1991},
  doi     = {10.1016/S0167-8191(05)80052-3}
}
```

* **Summary:**
  * Rastrigin (1974) originally proposed the 2D sinusoidal-parabolic test landscape for extremal control; **Mühlenbein, Schomisch & Born (1991)** popularized its standard scalable $d$-dimensional generalization $f(\mathbf{x}) = 10d + \sum_{i=1}^d [x_i^2 - 10\cos(2\pi x_i)]$ on $[-5.12, 5.12]^d$ with global minimum $\mathbf{x}^*=\mathbf{0}, f^*=0$.
  * Separable across coordinates, yet densely packed with a regular grid of $O(10^d)$ local minima superimposed on a global convex parabolic envelope—testing whether momentum or adaptive step sizes escape high-frequency local traps vs. getting trapped near initialization.
* **Takeaway for RQ1/RQ3 & Gap:** Essential for Table 4 to separate **stationary-point convergence** ($\|\nabla f\|_2 < \varepsilon$) from **global-minimum attainment** across 25–30 shared random initializations; original papers studied extremal control and parallel genetic algorithms, not first-order ML optimizers with $S_A$ stability metrics.

#### 2B.3 Ackley (1987) — *Ackley Function*

```bibtex
@book{ackley1987connectionist,
  author    = {Ackley, David H.},
  title     = {A Connectionist Machine for Genetic Hillclimbing},
  series    = {The Kluwer International Series in Engineering and Computer Science},
  volume    = {28},
  publisher = {Kluwer Academic Publishers},
  address   = {Boston, MA},
  year      = {1987},
  isbn      = {978-0-89838-236-5},
  doi       = {10.1007/978-1-4613-1997-9}
}
```

* **Summary:**
  * Introduces Ackley's multimodal landscape in his 1987 monograph (later cast in its canonical $d$-dimensional continuous form $f(\mathbf{x}) = -20\exp(-0.2\sqrt{\frac{1}{d}\sum x_i^2}) - \exp(\frac{1}{d}\sum \cos(2\pi x_i)) + 20 + e$ by Bäck 1996, with $\mathbf{x}^*=\mathbf{0}, f^*=0$).
  * Combines a **nearly flat outer plateau** (vanishing/small gradients far from the origin), **widespread local cosine ripples**, and a **steep central funnel** around $\mathbf{x}^*=\mathbf{0}$ (non-separable due to the $\ell_2$-norm radical term).
  * Stress-tests gradient-magnitude rescaling: standard GD stalls on the outer plateau or overshoots inside the steep central funnel, whereas adaptive methods (RMSProp/Adam) rescale small outer gradients—providing an informative contrast with Rosenbrock and Rastrigin.
* **Takeaway for RQ1/RQ3 & Gap:** Captures flat-plateau + steep-funnel non-convex geometry common in deep learning loss surfaces; original work studied connectionist hillclimbing rather than fair-budget benchmarking of modern first-order ML optimizers.

#### 2B.4 Jamil & Yang (2013) — *A Literature Survey of Benchmark Functions for Global Optimization Problems*

```bibtex
@article{jamil2013literature,
  author  = {Jamil, Momin and Yang, Xin-She},
  title   = {A literature survey of benchmark functions for global optimisation problems},
  journal = {International Journal of Mathematical Modelling and Numerical Optimisation},
  volume  = {4},
  number  = {2},
  pages   = {150--194},
  year    = {2013},
  doi     = {10.1504/IJMMNO.2013.055204},
  eprint  = {1308.4008},
  archivePrefix = {arXiv}
}
```

* **Summary (Primary-Source Verified from `B_JamilYang2013_BenchmarkFunctions.pdf`):**
  * Compiles **175 unconstrained benchmark functions** for global optimization and classifies every function along five structural axes: **continuity, differentiability, separability, scalability, and modality** (unimodal vs. multimodal).
  * Provides a unified taxonomy justifying why a balanced test suite must combine diverse landscape archetypes—curved non-separable valleys (Rosenbrock, #105), flat-plateau multimodal funnels (Ackley, #1), and multi-basin separable polynomials (Styblinski–Tang, #144)—complemented by high-frequency periodic multimodality (Rastrigin, via Rastrigin 1974 / Mühlenbein et al. 1991).
  * Emphasizes that no single test function suffices to diagnose optimizer behavior, and that standardized domains and known analytical optima $(\mathbf{x}^*, f^*)$ enable exact objective-gap evaluation.
* **Takeaway for RQ1/RQ3 & Gap:** Justifies the structural diversity of our Table 1 non-convex suite (unimodal/curved non-separable, periodic multimodal, flat-plateau funnel, asymmetric multi-basin with exact $3^d$ stationary points) and exact $\Delta_{\text{rel}}$ scoring; Jamil & Yang provide a static function catalog without empirical first-order optimizer benchmarks, noise/rotation stress tests, or ML transfer.

*(Note: **Styblinski & Tang (1990)**, the 4th function in Table 1, is already present in `paper/references.bib` and audited in Section 3 below with verified DOI `10.1016/0893-6080(90)90029-K`.)*

---

## 3. Reuse Audit of the 18 Existing Midterm References (`paper/references.bib`)

Audited every entry in `/Users/macbook/Desktop/HCMUE/Ths/Math/paper/references.bib` against the CITA paper scope (`TIEN_TRINH_BAI_BAO_CITA.md`: 12-page Springer `llncs`, cutting undergraduate calculus / hand-calculation material, keeping rigorous ML optimization theory, 7 core optimizers, Styblinski–Tang, and peer-reviewed surveys).

| # | BibTeX Key | Paper (Year) | Local PDF in `references/` | CITA Verdict | Target Section(s) | Verification & Metadata Action |
| :-: | :--- | :--- | :---: | :---: | :--- | :--- |
| 1 | `sun2020survey` | Sun, Cao, Zhu & Zhao (2020), *IEEE TCYB* | `07_Sun_et_al_2020...pdf` | **KEEP** | Sec. I, II | Verified 3rd author is **Han Zhu** (PDF p.1); add DOI `10.1109/TCYB.2019.2950779`. |
| 2 | `bottou2018optimization` | Bottou, Curtis & Nocedal (2018), *SIAM Review* | `06_Bottou_Curtis...pdf` | **KEEP** | Sec. I, II, III | Core peer-reviewed survey for ERM & SGD convergence; add DOI `10.1137/16M1080173`. |
| 3 | `ruder2016overview` | Ruder (2016), *arXiv:1609.04747* | `01_Ruder_2016...pdf` | **TRIM** | *(None — superseded)* | Unpublished blog-style arXiv overview; redundant alongside peer-reviewed Bottou (2018), Sun et al. (2020), and Sun (2020). Drop to keep LNCS bibliography high-prestige. |
| 4 | `sun2019optimization` | Sun, Ruoyu (2019 arXiv $\to$ **2020 JORSC**) | `08_Ruoyu_Sun_2019...pdf` | **KEEP (Upgrade)** | Sec. II | **Upgrade** from arXiv preprint to peer-reviewed *Journal of the Operations Research Society of China*, 8(2):249–294, 2020, title *"Optimization for Deep Learning: An Overview"*, DOI `10.1007/s40305-020-00309-6`. |
| 5 | `boyd2004convex` | Boyd & Vandenberghe (2004), *Cambridge UP* | `05_Boyd_Vandenberghe...pdf` | **KEEP** | Sec. II, III | Canonical reference for convexity, Hessian conditioning $\kappa$, and quadratic testbeds; add DOI `10.1017/CBO9780511804441`. |
| 6 | `bubeck2015convex` | Bubeck (2015), *FnT ML* | `09_Bubeck_2015...pdf` | **KEEP (Fix)** | Sec. II, III | Fix pages `231--357` $\to$ **`231--358`** (verified on PDF p.1); add DOI `10.1561/2200000050`. |
| 7 | `cauchy1847methode` | Cauchy (1847), *C. R. Acad. Sci.* | *(None)* | **OPTIONAL / TRIM** | Sec. II *(only if brief)* | Historical 1847 origin of GD; safe to **trim** for a concise 12-page ML conference paper (Boyd 2004 / Bubeck 2015 suffice), or keep only as a 1-word historical citation. |
| 8 | `robbins1951stochastic` | Robbins & Monro (1951), *Ann. Math. Stat.* | *(None)* | **KEEP** | Sec. II, III | Primary origin of SGD (one of our 7 core optimizers); add DOI `10.1214/aoms/1177729586`. |
| 9 | `rumelhart1986learning` | Rumelhart, Hinton & Williams (1986), *Nature* | *(None)* | **TRIM** | *(None — cut)* | Used in the midterm's Chain Rule / Backpropagation review, which is explicitly cut from the CITA paper. |
| 10 | `polyak1964some` | Polyak (1964), *USSR Comput. Math. Math. Phys.* | *(None)* | **KEEP** | Sec. II, III | Primary origin of Polyak Heavy-Ball Momentum (core optimizer #2); add DOI `10.1016/0041-5553(64)90137-5`. |
| 11 | `nesterov1983method` | Nesterov (1983), *Soviet Math. Dokl.* | *(None)* | **KEEP** | Sec. II, III | Primary origin of NAG (core optimizer #3). Verified exact volume/pages `27(2):372--376`. |
| 12 | `sutskever2013importance` | Sutskever, Martens, Dahl & Hinton (2013), *ICML* | `11_Sutskever_2013...pdf` | **KEEP (Fix)** | Sec. II, V | Key ML study of initialization & Polyak vs. NAG; add PMLR `volume = {28}`, `number = {3}`, `publisher = {PMLR}`. |
| 13 | `duchi2011adaptive` | Duchi, Hazan & Singer (2011), *JMLR* | `10_Duchi_Hazan...pdf` | **KEEP** | Sec. II, III | Primary origin of AdaGrad (core optimizer #4, diagonal preconditioner); verified `12:2121--2159`. |
| 14 | `tieleman2012rmsprop` | Tieleman & Hinton (2012), *Coursera Lecture 6.5* | *(None)* | **KEEP (Fix)** | Sec. II, III | Primary origin of RMSProp (core optimizer #5); **remove spurious** `volume={4}, number={2}, pages={26--31}` fields (non-existent for a Coursera slide deck) so BibTeX is clean for Springer LNCS. |
| 15 | `kingma2015adam` | Kingma & Ba (2015), *ICLR* | `02_Kingma_Ba_2015...pdf` | **KEEP** | Sec. I, II, III, IV, V | Primary origin of Adam (core optimizer #6); note `eprint = {1412.6980}` (verified ICLR 2015). |
| 16 | `styblinski1990experiments` | Styblinski & Tang (1990), *Neural Networks* | *(None)* | **KEEP (Fix)** | Sec. III (Table 1) | Primary origin of Table 1's 4th non-convex benchmark; add DOI `10.1016/0893-6080(90)90029-K`. |
| 17 | `loshchilov2019decoupled` | Loshchilov & Hutter (2019), *ICLR* | `03_Loshchilov_Hutter...pdf` | **KEEP** | Sec. II, III, V | Primary origin of AdamW (core optimizer #7, required for Block 4 ML experiments); note `eprint = {1711.05101}`. |
| 18 | `foret2021sharpness` | Foret, Kleiner, Mobahi & Neyshabur (2021), *ICLR* | `04_Foret_2021_SAM...pdf` | **OPTIONAL / TRIM** | Sec. II or VI *(if mentioned)* | Only keep if Section II/VI briefly discusses sharpness-aware / flat-minima extensions; otherwise **trim** to stay focused on standard first-order methods within 12 pages. |

**Audit Summary:** Of the 18 midterm references, **14 are KEEP** (10 clean + 4 minor metadata upgrades/fixes: `sun2019optimization` $\to$ JORSC 2020, `bubeck2015convex` pages/DOI, `sutskever2013importance` PMLR vol., `tieleman2012rmsprop` clean `@misc`), **2 are TRIM** (`ruder2016overview`, `rumelhart1986learning`), and **2 are OPTIONAL/TRIM** (`cauchy1847methode`, `foret2021sharpness`, retain only if explicitly cited in prose).

---

## 4. Downloaded Open-Access Reference PDFs (`conference_paper/references/B_*.pdf`)

All 5 newly acquired open-access key papers have been downloaded into `/Users/macbook/Desktop/HCMUE/Ths/Math/conference_paper/references/` and verified to have valid `%PDF` headers and non-empty payloads:

| Filename | Paper | Source | Size (bytes) | Header |
| :--- | :--- | :--- | ---: | :---: |
| `B_Choi2019_EmpiricalComparisons.pdf` | Choi et al. (2019), *On Empirical Comparisons of Optimizers for Deep Learning* | `arxiv.org/pdf/1910.05446.pdf` | 644,755 | `%PDF-1.5` |
| `B_Sivaprasad2020_OptimizerBenchmarkingTuning.pdf` | Sivaprasad et al. (2020), *Optimizer Benchmarking Needs to Account for Hyperparameter Tuning* (ICML) | `proceedings.mlr.press/v119/sivaprasad20a/sivaprasad20a.pdf` | 583,224 | `%PDF-1.5` |
| `B_Schmidt2021_CrowdedValley.pdf` | Schmidt, Schneider & Hennig (2021), *Descending through a Crowded Valley* (ICML) | `proceedings.mlr.press/v139/schmidt21a/schmidt21a.pdf` | 482,873 | `%PDF-1.6` |
| `B_Dahl2023_AlgoPerf.pdf` | Dahl et al. (2023), *Benchmarking Neural Network Training Algorithms* (AlgoPerf) | `arxiv.org/pdf/2306.07179.pdf` | 1,367,137 | `%PDF-1.7` |
| `B_JamilYang2013_BenchmarkFunctions.pdf` | Jamil & Yang (2013), *A Literature Survey of Benchmark Functions for Global Optimization Problems* | `arxiv.org/pdf/1308.4008.pdf` | 346,907 | `%PDF-1.4` |
