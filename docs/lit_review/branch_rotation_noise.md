# Literature Review Branch: Rotation Sensitivity, Loss Landscape Geometry, and Gradient Noise

**Branch Owner:** `rotation-noise`  
**Target Paper:** *Geometry and Noise-Aware Analysis of First-Order Optimization Methods for Machine Learning* (CITA — Springer LNCS/CCIS `llncs`, $\le 12$ pages)  
**Baseline Deduplication:** Audited against the 18 existing midterm references in `paper/references.bib` (`cauchy1847methode`, `robbins1951stochastic`, `rumelhart1986learning`, `polyak1964some`, `nesterov1983method`, `sutskever2013importance`, `duchi2011adaptive`, `tieleman2012rmsprop`, `kingma2015adam`, `loshchilov2019decoupled`, `foret2021sharpness`, `boyd2004convex`, `bubeck2015convex`, `styblinski1990experiments`, `ruder2016overview`, `bottou2018optimization`, `sun2019optimization`, `sun2020survey`). **Zero overlap** — all **11 papers** below are newly verified additions.  
**Verification Sources:** Official NeurIPS proceedings (`proceedings.neurips.cc`), PMLR proceedings (`proceedings.mlr.press`), OpenReview (`openreview.net`), arXiv API (`export.arxiv.org`), Crossref (`api.crossref.org`), OpenAlex (`api.openalex.org`), and direct full-text inspection of the 5 downloaded open-access PDFs.

---

## Executive Summary & Critical Novelty Guardrails for Our CITA Paper

### 1. Strict Novelty Boundary: What Prior Work ALREADY Proved on Rotation Sensitivity
To avoid overclaiming and pass rigorous peer review, our CITA paper **MUST NOT** claim Adam's coordinate/rotation sensitivity — or even the 2D rotated quadratic contrast between SGD-Momentum and Adam — as a novel discovery. Specifically, prior literature has already established:
1. **Foundational coordinate dependence of diagonal adaptive methods:** Duchi et al. (2011) already noted the basis dependence of diagonal AdaGrad (which motivated full-matrix AdaGrad).
2. **Sign-descent and diagonal preconditioning decomposition:** Balles & Hennig (ICML 2018) dissected Adam into coordinate-wise sign direction plus relative variance scaling; Kunstner et al. (ICLR 2023) showed the Adam–SGD gap on Transformers persists in full-batch (noise-free) training and mirrors sign descent with momentum.
3. **Formal proof of rotational equivariance vs. permutation equivariance + 2D rotated quadratic illustration:**
   - **Xie, Mohamadi, & Li (ICLR 2025)** formally proved (**Theorem 2.2**) that SGD and AdaSGD are *rotation-equivariant* while Adam and SignGD are *only permutation-equivariant*, illustrated directly on a **2D rotated quadratic** (Fig. 2), and derived $\ell_\infty$-smoothness convergence bounds governed by the Hessian $(1,1)$-norm $\|\nabla^2 L(x)\|_{1,1}$.
   - **Zhang et al. (NeurIPS 2025)** formally proved (**Definition 1 & Proposition 1**) that SGD-M is rotation-equivariant while Adam is not, also illustrated on a **2D rotated quadratic** (Fig. 2), empirically quantified Adam's slowdown under Global / Layer-wise / Input-wise / Output-wise random rotations on GPT-2 (124M, 16% slowdown), ViT/S (22M, 96% slowdown), and ResNet-50, showed SVD rotations *improve* Adam, refuted three rotation-dependent assumptions ($\ell_\infty$-bounded gradients, strict block-diagonal Hessian, and partial gaps in $(1,1)$-norm), and proposed **scaled semi-orthogonality of layer updates** ($\mathrm{CV}(s_i)$) as a better predictor.

**How Our CITA Paper Positions Its True Novelty:**
- Cite `duchi2011adaptive`, `xie2025adam`, and `zhang2025understanding` explicitly when introducing rotational equivariance and Adam's basis sensitivity.
- Frame **Block 1 (`Fig. 1`)** explicitly as a *controlled diagnostic baseline* that transitions from prior qualitative 2D illustrations / Transformer-only ablations to a **systematic joint factorial quantification** across rotation angle $\theta \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ, 60^\circ, 90^\circ\}$ (and Haar-random $Q \in O(d)$ in $d \in \{2, 10, 50, 100\}$), condition number $\kappa \in \{1, 10, 100, 1000\}$, controlled noise $\rho \in \{0, 0.01, 0.05, 0.1, 0.2\}$, 4 non-convex multi-init landscapes, and 6–7 optimizers (GD/SGD, Polyak, NAG, AdaGrad, RMSProp, Adam, AdamW) under **equal tuning budgets**, culminating in quantitative **Stability Maps ($S_A$)** (`Fig. 2–4`) and an **empirically validated problem-aware optimizer selection rule** (RQ3) tested on held-out synthetic tasks and real ML benchmarks (including $L_2$-regularized Logistic Regression with exact orthogonal feature rotation $X \mapsto XQ$, MLP, Small CNN, and `EngageCLIP-Concept`).

### 2. Strict Scientific Boundary: Synthetic Isotropic Gaussian Noise vs. Real Mini-Batch Noise
Our literature audit also enforces Quality Rule #3 (do not conflate isotropic Gaussian noise with real mini-batch noise):
- **Şimşekli et al. (ICML 2019)** and **Zhang et al. (NeurIPS 2020)** prove real mini-batch gradient noise in deep networks can be **heavy-tailed ($\alpha$-stable)** rather than Gaussian, causing SGD to stall/diverge while coordinate-wise clipping/Adam remains robust.
- **Wu et al. (NeurIPS 2018)** and **Zhu et al. (ICML 2019)** prove mini-batch SGD noise is **state-dependent and anisotropic** (covariance aligned with Hessian curvature), giving qualitatively different stability and escape behavior than **isotropic Gaussian noise** (Langevin diffusion).
- **Kunstner et al. (ICLR 2023)** further demonstrates that noise alone does not explain the entire Adam–SGD gap; deterministic geometry and sign-descent dynamics remain decisive.
- **Implication for Our Paper:** Explicitly state that Block 2's additive isotropic Gaussian model $\tilde{\mathbf{g}}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t$, $\boldsymbol{\xi}_t \sim \mathcal{N}(0, \sigma^2 I_d)$ with dimension-normalized $\sigma = \rho \|\nabla f(\mathbf{x}_0)\|_2 / \sqrt{d}$ is a **controlled diagnostic probe** isolating SNR sensitivity from curvature-aligned mini-batch stochasticity, and that Block 4 explicitly tests transfer under genuine mini-batch noise on real ML datasets.

---

## Part 1: Rotation Sensitivity & Diagonal Preconditioning of Adaptive Optimizers (4 Papers)

### 1.1 Zhang et al. (NeurIPS 2025) — **MANDATORY ANCHOR PAPER**
*Verified via official NeurIPS 2025 BibTeX (`proceedings.neurips.cc`), Crossref DOI `10.52202/085713-3838`, arXiv API (`2410.19964v3`), and direct reading of downloaded PDF (`R_NeurIPS2025_Adam_Rotation.pdf`). Note on pagination: official `proceedings.neurips.cc` BibTeX lists `pages = {115111--115152}` (Main Conference), whereas Crossref print proceedings lists `127604--127645` (both 42 pages); we report the official `proceedings.neurips.cc` pagination below.*

```bibtex
@inproceedings{zhang2025understanding,
  author    = {Zhang, Tianyue H. and Maes, Lucas and Milligan, Alan and Jolicoeur-Martineau, Alexia and Mitliagkas, Ioannis and Scieur, Damien and Lacoste-Julien, Simon and Guille-Escuret, Charles},
  title     = {Understanding {Adam} Requires Better Rotation Dependent Assumptions},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {38},
  pages     = {115111--115152},
  publisher = {Curran Associates, Inc.},
  year      = {2025},
  doi       = {10.52202/085713-3838},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2025/file/a6ffe4ec7aaa6e7e7d5bd28e14827d3a-Paper-Conference.pdf},
  note      = {arXiv:2410.19964}
}
```

- **Core Claims, Theorems & Method:**
  - Formalizes **rotational equivariance** (Definition 1) under $f^{(R)}(w) = f(R^\top w)$ for $R \in SO(d)$ and proves **Proposition 1** (SGD with momentum is rotation-equivariant, whereas Adam is not due to element-wise division), illustrated on a 2D rotated quadratic (Fig. 2).
  - Empirically tests four random rotation scopes (**Global**, **Layer-wise**, **Input-wise**, **Output-wise**) via scalable block-diagonal + permutation orthogonal transforms on **GPT-2 (124M, OpenWebText)**, **ViT/S (22M, ImageNet-1K)**, and **ResNet-50 (ImageNet-1K)**: global random rotations slow down Adam by **16% on GPT-2** and **96% on ViT/S**, degrade progressively with broader rotation scope, barely affect ResNet-50, and leave output-wise rotations intact (slightly improving GPT-2); full-rank **SVD rotations** ($G = USV^\top \implies U^\top G V$, recomputed every 250 steps) *outperform* the canonical basis.
  - Audits three rotation-dependent theoretical assumptions from prior literature against GPT-2 rotation experiments: (i) **$\ell_\infty$-bounded gradients** fails (bound $\tilde{C}$ decreases under global rotation while performance worsens); (ii) **$\ell_\infty$-smoothness / Hessian $(1,1)$-norm** (Xie et al., 2025) tracks global and SVD rotations but fails to explain output-wise rotation gains; (iii) **strict block-diagonal Hessian** (Zhang et al., 2024) fails because off-diagonal cross-layer Hessian blocks dominate actual directional gradient changes (Table 1).
  - Proposes **scaled semi-orthogonality of layer updates** (measured by the coefficient of variation $\mathrm{CV}(s_i) = \sigma_s/\mu_s$ of update singular values) as a basis-sensitive quantity that aligns monotonically with Adam's performance across Global, No Rotation, Output-wise, and SVD rotations, linking to Muon and SOAP.
- **Relevance to Our RQ1 / RQ2:** Directly anchors our **RQ2** theoretical foundation (rotational equivariance of GD/Polyak/NAG vs. basis sensitivity of diagonal adaptive methods AdaGrad/RMSProp/Adam) and provides the strongest contemporary (NeurIPS 2025) evidence that rotation-invariant theory is insufficient for adaptive optimizers.
- **Exact Gap Compared to Our Work:** Focuses almost exclusively on **Adam on large-scale Transformers/ResNet** without comparing the full spectrum of 6–7 first-order optimizers (GD, Polyak, NAG, AdaGrad, RMSProp, Adam, AdamW) under **controlled joint sweeps** of $(\kappa, d, \theta, \rho)$, equal hyperparameter tuning budgets, non-convex multi-initialization success rates, quantitative **Stability Maps ($S_A$)**, or a validated **problem-aware optimizer selection rule** (RQ3).

---

### 1.2 Xie, Mohamadi, & Li (ICLR 2025)
*Verified via OpenReview (`PUnD86UEK5`), OpenAlex, arXiv API (`2410.08198v3`), and direct reading of downloaded PDF (`R_ICLR2025_Adam_Linf_Geometry.pdf`).*

```bibtex
@inproceedings{xie2025adam,
  author    = {Xie, Shuo and Mohamadi, Mohamad Amin and Li, Zhiyuan},
  title     = {{Adam} Exploits {$\ell_\infty$}-geometry of Loss Landscape via Coordinate-wise Adaptivity},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  doi       = {10.48550/arXiv.2410.08198},
  url       = {https://openreview.net/forum?id=PUnD86UEK5},
  note      = {arXiv:2410.08198}
}
```

- **Core Claims, Theorems & Method:**
  - Proves **Theorem 2.2**: SGD and AdaSGD (scalar/global adaptive step size) are **rotation-equivariant**, whereas Adam and SignGD are **only permutation-equivariant** (Definition 2.1), visualized on a 2D rotated quadratic (Fig. 2).
  - Demonstrates on GPT-2 (OpenWebText) and ResNet (CIFAR-10) that rotating the loss landscape drastically degrades Adam — even making Rotated Adam slower than rotation-equivariant AdaSGD — proving that standard $\ell_2$-smoothness (which gives identical $\tilde{\mathcal{O}}(T^{-1/4})$ minimax bounds for SGD and Adam) cannot explain Adam's advantage.
  - Introduces **$\ell_\infty$-smoothness** (Definition 3.1) and a unified **blockwise $\Phi$-smoothness** measure $H(L, \Phi)$ (Definition 3.9, bounded by the Hessian **$(1,1)$-norm** $\|\nabla^2 L(x)\|_{1,1} = \sum_{i,j}|H_{ij}|$ for Adam vs. $d\|\nabla^2 L(x)\|_2$ for AdaSGD), proving non-convex convergence rates of $\mathcal{O}(T^{-1/2})$ deterministic (**Theorem 3.2**, SignGD) and $\mathcal{O}((\log T / T)^{1/4})$ stochastic (**Theorems 3.5 & 3.11**, RMSProp / Blockwise Adam).
  - Empirically confirms on synthetic quadratics, GPT-2, and ResNet that rotating coordinates inflates $\|\nabla^2 L(x)\|_{1,1}$ in tandem with Adam's convergence slowdown.
- **Relevance to Our RQ1 / RQ2:** Explains *mathematically* why diagonal preconditioning succeeds when curvature is axis-aligned ($\theta = 0^\circ$, where $\|H\|_{1,1} = \operatorname{Tr}(|H|)$ is small relative to $d\lambda_{\max}$) and breaks down under coordinate rotation ($\theta = 45^\circ$ or Haar-random $Q$, which fills off-diagonal entries of $A = Q\Lambda Q^\top$ and inflates $\|A\|_{1,1}$). Directly complements `zhang2025understanding`, which explicitly tests and critiques Xie et al.'s $(1,1)$-norm surrogate.
- **Exact Gap Compared to Our Work:** Analyzes convergence rates theoretically for $\beta_1 = 0$ (SignGD/RMSProp/Blockwise Adam) without incorporating momentum ($\beta_1 > 0$), controlled Gaussian noise sweeps ($\rho$), high-dimensional conditioning sweeps ($\kappa \times d$), non-convex benchmark multi-start stability maps ($S_A$), or an empirically validated optimizer selection protocol across families.

---

### 1.3 Balles & Hennig (ICML 2018)
*Verified via official PMLR Vol. 80 proceedings (`proceedings.mlr.press/v80/balles18a.html`), OpenAlex, and arXiv API (`1705.07774v4`).*

```bibtex
@inproceedings{balles2018dissecting,
  author    = {Balles, Lukas and Hennig, Philipp},
  title     = {Dissecting {Adam}: The Sign, Magnitude and Variance of Stochastic Gradients},
  booktitle = {Proceedings of the 35th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {80},
  pages     = {404--413},
  publisher = {PMLR},
  year      = {2018},
  doi       = {10.48550/arXiv.1705.07774},
  url       = {https://proceedings.mlr.press/v80/balles18a.html},
  note      = {arXiv:1705.07774}
}
```

- **Core Claims & Method:**
  - Decomposes Adam's coordinate-wise update $\hat{m}_{t,i}/(\sqrt{\hat{v}_{t,i}}+\epsilon)$ into two distinct mechanisms: (1) **update direction** governed by the coordinate-wise **sign** of stochastic gradients ($\operatorname{sign}(g_{t,i})$), and (2) **update magnitude** governed by an estimate of the **relative variance** (signal-to-noise ratio) of each gradient coordinate.
  - Disentangles these two factors experimentally and theoretically, isolating the **coordinate-wise sign component** (rather than variance adaptation) as the primary driver behind cases where Adam generalizes worse than SGD.
  - Transfers the variance-adaptation factor to standard SGD and Momentum-SGD to construct **SVAG** and **M-SVAG** (*Momentum Stochastic Variance-Adapted Gradient*), recovering variance damping without sign-induced basis distortion.
- **Relevance to Our RQ2:** Provides the foundational mechanistic link between **coordinate-wise diagonal adaptivity** (which creates rotation sensitivity via axis-aligned sign steps) and **gradient noise variance** (which interacts with Adam's second moment $\hat{s}_t$ in our Block 2 noise sweep $\rho \in [0, 0.2]$).
- **Exact Gap Compared to Our Work:** Does not study orthogonal coordinate rotations ($R_\theta, Q$), ill-conditioning scaling ($\kappa, d$), equal-budget multi-optimizer stability maps ($S_A$), or problem-aware selection rules across convex/non-convex and real ML benchmarks.

---

### 1.4 Kunstner, Chen, Lavington, & Schmidt (ICLR 2023)
*Verified via OpenReview (`a65YK0cqH8g`), OpenAlex, arXiv API (`2304.13960v1`), and direct reading of downloaded PDF (`R_ICLR2023_SignDescent_Adam.pdf`).*

```bibtex
@inproceedings{kunstner2023noise,
  author    = {Kunstner, Frederik and Chen, Jacques and Lavington, Jonathan Wilder and Schmidt, Mark},
  title     = {Noise Is Not the Main Factor Behind the Gap Between {SGD} and {Adam} on Transformers, but Sign Descent Might Be},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  doi       = {10.48550/arXiv.2304.13960},
  url       = {https://openreview.net/forum?id=a65YK0cqH8g},
  note      = {arXiv:2304.13960}
}
```

- **Core Claims & Method:**
  - Directly tests the **heavy-tailed noise hypothesis** (Zhang et al., 2020) across vision (**MNIST**, **CIFAR-10**) and language/Transformer benchmarks (**PTB**, **WikiText-2**, **SQuAD**) by progressively scaling mini-batch sizes all the way to **full-batch (deterministic) training**, eliminating sampling noise.
  - Proves empirically that stochasticity and heavy-tailed mini-batch noise are **not** the primary cause of the SGD–Adam gap: as batch size increases toward full-batch, **Adam improves substantially** while SGD fails to exploit noise reduction, so the gap actually persists or widens in the deterministic regime.
  - Shows through ablations on simplified SGD variants (normalized GD, clipped GD, sign descent) that large-batch/full-batch Adam closely mirrors **sign descent with momentum**, pointing to deterministic **coordinate geometry** rather than stochastic noise robustness alone.
- **Relevance to Our RQ1 / RQ2:** Crucial narrative bridge between our **Noise** theme and our **Geometry / Rotation** theme: it proves why an evaluation framework MUST disentangle *deterministic geometry* ($\kappa, \theta, d$, $\rho = 0$) from *stochastic noise* ($\rho > 0$ and mini-batch noise) rather than attributing optimizer differences solely to noise.
- **Exact Gap Compared to Our Work:** Focuses on the SGD vs. Adam dichotomy on deep vision/NLP tasks without controlled synthetic geometry sweeps ($\kappa, d, \theta, \rho$), without benchmarking AdaGrad/RMSProp/Polyak/NAG jointly, and without constructing Stability Maps ($S_A$) or a transfer-validated optimizer selection rule (RQ3).

---

## Part 2: Loss Landscape Geometry, Sharpness & Gradient Noise (7 Papers)

### 2A. Empirical Loss Geometry, Hessian Conditioning & Edge of Stability (3 Papers)

### 2.1 Li, Xu, Taylor, Studer, & Goldstein (NeurIPS 2018)
*Verified via official NeurIPS 2018 proceedings (`proceedings.neurips.cc`), OpenAlex, DBLP (`conf/nips/Li0TSG18`, pp. 6391–6401), and arXiv API (`1712.09913v3`).*

```bibtex
@inproceedings{li2018visualizing,
  author    = {Li, Hao and Xu, Zheng and Taylor, Gavin and Studer, Christoph and Goldstein, Tom},
  title     = {Visualizing the Loss Landscape of Neural Nets},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  pages     = {6391--6401},
  publisher = {Curran Associates, Inc.},
  year      = {2018},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2018/file/a41b3bb3e6b050b6c9067c67f663b915-Paper.pdf},
  note      = {arXiv:1712.09913}
}
```

- **Core Claims & Method:**
  - Introduces **filter-wise normalization** to remove parameter scale-invariance artifacts in ReLU networks, enabling faithful 2D/3D contour visualizations and fair cross-model curvature comparisons of high-dimensional non-convex loss landscapes.
  - Empirically visualizes how architectural choices (**skip connections** in ResNets vs. deep plain nets, width) dramatically smooth chaotic, highly non-convex surfaces into nearly convex basins around minima, and links minimum **flatness/sharpness** (via Hessian eigenvalue ratios) to generalization under different batch sizes and weight decay.
  - Shows how optimizer trajectories projected onto PCA directions traverse low-dimensional subspaces and behave differently across smooth vs. chaotic non-convex terrain.
- **Relevance to Our RQ1:** Motivates our **geometry-aware evaluation design** — demonstrating why real neural network landscapes exhibit distinct local curvature, chaotic vs. smooth non-convexity, and basin-width properties that motivate our multi-function non-convex testbed (Rosenbrock narrow curved valley, Rastrigin multi-modal grid, Ackley flat outer plateau, Styblinski–Tang $3^d$ stationary points) and real ML evaluation (MLP/CNN).
- **Exact Gap Compared to Our Work:** Primarily a **visual and qualitative architectural geometry** study; it does not systematically compare first-order optimizer families across controlled conditioning ($\kappa$), rotations ($\theta$), or noise ($\rho$), nor does it build quantitative stability maps ($S_A$) or an optimizer selection rule.

---

### 2.2 Ghorbani, Krishnan, & Xiao (ICML 2019)
*Verified via official PMLR Vol. 97 proceedings (`proceedings.mlr.press/v97/ghorbani19b.html`), OpenAlex, and arXiv API (`1901.10159v1`).*

```bibtex
@inproceedings{ghorbani2019investigation,
  author    = {Ghorbani, Behrooz and Krishnan, Shankar and Xiao, Ying},
  title     = {An Investigation into Neural Net Optimization via {Hessian} Eigenvalue Density},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {97},
  pages     = {2232--2241},
  publisher = {PMLR},
  year      = {2019},
  doi       = {10.48550/arXiv.1901.10159},
  url       = {https://proceedings.mlr.press/v97/ghorbani19b.html},
  note      = {arXiv:1901.10159}
}
```

- **Core Claims & Method:**
  - Adapts **stochastic Lanczos quadrature** (numerical linear algebra) to estimate the full **Hessian eigenvalue spectral density** of ImageNet-scale deep networks (ResNets, Inception-V3) throughout training.
  - Discovers that in non-batch-normalized networks, **large isolated outlier eigenvalues** rapidly emerge in the Hessian spectrum — creating extreme effective ill-conditioning — while gradients concentrate heavily inside those top outlier eigenspaces, slowing first-order convergence.
  - Shows that **Batch Normalization** suppresses these outlier eigenvalues and gradient concentration, directly linking spectral conditioning of the Hessian to optimization speed and stability.
- **Relevance to Our RQ1:** Directly justifies our **spectral conditioning modeling** in Block 2 ($A = Q\Lambda Q^\top$ with controlled log-spaced spectrum $\lambda_i = \kappa^{(i-1)/(d-1)}$, $\kappa \in \{1, 10, 100, 1000\}$) and our Block 4 real-network experiments by showing that severe Hessian eigenvalue spread is a first-order driver of real neural network optimization difficulty.
- **Exact Gap Compared to Our Work:** Characterizes Hessian spectral evolution primarily under SGD on vision architectures without comparing adaptive vs. momentum families under controlled rotations/noise, without equal-budget stability maps ($S_A$), and without deriving a practical optimizer selection rule.

---

### 2.3 Cohen, Kaur, Li, Kolter, & Talwalkar (ICLR 2021)
*Verified via OpenReview (`jh-rTtvkGeM`), OpenAlex, arXiv API (`2103.00065v3`), and direct reading of downloaded PDF (`R_ICLR2021_EdgeOfStability.pdf`).*

```bibtex
@inproceedings{cohen2021gradient,
  author    = {Cohen, Jeremy M. and Kaur, Simran and Li, Yuanzhi and Kolter, J. Zico and Talwalkar, Ameet},
  title     = {Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2021},
  doi       = {10.48550/arXiv.2103.00065},
  url       = {https://openreview.net/forum?id=jh-rTtvkGeM},
  note      = {arXiv:2103.00065}
}
```

- **Core Claims, Formulas & Method:**
  - Establishes exact quadratic **Maximum Stable Sharpness (MSS)** thresholds (Eq. 1) for full-batch first-order methods: $\mathrm{MSS}_{\text{GD}}(\eta) = \frac{2}{\eta}$, $\mathrm{MSS}_{\text{Polyak}}(\eta, \beta) = \frac{2+2\beta}{\eta}$, and $\mathrm{MSS}_{\text{Nesterov}}(\eta, \beta) = \frac{2+2\beta}{\eta(1+2\beta)}$.
  - Empirically proves across fully-connected nets, VGG, and ResNets (CIFAR-10 and other tasks) that gradient descent undergoes **progressive sharpening**: the largest Hessian eigenvalue (sharpness $\lambda_{\max}$) rises monotonically until it hits the stability threshold $2/\eta$ (or the corresponding Momentum/NAG MSS).
  - Identifies the **Edge of Stability (EoS)** regime: once sharpness reaches $2/\eta$, GD does not immediately diverge; instead, sharpness hovers right at or slightly above $2/\eta$ while training loss oscillates non-monotonically over short horizons yet steadily decreases over long horizons.
  - Demonstrates that step sizes small enough to avoid EoS are dramatically suboptimal in practice, challenging classical $L$-smooth monotonic-descent assumptions.
- **Relevance to Our RQ1 & RQ3:** Directly grounds our mathematical precision on the **$\eta = 2/\lambda_{\max}$ stability boundary** (and the distinct stability regions of GD, Polyak, and NAG in our `Fig. 2` `Learning rate × κ` stability maps!), while explaining why non-convex neural nets in Block 4 can tolerate transient non-monotonic oscillations near stability boundaries unlike pure quadratics in Blocks 1–2.
- **Exact Gap Compared to Our Work:** Focuses on **full-batch deterministic GD and Momentum** (not a full comparative study with AdaGrad/RMSProp/Adam under noise $\rho$ and coordinate rotations $\theta$), does not quantify multi-config success rates ($S_A$) across synthetic + real tasks, and does not construct an operational optimizer selection rule.

---

### 2B. Gradient Noise Effects: Heavy-Tailed, Anisotropic & Dynamical Stability (4 Papers)

### 2.4 Zhang, Karimireddy, Veit, Kim, Reddi, Kumar, & Sra (NeurIPS 2020)
*Verified via official NeurIPS 2020 BibTeX (`proceedings.neurips.cc`), OpenAlex, arXiv API (`1912.03194v2`), and direct reading of downloaded PDF (`R_NeurIPS2020_Adaptive_Attention_Noise.pdf`).*

```bibtex
@inproceedings{zhang2020why,
  author    = {Zhang, Jingzhao and Karimireddy, Sai Praneeth and Veit, Andreas and Kim, Seungyeon and Reddi, Sashank and Kumar, Sanjiv and Sra, Suvrit},
  title     = {Why are Adaptive Methods Good for Attention Models?},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {33},
  pages     = {15383--15393},
  publisher = {Curran Associates, Inc.},
  year      = {2020},
  doi       = {10.48550/arXiv.1912.03194},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2020/file/b05b57f6add810d3b7490866d74c0053-Paper.pdf},
  note      = {arXiv:1912.03194}
}
```

- **Core Claims, Theorems & Method:**
  - Empirically contrasts stochastic gradient norm distributions across tasks: mini-batch gradient noise is tightly concentrated (nearly Gaussian) on **ImageNet (ResNet)** where tuned SGD excels, but exhibits **heavy-tailed noise** on **BERT (attention models)** where SGD diverges or stalls.
  - Under bounded $\alpha$-th moment heavy-tailed noise ($\alpha \in (1, 2]$, Assumption 1), proves **tight matching upper and lower bounds** for clipped/adaptive methods: $\mathcal{O}(K^{-(2\alpha-2)/(3\alpha-2)})$ for non-convex objectives (**Theorems 2 & 6**) and $\mathcal{O}(K^{-2(\alpha-1)/\alpha})$ for strongly convex objectives (**Theorems 4 & 5**), while unclipped SGD fails when $\alpha < 2$.
  - Under coordinate-wise heavy-tailed noise (Assumption 2), proves coordinate-wise clipping (**CClip, Theorem 8**) removes the dimension factor $d$ suffered by global clipping (**Corollary 7**), connects RMSProp/Adam ($\beta_1 = 0$) to implicit coordinate-wise clipping (Section 6), and proposes **ACClip** (*Adaptive Coordinate-wise Clipping*), outperforming Adam on BERT pretraining and finetuning.
- **Relevance to Our RQ2:** Anchors the **noise-driven explanation** of why adaptive methods stabilize training under severe gradient perturbations (contrasted directly with `kunstner2023noise`'s full-batch sign-descent view), and explains why noise tail structure matters when transferring findings from our Block 2 Gaussian noise ($\alpha = 2$) to Block 4 real ML mini-batch training.
- **Exact Gap Compared to Our Work:** Assumes coordinate-aligned heavy-tailed noise without studying **orthogonal coordinate rotations** ($R_\theta, Q$), **condition number $\times$ noise** joint stability maps ($S_A$), non-convex multi-initialization benchmarks, or a unified optimizer selection rule validated across held-out synthetic and real ML regimes.

---

### 2.5 Şimşekli, Sagun, & Gürbüzbalaban (ICML 2019)
*Verified via official PMLR Vol. 97 proceedings (`proceedings.mlr.press/v97/simsekli19a.html`), OpenAlex, and arXiv API (`1901.06053v1`). Note: ICML 2019 Best Paper Honorable Mention.*

```bibtex
@inproceedings{simsekli2019tail,
  author    = {{\c{S}}im{\c{s}}ekli, Umut and Sagun, Levent and G{\"u}rb{\"u}zbalaban, Mert},
  title     = {A Tail-Index Analysis of Stochastic Gradient Noise in Deep Neural Networks},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {97},
  pages     = {5827--5837},
  publisher = {PMLR},
  year      = {2019},
  doi       = {10.48550/arXiv.1901.06053},
  url       = {https://proceedings.mlr.press/v97/simsekli19a.html},
  note      = {arXiv:1901.06053}
}
```

- **Core Claims & Method:**
  - Challenges the classical Central Limit Theorem (CLT) assumption that mini-batch stochastic gradient noise (SGN) in deep learning is Gaussian (and thus well-modeled by Brownian-motion SDEs).
  - Invokes the **Generalized Central Limit Theorem (GCLT)** to model SGN as a heavy-tailed **$\alpha$-stable** process, leading to **Lévy-driven SDEs** whose discrete "jumps" enable SGD to escape narrow basins and transition toward wider, flatter minima (via metastability theory).
  - Empirically estimates the tail-index $\alpha$ across multiple architectures, network sizes, loss functions, and datasets, showing SGN is consistently non-Gaussian ($\alpha < 2$) and depends on architecture and batch size.
- **Relevance to Our RQ2:** Essential methodological guardrail for our paper (Quality Rule #3): formally justifies why we **explicitly distinguish** Block 2's controlled synthetic **isotropic Gaussian noise** ($\alpha = 2$, isolating SNR degradation across $\rho$) from Block 4's real **mini-batch gradient noise** in MLP/CNN/Transformer-adjacent heads.
- **Exact Gap Compared to Our Work:** Focuses purely on statistical characterization of SGD's gradient noise and basin-escape theory; it does not compare adaptive optimizers (AdaGrad/RMSProp/Adam/AdamW) vs. momentum methods, does not examine coordinate rotations or conditioning $\kappa$, and provides no stability maps or optimizer selection rule.

---

### 2.6 Wu, Ma, & E (NeurIPS 2018)
*Verified via official NeurIPS 2018 BibTeX (`proceedings.neurips.cc`, Vol. 31) and OpenAlex (`pp. 8279--8288`). No separate arXiv ID for this exact NeurIPS 2018 paper.*

```bibtex
@inproceedings{wu2018how,
  author    = {Wu, Lei and Ma, Chao and E, Weinan},
  title     = {How {SGD} Selects the Global Minima in Over-parameterized Learning: A Dynamical Stability Perspective},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  pages     = {8279--8288},
  publisher = {Curran Associates, Inc.},
  year      = {2018},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2018/file/6651526b6fb8f29a00507de6a49ce30f-Paper.pdf}
}
```

- **Core Claims & Method:**
  - Analyzes global minima selection in over-parameterized models through **linear dynamical stability** of discrete-time SGD around a global minimum rather than static landscape properties alone.
  - Introduces two coupled geometric-stochastic quantities governing whether a minimum is dynamically stable under SGD: local **sharpness** (Hessian eigenvalues) and **non-uniformity** (directional variance/fluctuation of sample-wise gradients across data points).
  - Derives linear stability criteria showing that **learning rate $\eta$** and **batch size $B$** play distinct roles: larger $\eta$ or smaller $B$ destabilizes sharp/non-uniform minima, forcing SGD to escape into flatter, better-generalizing basins.
- **Relevance to Our RQ1 / RQ2 / RQ3:** Bridges **geometry (Hessian sharpness)**, **stochastic noise (non-uniformity)**, and **hyperparameter stability ($\eta$)** — directly motivating our `Fig. 2` (`LR × κ`) and `Fig. 3` (`LR × ρ`) **Stability Maps ($S_A$)** and reinforcing why training stability must be studied jointly in $(\eta, \kappa, \rho)$ space.
- **Exact Gap Compared to Our Work:** Studies only **SGD** near interpolating global minima of over-parameterized models; it does not cover Momentum/NAG or adaptive methods (AdaGrad/RMSProp/Adam/AdamW), coordinate rotation sensitivity, equal-budget benchmarking, or an operational optimizer selection rule.

---

### 2.7 Zhu, Wu, Yu, Wu, & Ma (ICML 2019)
*Verified via official PMLR Vol. 97 proceedings (`proceedings.mlr.press/v97/zhu19e.html`), OpenAlex, and arXiv API (`1803.00195v5`).*

```bibtex
@inproceedings{zhu2019anisotropic,
  author    = {Zhu, Zhanxing and Wu, Jingfeng and Yu, Bing and Wu, Lei and Ma, Jinwen},
  title     = {The Anisotropic Noise in Stochastic Gradient Descent: Its Behavior of Escaping from Sharp Minima and Regularization Effects},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {97},
  pages     = {7654--7663},
  publisher = {PMLR},
  year      = {2019},
  doi       = {10.48550/arXiv.1803.00195},
  url       = {https://proceedings.mlr.press/v97/zhu19e.html},
  note      = {arXiv:1803.00195}
}
```

- **Core Claims & Method:**
  - Unifies mini-batch SGD and isotropic Langevin dynamics (full-batch GD + isotropic Gaussian noise) under a single general unbiased noisy gradient-dynamics framework.
  - Derives an **escaping efficiency indicator** measuring the alignment between the **noise covariance matrix** and the **loss Hessian curvature**, establishing two sufficient conditions under which anisotropic noise escapes sharp minima strictly faster than isotropic noise of the same magnitude.
  - Proves theoretically and verifies experimentally that **mini-batch SGD noise is inherently anisotropic** and strongly aligned with Hessian curvature, explaining its superior sharp-minima escape and implicit regularization over full GD + isotropic Gaussian noise.
- **Relevance to Our RQ2:** Provides the exact theoretical contrast required by our advisor's **Quality Rule #3**: directly explains *how* Block 2's **isotropic Gaussian noise** ($\Sigma = \sigma^2 I_d$) differs structurally from Block 4's **anisotropic, Hessian-aligned mini-batch noise** — ensuring our paper makes rigorous, non-conflated claims when comparing synthetic noise sensitivity against real ML training.
- **Exact Gap Compared to Our Work:** Compares only mini-batch SGD vs. isotropic Langevin GD for sharp-minima escape; does not analyze diagonal adaptive optimizers, coordinate rotation equivariance/breaking, conditioning $\times$ noise stability maps ($S_A$), or validated optimizer selection across diverse tasks.

---

## Quick Synthesis Table (11 Verified New Papers for `@synthesizer`)

| BibTeX Key | Authors & Venue | Core Focus | Key Factor(s) Covered | Primary RQ Link | PDF Downloaded (`R_*`) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `zhang2025understanding` | Zhang et al., **NeurIPS 2025** | Rotation sensitivity of Adam (random & SVD), critique of rotation-dependent assumptions, update semi-orthogonality | Rotation, Diagonal Precond., Hessian | **RQ2** (Mandatory Anchor) | `R_NeurIPS2025_Adam_Rotation.pdf` |
| `xie2025adam` | Xie, Mohamadi, & Li, **ICLR 2025** | Rotation vs. permutation equivariance (Thm 2.2), $\ell_\infty$-smoothness & Hessian $(1,1)$-norm bounds for Adam | Rotation, $\ell_\infty$-Geometry, Diagonal Precond. | **RQ1, RQ2** | `R_ICLR2025_Adam_Linf_Geometry.pdf` |
| `balles2018dissecting` | Balles & Hennig, **ICML 2018** | Dissects Adam into sign direction vs. relative variance scaling (SVAG / M-SVAG) | Sign Descent, Noise Variance, Diagonal Precond. | **RQ2** | — |
| `kunstner2023noise` | Kunstner et al., **ICLR 2023** | Full-batch scaling shows SGD–Adam gap is not mainly noise; resembles sign descent with momentum | Noise vs. Geometry, Sign Descent | **RQ1, RQ2** | `R_ICLR2023_SignDescent_Adam.pdf` |
| `li2018visualizing` | Li et al., **NeurIPS 2018** | Filter-normalized 2D/3D loss landscape visualization; skip connections & basin flatness | Non-convex Geometry, Sharpness | **RQ1** | — |
| `ghorbani2019investigation` | Ghorbani, Krishnan, & Xiao, **ICML 2019** | Hessian eigenvalue density in deep nets; outlier eigenvalues & BatchNorm conditioning | Conditioning ($\kappa$), Hessian Spectrum | **RQ1** | — |
| `cohen2021gradient` | Cohen et al., **ICLR 2021** | Progressive sharpening & Edge of Stability ($\lambda_{\max} \approx 2/\eta$ and Momentum/NAG MSS Eq. 1) | Sharpness, Step-size Stability ($\eta \times \kappa$) | **RQ1, RQ3** | `R_ICLR2021_EdgeOfStability.pdf` |
| `zhang2020why` | Zhang et al., **NeurIPS 2020** | Heavy-tailed gradient noise in attention models; minimax clipping bounds & ACClip | Heavy-Tailed Noise, Adaptive Clipping | **RQ2** | `R_NeurIPS2020_Adaptive_Attention_Noise.pdf` |
| `simsekli2019tail` | Şimşekli, Sagun, & Gürbüzbalaban, **ICML 2019** | $\alpha$-stable heavy-tailed gradient noise & Lévy SDE basin escape (non-Gaussian SGN) | Heavy-Tailed vs. Gaussian Noise | **RQ2** (Rule #3 Guardrail) | — |
| `wu2018how` | Wu, Ma, & E, **NeurIPS 2018** | Dynamical stability of SGD around global minima via sharpness & gradient non-uniformity | Sharpness $\times$ Noise $\times$ LR/Batch | **RQ1, RQ2, RQ3** | — |
| `zhu2019anisotropic` | Zhu et al., **ICML 2019** | Anisotropic Hessian-aligned mini-batch SGD noise vs. isotropic Gaussian Langevin noise | Anisotropic vs. Isotropic Noise | **RQ2** (Rule #3 Guardrail) | — |

---

## Downloaded Open-Access PDFs (`conference_paper/references/R_*.pdf`)

All 5 PDFs were downloaded from official open-access arXiv repositories and verified for file integrity and page count:

1. `/Users/macbook/Desktop/HCMUE/Ths/Math/conference_paper/references/R_NeurIPS2025_Adam_Rotation.pdf` — **6.6 MB, 42 pages** — Zhang et al. (NeurIPS 2025), `https://arxiv.org/pdf/2410.19964.pdf` (`arXiv:2410.19964v3`, matches NeurIPS 2025 camera-ready).
2. `/Users/macbook/Desktop/HCMUE/Ths/Math/conference_paper/references/R_ICLR2025_Adam_Linf_Geometry.pdf` — **924 KB, 31 pages** — Xie, Mohamadi, & Li (ICLR 2025), `https://arxiv.org/pdf/2410.08198.pdf` (`arXiv:2410.08198v3`).
3. `/Users/macbook/Desktop/HCMUE/Ths/Math/conference_paper/references/R_ICLR2023_SignDescent_Adam.pdf` — **3.0 MB, 28 pages** — Kunstner et al. (ICLR 2023), `https://arxiv.org/pdf/2304.13960.pdf` (`arXiv:2304.13960v1`).
4. `/Users/macbook/Desktop/HCMUE/Ths/Math/conference_paper/references/R_ICLR2021_EdgeOfStability.pdf` — **7.9 MB, 84 pages** — Cohen et al. (ICLR 2021), `https://arxiv.org/pdf/2103.00065.pdf` (`arXiv:2103.00065v3`).
5. `/Users/macbook/Desktop/HCMUE/Ths/Math/conference_paper/references/R_NeurIPS2020_Adaptive_Attention_Noise.pdf` — **672 KB, 23 pages** — Zhang et al. (NeurIPS 2020), `https://arxiv.org/pdf/1912.03194.pdf` (`arXiv:1912.03194v2`).
