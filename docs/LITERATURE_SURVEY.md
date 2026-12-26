# Tổng Quan Tài Liệu Chuyên Sâu (Literature Survey) — Bài Báo Hội Nghị CITA

**Tên bài báo:** *Geometry and Noise-Aware Analysis of First-Order Optimization Methods for Machine Learning*  
**Hội nghị đích:** CITA (Springer LNCS/CCIS — `llncs`, 1 cột, $\le 12$ trang tiếng Anh)  
**Tài nguyên đi kèm:**
- Bản thảo Section II chuẩn Springer `llncs`: [`paper/related_work_draft.tex`](paper/related_work_draft.tex)
- Cơ sở dữ liệu BibTeX chuẩn hóa (39 tài liệu đã thẩm định): [`paper/references.bib`](paper/references.bib)
- Thư mục 10 PDF mở mới tải (`R_*.pdf` & `B_*.pdf`): `conference_paper/references/` (bổ sung cho 11 PDF giữa kỳ trong `references/`)

---

## 1. Tổng Quan Phạm Vi & 3 Ranh Giới Khoa Học Bắt Buộc (Advisor Guardrails)

Tổng quan này tổng hợp **39 công trình đã thẩm định nguyên gốc** (gồm **15** tài liệu kế thừa & chuẩn hóa từ báo cáo giữa kỳ, **11** tài liệu mới thuộc nhánh *Rotation Sensitivity, Loss Geometry & Gradient Noise*, và **13** tài liệu mới thuộc nhánh *Fair Benchmarking, Stability Metrics, Selection Rules & Non-Convex Testbeds*). Toàn bộ cấu trúc bài báo CITA tuân thủ nghiêm ngặt **3 ranh giới khoa học** sau:

> [!IMPORTANT]
> **Ranh giới 1 — Không nhận công phát hiện mới về tính nhạy phép xoay của Adam:**  
> Tính phụ thuộc hệ trục tọa độ (*basis/rotation sensitivity*) của các bộ tiền điều kiện đường chéo (*diagonal preconditioners*) đã được biết từ AdaGrad (`duchi2011adaptive`), phân tích cơ chế *sign-descent* (`balles2018dissecting`, `kunstner2023noise`), và **chứng minh tường minh cùng thí nghiệm trên hàm bậc hai 2D xoay** trong hai công trình hàng đầu năm 2025: **Xie et al. (ICLR 2025)** [`xie2025adam`] và **Zhang et al. (NeurIPS 2025)** [`zhang2025understanding`]. Do đó, bài báo CITA **trích dẫn đầy đủ** các công trình này và đặt đóng góp mới vào **định lượng tương tác tổng hợp $(\kappa, d, \theta/Q, \rho)$ trên 6–7 họ optimizer dưới ngân sách tuning công bằng $\to$ Bản đồ độ ổn định $S_A$ & Quy tắc lựa chọn kiểm chứng độc lập (RQ3)**.

> [!WARNING]
> **Ranh giới 2 — Tách bạch tuyệt đối Nhiễu Gaussian đẳng hướng (Khối 2) vs. Nhiễu Mini-batch thực tế (Khối 4):**  
> Văn liệu đã chứng minh nhiễu mini-batch thực tế trong mạng nơ-ron có tính **bất đẳng hướng** (*anisotropic*, hiệp phương sai thẳng hàng với Hessian — `zhu2019anisotropic`), **phụ thuộc trạng thái** (`wu2018how`) và có thể mang **đuôi nặng $\alpha$-stable** (*heavy-tailed*, $\alpha < 2$ — `simsekli2019tail`, `zhang2020why`). Vì vậy, mô hình nhiễu cộng đẳng hướng $\tilde{\mathbf{g}}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t,\; \boldsymbol{\xi}_t \sim \mathcal{N}(0, \sigma^2 I_d)$ ở Khối 2 **chỉ được định vị là công cụ chẩn đoán có kiểm soát** (*controlled diagnostic probe*) nhằm cô lập độ nhạy theo tỷ số tín hiệu/nhiễu $\rho$, **không đồng nhất** với nhiễu mini-batch; khả năng chuyển giao sang nhiễu mini-batch thật phải được kiểm chứng trực tiếp ở Khối 4.

> [!NOTE]
> **Ranh giới 3 — Định vị Quy tắc lựa chọn Optimizer (RQ3) là Giả thuyết Thực nghiệm cần kiểm chứng:**  
> Theo chuẩn mực *Algorithm Selection* (`kerschke2019automated`) và *AlgoPerf* (`dahl2023benchmarking`), quy tắc lựa chọn rút ra từ Bản đồ $S_A$ (Khối 3) được phát biểu như một **giả thuyết thực nghiệm có thể diễn giải** (*interpretable empirical hypothesis*), xây dựng hoàn toàn trên tập phát triển (*dev regimes*) và chỉ được khẳng định giá trị khi số liệu kiểm chứng trên tổ hợp *held-out* (tổng hợp + ML thật ở Khối 4) chứng minh hiệu quả cạnh tranh hoặc vượt trội so với *Single Best Solver* (Adam mặc định) và tuning chuẩn. Không đưa số liệu giả định trước khi hoàn tất thực nghiệm.

---

## 2. Phân Tích Chuyên Sâu 5 Chủ Đề Cốt Lõi (5 Advisor Themes)

### Chủ đề 1: Các Phương pháp Tối ưu Bậc nhất (*First-Order Optimization Methods*) — 10 tài liệu

* **Các bài tổng quan nền tảng:**
  * **Bottou, Curtis & Nocedal (2018)** [`bottou2018optimization`, *SIAM Review*]: Chuẩn mực toán học cho *Empirical Risk Minimization (ERM)* vs. *Expected Risk*, hội tụ GD/SGD dưới giả thiết $L$-smooth và $\mu$-strongly convex.
  * **Sun, Cao, Zhu & Zhao (2020)** [`sun2020survey`, *IEEE TCYB*]: Phân loại toàn diện các họ tối ưu bậc 0, bậc 1, bậc 2 trong ML và đánh đổi chi phí bộ nhớ/tính toán $O(d)$ vs. $O(d^2)$–$O(d^3)$.
* **Họ SGD & Gia tốc Động lượng (*Momentum Family*):**
  * **Robbins & Monro (1951)** [`robbins1951stochastic`, *Ann. Math. Stat.*]: Khai sinh *Stochastic Approximation* / SGD.
  * **Polyak (1964)** [`polyak1964some`, *USSR Comput. Math. Math. Phys.*]: *Heavy-Ball Momentum*, giảm dao động theo phương độ cong lớn và gia tốc hội tụ trên hàm lồi bậc hai.
  * **Nesterov (1983)** [`nesterov1983method`, *Soviet Math. Dokl.*]: *Nesterov Accelerated Gradient (NAG)* đạt tốc độ tối ưu $O(1/k^2)$ cho hàm lồi trơn.
  * **Sutskever, Martens, Dahl & Hinton (2013)** [`sutskever2013importance`, *ICML*]: Chứng minh tầm quan trọng sống còn của khởi tạo (*initialization*) kết hợp Polyak vs. NAG trong mạng sâu.
* **Họ Thích nghi Đường chéo (*Coordinate-wise Adaptive Family*):**
  * **Duchi, Hazan & Singer (2011)** [`duchi2011adaptive`, *JMLR*]: Đề xuất **AdaGrad** với tiền điều kiện đường chéo $\operatorname{diag}(G_t)^{-1/2}$ (đồng thời đã chỉ ra hạn chế phụ thuộc hệ cơ sở so với phiên bản toàn ma trận *full-matrix AdaGrad*).
  * **Tieleman & Hinton (2012)** [`tieleman2012rmsprop`, *Coursera Lecture 6.5*]: Đề xuất **RMSProp** dùng trung bình trượt hàm mũ (EMA) khắc phục suy giảm bước học quá sớm của AdaGrad.
  * **Kingma & Ba (2015)** [`kingma2015adam`, *ICLR*]: Đề xuất **Adam** kết hợp mô-men bậc 1, bậc 2 và hiệu chỉnh độ lệch khởi tạo (*initialization bias correction*). *Lưu ý toán học CITA:* phép chia $(1-\beta_1^t)$ chỉ loại bỏ độ lệch khởi tạo dưới giả thiết kỳ vọng gradient dừng ($\mathbb{E}[\mathbf{g}_k]=\boldsymbol{\mu}$), không đồng nghĩa ước lượng không chệch tức thời khi $\mathbf{x}_t$ di chuyển.
  * **Loshchilov & Hutter (2019)** [`loshchilov2019decoupled`, *ICLR*]: Chứng minh điều chuẩn $L_2$ không tương đương *weight decay* trong Adam và đề xuất **AdamW** — bắt buộc đưa vào Khối 4 trên bài toán ML thật.
* **Khoảng trống dẫn sang bài CITA:** Các bài gốc chứng minh hội tụ trong điều kiện lý tưởng riêng lẻ, chưa xây dựng bản đồ định lượng chung về độ ổn định hữu hạn (*finite-budget stability*) của cả 7 thuật toán khi hình học, phép xoay và nhiễu biến thiên đồng thời.

---

### Chủ đề 2: Hình học Bề mặt Mất mát, Số điều kiện & Không lồi (*Loss Landscape Geometry, Conditioning & Non-Convexity*) — 13 tài liệu

* **Nền tảng Lồi & Số điều kiện $\kappa$:**
  * **Boyd & Vandenberghe (2004)** [`boyd2004convex`, *Cambridge UP*] & **Bubeck (2015)** [`bubeck2015convex`, *FnT ML*]: Chuẩn hóa số điều kiện $\kappa = \lambda_{\max}/\lambda_{\min}$, chứng minh biên hội tụ $\eta < 2/\lambda_{\max}$ (lưu ý tại đúng $\eta = 2/\lambda_{\max}$ GD dao động tuần hoàn $(-1)^t$ không hội tụ) và tốc độ hội tụ $O(\kappa \log(1/\varepsilon))$ của GD vs. $O(\sqrt{\kappa}\log(1/\varepsilon))$ của gia tốc Nesterov.
* **Hình học Mạng Nơ-ron Sâu, Phổ Hessian & Edge of Stability:**
  * **Ruo-Yu Sun (2020)** [`sun2020optimization`, *JORSC*, bản nâng cấp chuẩn hóa từ bản arXiv 2019]: Tổng quan lý thuyết tối ưu cho Deep Learning — phân tích điểm yên ngựa (*saddle points*), cực tiểu cục bộ xấu, và cấu trúc kết nối cực tiểu (*mode connectivity*).
  * **Li, Xu, Taylor, Studer & Goldstein (2018)** [`li2018visualizing`, *NeurIPS*]: Đề xuất chuẩn hóa theo bộ lọc (*filter-wise normalization*) để trực quan hóa 2D/3D bề mặt mất mát; cho thấy *skip connections* làm mịn địa hình hỗn loạn và liên hệ độ phẳng cực tiểu (*flat minima*) với khả năng tổng quát hóa.
  * **Foret, Kleiner, Mobahi & Neyshabur (2021)** [`foret2021sharpness`, *ICLR*]: Mở rộng hướng hình học cực tiểu phẳng bằng **SAM (*Sharpness-Aware Minimization*)** giải bài toán min–max cục bộ (giữ làm ngữ cảnh mở rộng, trong khi bài báo tập trung phân tích 7 họ bậc nhất chuẩn).
  * **Ghorbani, Krishnan & Xiao (2019)** [`ghorbani2019investigation`, *ICML*]: Dùng *stochastic Lanczos quadrature* ước lượng mật độ phổ trị riêng Hessian trên ResNet/Inception-V3; phát hiện các **trị riêng ngoại lai lớn** (*isolated outlier eigenvalues*) gây điều kiện xấu nghiêm trọng và hút gradient vào không gian riêng đỉnh (BatchNorm làm giảm mạnh các outlier này) $\implies$ **biện minh trực tiếp** cho thiết kế phổ trị riêng *log-spaced* $\lambda_i = \kappa^{(i-1)/(d-1)}$ ở Khối 2!
  * **Cohen, Kaur, Li, Kolter & Talwalkar (2021)** [`cohen2021gradient`, *ICLR*]: Chứng minh hiện tượng *progressive sharpening* và **Edge of Stability (EoS)** — độ sắc nét $\lambda_{\max}$ tăng dần cho tới đúng ngưỡng ổn định bậc hai *Maximum Stable Sharpness (MSS)*:
    $$\mathrm{MSS}_{\text{GD}}(\eta) = \frac{2}{\eta}, \qquad \mathrm{MSS}_{\text{Polyak}}(\eta, \beta) = \frac{2 + 2\beta}{\eta}, \qquad \mathrm{MSS}_{\text{NAG}}(\eta, \beta) = \frac{2 + 2\beta}{\eta(1 + 2\beta)}.$$
    Trong mạng nơ-ron không lồi, GD không lập tức phân kỳ ở $2/\eta$ mà dao động không đơn điệu quanh biên ổn định — nền tảng trực tiếp để phân tích `Fig. 2` (`Learning rate × κ`) và giải thích khác biệt giữa hàm bậc hai (Khối 1–2) với mạng sâu (Khối 4).
* **Hệ thống Hàm Kiểm thử Không lồi Chuẩn cho Table 1 (6 tài liệu):**
  * **Jamil & Yang (2013)** [`jamil2013literature`, *IJMMNO*]: Khảo sát phân loại 175 hàm chuẩn theo 5 trục (liên tục, khả vi, khả tách biến, mở rộng theo $d$, đơn/đa cực trị). *(Cảnh báo kiểm toán nguyên gốc từ PDF `B_JamilYang2013`: bài khảo sát này **bỏ sót hàm Rastrigin** và **in nhầm `-0.02` thay vì `-0.2`** trong công thức Ackley #1, đồng thời gắn nhãn sai tính khả tách của Styblinski–Tang #144 $\implies$ Table 1 bắt buộc trích dẫn trực tiếp các nguồn nguyên gốc dưới đây song song với Jamil & Yang 2013!)*
  * **Rosenbrock (1960)** [`rosenbrock1960automatic`, *Computer Journal*]: Thung lũng hẹp cong dạng chuối (*banana valley*), tương tác phi tuyến mạnh (không tách biến, hướng độ cong chính tự xoay liên tục dọc đáy thung lũng).
  * **Rastrigin (1974)** [`rastrigin1974systems`, *Nauka*] & **Mühlenbein, Schomisch & Born (1991)** [`muhlenbein1991parallel`, *Parallel Computing*]: Dạng tổng quát $d$-chiều với lưới cực tiểu cục bộ dày đặc $O(10^d)$ chồng trên bao parabol lồi — kiểm tra sắc nét sự khác biệt giữa **đạt điểm dừng** vs. **đạt cực tiểu toàn cục**.
  * **Ackley (1987)** [`ackley1987connectionist`, *Kluwer*]: Miền ngoài gần phẳng (gradient rất nhỏ), nhiều sóng cosin cục bộ bao quanh phễu tâm rất dốc — thử thách cơ chế tái chuẩn hóa biên độ gradient của họ thích nghi.
  * **Styblinski & Tang (1990)** [`styblinski1990experiments`, *Neural Networks*]: Đa thức khả tách có chính xác $3^d$ điểm dừng ($2^d$ cực tiểu, $1$ toàn cục) — kiểm chứng độ nhạy khởi tạo đa cực trị.

---

### Chủ đề 3: Nhiễu Gradient & Ổn định Động lực học (*Gradient Noise & Dynamical Stability*) — 5 tài liệu

* **Şimşekli, Sagun & Gürbüzbalaban (2019)** [`simsekli2019tail`, *ICML*]: Phản bác giả thiết nhiễu mini-batch tuân theo phân phối chuẩn (CLT); dùng *Generalized CLT* chứng minh nhiễu gradient ngẫu nhiên (SGN) trong mạng sâu mang **đuôi nặng $\alpha$-stable** ($\alpha < 2$), dẫn tới phương trình SDE dẫn động bởi quá trình Lévy có bước nhảy giúp thoát khỏi cực tiểu hẹp.
* **Zhang, Karimireddy, Veit, Kim, Reddi, Kumar & Sra (2020)** [`zhang2020why`, *NeurIPS*]: So sánh trực tiếp phân phối chuẩn gradient giữa ResNet/ImageNet (gần Gaussian $\to$ SGD tốt) và BERT/Attention (đuôi nặng $\to$ SGD suy thoái/phân kỳ); chứng minh chặn dưới/trên *minimax* dưới nhiễu có mô-men bậc $\alpha \in (1, 2]$ và chỉ ra cơ chế cắt xén theo tọa độ (*coordinate-wise clipping*) tương đồng với RMSProp/Adam giúp triệt tiêu hệ số phụ thuộc chiều $d$.
* **Wu, Ma & E (2018)** [`wu2018how`, *NeurIPS*]: Xây dựng lý thuyết **ổn định động lực học tuyến tính** (*linear dynamical stability*) cho SGD quanh cực tiểu toàn cục; chứng minh độ ổn định bị chi phối đồng thời bởi **độ sắc nét (Hessian sharpness)** và **tính không đồng nhất gradient (*non-uniformity*)** thông qua tỷ số $\eta$ và kích thước lô $B$ $\implies$ trực tiếp tạo động lực cho Bản đồ độ ổn định `Fig. 2` (`LR × κ`) và `Fig. 3` (`LR × ρ`).
* **Zhu, Wu, Yu, Wu & Ma (2019)** [`zhu2019anisotropic`, *ICML*]: Chứng minh **nhiễu mini-batch SGD là bất đẳng hướng (*anisotropic*) và thẳng hàng với độ cong Hessian**, giúp thoát cực tiểu sắc nét nhanh hơn hẳn so với nhiễu Gaussian đẳng hướng (*isotropic Langevin noise*) cùng cường độ.
* **Kunstner, Chen, Lavington & Schmidt (2023)** [`kunstner2023noise`, *ICLR*]: Cầu nối quyết định giữa Chủ đề 3 và Chủ đề 4 — mở rộng kích thước lô tới **full-batch (triệt tiêu hoàn toàn nhiễu lấy mẫu)** trên MNIST, CIFAR-10 và Transformer (PTB, WikiText-2, SQuAD) và chứng minh khoảng cách SGD–Adam **vẫn tồn tại hoặc mở rộng khi không còn nhiễu**, đồng thời hành vi của Adam sát với **Sign Descent + Momentum**. Điều này khẳng định không thể giải thích lợi thế của Adam chỉ bằng nhiễu; cần cô lập đồng thời **hình học xác định ($\rho=0$)** và **nhiễu ($\rho>0$)**.

| Tiêu chí đối chiếu | Nhiễu Gaussian Nhân tạo (Khối 2 — Diagnostic Probe) | Nhiễu Mini-batch Thực tế (Khối 4 — Real ML Transfer) |
| :--- | :--- | :--- |
| **Cấu trúc hiệp phương sai** | Đẳng hướng (*isotropic*): $\Sigma = \sigma^2 I_d$ với $\sigma = \rho\|\nabla f(\mathbf{x}_0)\|_2/\sqrt{d}$ | Bất đẳng hướng (*anisotropic*), thẳng hàng độ cong Hessian (`zhu2019anisotropic`) |
| **Phụ thuộc trạng thái $\mathbf{x}_t$** | Độc lập trạng thái (cố định theo $\rho$ và $\mathbf{x}_0$) | Phụ thuộc mạnh vào $\mathbf{x}_t$ và kích thước lô $B$ (`wu2018how`) |
| **Độ nặng đuôi phân phối** | Gaussian chuẩn ($\alpha = 2$) | Có thể đuôi nặng $\alpha$-stable ($\alpha < 2$) trên kiến trúc sâu/attention (`simsekli2019tail`, `zhang2020why`) |
| **Vai trò khoa học trong bài CITA** | Cô lập độ nhạy SNR theo $(\kappa, d, \rho)$ để dựng bản đồ $S_A$ sạch | Kiểm chứng độc lập sự chuyển giao của hành vi ổn định & Quy tắc chọn trên dữ liệu thật |

---

### Chủ đề 4: Tính nhạy Phép xoay Hệ tọa độ & Tiền điều kiện Đường chéo (*Coordinate Rotation Sensitivity & Diagonal Preconditioning*) — 3 tài liệu mới (+ liên kết `duchi2011adaptive`, `kunstner2023noise`)

* **Balles & Hennig (2018)** [`balles2018dissecting`, *ICML*]: Giải phẫu bước cập nhật của Adam thành hai thành phần tách biệt: (1) **hướng cập nhật** bị chi phối bởi **dấu từng tọa độ** $\operatorname{sign}(g_{t,i})$ (nguồn gốc sự phụ thuộc trục tọa độ) và (2) **độ lớn bước** điều chỉnh theo phương sai tương đối (*SNR*). Đề xuất SVAG/M-SVAG chuyển phần điều chỉnh phương sai sang SGD để tránh méo hướng theo trục.
* **Xie, Mohamadi & Li (2025)** [`xie2025adam`, *ICLR 2025*]:
  * Chứng minh **Theorem 2.2**: SGD và AdaSGD (bước thích nghi vô hướng) có tính **đẳng biến qua phép xoay** (*rotation-equivariant*), trong khi Adam và SignGD chỉ **đẳng biến qua phép hoán vị trục** (*permutation-equivariant*), minh họa trực diện trên hàm bậc hai 2D xoay (Fig. 2).
  * Giới thiệu giả thiết **$\ell_\infty$-smoothness** và **blockwise $\Phi$-smoothness** chặn bởi chuẩn **$(1,1)$ của Hessian** $\|\nabla^2 L(\mathbf{x})\|_{1,1} = \sum_{i,j}|H_{ij}|$: khi trục riêng trùng hệ tọa độ chuẩn ($\theta=0^\circ$), $\|H\|_{1,1}$ nhỏ hơn nhiều so với $d\lambda_{\max}$; khi xoay hệ tọa độ ($\theta = 45^\circ$ hoặc $Q$ ngẫu nhiên), các phần tử ngoài đường chéo của $A = Q\Lambda Q^T$ bùng nổ làm phình $\|A\|_{1,1}$ và làm chậm Adam.
* **Zhang, Maes, Milligan, Jolicoeur-Martineau, Mitliagkas, Scieur, Lacoste-Julien & Guille-Escuret (2025)** [`zhang2025understanding`, *NeurIPS 2025* — **BÀI NEO BẮT BUỘC**]:
  * Định nghĩa tường minh *rotational equivariance* (**Definition 1**) và chứng minh **Proposition 1** (SGD-Momentum đẳng biến xoay, Adam không đẳng biến xoay), kèm minh họa hàm bậc hai 2D xoay (Fig. 2).
  * Thực nghiệm phép xoay trực giao ngẫu nhiên ở 4 mức phạm vi (*Global, Layer-wise, Input-wise, Output-wise*) trên **GPT-2 (124M)**, **ViT/S (22M)** và **ResNet-50**: xoay toàn cục làm chậm Adam **16% trên GPT-2** và **96% trên ViT/S** (ít ảnh hưởng trên ResNet-50), xoay *output-wise* không làm hại thậm chí cải thiện nhẹ GPT-2, còn xoay bằng **SVD** ($U^T G V$) giúp Adam **vượt trội cả hệ trục gốc**.
  * Kiểm định thực nghiệm và bác bỏ/chỉ ra hạn chế của 3 giả thiết phụ thuộc phép xoay phổ biến: (i) gradient chặn theo chuẩn $\ell_\infty$, (ii) Hessian chéo theo khối chặt (*strict block-diagonal Hessian*), và (iii) chuẩn $(1,1)$ của Xie et al. (2025) không giải thích được kết quả xoay *output-wise*.
  * Đề xuất đại lượng mới **tính bán trực giao có tỷ lệ của bước cập nhật lớp (*scaled semi-orthogonality*, đo qua hệ số biến thiên $\mathrm{CV}(s_i)$ của giá trị kỳ dị)** dự báo đơn điệu hiệu năng của Adam qua các phép xoay.

#### Phân ranh rõ ràng: Văn liệu đã chứng minh gì vs. Bài báo CITA đóng góp gì?

| Khía cạnh | Đã chứng minh trong Văn liệu (`duchi2011adaptive`, `xie2025adam`, `zhang2025understanding`) | Đóng góp chẩn đoán bổ sung của Bài báo CITA |
| :--- | :--- | :--- |
| **Bất biến / nhạy xoay cơ bản** | Đã chứng minh toán học (SGD-M đẳng biến xoay vs. Adam chỉ đẳng biến hoán vị) + minh họa 2D xoay | Kế thừa Khối 1 (`Fig. 1`) như điểm tựa kiểm chuẩn (*diagnostic baseline*), mở rộng đồng bộ trên **6–7 họ optimizer** (GD, Polyak, NAG, AdaGrad, RMSProp, Adam, AdamW) |
| **Tương tác đa biến $(\theta/Q \times \kappa \times d \times \rho)$** | Chủ yếu phân tích riêng từng yếu tố hoặc xoay trên mô hình lớn GPT-2/ViT/ResNet với Adam | Khảo sát giai thừa có kiểm soát: góc xoay $\theta \in [0^\circ, 90^\circ]$ & ma trận Haar $Q \in O(d)$ $\times$ $\kappa \in [1, 10^3]$ $\times$ $d \in [2, 100]$ $\times$ nhiễu $\rho \in [0, 0.2]$ |
| **Định lượng ổn định & Quy tắc chọn** | Chưa lập bản đồ tỷ lệ thành công $S_A$ dưới ngân sách tuning công bằng hay quy tắc chọn optimizer | Xây dựng **Bản đồ ổn định $S_A$** (`Fig. 2–4`) dưới ngân sách bằng nhau (20 cấu hình/optimizer) + **Quy tắc lựa chọn** kiểm chứng trên held-out & ML thật (kể cả Logistic Regression $L_2$ xoay đặc trưng $X \mapsto XQ$) |

---

### Chủ đề 5: Đánh giá Công bằng, Chỉ số Ổn định & Quy tắc Lựa chọn (*Fair Benchmarking, Stability Metrics & Optimizer Selection*) — 8 tài liệu

* **Tiến hóa chuẩn mực Đánh giá Công bằng Optimizer trong Deep Learning:**
  * **Schneider, Balles & Hennig (2019)** [`schneider2019deepobs`, *ICLR* — **DeepOBS**]: Bộ chuẩn mã nguồn mở đầu tiên cố định kiến trúc/dữ liệu cho optimizer, song bản gốc chỉ tinh chỉnh $\eta$ với siêu tham số mặc định.
  * **Choi, Shallue, Nado, Lee, Maddison & Dahl (2019)** [`choi2019empirical`, *arXiv:1910.05446*]: Hình thức hóa **hệ phân cấp bao hàm** ($\text{SGD} \subseteq \text{Momentum} \subseteq \text{Adam}$ khi cho phép $\epsilon, \beta_1, \beta_2$ biến thiên) và chứng minh thiết kế không gian tìm kiếm siêu tham số có thể đảo ngược hoàn toàn thứ hạng giữa SGD và Adam $\implies$ bắt buộc công bố tường minh siêu tham số nào được tune vs. cố định (Bảng 2) và chọn siêu tham số **chỉ trên tập validation**.
  * **Sivaprasad, Mai, Vogels, Jaggi & Fleuret (2020)** [`sivaprasad2020optimizer`, *ICML*]: Định nghĩa optimizer là cặp $(U_\Theta, p_\Theta)$ và đề xuất **Expected Validation Performance (EVP)** theo ngân sách tuning $B$; chứng minh dưới ngân sách hạn chế, độ rộng miền siêu tham số ổn định (*tunability*) quan trọng hơn điểm tối ưu sắc nét — giải hòa tranh luận giữa SGD và Adam.
  * **Schmidt, Schneider & Hennig (2021)** [`schmidt2021descending`, *ICML* — **Crowded Valley**]: Thực nghiệm $>50{,}000$ lượt chạy trên 15 optimizer $\times$ 8 tác vụ DeepOBS với 4 mức ngân sách (1, 25, 50, 75 cấu hình) và 10 seeds; khẳng định **không có optimizer thắng tuyệt đối trên mọi bài toán**, hiệu năng phụ thuộc mạnh vào đặc trưng tác vụ và Adam mặc định/tuned là baseline rất mạnh.
  * **Dahl et al. (2023)** [`dahl2023benchmarking`, *arXiv:2306.07179* — **MLCommons AlgoPerf**]: Chuẩn vàng đánh giá thuật toán huấn luyện theo *time-to-result* với quy tắc **External Tuning (đúng 20 thử nghiệm bán ngẫu nhiên/nghiên cứu, 5 nghiên cứu, chọn theo validation và chấm median trên test)**, bổ sung tác vụ biến thể *held-out* chống quá khớp bộ tối ưu, và **giữ nguyên 100% lần chạy thất bại** bằng chi phí $t = \infty$ quy về tích phân đường cong Dolan–Moré.
* **Chỉ số Ổn định, Kiểm chuẩn Liên tục & Lựa chọn Thuật toán:**
  * **Dolan & Moré (2002)** [`dolan2002benchmarking`, *Mathematical Programming*]: Khai sinh **Performance Profiles** $\rho_s(\tau)$ xử lý run thất bại bằng $r_{p,s} = \infty$ sao cho $\lim_{\tau\to\infty}\rho_s(\tau)$ chính là **tỷ lệ giải thành công (*reliability / success rate*)**, tách bạch hiệu suất (*efficiency*) và độ vững (*robustness*) $\implies$ nền tảng toán học trực tiếp cho chỉ số **$S_A$** và đồ thị Pareto ($S_A$ vs. `grad_evals`) của bài báo.
  * **Hansen, Auger, Ros, Mersmann, Tušar & Brockhoff (2021)** [`hansen2021coco`, *OMS* — **COCO/BBOB**]: Nền tảng chuẩn hóa hàm liên tục theo các trục hình học có kiểm soát — bao gồm **phép xoay trực giao ngẫu nhiên ($Q\Lambda Q^T$)**, **số điều kiện cao $\kappa$**, **đa cực trị**, **nhiễu**, và đo bằng **số lượt gọi hàm mục tiêu (*oracle evaluations*)** để loại trừ thiên lệch trục tọa độ.
  * **Kerschke, Hoos, Neumann & Trautmann (2019)** [`kerschke2019automated`, *Evolutionary Computation*]: Tổng quan chuẩn về **Automated Algorithm Selection** — ánh xạ đặc trưng bài toán $\mathcal{F}(x)$ sang danh mục bộ giải $\mathcal{A}$, đòi hỏi kiểm chứng nghiêm ngặt trên tập *held-out* so với **Single Best Solver (SBS)** (tương ứng Adam mặc định/tuned) và **Virtual Best Solver (VBS/Oracle)**.

#### Ánh xạ Giao thức từ Văn liệu vào Khung Đánh giá (Section III) của Bài CITA

| Thành phần Khung Đánh giá (Sec. III) | Cơ sở Văn liệu trực tiếp | Triển khai cụ thể trong Bài báo CITA |
| :--- | :--- | :--- |
| **Ngân sách tuning công bằng** | `sivaprasad2020optimizer`, `schmidt2021descending` (25), `dahl2023benchmarking` (20) | Cố định **20 cấu hình/optimizer** trên không gian chuẩn hóa (`Table 2`) |
| **Minh bạch không gian & phân cấp bao hàm** | `choi2019empirical`, `schmidt2021descending` | Khai báo rõ HP được tune vs. cố định ($\epsilon=10^{-8}$, lưới log $\eta$); kết luận gắn với ngân sách hữu hạn |
| **Tách Dev/Val và Held-out Test** | `choi2019empirical`, `dahl2023benchmarking`, `kerschke2019automated` | Dựng **Quy tắc chọn** trên dev/val; kiểm chứng độc lập trên tổ hợp $(\kappa,d,\rho,\theta)$ *held-out* & 4 bài ML thật (`Table 5`) |
| **Đo chi phí độc lập phần cứng** | `hansen2021coco`, `dahl2023benchmarking` | Ghi song song **`grad_evals`** (1 lượt/bước cho cả 7 optimizer) và `wall_time` |
| **Giữ 100% run thất bại & Thống kê phi tham số** | `dolan2002benchmarking`, `schmidt2021descending`, `dahl2023benchmarking` | Lưu đủ `converged=False`/`diverged=True` trong `raw_logs/`; báo cáo **$S_A$** (95% Wilson CI) & **Median/IQR** (95% Bootstrap CI) cùng Mean $\pm$ SD |

---

## 3. Ma Trận So Sánh: Công Trình Liên Quan vs. Bài Báo CITA của Nhóm

Ký hiệu: **✓** = Bao phủ có hệ thống / trọng tâm · **◐** = Bao phủ một phần (xem chú thích) · **✗** = Không nghiên cứu.

| Công trình / Nhóm nghiên cứu | Geometry ($\kappa$ / High-$d$) | Rotation ($R_\theta, Q$) | Controlled Noise ($\rho$) | Non-convex Multi-Init | Fair Equal Budget | Stability Maps ($S_A$) | Validated Selection Rule | Real ML Transfer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Boyd (2004) / Bubeck (2015)** [`boyd2004convex`, `bubeck2015convex`] | ✓ *(lý thuyết lồi)* | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Li et al. (2018) / Ghorbani et al. (2019)** [`li2018visualizing`, `ghorbani2019investigation`] | ◐ *(phổ Hessian DL)* | ✗ | ✗ | ◐ *(trực quan hóa)* | ✗ | ✗ | ✗ | ✓ *(ResNet/CNN)* |
| **Cohen et al. (2021) — Edge of Stability** [`cohen2021gradient`] | ✓ *(MSS vs. $\lambda_{\max}$)* | ✗ | ✗ *(full-batch)* | ◐ *(mạng sâu)* | ✗ | ✗ | ✗ | ✓ *(VGG/ResNet)* |
| **Şimşekli (2019) / Zhu (2019) / Wu (2018)** [`simsekli2019tail`, `zhu2019anisotropic`, `wu2018how`] | ◐ *(sharpness)* | ✗ | ◐ *(nhiễu SGD/Langevin)* | ◐ *(thoát cực tiểu)* | ✗ | ✗ | ✗ | ✓ *(SGD trên DL)* |
| **Zhang et al. (2020) — Attention Noise** [`zhang2020why`] | ✗ | ✗ | ◐ *(heavy-tailed)* | ✗ | ✗ | ✗ | ✗ | ✓ *(ResNet/BERT)* |
| **Kunstner et al. (2023) — Sign Descent** [`kunstner2023noise`] | ◐ *(sign geometry)* | ✗ | ◐ *(full vs. mini-batch)* | ✗ | ◐ *(LR grid)* | ✗ | ✗ | ✓ *(Vision/NLP)* |
| **Xie et al. (ICLR 2025) — $\ell_\infty$ Geometry** [`xie2025adam`] | ◐ *($\|H\|_{1,1}$)* | ✓ *(2D + GPT-2/ResNet)* | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ *(GPT-2/ResNet)* |
| **Zhang et al. (NeurIPS 2025) — Rotation** [`zhang2025understanding`] | ◐ *(semi-orthog.)* | ✓ *(2D + 4 kiểu xoay + SVD)* | ✗ | ✗ | ◐ *(tune Adam)* | ✗ | ✗ | ✓ *(GPT-2/ViT/RN50)* |
| **Choi et al. (2019)** [`choi2019empirical`] | ✗ | ✗ | ✗ | ✗ | ◐ *(high budget)* | ✗ | ✗ | ✓ *(7 bài DL)* |
| **Sivaprasad et al. (ICML 2020)** [`sivaprasad2020optimizer`] | ✗ | ✗ | ◐ *(1 hàm bậc 2 nhiễu)* | ✗ | ✓ *(EVP theo $B$)* | ◐ *(EVP 1D)* | ✗ | ✓ *(9 tác vụ DeepOBS)* |
| **Schmidt et al. (ICML 2021) — Crowded Valley** [`schmidt2021descending`] | ✗ | ✗ | ◐ *(1 hàm bậc 2 nhiễu)* | ✗ | ✓ *(4 ngân sách, 10 seeds)* | ◐ *(độ lệch seed)* | ✗ | ✓ *(8 tác vụ DeepOBS)* |
| **Dahl et al. (2023) — AlgoPerf** [`dahl2023benchmarking`] | ✗ | ✗ | ✗ | ✗ | ✓ *(20 trials, held-out)* | ◐ *(Dolan–Moré 1D)* | ✗ | ✓ *(8 tác vụ lớn)* |
| **Hansen et al. (2021) — COCO/BBOB** [`hansen2021coco`] | ✓ *($\kappa, d$)* | ✓ *($Q\Lambda Q^T$)* | ✓ *(nhiễu có kiểm soát)* | ✓ *(đa thực thể)* | ✓ *(oracle evals)* | ◐ *(ECDF 1D)* | ✗ | ✗ *(black-box/DFO)* |
| **Kerschke et al. (2019) — Algo. Selection** [`kerschke2019automated`] | ◐ *(ELA features)* | ◐ *(qua BBOB)* | ◐ *(tùy miền)* | ◐ *(BBOB)* | ✓ *(CV / held-out)* | ✗ | ✓ *(SAT/BBOB)* | ✗ *(không chuyên ML bậc 1)* |
| **Bài báo CITA của nhóm *(Our Work)*** | **✓** *($\kappa \in [1,10^3], d \in [2,100]$)* | **✓** *($R_\theta$, Haar $Q$, $X\mapsto XQ$)* | **✓** *($\rho \in [0, 0.2]$ chuẩn hóa $\sqrt{d}$)* | **✓** *(4 hàm $\times$ 25–30 init chung)* | **✓** *(20 configs/opt, val/test split)* | **✓** *(`LR×κ`, `LR×ρ`, `θ×κ`, Pareto)* | **✓\*** *(Giả thuyết RQ3 kiểm chứng độc lập)* | **✓** *(LR xoay, MLP, CNN, `EngageCLIP`)* |

*\*Ghi chú minh bạch cho hàng cuối:* Cột **Validated Selection Rule** là **mục tiêu thiết kế và kiểm chứng thực nghiệm ở RQ3** (so với Adam mặc định/SBS và tuning chuẩn trên tập *held-out* tổng hợp lẫn ML thật); mức độ hiệu quả cuối cùng sẽ được kết luận hoàn toàn dựa trên dữ liệu thực nghiệm ghi trong `results/raw_logs/` (Quy tắc Chất lượng #1 & #3).

---

## 4. Định Vị Khoảng Trống Nghiên Cứu (*Research Gap*) Theo RQ1–RQ3

Tổng hợp ma trận trên cho thấy văn liệu hiện tại bị **phân cực thành hai nhánh tách rời**: (a) nhánh **lý thuyết / chẩn đoán đơn nhân tố** (xét riêng $\kappa$-conditioning, độ sắc nét EoS, nhiễu đuôi nặng, hoặc tính nhạy xoay của Adam trên Transformer), và (b) nhánh **benchmark hộp đen quy mô lớn** (DeepOBS, Crowded Valley, AlgoPerf) khẳng định thứ hạng phụ thuộc bài toán nhưng trộn lẫn hình học, độ xoay và nhiễu nên không đưa ra được quy tắc chẩn đoán tường minh. Trong khi đó, COCO và *Algorithm Selection* lại tập trung vào tối ưu hộp đen không đạo hàm (*derivative-free*) hoặc tổ hợp.

Bài báo CITA lấp khoảng trống giao điểm này theo đúng 3 câu hỏi nghiên cứu:

1. **Khoảng trống 1 $\to$ RQ1 (Hình học, Số chiều & Không lồi):** Chưa có khung chẩn đoán đồng nhất so sánh cả 6–7 họ optimizer bậc nhất chuẩn xuyên suốt từ phổ trị riêng kiểm soát $(\kappa \in [1, 10^3],\; d \in [2, 100])$ sang 4 địa hình không lồi bổ sung lẫn nhau (Rosenbrock, Rastrigin, Ackley, Styblinski–Tang với 25–30 khởi tạo dùng chung) mà tách rõ **tỷ lệ đạt điểm dừng** vs. **tỷ lệ đạt cực tiểu toàn cục** và giữ lại mọi lần chạy thất bại.
   * *Ánh xạ triển khai:* Khối 2 & Khối 3 $\to$ `Table 1`, `Table 3`, `Table 4`, `Fig. 2`.
2. **Khoảng trống 2 $\to$ RQ2 (Tương tác Nhiễu $\rho$ $\times$ Phép xoay $R_\theta, Q$ dưới Ngân sách Công bằng):** Dù `xie2025adam` và `zhang2025understanding` đã chứng minh tính nhạy xoay của Adam, chưa có nghiên cứu nào định lượng đồng thời tác động tương tác giữa **góc xoay/xoay trực giao ngẫu nhiên**, **số điều kiện $\kappa$**, và **mức nhiễu Gaussian kiểm soát $\rho$** trên toàn bộ các họ Momentum và Adaptive dưới **ngân sách tuning công bằng (20 cấu hình)**, đồng thời tách bạch rành mạch nhiễu Gaussian đẳng hướng với nhiễu mini-batch bất đẳng hướng khi chuyển sang ML thật.
   * *Ánh xạ triển khai:* Khối 1, Khối 2 & Khối 4a (Logistic Regression $L_2$ xoay $X \mapsto XQ$) $\to$ `Fig. 1`, `Fig. 3`, `Fig. 4`, `Table 3`.
3. **Khoảng trống 3 $\to$ RQ3 (Bản đồ Độ ổn định $S_A$ & Quy tắc Lựa chọn Kiểm chứng Độc lập):** Các benchmark lớn chỉ xuất ra bảng xếp hạng hoặc đường cong 1D theo bài toán hộp đen. Bài báo đề xuất **Bản đồ độ ổn định 2D ($S_A$)** trên các lát cắt (`LR × κ`, `LR × ρ`, `θ × κ` + Pareto $S_A$ vs. `grad_evals`) để làm lộ rõ *vùng hoạt động an toàn* của từng họ thuật toán, từ đó xây dựng **Quy tắc lựa chọn Optimizer theo đặc trưng hình học–nhiễu** (định vị như giả thuyết thực nghiệm dựng trên dev) và kiểm chứng độc lập trên các tổ hợp tổng hợp *held-out* cùng 4 bài toán ML thật (Logistic Regression xoay, MLP MNIST/Fashion-MNIST, Small CNN CIFAR-10, và Case Study `EngageCLIP-Concept`) đối chiếu với Adam mặc định và tuning chuẩn.
   * *Ánh xạ triển khai:* Khối 3 & Khối 4 $\to$ `Table 2`, `Table 5`, `Fig. 2–4`.

---

## 5. Kiểm Toán Tái Sử Dụng 18 Tài Liệu Giữa Kỳ & Danh Mục PDF Lưu Trữ

### 5.1. Quyết định giữ / chuẩn hóa / cắt bỏ từ `paper/references.bib` (18 bài cũ $\to$ 15 bài giữ)

| Hành động | Số lượng | Danh sách BibTeX Keys & Chỉnh sửa Metadata đã thực hiện trong `conference_paper/paper/references.bib` |
| :--- | :---: | :--- |
| **GIỮ & NÂNG CẤP METADATA** | **15** | `bottou2018optimization` (+DOI), `sun2020survey` (xác minh tác giả thứ 3 Han Zhu +DOI), **`sun2020optimization`** (*nâng cấp* từ `sun2019optimization` arXiv lên bài báo chuẩn JORSC 2020, Vol. 8(2):249–294, DOI `10.1007/s40305-020-00309-6`), `boyd2004convex` (+DOI), `bubeck2015convex` (sửa trang `231--358` +DOI), `robbins1951stochastic` (+DOI), `polyak1964some` (+DOI), `nesterov1983method`, `sutskever2013importance` (+PMLR Vol. 28 No. 3), `duchi2011adaptive`, `tieleman2012rmsprop` (xóa các trường `volume/number/pages` không có thực), `kingma2015adam` (+arXiv `1412.6980`), `loshchilov2019decoupled` (+OpenReview/arXiv), `foret2021sharpness` (+OpenReview/arXiv, giữ để dẫn ngữ cảnh *flat minima*), `styblinski1990experiments` (+DOI). |
| **CẮT BỎ (TRIM)** | **3** | `ruder2016overview` (bài arXiv dạng blog, dư thừa bên cạnh Bottou 2018 & Sun et al. 2020 đã bình duyệt), `rumelhart1986learning` (phần ôn tập Chain Rule/Backprop đã cắt khỏi bài CITA), `cauchy1847methode` (trích dẫn lịch sử không cần thiết cho bài hội nghị 12 trang). |

### 5.2. Danh mục 10 PDF Mở Mới Tải (`conference_paper/references/`)

Tất cả 10 tệp PDF đều đã kiểm tra hợp lệ (`%PDF-1.x`, dung lượng đầy đủ), bổ sung trực tiếp vào 11 tệp PDF nền tảng ở thư mục `references/`:

| Mã nhánh | Tên tệp PDF trong `conference_paper/references/` | Công trình tương ứng & BibTeX Key | Dung lượng | Chủ đề chính |
| :---: | :--- | :--- | :---: | :--- |
| **R1** | `R_NeurIPS2025_Adam_Rotation.pdf` | Zhang et al. (**NeurIPS 2025**) — `zhang2025understanding` | 6.95 MB | Tính nhạy xoay của Adam, SVD rotation, phản biện giả thiết |
| **R2** | `R_ICLR2025_Adam_Linf_Geometry.pdf` | Xie, Mohamadi & Li (**ICLR 2025**) — `xie2025adam` | 946 KB | Đẳng biến xoay vs. hoán vị, $\ell_\infty$-smoothness, chuẩn $(1,1)$ |
| **R3** | `R_ICLR2023_SignDescent_Adam.pdf` | Kunstner et al. (**ICLR 2023**) — `kunstner2023noise` | 3.12 MB | Full-batch SGD vs. Adam, cơ chế Sign Descent + Momentum |
| **R4** | `R_ICLR2021_EdgeOfStability.pdf` | Cohen et al. (**ICLR 2021**) — `cohen2021gradient` | 8.30 MB | Progressive sharpening & Edge of Stability ($2/\eta$, MSS) |
| **R5** | `R_NeurIPS2020_Adaptive_Attention_Noise.pdf` | Zhang et al. (**NeurIPS 2020**) — `zhang2020why` | 689 KB | Nhiễu đuôi nặng trên Attention, chặn minimax & ACClip |
| **B1** | `B_Choi2019_EmpiricalComparisons.pdf` | Choi et al. (2019) — `choi2019empirical` | 645 KB | Phân cấp bao hàm & thiên lệch không gian tìm kiếm HP |
| **B2** | `B_Sivaprasad2020_OptimizerBenchmarkingTuning.pdf` | Sivaprasad et al. (**ICML 2020**) — `sivaprasad2020optimizer` | 583 KB | Expected Validation Performance (EVP) theo ngân sách $B$ |
| **B3** | `B_Schmidt2021_CrowdedValley.pdf` | Schmidt, Schneider & Hennig (**ICML 2021**) — `schmidt2021descending` | 483 KB | Benchmark 15 optimizer / >50k runs, không có người thắng tuyệt đối |
| **B4** | `B_Dahl2023_AlgoPerf.pdf` | Dahl et al. (2023) — `dahl2023benchmarking` | 1.37 MB | MLCommons AlgoPerf (20-trial External Tuning, held-out, $t=\infty$) |
| **B5** | `B_JamilYang2013_BenchmarkFunctions.pdf` | Jamil & Yang (2013) — `jamil2013literature` | 347 KB | Phân loại 175 hàm chuẩn không lồi (+ lưu ý lỗi in Ackley / thiếu Rastrigin) |
