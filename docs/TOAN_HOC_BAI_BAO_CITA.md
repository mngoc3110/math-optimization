# Sổ Tay Toàn Bộ Kiến Thức Toán Học Cho Bài Báo Hội Nghị CITA

**Tên bài báo:** *Geometry and Noise-Aware Analysis of First-Order Optimization Methods for Machine Learning*  
**Mục đích file này:** Gom toàn bộ công thức, định nghĩa, bổ đề và lưu ý toán học cần dùng cho cả **4 Khối thực nghiệm** và **bài báo Springer LNCS/CCIS (CITA)** vào một chỗ duy nhất để bạn tra cứu trước — phần giảng trực quan từng mảng sẽ đi theo cuốn chiếu khi làm từng Khối.

---

## 0. Đính chính 4 điểm toán học quan trọng so với báo cáo giữa kỳ cũ

1. **Biên hội tụ của GD tại đúng $\eta = \frac{2}{\lambda_{\max}}$:**
   * Với $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^T A \mathbf{x}$ ($A \succ 0$, trị riêng $0 < \lambda_{\min} \le \dots \le \lambda_{\max}$):
     * $0 < \eta \le \frac{1}{\lambda_{\max}}$: mọi hệ số co $1 - \eta\lambda_i \in [0, 1) \Rightarrow$ hội tụ đơn điệu.
     * $\frac{1}{\lambda_{\max}} < \eta < \frac{2}{\lambda_{\max}}$: một số thành phần đổi dấu nhưng $|1 - \eta\lambda_i| < 1 \Rightarrow$ dao động tắt dần, **vẫn hội tụ** với mọi $\mathbf{x}_0$.
     * **Tại đúng biên $\eta = \frac{2}{\lambda_{\max}}$:** thành phần theo vector riêng ứng với $\lambda_{\max}$ có hệ số co $1 - \eta\lambda_{\max} = -1 \Rightarrow \tilde{x}_{\max, t} = (-1)^t \tilde{x}_{\max, 0}$ (**dao động vĩnh viễn / không hội tụ**, không nhất thiết phân kỳ ra $\infty$!).
     * **$\eta > \frac{2}{\lambda_{\max}}$:** $|1 - \eta\lambda_{\max}| > 1 \Rightarrow$ **phân kỳ** theo cấp số nhân (nếu $\tilde{x}_{\max, 0} \ne 0$).
2. **Giả thiết dừng (*stationarity*) của Bias Correction trong Adam:**
   * Từ $\mathbf{m}_t = (1 - \beta_1)\sum_{k=1}^t \beta_1^{t-k}\mathbf{g}_k$, lấy kỳ vọng:
     $$\mathbb{E}[\mathbf{m}_t] = (1 - \beta_1)\sum_{k=1}^{t}\beta_1^{t-k}\mathbb{E}[\mathbf{g}_k].$$
   * Chỉ khi **kỳ vọng gradient không đổi theo thời gian** ($\mathbb{E}[\mathbf{g}_k] = \boldsymbol{\mu},\; \forall k \le t$) thì mới rút được $\mathbb{E}[\mathbf{m}_t] = (1 - \beta_1^t)\boldsymbol{\mu} \implies \mathbb{E}[\hat{\mathbf{m}}_t] = \boldsymbol{\mu}$.
   * Trong thực tế tối ưu hóa, $\mathbf{x}_t$ di chuyển nên $\mathbb{E}[\mathbf{g}_k]$ **thay đổi theo thời gian** $\Rightarrow$ phép chia $(1 - \beta_1^t)$ là **hiệu chỉnh độ lệch khởi tạo** (*initialization bias correction*), **không đồng nghĩa** với ước lượng không chệch tức thời!
3. **Gradient nhỏ $\ne$ Cực tiểu:**
   * Điều kiện $\|\nabla f(\mathbf{x}_t)\|_2 < \varepsilon$ chỉ xác nhận **điểm dừng gần đúng** (có thể là cực tiểu cục bộ, điểm yên ngựa, hoặc vùng phẳng).
   * Trên hàm tổng hợp phải dùng **gradient chính xác** (không dùng gradient nhiễu để dừng!) kết hợp **relative objective gap**:
     $$\Delta_{\text{rel}}(\mathbf{x}_t) = \frac{f(\mathbf{x}_t) - f^*}{\max\big(1,\, |f^*|\big)} \quad \text{hoặc} \quad \frac{f(\mathbf{x}_t) - f^*}{f(\mathbf{x}_0) - f^*},$$
     và kiểm tra **trị riêng Hessian** / khoảng cách $\|\mathbf{x}_t - \mathbf{x}^*\|_2$ để phân biệt cực tiểu toàn cục, cực tiểu cục bộ và điểm yên ngựa.
4. **Tính nhạy phép xoay của Adam không phải phát hiện mới:**
   * Đã được phân tích trong văn liệu (kể cả NeurIPS 2025: *Understanding Adam Requires Better Rotation Dependent Assumptions*). Cần trích dẫn đúng và đặt đóng góp vào **tương tác tổng hợp (hình học $\times$ xoay $\times$ nhiễu $\times$ ngân sách tuning) $\to$ bản đồ ổn định $S_A$ & quy tắc lựa chọn**.

---

## 1. Toán học Khối 1 — Phép xoay hệ tọa độ & Tính đẳng biến xoay

### 1.1. Ma trận xoay trực giao 2D ($R_\theta$)
Với góc xoay $\theta \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ, 60^\circ, 90^\circ\}$:
$$R_\theta = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}, \qquad R_\theta^T R_\theta = R_\theta R_\theta^T = I_2, \qquad \det(R_\theta) = 1.$$
Họ hàm bậc hai 2D xoay với cùng số điều kiện $\kappa$ (giữ nguyên trị riêng $\{1, \kappa\}$, chỉ xoay hướng 2 vector riêng):
$$f_{\kappa, \theta}(\mathbf{x}) = \frac{1}{2}\mathbf{x}^T A_{\kappa, \theta}\mathbf{x}, \qquad A_{\kappa, \theta} = R_\theta \operatorname{diag}(1, \kappa) R_\theta^T, \qquad \nabla f_{\kappa, \theta}(\mathbf{x}) = A_{\kappa, \theta}\mathbf{x}.$$

### 1.2. Bổ đề Tính đẳng biến qua phép xoay (*Rotational Equivariance*)
* **Với GD và Momentum (Polyak, NAG):** Giả sử ta xoay đồng bộ bài toán ($A \mapsto QAQ^T$), điểm khởi tạo ($\mathbf{x}_0 \mapsto Q\mathbf{x}_0$), trạng thái vận tốc ($\mathbf{v}_0 \mapsto Q\mathbf{v}_0$) và nhiễu ($\xi_t \mapsto Q\xi_t$) với ma trận trực giao $Q^T Q = I$. Khi đó:
  $$\nabla \tilde{f}(Q\mathbf{x}) = (QAQ^T)(Q\mathbf{x}) = Q(A\mathbf{x}) = Q\nabla f(\mathbf{x}).$$
  Bằng quy nạp theo $t$, quỹ đạo sinh ra thỏa $\tilde{\mathbf{x}}_t = Q\mathbf{x}_t$ và $\tilde{f}(\tilde{\mathbf{x}}_t) = f(\mathbf{x}_t)$ tại **mọi bước $t$** (bất biến tuyệt đối với phép xoay hệ tọa độ!).
* **Với AdaGrad, RMSProp, Adam (Thích nghi theo từng tọa độ):** Vì phép bình phương theo từng phần tử $(\mathbf{g}_t \odot \mathbf{g}_t)$ và phép chia $\frac{1}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}$ tác động lên **đường chéo của hệ trục chuẩn**, mà $(Q\mathbf{g}_t) \odot (Q\mathbf{g}_t) \ne Q(\mathbf{g}_t \odot \mathbf{g}_t)$ nói chung $\implies$ các thuật toán thích nghi đường chéo **không đẳng biến qua phép xoay**! Cụ thể khi $\theta = 45^\circ$, hai trục riêng trộn đều vào cả $x$ và $y$, khiến bộ tiền điều kiện đường chéo (*diagonal preconditioner*) mất khả năng tách riêng hai độ cong $1$ và $\kappa$.

---

## 2. Toán học Khối 2 — Hàm bậc hai đa chiều & Mô hình nhiễu Gaussian

### 2.1. Tổng quát hóa hàm lồi lên $d$ chiều
$$f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^T A \mathbf{x}, \qquad A = Q \Lambda Q^T, \qquad Q^T Q = I_d, \qquad \mathbf{x} \in \mathbb{R}^d.$$
* **Số chiều:** $d \in \{2, 10, 50, 100\}$; **Số điều kiện:** $\kappa \in \{1, 10, 100, 1000\}$.
* **Kiểm soát phổ trị riêng $\Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_d)$ theo cấp số nhân (*log-spaced*):**
  $$\lambda_i = \kappa^{\frac{i - 1}{d - 1}}, \qquad i = 1, 2, \dots, d \quad (\text{suy ra } \lambda_1 = 1,\; \lambda_d = \kappa).$$
* **Sinh ma trận trực giao ngẫu nhiên $Q$ bằng phân rã QR:** Lấy ma trận $G \in \mathbb{R}^{d \times d}$ có các phần tử $G_{ij} \overset{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$, phân rã $G = Q R$ (chuẩn hóa dấu đường chéo của $R$ dương để $Q$ phân bố đều theo độ đo Haar trên nhóm trực giao $O(d)$). Lưu đối chứng $Q = I_d$.
* **Chuẩn hóa điểm khởi tạo:** $\|\mathbf{x}_0 - \mathbf{x}^*\|_2 = 1$ (khi xoay bằng $Q$, biến đổi $\mathbf{x}_0^{(Q)} = Q\mathbf{x}_0$ để khoảng cách và giá trị ban đầu $f(\mathbf{x}_0)$ giữ nguyên tuyệt đối).

### 2.2. Mô hình nhiễu gradient Gaussian có kiểm soát
$$\tilde{\mathbf{g}}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t, \qquad \boldsymbol{\xi}_t \sim \mathcal{N}(0, \sigma^2 I_d).$$
Chọn độ lệch chuẩn nhiễu tương đối theo mức $\rho \in \{0,\; 0.01,\; 0.05,\; 0.1,\; 0.2\}$:
$$\sigma = \frac{\rho\,\|\nabla f(\mathbf{x}_0)\|_2}{\sqrt{d}}.$$
* **Ý nghĩa toán học của hệ số $\frac{1}{\sqrt{d}}$:** Vì $\mathbb{E}[\|\boldsymbol{\xi}_t\|_2^2] = \sum_{i=1}^{d} \mathbb{E}[\xi_{t,i}^2] = d\sigma^2$, thay $\sigma$ vào ta được:
  $$\sqrt{\mathbb{E}\big[\|\boldsymbol{\xi}_t\|_2^2\big]} = \sqrt{d}\,\sigma = \rho\,\|\nabla f(\mathbf{x}_0)\|_2.$$
  Nhờ đó, độ lớn chuẩn Euclid trung bình của vector nhiễu luôn đúng bằng $\rho$ lần chuẩn gradient ban đầu, **độc lập với số chiều $d$**!
* **Lưu ý:** Đây là nhiễu cộng đẳng hướng (*synthetic isotropic Gaussian noise*), khác với nhiễu mini-batch phụ thuộc trạng thái $\mathbf{x}_t$ trong ML thực tế (sẽ kiểm chứng chuyển giao ở Khối 4).

---

## 3. Toán học Khối 3 — 4 Hàm không lồi, 7 Thuật toán & Bản đồ $S_A$

### 3.1. Bốn hàm kiểm thử không lồi tổng quát trong $\mathbb{R}^d$

| Hàm | Công thức $f(\mathbf{x})$ trong $\mathbb{R}^d$ | Miền khởi tạo chuẩn | Cực tiểu toàn cục $(\mathbf{x}^*, f^*)$ | Đặc trưng địa hình |
| :--- | :--- | :---: | :---: | :--- |
| **Rosenbrock** | $\sum_{i=1}^{d-1}\big[100(x_{i+1} - x_i^2)^2 + (1 - x_i)^2\big]$ | $[-2, 2]^d$ | $\mathbf{x}^* = (1,\dots,1)^T,\; f^* = 0$ | Thung lũng cong hẹp dạng chuối, biến tương tác phi tuyến mạnh |
| **Rastrigin** | $10d + \sum_{i=1}^{d}\big[x_i^2 - 10\cos(2\pi x_i)\big]$ | $[-5.12, 5.12]^d$ | $\mathbf{x}^* = \mathbf{0},\; f^* = 0$ | Dày đặc cực tiểu cục bộ xếp lưới tuần hoàn |
| **Ackley** | $-20\exp\!\Big(-0.2\sqrt{\frac{1}{d}\sum x_i^2}\Big) - \exp\!\Big(\frac{1}{d}\sum \cos(2\pi x_i)\Big) + 20 + e$ | $[-5, 5]^d$ | $\mathbf{x}^* = \mathbf{0},\; f^* = 0$ | Miền ngoài gần phẳng, nhiều sóng dao động cục bộ quanh phễu tâm |
| **Styblinski–Tang** | $\frac{1}{2}\sum_{i=1}^{d}(x_i^4 - 16x_i^2 + 5x_i)$ | $[-5, 5]^d$ | $x_i^* \approx -2.903534,\; f^* \approx -39.166166\,d$ | Tách biến, có đúng $3^d$ điểm dừng (gồm $2^d$ cực tiểu, $1$ toàn cục) |

*(Lưu ý: Trên hàm không lồi, ma trận Hessian $H(\mathbf{x})$ thay đổi theo vị trí nên không có số điều kiện toàn cục cố định; nếu báo cáo $\kappa(H(\mathbf{x}^*))$ phải ghi rõ điểm đánh giá và điều kiện $H(\mathbf{x}^*) \succ 0$.)*

### 3.2. Công thức 7 thuật toán tối ưu bậc nhất trong bộ Benchmark
Ký hiệu $\tilde{\mathbf{g}}_t$ là gradient (chính xác hoặc có nhiễu / mini-batch) ở bước $t$:
1. **GD / SGD:** $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\tilde{\mathbf{g}}_t$.
2. **Polyak Momentum:** $\mathbf{v}_{t+1} = \beta\mathbf{v}_t + \tilde{\mathbf{g}}_t,\quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\mathbf{v}_{t+1}$.
3. **Nesterov Accelerated Gradient (NAG — nhìn trước):**
   $$\tilde{\mathbf{g}}_t^{\text{look}} = \nabla f(\mathbf{x}_t - \eta\beta\mathbf{v}_t) + \boldsymbol{\xi}_t, \qquad \mathbf{v}_{t+1} = \beta\mathbf{v}_t + \tilde{\mathbf{g}}_t^{\text{look}}, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\mathbf{v}_{t+1}.$$
   *(Hoặc dạng chuẩn PyTorch tương đương không cần gọi thêm gradient: vẫn chỉ tốn đúng **1 lượt đánh giá gradient mỗi bước**!)*
4. **AdaGrad:** $\mathbf{G}_t = \mathbf{G}_{t-1} + (\tilde{\mathbf{g}}_t \odot \tilde{\mathbf{g}}_t),\quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\tilde{\mathbf{g}}_t}{\sqrt{\mathbf{G}_t} + \epsilon}$.
5. **RMSProp:** $\mathbf{s}_t = \beta_2\mathbf{s}_{t-1} + (1 - \beta_2)(\tilde{\mathbf{g}}_t \odot \tilde{\mathbf{g}}_t),\quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\tilde{\mathbf{g}}_t}{\sqrt{\mathbf{s}_t} + \epsilon}$.
6. **Adam:** $\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\tilde{\mathbf{g}}_t$, $\mathbf{s}_t = \beta_2\mathbf{s}_{t-1} + (1-\beta_2)(\tilde{\mathbf{g}}_t\odot\tilde{\mathbf{g}}_t)$, $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}$, $\hat{\mathbf{s}}_t = \frac{\mathbf{s}_t}{1-\beta_2^t}$, $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}$.
7. **AdamW (dùng trên bài toán ML có *weight decay* $\lambda_{\text{wd}}$):**
   $$\mathbf{x}_{t+1} = (1 - \eta\lambda_{\text{wd}})\mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}$$
   *(tách riêng suy giảm trọng số $\lambda_{\text{wd}}\mathbf{x}_t$ khỏi phép chia $\sqrt{\hat{\mathbf{s}}_t}$ thay vì cộng vào gradient như $L_2$ trong Adam gốc).*

### 3.3. Chỉ số Độ ổn định ($S_A$) & Thống kê đánh giá
* **Tỷ lệ chạy thành công (*Success Rate*):**
  $$S_A = \frac{N_{\text{thành công}}}{N_{\text{tổng số}}} \in [0, 1].$$
  Một lần chạy được tính là **thành công** khi thỏa đồng thời: (i) không phân kỳ ($\|\mathbf{x}_t\|_2$ hữu hạn, không `NaN`/`Inf`, không vượt biên cắt); và (ii) đạt ngưỡng relative objective gap $\Delta_{\text{rel}}(\mathbf{x}_t) \le \tau$ (vd $\tau = 10^{-6}$ khi không nhiễu, hoặc $\tau = 10^{-2}$ khi có nhiễu) trong ngân sách tối đa $T$ lượt gọi gradient.
* **Thống kê bắt buộc cho dữ liệu lệch / có run thất bại:**
  * Báo cáo **Mean ± SD** (khi phân bố đối xứng) hoặc **Median & IQR ($Q_{75} - Q_{25}$)** (khi có ngoại lai hoặc run chạm trần ngân sách $T$), kèm **95% Bootstrap Confidence Interval** (hoặc Wilson CI cho tỷ lệ $S_A$).

---

## 4. Toán học Khối 4 — Bài toán Học máy & Phép xoay đặc trưng

### 4.1. Logistic Regression với $L_2$ bất biến qua phép xoay đặc trưng
Với ma trận đặc trưng chuẩn hóa $X \in \mathbb{R}^{N \times p}$, nhãn $y_i \in \{0, 1\}$ (hoặc đa lớp Softmax Cross-Entropy) và hệ số điều chuẩn $\lambda_{\text{reg}} > 0$:
$$\mathcal{L}(\mathbf{w}, b) = \frac{1}{N}\sum_{i=1}^{N}\log\Big(1 + \exp\big(-y_i'(\mathbf{w}^T\mathbf{x}_i + b)\big)\Big) + \frac{\lambda_{\text{reg}}}{2}\|\mathbf{w}\|_2^2.$$
* **Kiểm chứng bất biến xoay:** Khi xoay toàn bộ đặc trưng $X \mapsto \tilde{X} = X Q$ (với $Q^T Q = I_p$) và xoay trọng số khởi tạo $\mathbf{w}_0 \mapsto \tilde{\mathbf{w}}_0 = Q^T\mathbf{w}_0$:
  1. Tích vô hướng giữ nguyên: $\tilde{\mathbf{w}}^T(Q^T\mathbf{x}_i) = \mathbf{w}^T Q Q^T \mathbf{x}_i = \mathbf{w}^T\mathbf{x}_i$.
  2. Số hạng điều chuẩn $L_2$ giữ nguyên: $\|Q^T\mathbf{w}\|_2^2 = \mathbf{w}^T Q Q^T \mathbf{w} = \|\mathbf{w}\|_2^2$ *(chú ý: dùng $L_2$, KHÔNG dùng $L_1$ vì chuẩn $L_1$ không bất biến qua phép xoay!)*.
  * Do đó bài toán tối ưu trước và sau xoay là **đẳng cấu hoàn toàn về mặt toán học** — mọi sai khác về tốc độ hội tụ giữa trước và sau xoay là bằng chứng thực nghiệm trực tiếp cho tính nhạy hệ tọa độ của optimizer (Adam/AdaGrad vs. SGD/Momentum)!

### 4.2. Mạng nơ-ron (MLP, Small CNN) & Case Study `EngageCLIP-Concept`
* **MLP (MNIST / Fashion-MNIST) & Small CNN (CIFAR-10):** Cố định kiến trúc, phân hoạch `train / val / test`, cùng trọng số khởi tạo (theo từng seed trong 5 seeds), cùng *batch size*, cùng lịch học (*LR schedule*) và cùng ngân sách tuning (chọn siêu tham số **chỉ trên validation**, báo cáo đánh giá cuối trên **test**).
* **Case Study Tầng 2 (`MoTIFTemporalHead` của `EngageCLIP-Concept`):** Chạy trên đặc trưng khái niệm đã trích xuất (tối ưu đầu phân loại `CE + Ordinal EMD + L1/L2` nhẹ trên GPU), dùng làm bài toán thực tế độc lập để kiểm chứng **Quy tắc chọn Optimizer** rút ra từ Khối 3.
