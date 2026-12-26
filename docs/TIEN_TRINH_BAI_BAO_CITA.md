# Tiến Trình Thống Nhất Toàn Bộ Bài Báo Hội Nghị CITA

**Tên bài báo:** *Geometry and Noise-Aware Analysis of First-Order Optimization Methods for Machine Learning*  
**Hội nghị đích:** **CITA** (`https://cita-conf.org/menu/17`) — Chuỗi kỷ yếu **Springer LNCS/CCIS (`llncs`, 1 cột, tối đa 12 trang tiếng Anh)**.  
**Nhóm tác giả:** Nguyễn Lê Minh Ngọc (Lead) · Phạm Võ Phương Nam · Nguyễn Ngọc Diệu Hương  
**Tài nguyên tính toán:** Máy cục bộ + **GPU Colab / Kaggle** (đủ chạy trọn bộ Khối 4 kể cả CIFAR-10 và Case Study Tầng 2 `EngageCLIP-Concept`).

---

## 1. Thống nhất Phạm vi & Sản phẩm cuối cùng (Deliverables)

### A. 3 Câu hỏi Nghiên cứu (RQ1–RQ3)
* **RQ1 (Hình học):** Số điều kiện $\kappa$, số chiều $d$ và cấu trúc không lồi ảnh hưởng như thế nào đến tốc độ hội tụ?
* **RQ2 (Nhiễu & Xoay):** Nhiễu gradient ($\rho$) và phép xoay hệ tọa độ ($R_\theta, Q$) ảnh hưởng như thế nào đến độ ổn định của các họ optimizer?
* **RQ3 (Quy tắc chọn):** Có thể xây dựng bản đồ độ ổn định ($S_A$) và quy tắc chọn optimizer/siêu tham số theo đặc trưng bài toán, và kiểm chứng được giá trị của quy tắc trên bài toán độc lập (cả tổng hợp lẫn ML thật) hay không?

### B. Danh mục Sản phẩm Bắt buộc nộp cùng Bài báo
* **Bài báo PDF (`llncs`, ≤ 12 trang, tiếng Anh):** 6 mục chính (`I. Introduction`, `II. Related Work`, `III. Evaluation Framework`, `IV. Experimental Results`, `V. Machine Learning Applications`, `VI. Conclusion + References`).
* **5 Bảng chính:**
  * `Table 1`: Danh mục họ hàm kiểm thử (lồi đa chiều + 4 hàm không lồi), số chiều, miền khởi tạo, nghiệm tham chiếu, $\kappa$.
  * `Table 2`: Không gian siêu tham số, ngân sách tuning công bằng (20 cấu hình/optimizer), dev/test split và cấu hình cuối.
  * `Table 3`: Kết quả hàm lồi đa chiều theo $(\kappa, d, \rho)$ — `grad_evals`, sai số cuối, $S_A$, mean ± SD / median–IQR.
  * `Table 4`: Kết quả 4 hàm không lồi (25–30 khởi tạo dùng chung) — *objective gap*, tỷ lệ đạt cực tiểu toàn cục, tỷ lệ đạt điểm dừng, $S_A$.
  * `Table 5`: Kết quả Khối 4 trên bài toán ML thật (Logistic Regression + xoay đặc trưng, MLP MNIST/Fashion-MNIST, Small CNN CIFAR-10, Case Study Tầng 2 `EngageCLIP-Concept`) qua $\ge 5$ seeds + so sánh **Quy tắc chọn** vs. Adam mặc định vs. tuning chuẩn.
* **4 Hình chính (300 DPI vector/PNG):**
  * `Fig. 1`: Quỹ đạo trên hàm 2D xoay ($\theta = 0^\circ$ vs. $45^\circ$) & đường cong hội tụ cùng điều kiện.
  * `Fig. 2`: Bản đồ độ ổn định 1 — `Learning rate × κ` (màu = $S_A$).
  * `Fig. 3`: Bản đồ độ ổn định 2 — `Learning rate × Mức nhiễu ρ` (màu = $S_A$).
  * `Fig. 4`: Bản đồ độ ổn định 3 — `Góc xoay θ × κ` (+ tùy chọn panel Pareto $S_A$ vs. `grad_evals`).
* **Gói Tái lập (*Reproducibility Package*):** Code sạch, file config YAML/JSON, seed cố định, phiên bản thư viện, **raw logs từng run (kể cả run thất bại)**, script tổng hợp và `README.md`.

---

## 2. Lộ Trình Triển Khai Cuốn Chiếu Theo 6 Giai Đoạn

> **Nguyên tắc làm việc:** Làm dứt điểm từng Giai đoạn — mỗi Giai đoạn đều có **giảng lại toán học trước** $\to$ **code & chạy thực nghiệm** $\to$ **kiểm tra log/hình thật** rồi mới chuyển sang Giai đoạn tiếp theo.

| Giai đoạn | Nội dung thực hiện chi tiết | Nơi chạy | Tiêu chí hoàn thành ("Done") | Người chính / Phối hợp |
| :--- | :--- | :---: | :--- | :--- |
| **GĐ 0**<br>*(Khởi tạo lõi & Test)* | Dựng khung `conference_paper/`, cài đặt 6+1 optimizer (GD/SGD, Polyak, NAG, AdaGrad, RMSProp, Adam, AdamW) có bộ đếm `grad_evals` & `wall_time`. Viết 2 unit test bắt buộc: (1) khớp PyTorch `float64` ($\le 10^{-15}$); (2) kiểm tra đẳng biến xoay của GD/Momentum. | Local CPU | `pytest` pass 100%; có cấu trúc `configs/` và `raw_logs/`. | **Ngọc** *(Nam rà code)* |
| **Khối 1**<br>*(2D & Phép xoay)* | Chạy hàm bậc hai 2D xoay $f_{\kappa, \theta}$ với $\theta \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ, 60^\circ, 90^\circ\}$, $\kappa \in \{1, 10, 100, 1000\}$ (xoay đồng bộ $\mathbf{x}_0$ & nhiễu). Kiểm chứng GD/Momentum bất biến vs. Adam/RMSProp/AdaGrad nhạy xoay. | Local CPU (~2–5 phút) | Xuất xong **`Fig. 1`** + raw CSV logs. | **Ngọc** *(Hương duyệt hình)* |
| **Khối 2**<br>*(Đa chiều $d$ & Nhiễu $\rho$)* | Sinh $A = Q\Lambda Q^T$ (QR + $Q=I$), $d \in \{2, 10, 50, 100\}$, $\kappa \in \{1, 10, 100, 1000\}$, nhiễu Gaussian $\rho \in \{0, 0.01, 0.05, 0.1, 0.2\}$. Dùng tiêu chí đánh giá trên gradient/gap chính xác, chạy nhiều seed dùng chung. | Local CPU / Kaggle CPU (~15–30 phút) | Xuất xong **`Table 3`** (median/IQR, mean ± SD, 95% CI, $S_A$) + raw logs. | **Ngọc** *(Nam chạy phụ trên Kaggle)* |
| **Khối 3**<br>*(4 Hàm không lồi, Bản đồ $S_A$ & Quy tắc chọn)* | Chạy 6 optimizer với ngân sách tuning công bằng (20 configs/optimizer, dev/test split) trên Rosenbrock, Rastrigin, Ackley, Styblinski–Tang (25–30 khởi tạo ngẫu nhiên dùng chung). Vẽ 3–4 Bản đồ nhiệt $S_A$. Thiết kế **Quy tắc chọn Optimizer** trên dev & kiểm chứng trên tổ hợp held-out. | Kaggle CPU (~30–60 phút) | Xuất xong **`Table 1, 2, 4`**, **`Fig. 2, 3, 4`** + bảng kiểm chứng Quy tắc chọn trên held-out. | **Ngọc** (code & bản đồ) + **Hương** (thống kê & bảng) |
| **Khối 4**<br>*(Bài toán ML thật trên GPU)* | **4a)** Logistic Regression (2 bộ UCI, kèm xoay đặc trưng $X \to XQ$ với $L_2$).<br>**4b)** MLP trên **MNIST** & **Fashion-MNIST** (5 seeds, 7 optimizer gồm AdamW, tune trên val).<br>**4c)** Small CNN trên **CIFAR-10** (5 seeds, GPU Kaggle/Colab).<br>**4d)** *(Case Study mở rộng)* Tầng 2 `MoTIF` đã cache từ `EngageCLIP-Concept` để kiểm chứng chuyển giao Quy tắc chọn. | **Kaggle / Colab GPU** (T4/P100) | Xuất xong **`Table 5`** (train loss, val/test acc, `grad_evals`, wall-time, mean ± SD qua 5 seeds + đối chiếu Quy tắc chọn). | **Ngọc + Nam** (chạy GPU Kaggle/Colab) + **Hương** (tổng hợp Table 5) |
| **GĐ 5**<br>*(Viết Paper CITA Springer `llncs`)* | Tải template chuẩn **Springer LNCS/CCIS (`llncs`)**, viết 6 mục bằng **tiếng Anh học thuật** ($\le 12$ trang, cắt toàn bộ phần giải tích phổ thông/tính tay cũ), bổ sung **Related Work** (kèm bài NeurIPS 2025 & benchmark tối ưu), rà 9 lỗi kỹ thuật của giảng viên, đóng gói repo tái lập & gửi thầy duyệt bản nháp! | Overleaf (`llncs`) | PDF hoàn chỉnh $\le 12$ trang, không lỗi format `llncs`, đủ 5 Bảng + 4 Hình + repo tái lập sạch. | **Cả 3 cùng viết & phản biện chéo** (Ngọc: III–IV; Nam: II & V; Hương: I, VI & layout `llncs`) |

---

## 3. Quy tắc Đảm bảo Chất lượng (Áp dụng xuyên suốt)
1. **Không bao giờ đưa số liệu mô phỏng/ước đoán vào bài:** Mọi con số trong Bảng 1–5 và Hình 1–4 phải sinh tự động trực tiếp từ `results/raw_logs/`.
2. **Giữ lại mọi lần chạy thất bại:** Khi phân kỳ hoặc chạm trần ngân sách $T$, ghi rõ `converged=False`, `diverged=True/False` trong log để tính đúng $S_A$ và median/IQR.
3. **Tách bạch tuyên bố khoa học:** Không đồng nhất nhiễu Gaussian nhân tạo với mini-batch; không suy diễn tổng quát hóa từ training loss; chỉ khẳng định lợi ích của Quy tắc lựa chọn khi số liệu kiểm chứng độc lập chứng minh được.
