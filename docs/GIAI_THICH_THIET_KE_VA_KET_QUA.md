# Giải Thích Thiết Kế Thực Nghiệm, Lựa Chọn Tham Số & Đọc Hiểu Kết Quả (CITA Paper)

> **Mục đích file này:** Lưu trữ đầy đủ toàn bộ lập luận khoa học cho **Mục III (Evaluation Framework)** và **Mục IV–V (Results & ML Applications)** để nhóm đọc lại và viết bài báo Springer LNCS/CCIS (`llncs`) mà không cần tra ngược lịch sử trao đổi.  
> **Đọc kèm với các tài liệu cùng thư mục `docs/`:**
> - Nền tảng toán học bản PDF (5 trang A4 + 4 hình): `docs/Giai_Thich_Toan_Hoc_Bai_Bao_CITA.pdf`
> - Nền tảng toán học bản Markdown: `docs/TOAN_HOC_BAI_BAO_CITA.md`
> - Tổng quan tài liệu (39 trích dẫn chuẩn hóa): `docs/LITERATURE_SURVEY.md`
> - Tiến trình & phân công toàn bài: `docs/TIEN_TRINH_BAI_BAO_CITA.md`

---

## 1. Tại sao chọn đúng **7 Optimizer** (+ Default Adam)? Có đủ cho bài báo hội nghị không?

**Có — vừa đủ, chặt chẽ và có cấu trúc giải phẫu từng cơ chế toán học** (phù hợp khuyến nghị của Schmidt et al., ICML 2021 *Crowded Valley* và Choi et al., 2019):

| Nấc tiến hóa bậc nhất | Thuật toán | Vai trò đối chứng trong bài báo |
| :--- | :--- | :--- |
| **1. Bậc 1 cơ bản** *(đẳng biến xoay)* | `GD / SGD` | Baseline gốc, phơi bày độ nhạy $\kappa$ và có phương sai nhiễu thấp nhất ở chế độ $\rho$ vừa. |
| **2. Bậc 1 có quán tính** *(đẳng biến xoay, $\kappa \to \sqrt{\kappa}$)* | `Polyak`, `NAG` | So sánh đo dốc tại chỗ vs. nhìn trước (*lookahead*, cùng đúng **1 `grad_eval`/bước**). Lưu ý toán học: ngưỡng ổn định của NAG $\frac{2(1+\beta)}{(1+2\beta)\lambda_{\max}}$ hẹp hơn Polyak $\frac{2(1+\beta)}{\lambda_{\max}}$ đúng hệ số $1+2\beta$. |
| **3. Bậc 1 thích nghi đường chéo** *(nhạy xoay — "giải phẫu" Adam)* | `AdaGrad`, `RMSProp`, `Adam` | Tách rời từng mảnh của Adam: `AdaGrad` (tổng bình phương $\to$ tự giảm bước $O(1/\sqrt{t})$ chống nhiễu tốt), `RMSProp` (thay bằng EMA bậc 2), `Adam` (ghép mô-men bậc 1 + EMA bậc 2 + *Initialization Bias Correction*). |
| **4. Tách Weight Decay cho ML thật** | `AdamW` | Bắt buộc ở Khối 4 (Loshchilov & Hutter, ICLR 2019) để đối chiếu phạt **$L_2$ gộp vào gradient** (`Adam`) vs. **Weight Decay tách rời** (`AdamW`). |
| **Mốc không tuning (RQ3)** | `+ Default Adam (lr=1e-3)` | Đại diện thói quen thực tế "cắm Adam mặc định chạy luôn", dùng làm baseline đo giá trị thật của tuning & Quy tắc chọn. |

- **Lý do không nhồi thêm 15–20 optimizer (Lion, Sophia, Shampoo, L-BFGS, SAM):** Phạm vi bài báo là phân tích có kiểm soát cơ chế của **các phương pháp bậc nhất kinh điển** dưới ngân sách tuning công bằng; các phương pháp **tiền điều kiện không đường chéo / bậc hai** (Shampoo, K-FAC, L-BFGS) và **phẳng hóa miền cực tiểu** (SAM — Foret et al., ICLR 2021) được đặt rõ vào mục **Limitations & Future Work** như hướng mở rộng trực tiếp để khắc phục tính nhạy xoay ngoài đường chéo.

---

## 2. Tại sao chọn đúng các siêu tham số và giao thức này?

1. **Ngân sách tuning bằng nhau $B = 20$ cấu hình / optimizer (`configs/tuning_grid.yaml`):**
   - Khớp chính xác chuẩn **External Tuning ($20$ trials)** của bộ chuẩn quốc tế **MLCommons AlgoPerf (Dahl et al., 2023)**.
   - Loại bỏ hoàn toàn thiên lệch "thuật toán nhiều tham số được thử nhiều hơn" hoặc "Polyak dùng công thức giải tích còn Adam chọn tay". *(Các mốc giải tích $\eta^*_{\text{GD}}, \eta^*_{\text{Polyak}}, \beta^*_{\text{Polyak}}$ luôn tách riêng với nhãn `analytical_ref`, không trộn vào bảng thi tuning!)*
2. **Cách chia lưới `10 mức lr (log-spaced) × 2 mức tham số phụ = 20`:**
   - **Dải `lr` theo thang logarit (`np.geomspace`):** Theo Choi et al. (2019) & Sivaprasad et al. (ICML 2020), `lr` là siêu tham số nhạy nhất và biến thiên theo bậc $10\times$.
     - Hàm tổng hợp (Khối 1–3): $\eta \in [10^{-4},\; 10^{0.5} \approx 3.16]$.
     - Bài toán ML thật (Khối 4b–4d): $\eta \in [10^{-4},\; 1.0]$.
     - Phủ trọn từ vùng `lr` nhỏ của `Adam/RMSProp` (`1e-4 – 1e-2`) tới vùng `lr` lớn của `SGD/AdaGrad` (`0.05 – 1.0`).
   - **Không chia lưới quá thô kiểu `4 lr × 5 beta`** vì 4 mức `lr` rất dễ nhảy qua khe hội tụ hẹp của `GD/Polyak/NAG`.
   - **2 mức tham số phụ đại diện cho hai chế độ lý thuyết đối lập:**
     - *Khối 1–3 (tổng hợp):* `Polyak/NAG`: $\beta \in \{0.5, 0.9\}$ (an toàn khi có nhiễu vs. tăng tốc mạnh ở $\kappa$ lớn); `RMSProp`: $\beta_2 \in \{0.9, 0.999\}$; `Adam`: $(\beta_1,\beta_2) \in \{(0.9, 0.999), (0.5, 0.99)\}$; `GD/AdaGrad`: nhận đủ `20 mức lr` ($\epsilon = 10^{-8}$ cố định).
     - *Khối 4b–4d (ML thật):* Khóa hệ số mô-men chuẩn ($\beta = 0.9$, $\beta_1 = 0.9, \beta_2 = 0.999$) và quét **10 mức `lr` $\times$ 2 mức *weight decay* $\lambda_{\text{wd}} \in \{10^{-4}, 10^{-2}\}$** (riêng `RMSProp` quét $\beta_2 \in \{0.9, 0.99\}$ ở $\lambda_{\text{wd}} = 10^{-4}$), giúp so sánh trực tiếp 1-đối-1 giữa `Adam` và `AdamW`.
   - **Lưới căn hàng riêng cho Bản đồ nhiệt `Fig. 2` & `Fig. 3` (`mode='aligned_lr'`):** Cả 6 thuật toán dùng chung đúng **20 mức `lr`** trên trục tung với tham số mặc định chuẩn để mọi hàng ngang trên bản đồ nhiệt khớp 1-đối-1.
3. **Kỷ luật thống kê & chống rò rỉ dữ liệu:**
   - **Dev / Validation vs. Held-out Test tách biệt tuyệt đối:** Siêu tham số chỉ chọn trên `Dev`/`Validation`; mọi con số báo cáo trong Bảng 3, 4, 5 đo trên `Test` độc lập.
   - **$\ge 5$ Shared Seeds** (cùng split, cùng thứ tự batch, cùng khởi tạo trọng số $W_0$ — *Common Random Numbers*) $\to$ báo cáo `Mean ± SD` cho bài toán ML, và `Median / IQR` + `95% Bootstrap CI` + `S_A (95% Wilson CI)` cho bài toán tổng hợp.
   - **Giữ 100% ca phân kỳ / `NaN` / chạm trần $T$** trong `results/raw_logs/*.csv.gz` (chống *survivorship bias*); các ca thất bại được phạt ở mức trần $T$ khi tính trung vị có kiểm duyệt (*censored median `grad_evals`*), tuyệt đối không để ca nổ ở bước 2 bị xếp hạng là "nhanh nhất"!

---

## 3. Tóm tắt nhanh các phát hiện khoa học then chốt (Khối 1 → Khối 4a & RQ3)

### Khối 1 — 2D Xoay (`results/figures/fig1_rotation_2d.png` & `fig4_rotation_theta_kappa.png`)
- **Đẳng biến xoay tuyệt đối:** `GD`, `Polyak`, `NAG` có $\Delta S_A = 0.000$ và đường cong $0^\circ$ vs. $45^\circ$ trùng khít 100%.
- **Sụp đổ ngoài đường chéo:** Ở $\kappa = 1000, \theta \in \{30^\circ, 45^\circ, 60^\circ\}$, `AdaGrad` và `RMSProp` rơi thẳng về **$S_A = 0.00$** (từ `0.46` và `0.62` ở $0^\circ$), rồi bật lại ở $90^\circ$.
- **Đánh đổi Pareto (Speed vs. Stability):** Ở $\kappa = 1000, \theta = 45^\circ$, **Polyak (`156` bước)** nhanh gấp **3×** **Adam (`460` bước)**; nhưng **Adam** giữ vùng ổn định siêu tham số rộng gấp gần **4×** (`S_A = 0.52` vs. `0.14`)!

### Khối 2 — Đa chiều $d \to 100$ & Nhiễu Gaussian (`results/tables/table3_highd_noise.csv`, `fig2`, `fig3`)
- **Lật kèo mạnh dưới nhiễu ($\rho \ge 0.05$, $d=50, \kappa=100$, xoay Haar $Q$):** **Adam rơi xuống ĐỘI SỔ** về $S_A$ (`0.305 → 0.210 → 0.090` ở $\rho = 0.05, 0.10, 0.20$) do phép chia $\sqrt{\hat{s}_t}$ giữ biên độ bước $\approx \pm \eta$ gần đáy nên dao động mạnh quanh nền nhiễu.
- **AdaGrad vươn lên Hạng 1 ở nhiễu mạnh ($\rho = 0.20$):** nhờ mẫu số tích lũy $\sqrt{G_t} \sim \sqrt{t}\,\sigma$ tự tạo giảm tốc độ học $O(1/\sqrt{t})$ kiểu Robbins–Monro (`S_A = 0.165`, `1258.5` bước vs. Adam `0.090`, `1961.0` bước).
- **GD thuần giữ dải an toàn rất bền tới $\rho = 0.05$ và nhanh nhất ở $\rho = 0.10$ (`428` bước)**, trong khi Polyak/NAG ($\beta=0.9$) tụt vách sớm hơn vì quán tính cao khuếch đại phương sai nhiễu.

### Khối 3 — 4 Hàm không lồi (`results/tables/table4_nonconvex.csv`, `fig4b_pareto_regimes.png`)
- **Tách bạch điểm dừng vs. cực tiểu toàn cục:** Trên *Rastrigin*, `GD/Polyak/NAG` đạt **100% điểm dừng ($H \succ 0$)** nhưng **0% cực tiểu toàn cục** (kẹt hố giả, `gap = 86.56` ở $d=10$).
- **Phân hóa theo địa hình:** `AdaGrad` giảm sai số vượt trội trên *Ackley* (`gap = 0.0497` vs. Adam `3.80–4.25`, thấp hơn **~80×**) và *Rastrigin* (`28.36` vs. Adam `66.63`); ngược lại **`Adam`**, **`NAG`** và **`Polyak`** thống trị tuyệt đối trên thung lũng cong *Rosenbrock* (`S_A = 0.85 / 0.80 / 0.75` ở $d=10$) và 2D *Styblinski–Tang* (`Adam S_A = 0.85`).

### RQ3 — Kiểm chứng độc lập Quy tắc chọn trên 12 bài toán Held-out mới (`results/tables/rq3_aggregate_summary.csv`)
- Chỉ dùng phép đo cục bộ giá rẻ tại $\mathbf{x}_0$ (không nhìn thấy $\kappa, \rho$ hay 12 bài mới khi xây quy tắc):
  - Khớp **11/12 bài toán mới** với **Full 6-Optimizer Grid (`120` cấu hình)** ở chi phí tuning **nhỏ hơn 6 lần (`20` cấu hình)**.
  - **Mean $S_A = 0.786$** (vượt **+10.1%** so với Tuned Adam `0.685`, và **+24.4%** so với Default Adam `0.542`), **nhanh hơn 1.94×** theo trung bình nhân và **giảm sai số không lồi 2.74×** (`4.494` vs. `12.331`).

### Khối 4a — Logistic Regression ($L_2$) xoay đặc trưng trên dữ liệu UCI thật (`fig5a_logreg_rotation.png`)
- **Chứng minh thực nghiệm trên dữ liệu thật:** `GD`, `Polyak`, `NAG` bất biến tuyệt đối với phép xoay $X \mapsto XQ$ ($\max|\Delta \mathcal{L}_{\text{train}}| \le 8.88 \times 10^{-16}$).
- **Họ thích nghi nhạy xoay trên UCI Optical Digits ($p=64$):** sau khi xoay trực giao đẳng cấu $X \mapsto XQ$, `RMSProp` chậm đi **2.65×** (`20 → 53`), `Adam` chậm đi **2.22×** (`32 → 71`), và `AdamW` lệch tới `+1.78%` Test Accuracy (`93.22% → 95.00%`) chỉ do xoay hệ trục đặc trưng!
