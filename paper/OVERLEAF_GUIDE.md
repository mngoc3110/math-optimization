# Hướng Dẫn Biên Dịch Bộ Template CITA (Springer LNCS/CCIS) Trên Máy Mac & Overleaf

Thư mục `paper/` này là **bộ dự án LaTeX độc lập 100%** theo chuẩn chính chủ **Springer LNCS/CCIS** (`llncs.cls` v2.26 + `splncs04.bst`, khổ 1 cột `12.2 cm`, giới hạn **tối đa 12 trang** cho hội nghị **CITA**).

## 1. Biên dịch trực tiếp ngay trên máy Mac của bạn (Khuyến nghị — chỉ 1 lệnh!)
Máy bạn đã cài sẵn **`tectonic`** (`/opt/homebrew/bin/tectonic`), tự động chạy đủ LaTeX + BibTeX + tham chiếu chéo trong **2–3 giây**:
```bash
cd /Users/macbook/Desktop/HCMUE/Ths/Math/conference_paper/paper
tectonic main.tex
open main.pdf
```
- Mỗi lần bạn sửa nội dung trong `sections/01_introduction.tex` $\to$ `06_conclusion.tex`, chỉ cần chạy lại `tectonic main.tex` là `main.pdf` tự cập nhật!
- *(Mẹo trong VS Code / Cursor / Antigravity)*: cài thêm extension **PDF Preview** để mở `main.pdf` chia đôi màn hình cạnh file `.tex`.

## 2. Cách đưa lên Overleaf (nếu muốn đồng soạn thảo cùng Nam & Hương)
1. Nén toàn bộ thư mục `conference_paper/paper/` thành file `cita_paper_template.zip`:
   ```bash
   cd /Users/macbook/Desktop/HCMUE/Ths/Math/conference_paper
   zip -r cita_paper_template.zip paper/
   ```
2. Vào https://www.overleaf.com $\rightarrow$ bấm **New Project** $\rightarrow$ **Upload Project** $\rightarrow$ chọn `cita_paper_template.zip`.
3. Ở góc trái trên bấm **Menu**:
   - **Compiler:** chọn **`pdfLaTeX`**
   - **Main document:** chọn **`paper/main.tex`** (hoặc `main.tex` nếu nén từ bên trong `paper/`)
4. Bấm **Recompile** $\rightarrow$ Overleaf tự động biên dịch đủ 6 chương, toàn bộ hình vector (`figures/*.pdf`), bảng số liệu (`tables/*.tex`) và 39 tài liệu tham khảo chuẩn Springer (`splncs04.bst`)!

## 2. Cách cập nhật tự động `Table 5` sau khi chạy xong Kaggle GPU (Khối 4b–4d)
Sau khi tải `block4_gpu_results.zip` từ Kaggle về máy Mac:
```bash
cd /Users/macbook/Desktop/HCMUE/Ths/Math/conference_paper
unzip -o ~/Downloads/block4_gpu_results.zip -d results/
python3 analysis/make_table5.py
python3 analysis/export_latex_tables.py
```
Lệnh cuối sẽ tự cập nhật file `paper/tables/table5_ml.tex` bằng số liệu thật từ Kaggle GPU — bạn chỉ cần dán lại đúng file `table5_ml.tex` vào Overleaf là bảng tự đổi!

## 3. Kiểm tra nhanh các quy tắc bắt buộc của CITA (Springer LNCS)
- **Tuyệt đối không sửa** `llncs.cls`, `splncs04.bst`, cỡ chữ hay lề trang (`\geometry` bị cấm!).
- **Độ dài tối đa:** $\le 12$ trang (đã bao gồm References).
- **Văn phong & tự viết:** Các mục có chú thích `% [TODO ...]` đánh dấu sẵn chỗ nhóm bạn tự viết câu văn tiếng Anh học thuật bằng giọng văn của nhóm (tránh để nguyên văn bản nháp thô).
- **Tên tác giả & email:** Cập nhật lại đúng email trường HCMUE trong `main.tex`.
