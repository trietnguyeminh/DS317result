# DS317 — Mortgage Risk | Stage B

Ứng dụng nghiên cứu dự đoán điểm rủi ro quá hạn nghiêm trọng/REO trong 12 tháng đầu của khoản vay mua nhà. Tái sử dụng đúng hai mô hình Pilot (LR, XGBoost), mã lượt chạy 20261115_112427. Huấn luyện 2012–2016 (2.688.363 khoản); đánh giá 2019 (933.708 khoản); 18 đặc trưng. Không huấn luyện lại, không mở holdout 2024. Không sử dụng cho quyết định cấp tín dụng thực tế.

## Chuẩn bị dữ liệu (không commit)

Tải và giải nén [Gold ds0011](https://www.kaggle.com/datasets/selaninguyen/ds0011) vào `output/research/`, [Stage B stagebb](https://www.kaggle.com/datasets/selaninguyen/stagebb) vào `output/baseline/run/`. Cần quyền truy cập Kaggle; dùng nút Download, không lưu trang HTML. Giữ dữ liệu và mô hình riêng tư theo quy định của nhóm và giấy phép Freddie Mac.

```text
output/research/
  features.parquet
  target.parquet
  split.parquet
  membership.parquet
output/baseline/run/
  stage_b_lr.pkl
  stage_b_xgb.pkl
  development_test_lr.parquet
  development_test_xgb.parquet
  run_manifest.json
```

Có thể nằm trong thư mục con. Nếu đặt ở vị trí khác, cấu hình biến môi trường GOLD_DIR và PILOT_DIR. Chỉ tải mô hình gốc khớp SHA-256 đã khóa trong stage_b.py trước khi deserialize.

## Chạy trên Windows (PowerShell)

Cài Python 3.13 64-bit và Git. Mở PowerShell:

```powershell
git clone https://github.com/trietnguyeminh/DS317result.git
cd DS317result
py -3.13 -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install -r requirements-demo.txt
# Giải nén hai dataset theo cấu trúc trên trước khi chạy.
.\.venv-demo\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Mở http://127.0.0.1:8501. CPU đủ, không cần GPU. Nếu pip báo thiếu phiên bản, không tự đổi mô hình hoặc nới sai số; thử môi trường Kaggle tương ứng trước. Các phiên bản NumPy, pandas, scikit-learn, XGBoost, DuckDB, PyArrow lấy từ NB11 đã chạy; SciPy và Streamlit chưa được khóa chính xác.

## Kiểm chứng và trình diễn

- Khởi động: xác nhận 9 SHA-256, đúng manifest, bộ tiền xử lý, tập đánh giá và 512 dự đoán mỗi mô hình với sai số <= 1e-8. Không mở app nếu kiểm chứng thất bại.
- Dự đoán hồ sơ: nhập đủ 18 trường (cho phép thiếu từng trường), từ chối dữ liệu không hợp lệ, xem hai điểm mô hình.
- Ví dụ thực tế: thấp/giữa/cao theo thứ hạng LR trong mẫu, thêm một trường hợp có nhãn dương. So dự đoán mới với kết quả gốc. Chỉ trình diễn cục bộ với người có quyền truy cập.
- Hiệu quả: AP, ROC-AUC, Capture@5% từ báo cáo Pilot; không phải tỷ lệ khớp dự đoán.
- Nghiệm thu: xuất báo cáo tổng hợp mới khi khởi động đạt. Không lưu hồ sơ nhập tay.

## Bản chất Stage B

Hồ sơ 18 đặc trưng -> bộ tiền xử lý đã học trên train -> mô hình đã lưu -> điểm rủi ro. LR dùng sigmoid của tích ma trận đặc trưng và hệ số đã lưu cộng hệ số chặn (tương thích phiên bản sklearn); XGB dùng predict_proba gốc. Không gọi fit hay fit_transform. M1/M2 so sánh độ dài lịch sử huấn luyện; kết quả đó không thay thế Pilot trong demo này.

## Bằng chứng và phạm vi

- `notebooks/11_Stage_B_Demo.ipynb`: mã NB11 V3 đã chạy, loại bỏ toàn bộ output, metadata widget và thông tin hồ sơ. Trên Kaggle gắn ds0011 và stagebb, CPU, Run All.
- `reports/nb11_acceptance.json`: trích từ kết quả notebook đã thực thi, 1.024/1.024, max error 0, 7/7 đầu vào sai bị từ chối. Không phải báo cáo mới của Streamlit.
- `stage_b.py` và `app.py`: ứng dụng chuyển từ logic NB11 V3. Chưa chạy thử đầu cuối trên laptop trong lần bàn giao này; cần chạy kiểm chứng khởi động và thao tác giao diện. Bản thân NB11 đã PASS, không đồng nghĩa app độc lập đã PASS.
- Không đưa dữ liệu, pickle, loan_id, dự đoán từng khoản hoặc output notebook lên repo. Không công khai ứng dụng chứa dữ liệu thực. M1/M2 reload toàn bộ mô hình không nằm trong phạm vi NB11.

## Kiểm thử không cần giao diện

```powershell
.\.venv-demo\Scripts\python.exe -m py_compile app.py stage_b.py
.\.venv-demo\Scripts\python.exe verify_app.py
```

Sau khi chạy thành công, mở app, thử hồ sơ hợp lệ và sai, cả bốn ví dụ, kiểm tra báo cáo và giao diện. Không đánh dấu nghiệm thu thủ công nếu chưa thực hiện.
