# DS317 — Mortgage Risk | Stage B

Ứng dụng nghiên cứu dự đoán điểm rủi ro quá hạn nghiêm trọng/REO trong 12 tháng đầu của khoản vay mua nhà. Tái sử dụng đúng hai mô hình Pilot (LR, XGBoost), mã lượt chạy 20261115_112427. Huấn luyện 2012–2016 (2.688.363 khoản); đánh giá 2019 (933.708 khoản); 18 đặc trưng. Không huấn luyện lại, không mở holdout 2024. Không sử dụng cho quyết định cấp tín dụng thực tế.

## Chạy nhanh (Windows / Git Bash)

Đã cài môi trường và tải dữ liệu từ trước:

```bash
cd ~/DS317result
git pull --ff-only
bash run_app.sh
```

Mở http://127.0.0.1:8501. Dừng ứng dụng bằng Ctrl+C.

Tập lệnh dùng trực tiếp Python 3.13 trong `.venv-demo`, không cần activate, không dùng Python 3.14 của hệ thống, không tự cài lại thư viện.

**Chỉ khi chưa có môi trường hoặc thiếu thư viện**, cài Python 3.13 64-bit rồi chạy:

```bash
py -3.13 -m venv .venv-demo
.venv-demo/Scripts/python.exe -m pip install -r requirements-demo.txt
bash run_app.sh
```

Nếu đã có môi trường nhưng thiếu Streamlit, chỉ cần chạy lệnh pip ở trên bằng Python trong môi trường đó; không cần tạo lại venv. Dữ liệu, mô hình và báo cáo NB13 phải được chuẩn bị theo hướng dẫn bên dưới.

## Hướng dẫn đọc kết quả và phương pháp

- [Từ điển chỉ số đánh giá — công thức, thang đo, ví dụ và cách đọc kết quả](docs/METRICS_VI.md)
- [Tiền xử lý, cửa sổ thời gian và đề xuất tăng tốc cuML](docs/PREPROCESSING_AND_GPU_VI.md)

Hai tài liệu phân biệt rõ Pilot Stage B và M1/M2, các số lượng, tỷ lệ, xác suất, đơn vị phần trăm và chỉ số nghiệp vụ. Không xem PASS kỹ thuật là độ chính xác dự báo.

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
- Dự đoán hồ sơ: chế độ thông thường yêu cầu đầy đủ 18 trường và qua kiểm soát NB13; chế độ thí nghiệm mới cho phép hồ sơ thiếu hợp lệ. Từ chối dữ liệu sai kiểu/miền.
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

## Windows: sửa lỗi XGBoost `input stream corrupted`

Nếu `verify_app.py` đã qua SHA-256 và LR nhưng không nạp được XGB trên Windows, không cần tải lại hai dataset hay đổi phiên bản Python. XGBoost pickle lưu ảnh chụp trạng thái nội bộ, có thể không tương thích Linux/Windows dù cùng phiên bản. Dùng định dạng mô hình chính thức UBJSON.

1. Trên Kaggle import [NB12](notebooks/12_Export_Portable_XGB.ipynb), gắn đúng ds0011 và stagebb, CPU, Run All.
2. NB12 kiểm chứng lại NB11, sau đó xuất UBJSON + preprocessor gốc và kiểm tra 512/512 dự đoán XGB. Chỉ tải `portable_xgb.zip` nếu hiện `PORTABLE XGB EXPORT PASS: 512 / 512`.
3. Giải nén ZIP vào `output/baseline/run/` để có `output/baseline/run/portable_xgb/` chứa ba tệp: `stage_b_xgb.ubj`, `stage_b_xgb_preprocessor.pkl`, `portable_manifest.json`. Giữ nguyên 9 tệp gốc.
4. Trên Git Bash (đang trong DS317result, môi trường .venv-demo đã cài):

```bash
git pull --ff-only
source .venv-demo/Scripts/activate
python verify_app.py
python -m streamlit run app.py --server.address 127.0.0.1
```

Kết quả yêu cầu: XGB LOAD FORMAT: UBJSON (portable), 1.024/1.024 mẫu khớp, 7/7 kiểm tra đầu vào và 8 lượt đối chiếu ví dụ đạt. Báo cáo ghi `xgb_load_format: ubjson`. Không nới sai số 1e-8. Nếu lỗi, gửi log mới.

**An toàn:** Chỉ dùng gói tự xuất từ NB12 với dữ liệu/mô hình của nhóm. SHA-256 trong manifest mới kiểm tra toàn vẹn khi truyền tệp, không xác thực gói từ người lạ. Không tải gói UBJSON/preprocessor lên repo public. Mã nguồn chuyển định dạng chưa được chạy thực tế trong lần cập nhật này; cần nghiệm thu NB12 và Windows.

## NB13 — Chẩn đoán Stage B (không huấn luyện lại)

TC02 do người kiểm thử báo cáo: FICO 550, chín trường phân loại thiếu, LR 97.215608%, XGB 0.635729%. Chênh lệch là phát hiện cần điều tra, không chứng minh lỗi thuật toán hay chọn mô hình tốt hơn.

1. Git Bash: `git pull --ff-only`, kích hoạt môi trường cũ, `python -m py_compile app.py stage_b.py diagnostics.py verify_diagnostics.py`.
2. Chạy `python verify_diagnostics.py`. Kiểm chứng lõi 1024/1024 vẫn bắt buộc; giải thích phải tái tạo được điểm mô hình; TC01–TC13 kiểm tra chức năng, không phải độ đúng xác suất. Báo cáo cục bộ trong output/diagnostics.
3. Import [NB13](notebooks/13_Stage_B_Diagnostics.ipynb) lên Kaggle, gắn ds0011 và stagebb, CPU, Run All. NB13 đọc đúng train_refit 2012–2016 (2.688.363) và development_test 2019 (933.708, 24.100 sự kiện), kiểm tra số lượng và nhãn/cohort; nếu vai trò không khớp thì dừng. Không mở 2024. Thống kê thiếu (NULL/chuỗi rỗng, không đồng nhất với mã sentinel), phân vị FICO, phân bố, tỷ lệ sự kiện và độ tin cậy theo điểm đã lưu. Không fit bộ hiệu chuẩn.
4. Tải stage_b_diagnostics.json về output/diagnostics/stage_b_diagnostics.json. Chạy `python -m streamlit run app.py --server.address 127.0.0.1` và mở tab Phân tích mô hình.

### Kiến thức và giới hạn

- Tiền xử lý: đọc thống kê và giá trị sau biến đổi của bộ điền thiếu đã học, không fit lại, không tự điền mã giả. 9 trường thiếu là tình huống thí nghiệm; không mặc định coi người vay đầy đủ hồ sơ.
- Hồi quy logistic: đóng góp hệ số × giá trị đã biến đổi, cộng hệ số chặn và áp sigmoid; kiểm tra tái tạo điểm. XGBoost: native TreeSHAP, kiểm tra tổng đóng góp và margin; phần mở rộng giải thích mô hình, không gọi là nội dung đã xác minh trong bài giảng.
- Phân tích độ nhạy: thay đổi một đặc trưng trên hồ sơ cố định; LTV có thể kéo CLTV lên để hợp lệ. Không suy diễn nhân quả. Cảnh báo bất đồng 20 điểm phần trăm là lựa chọn hiển thị minh họa, không phải ngưỡng cấp tín dụng.
- Hiệu chuẩn: biểu đồ độ tin cậy, Brier, log loss, ECE theo nhóm phân vị. Chỉ phân tích dự đoán đã lưu trên 2019; không tối ưu trên tập đánh giá. Nếu cần hiệu chuẩn lại, đề xuất quy trình riêng với tập hiệu chuẩn trước 2019 không trùng huấn luyện/đánh giá, nhóm duyệt trước; giữ nguyên holdout 2024.
- Tài liệu môn học ZIP chưa đọc được trong phiên làm việc, chưa xác nhận nội dung theo từng bài. Các chức năng mới chưa chạy đầu cuối với dữ liệu thật; cần NB13 và kiểm thử Windows. Không đưa đầu ra hồ sơ, model, dữ liệu riêng hoặc báo cáo cục bộ lên repo nếu chưa rà soát.

## Hoàn thiện ứng dụng — kiểm soát hồ sơ và ngưỡng

- Chế độ **Thông thường**: kiểm tra đủ 18 trường, mã không rõ, miền min/max từ NB13, nhóm FICO có hỗ trợ thấp (dưới 30 mẫu hoặc dưới 0,1% tập huấn luyện). Cảnh báo phân vị 1–99% và IQR 1,5. Các ngưỡng hỗ trợ là quy tắc minh họa bảo thủ do dự án chọn, không phải tiêu chí cấp tín dụng hay bộ phát hiện ngoài phân bố đa biến.
- Chế độ **Thí nghiệm**: vẫn dùng bộ điền thiếu và mô hình gốc để tái hiện TC02/độ nhạy; không gán nhãn nghiệp vụ. Dữ liệu sai kiểu, miền hợp lệ hoặc quan hệ CLTV/LTV vẫn bị từ chối.
- Nếu thiếu báo cáo NB13 hợp lệ, chế độ thông thường bị khóa; dữ liệu và mô hình gốc vẫn có thể chạy ở chế độ thí nghiệm. Không thay đổi `system["predict"]` nên bộ 45 ca cũ vẫn kiểm tra cùng hành vi gốc.
- Thanh trượt ngưỡng và ma trận nhầm lẫn, Precision, Recall, F1, tỷ lệ gắn cờ được tính từ 933.708 điểm đã lưu năm 2019, so sánh bằng >= và giữ các điểm đồng hạng. Không lựa chọn ngưỡng tối ưu hay hiệu chuẩn lại trên 2019. Chi phí FN/FP là giả định minh họa.
- CSV tối đa 200 dòng, đủ 18 tên cột, trả trạng thái INVALID/BLOCKED/PREDICT/EXPERIMENT; không ghi hồ sơ vào đĩa. Điểm CSV trên thang 0–1. Không công khai ứng dụng có dữ liệu thực.
- 45/45 ca kiểm thử tự động phiên bản cũ đã được người dùng báo cáo PASS; đây không phải nghiệm thu giao diện phiên bản mới. Mã và kiểm thử mới chưa chạy với mô hình thật trong lần cập nhật này.

Sau khi đặt báo cáo NB13 vào output/diagnostics/stage_b_diagnostics.json, chạy trên Git Bash:
```bash
git pull --ff-only
source .venv-demo/Scripts/activate
python -m py_compile app.py stage_b.py diagnostics.py product_controls.py verify_product.py
python -m unittest test_product_controls -v
python verify_product.py
python run_app_testcases.py
python -m streamlit run app.py --server.address 127.0.0.1
```
Lệnh run_app_testcases.py chỉ dùng nếu đã giải nén bộ 45 ca vào máy. Kiểm tra TC16 chuẩn, TC02/TC18 bị chặn trong chế độ thường nhưng tái tạo đúng ở chế độ thí nghiệm, thay đổi ngưỡng, xem ma trận, nhập CSV và tải kết quả. Không thay đổi mô hình, không truy cập tập 2024. Hiệu chuẩn lại chỉ xem xét với tập hiệu chuẩn thời gian độc lập được nhóm phê duyệt.

## NB14 — Hiệu chuẩn xác suất (V3, chưa nghiệm thu)

1. Import [NB14 V3](notebooks/14_Stage_B_Calibration.ipynb) vào Kaggle; gắn đúng hai dataset riêng tư `selaninguyen/ds0011` và `selaninguyen/stagebb`.
2. Chọn CPU / Accelerator None, Run All. Notebook độc lập, đã tích hợp bước kiểm tra 9 SHA-256 và tái tạo 1.024 dự đoán. Không cần chạy các notebook trước.
3. Kiểm tra thống kê `nb14_label_readiness.csv`, `nb14_label_end_years.csv`, `nb14_candidate_split_audit.csv`: ứng viên 2017Q1–Q3, nhãn khả dụng theo month_index(label_window_end)+3 <= month_index(2019-01); không trùng các vai trò Pilot gốc. Loại riêng ngày sai hoặc chưa khả dụng; không bỏ qua kiểm tra ID/membership.
4. So sánh LR/XGB gốc, Platt Scaling, Isotonic Regression trên 933.708 khoản đánh giá 2019. Tải `/kaggle/working/nb14_results.zip` nếu có `NB14 CALIBRATION TECHNICAL PASS`. Nếu lỗi, gửi notebook/log cùng ba bảng thống kê (nếu đã xuất).
5. Đối chiếu AP, ROC-AUC, Capture@5%, Brier, Log Loss, ECE, biểu đồ độ tin cậy và điểm trung bình. PASS kỹ thuật không đồng nghĩa cải thiện chỉ số. Không tự đưa bộ hiệu chuẩn vào app trước khi phân tích và thống nhất với nhóm.

Phạm vi: nghiên cứu hồi cứu Pilot Stage B, không huấn luyện lại mô hình gốc, không đánh giá 2024. Năm 2019 đã được phân tích trong NB13, năm 2017 đã dùng riêng trong M2; không gọi đây là kiểm định cuối cùng trên dữ liệu chưa quan sát. V3 chưa được chạy có bằng chứng trên dữ liệu thật; hai bản trước dừng ở khởi tạo hoặc kiểm tra readiness.

## NB16 — Phân tích độ nhạy Full History

[Xem hướng dẫn chạy thí nghiệm loại năm 2007–2008](docs/NB16_CRISIS_SENSITIVITY.md). Thực nghiệm riêng, không sửa 48 kết quả M1/M2 và không đánh giá 2024.

## NB17 — Thiết kế mới: cố định test 2018

[Notebook và hướng dẫn 15 thực nghiệm](docs/NB17_FIXED_2018.md). Năm cửa sổ 1/3/5/10/full, bỏ cohort 2007–2008. Không thay thế kết quả gốc khi chưa nghiệm thu.

## Tiến độ nghiên cứu NB17–NB20 (07/12/2026)

**99 cấu hình đã thực thi:** M1/M2 48, NB17 15/15, NB18 6/6, NB19 30/30. NB20 đã xây dựng 3 notebook, 0/12 cấu hình chạy thật; [thiết kế NB20](docs/NB20_IMBALANCE.md). Tập cuối 2024 chưa đánh giá theo manifest. [Báo cáo tiến độ và bảng số liệu đã nghiệm thu](docs/RESEARCH_PROGRESS_2026-12-07.md). Kết quả mới là benchmark hồi cứu 2018; PASS có giới hạn, chưa phê duyệt mô hình cuối.

## Tiến độ mới nhất NB20–NB22 (13/12/2026)

NB20 12/12 (PASS có giới hạn); NB21 26+4/30 lượt (PASS notebook); NB22 6 refit, 18/18 đánh giá (PASS notebook). [Tiến độ và số liệu NB20–NB22](docs/RESEARCH_PROGRESS_2026-12-13.md) · [Phân tích hiệu chuẩn NB22](docs/NB22_CALIBRATION_RESULTS.md). Chưa kiểm toán tệp dự đoán NB21/NB22; không đánh giá 2024 theo hồ sơ chạy. NB23 kiểm định ghép cặp là bước tiếp theo. Không công bố dữ liệu từng khoản vay.

## NB23 — Mean/Mode và kiểm định (14/12/2026)

[Thiết kế và tiến độ NB23](docs/NB23_MEAN_MODE_AND_INFERENCE.md). Đã chuẩn bị 3 notebook Mean/Mode, 7 fit / 21 đánh giá chưa chạy; không thay thế hồi tố NB17–NB22. [Kiểm định ghép cặp sơ bộ NB20](reports/nb20_paired_capture_test.csv): 3 cặp, không có khác biệt có ý nghĩa sau Holm; kiểm định đầy đủ trên Mean/Mode còn chờ đầu ra. Holdout 2024 chưa mở.

## 14/12/2026 — Đối chứng Mean/Mode và kiểm định sơ bộ

NB22B đã chuẩn bị notebook, chưa chạy Gold; NB23 đã thực hiện 3 kiểm định ghép cặp thăm dò trên dự đoán NB19/NB20, bootstrap đầy đủ chưa chạy. [Thiết kế và kết quả sơ bộ](docs/NB22B_IMPUTATION_AND_NB23.md). Giữ nguyên benchmark Median/UNKNOWN trước đó; 2024 chưa đánh giá.
