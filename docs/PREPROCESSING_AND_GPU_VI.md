# Tiền xử lý, thiết kế thực nghiệm và đề xuất GPU

## 1. Dữ liệu không được đưa thẳng vào mô hình

Phân biệt hai tuyến nghiên cứu: **Pilot Stage B** (mô hình demo LR/XGB đã lưu) và **M1/M2** (48 thí nghiệm độ dài lịch sử, LR/XGB/RF). 16.641.482 khoản Gold là quy mô tổng, không phải số hàng dùng để fit mỗi mô hình. Gold đã lọc khoản vay mua nhà đủ điều kiện, chuẩn hóa mã sentinel theo hợp đồng dữ liệu và tách features/target/split/membership. Chỉ dùng 18 biến tại lúc phát sinh khoản vay; loan_id, nhãn, cohort, metadata readiness không được đưa vào đặc trưng.

## 2. Quy trình hiện có

| Hạng mục | Pilot Stage B | M1/M2 |
|---|---|---|
| Điền thiếu số | Median fit trên train | Median theo từng cửa sổ train; nếu toàn cột thiếu, 0 theo mã M1/M2 |
| Điền thiếu phân loại | UNKNOWN | UNKNOWN |
| Mã hóa | OneHotEncoder, handle_unknown=ignore, sparse | Tự xây One-hot CSR tương đương cách biểu diễn, từ điển chỉ học train; mã mới không bật cột |
| Chuẩn hóa | StandardScaler cho biến số LR; XGB không scale | LR tính mean/std trên train sau điền median, áp lên eval; XGB/RF không scale |
| Bộ nhớ | Bộ tiền xử lý gốc đã lưu; demo không đổi kiểu tùy ý | Ma trận CSR float32; chỉ số/cột CSR int32, nhãn int8; thống kê fit và điểm đánh giá float64 |
| Mất cân bằng | Không class_weight/resampling theo cấu hình gốc | LR/RF class_weight=None, không tự cân bằng hoặc đổi nhãn; giữ phân bố tự nhiên |
| Fit/transform | Mô hình app chỉ transform/predict | Fit riêng từng tập train, dùng nguyên tham số để transform eval |

M1/M2 không gọi sklearn OneHotEncoder/StandardScaler theo đúng tên lớp ở mọi notebook: mã tự tính chuẩn hóa và tạo CSR để tiết kiệm RAM; về nguyên tắc tương ứng với One-hot và z-score. XGB/RF dùng dữ liệu đã điền và mã hóa nhưng chưa chuẩn hóa, không phải dữ liệu gốc chưa xử lý. M2 dùng DuckDB lọc theo thời gian, tệp phân mảnh và mảng ánh xạ đĩa (memmap), CSR theo lô; lưu bộ tiền xử lý riêng cho mỗi thí nghiệm. Với XGB, các phần tử 0 ngầm trong ma trận thưa có ngữ nghĩa thiếu theo cách biểu diễn gốc; chuyển sang ma trận đặc có thể thay đổi kết quả, không tự thay.

### Tối ưu kiểu dữ liệu

Đề xuất float64 -> float32 và int64 -> int32 hợp lý nếu kiểm tra trước. M1/M2 đã dùng float32 cho giá trị trong ma trận thưa, int32 cho chỉ số, int8 cho nhãn; giữ float64 khi tính median/mean/std và tính chỉ số. Không đổi toàn bộ dataframe mù quáng: mã khoản vay giữ nguyên dạng, số nguyên có thể vượt [-2147483648,2147483647], mã ngày/giá trị thiếu cần giữ đúng nghĩa, float32 có thể mất độ chính xác. Kiểm tra sai số round-trip, miền, null mask và không ghi đè Gold. Bộ nhớ một phần tử giảm từ 8 xuống 4 byte, nhưng RAM toàn tiến trình không nhất thiết giảm một nửa.

## 3. Cửa sổ thời gian đã thực hiện

M1/M2 quy ước năm đánh giá Y; năm huấn luyện cuối = Y-3. Bắt đầu 3/5/10 năm tương ứng cuối-2/cuối-4/cuối-9; mở rộng từ 1999. Chỉ đưa vào train khi month_index(label_window_end)+3 <= month_index(Y-01). Lag 3 tháng là giả định nghiên cứu nhóm; năm phát sinh không thay thế kiểm tra readiness từng khoản. Mốc kết thúc Y-3 là lựa chọn bảo thủ của M1/M2, không suy ra duy nhất từ horizon 12 tháng.

| Năm đánh giá | 3 năm | 5 năm | 10 năm | Mở rộng |
|---|---|---|---|---|
| 2017 | 2012–2014 | 2010–2014 | 2005–2014 | 1999–2014 |
| 2019 | 2014–2016 | 2012–2016 | 2007–2016 | 1999–2016 |
| 2021 | 2016–2018 | 2014–2018 | 2009–2018 | 1999–2018 |
| 2023 | 2018–2020 | 2016–2020 | 2011–2020 | 1999–2020 |

M1 = 2019 x 4 cửa sổ x 3 mô hình = 12; M2 bổ sung 2017/2021/2023 = 36, tổng 48. NB10 đạt 48/48 kỹ thuật; phê duyệt protocol và reload toàn bộ 48 mô hình là việc riêng. Pilot Stage B là 2012–2016 -> 2019 với 2.688.363 train và 933.708 eval; không phải một kết quả M1/M2 thay thế được.

Đề xuất test OOT 2018, train 2015–2017/2013–2017/2008–2017/1999–2017 là bốn cửa sổ mới. Không thể dùng toàn bộ 2017 có nhãn 12 tháng để mô phỏng fit tại 01/2018; nhiều nhãn chưa khả dụng, còn lag 3 tháng. Nếu áp đúng quy ước M1/M2 cho 2018: 2013–2015, 2011–2015, 2006–2015, 1999–2015, và lọc readiness từng khoản. Nếu nhóm chọn mốc khác, cần ghi rõ ngày fit, kiểm tra readiness và chấp thuận thiết kế trước; không ghi đè kết quả 48 ca. 2024 vẫn giữ nguyên.

## 4. GPU đã sử dụng và đề xuất cuML

M1/M2: LR và RF dùng scikit-learn CPU; XGBoost dùng thư viện xgboost với device=cuda:0 trong mỗi worker được gán một GPU vật lý bằng CUDA_VISIBLE_DEVICES. Hai T4 chạy các cửa sổ độc lập song song, không phải một mô hình phân tán trên cả hai GPU. Có kiểm tra cấu hình booster và nhật ký nvidia-smi. M2 worker time loại trừ tiền xử lý riêng; M1 CPU time có tiền xử lý, không so trực tiếp các con số thời gian cũ.

cuML (RAPIDS) là hướng thử nghiệm tăng tốc LR/RF, chưa triển khai/đo trên dữ liệu dự án. Không thay XGBoost đã chạy CUDA bằng một thuật toán khác. Cần kiểm tra phiên bản CUDA, GPU, cuML, sklearn tương thích; xác nhận thật sự chạy GPU chứ không âm thầm quay về CPU. Theo [tài liệu giới hạn cuML accel](https://docs.rapids.ai/api/cuml/stable/cuml-accel/limitations/), RandomForestClassifier với X sparse có thể quay về CPU; thuật toán RF và bộ giải LR khác sklearn, không đòi hệ số giống từng bit. Không gọi .toarray() toàn bộ dữ liệu mà chưa ước lượng RAM/VRAM.

### Thí nghiệm đề xuất (chưa chạy)

1. Chọn trước một cửa sổ nhỏ 3 năm, eval 2019; dùng đúng manifest, tập hồ sơ, seed, tiền xử lý fit trên train và tiêu chí đánh giá gốc.
2. So CPU sklearn với cuML GPU, giữ đặc trưng và các tham số tương đương khi có thể. Ghi rõ khác biệt bộ giải, regularization, RF bins, dense/sparse, và phiên bản.
3. Đo riêng thời gian chuẩn bị, truyền CPU/GPU, fit, predict, tổng end-to-end; peak RAM/VRAM, GPU utilization, CPU fallback; lặp 3 lần nếu tài nguyên cho phép.
4. So AP, ROC-AUC, Capture@5%, Brier, Log Loss trên cùng eval, ghi chênh lệch. Nhóm thống nhất dung sai chất lượng trước khi mở rộng; không coi nhanh hơn là tốt hơn mặc định.
5. Nếu RF cần dense, tính rows*columns*4 bytes cho float32 trước, tính thêm overhead, thử quy mô nhỏ theo tập mẫu cố định và dùng cùng mẫu CPU/GPU. Không biến thí nghiệm mẫu thành kết quả toàn tập.
6. Nếu kết quả tốt, mở rộng cửa sổ sau khi được duyệt. Không thay mô hình đã nghiệm thu hoặc đụng 2024.

Nguồn: notebook NB06–NB10 bản M2 schema 2 đã dùng, [cấu hình Pilot](https://github.com/huynndacoder/DS317-Team2/blob/main/configs/baseline.yaml), [mã train gốc](https://github.com/huynndacoder/DS317-Team2/blob/main/scripts/model/train_baseline.py), [NB11](../notebooks/11_Stage_B_Demo.ipynb), [tài liệu cuML](https://docs.rapids.ai/api/cuml/stable/cuml-accel/limitations/). M1/M2 notebook gốc không nằm trong repo demo này; nội dung đối chiếu không thay cho gói bàn giao M1/M2.
