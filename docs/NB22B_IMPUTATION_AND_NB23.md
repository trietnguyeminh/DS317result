# NB22B — Mean/Mode và NB23 — Kiểm định ghép cặp (14/12/2026)

## Trạng thái
Phương pháp cũ là Median/UNKNOWN; mean/std của LR là chuẩn hóa, không phải mean imputation. Yêu cầu mới: Mean cho biến số, Mode cho biến phân loại. Không ghi đè Gold, không sửa số liệu cũ. NB22B đã tạo ba notebook trực tiếp trong chat, 19 kiểm tra cục bộ; chưa chạy Gold thật. NB23 đã tạo notebook CPU, kiểm tra công thức metric có trọng số trên 10 mẫu bootstrap giả lập; chưa chạy bootstrap trên dữ liệu NB22B. Không mở 2024.

## Thiết kế NB22B
7 cấu hình (6 NB22 + LR 18f 10y exclude không trọng số NB17); 2 nhánh mean_mode và median_unknown, 14 lượt fit, mỗi lượt đánh giá raw/Platt/isotonic. Mean/Mode chạy trước. Mean, mode, danh mục, scaling chỉ fit trên full training; mode đồng hạng chọn theo thứ tự từ điển; toàn cột thiếu fallback 0/UNKNOWN và ghi audit. Giữ tập Gold, membership, seed, chính sách mất cân bằng, đặc trưng, tham số; cùng mẫu âm khi giảm mẫu. Hiệu chuẩn lại 2016, khóa phương pháp trước 2018. So sánh raw để cô lập tác động điền thiếu; so sánh pipeline đã hiệu chuẩn bao gồm tác động hiệu chuẩn lại. Không tuyên bố 48 cấu hình đa năm hay toàn bộ NB17–NB22 đã chuyển Mean/Mode. Nếu nhóm bắt buộc tất cả benchmark dùng Mean/Mode cần tái thực thi tương ứng. Tài liệu và báo cáo cũ phải tiếp tục ghi Median/UNKNOWN.

## Kiểm định thực tế sơ bộ
Đọc lại 4 Parquet từ ZIP nghiệm thu NB19 RF 10f 10y, NB20 RF 10f giảm mẫu âm, XGB 18f giữ 2007–08 trọng số vừa, XGB 10f bỏ 2007–08 giảm mẫu âm. Mỗi tệp có 822454 khoản, 1799 dương, digest ID/cohort/label 1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625. Chọn ceil(5% n) từng quý, score giảm dần, loan_id tăng dần khi bằng điểm, 41125 hồ sơ. TP tái lập 566,611,618,607. Kiểm định McNemar chính xác trên 1799 khoản dương, điều kiện trên cờ top5 quan sát, hiệu chỉnh Holm trong 3 so sánh thăm dò.
- RF giảm mẫu âm so với RF NB19: +45 TP, +2.5014 điểm phần trăm capture, 101 chỉ mới bắt được và 56 chỉ cũ bắt được, p=0.00041037; Holm=0.00123111.
- RF NB20 so với XGB18 NB20: -7 TP, p=0.65923676; Holm=0.77900526.
- XGB10 NB20 so với XGB18 NB20: -11 TP, p=0.38950263; Holm=0.77900526.
[CSV kèm hash dự đoán](../reports/nb23_preliminary_NB19_NB20_mcnemar.csv).
Đây là phân tích thăm dò 2018 đã quan sát nhiều lần, không chứng minh nhân quả hay tương đương. Cờ top5 có phụ thuộc do ngân sách; kiểm định điều kiện này không thay bootstrap tái xếp hạng.

## NB23 đầy đủ (chưa chạy)
Nhập ZIP riêng tư NB22B với cả hai nhánh; kiểm tra SHA dự đoán, khóa hiệu chuẩn, ID/nhãn, cùng điều kiện train, tính lại 6 metric. Bootstrap ghép cặp phân tầng quý và nhãn, 1000 lần, cùng số lần xuất hiện khoản vay cho mọi mô hình; tính lại ngân sách top5 trong từng mẫu. Khoảng tin cậy percentile 95% từng so sánh cho AUC, AP, Capture, Precision, Brier và Log Loss. Bảy so sánh raw Mean/Mode vs Median/UNKNOWN là chính; pipeline hiệu chuẩn và các ứng viên là phụ. Holm trên p chính xác có điều kiện của 7 so sánh chính. CI riêng từng so sánh, không phải CI đồng thời; không chứng minh tổng quát hóa thời gian. Chưa kiểm toán đầu ra NB21/NB22 cũ. Không commit dữ liệu khoản vay, dự đoán, model. Notebook thực thi cung cấp qua chat, chưa đồng bộ notebook mới lên repo.

## Bàn giao Power BI
Chốt phiên bản Gold, phạm vi cohort, nhãn D90/REO 12 tháng, tỷ lệ theo đúng mẫu số, quy tắc thiếu/sentinel, số liệu population gốc vs fit sau undersampling, giữ/bỏ khủng hoảng, top5 theo quý, chỉ số AP/AUC/Calibration, nguồn CSV và phiên bản trước đưa vào báo cáo. Không trộn số liệu từ hai phương pháp imputation. Power BI mô tả phân bố Gold riêng, kết quả mô hình lấy báo cáo đã kiểm chứng.
