# Tiến độ DS317 — 13/12/2026

| Giai đoạn | Hoàn thành | Nghiệm thu |
|---|---|---|
| M1/M2 | 48 cấu hình | Hồ sơ NB10 |
| NB17 | 15/15 | PASS có giới hạn, 419 kiểm tra |
| NB18 | 6/6 | PASS có giới hạn, 255 kiểm tra |
| NB19 | 30/30 | PASS có giới hạn, 1211 kiểm tra |
| NB20 | 12/12 | PASS có giới hạn, 541 kiểm tra, 72/72 chỉ số tính lại từ dự đoán gốc |
| NB21 | 26 lượt xác thực + 4 refit | PASS notebook, 68 kiểm tra, chưa kiểm toán dự đoán gốc |
| NB22 | 6 refit + 18 đánh giá | PASS notebook, 76 kiểm tra, chưa kiểm toán dự đoán gốc |
| NB23 | Chưa chạy | Kiểm định ghép cặp |
| NB24 | Chưa chạy | Holdout 2024 bảo toàn theo log |

Không cộng 18 phép hiệu chuẩn như 18 mô hình mới. Số lượt fit mô hình gốc đã báo cáo: 48+15+6+30+12+30+6=147, gồm 26 lượt xác thực NB21 và 6 refit NB22; không phải 147 cấu hình độc lập. 2018 benchmark có 822454 khoản, 1799 dương, ngân sách 41125 theo quý. Không gọi 2018 là holdout cuối.

## Kết quả NB20
[12 kết quả tóm tắt](../reports/nb20_12_results_summary.csv). RF 10f giảm mẫu âm tăng TP từ 566 lên 611, dùng 111111/3535618 mẫu fit; XGB 18f trọng số vừa 618 TP cao nhất. LR 5f suy giảm khi cân bằng. XGB 10f giảm mẫu âm AP 0.012741736. Cả 12 cấu hình xấu hơn về Brier/log loss so với đối chứng; cần hiệu chuẩn. Chưa tái fit độc lập, chưa đối chiếu từng ID train với Gold.

## Kết quả NB21
[26 lượt xác thực](../reports/nb21_26_validation_trials.csv), [4 kết quả 2018](../reports/nb21_4_final_results_summary.csv). Huấn luyện 2004–2013, xác thực 2016 đã đủ nhãn; chốt theo AP rồi Capture/AUC trước refit 2006–2015. RF chọn trial06 (250 cây, depth16, leaf15): 615 TP, AUC 0.817946. XGB 10f chọn trial02 (500 cây, depth4, LR0.03): AP 0.0128130376, 604 TP. Hai XGB 18f chọn trial02 (350 cây, depth5, LR0.04, min_child_weight5): 615/613 TP. NB21 chỉ nghiệm thu notebook, các Brier/log loss hiển thị 6 chữ số. Không có ý nghĩa thống kê được chứng minh.

## Kết quả NB22
[Phân tích và giới hạn](NB22_CALIBRATION_RESULTS.md). Platt khắc phục sai lệch xác suất do cân bằng, giữ xếp hạng ở độ chính xác hiển thị; isotonic giảm TP ở 6/6 cấu hình. 5/6 khóa Platt, 1/6 isotonic. Chưa có kiểm toán đầu ra độc lập. Tập 2024 chưa được đánh giá theo log. NB14 Stage B riêng không có nghiệm thu mới.

## Bước tiếp theo
Thu đủ ZIP tổng hợp và dự đoán Parquet NB21/NB22 (lưu riêng tư), kiểm tra hash khóa và tái tính chỉ số. NB23 so sánh ghép cặp các ứng viên được khóa, báo cáo khoảng tin cậy và hạn chế do quan sát nhiều lần trên 2018. Chốt thiết kế NB24 trước mở 2024. Không cập nhật app/đưa model vào sản phẩm khi chưa phê duyệt.
