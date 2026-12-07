# Tiến độ DS317 — 07/12/2026

| Giai đoạn | Số cấu hình hoàn thành | Trạng thái |
|---|---:|---|
| M1/M2 | 48 | Đã chạy; hồ sơ NB10 |
| NB17 | 15/15 | PASS có giới hạn; 419 kiểm tra, 10/15 dự đoán gốc kiểm tra độc lập |
| NB18 | 6/6 | PASS có giới hạn; 255/255 kiểm tra, 36/36 chỉ số tính lại |
| NB19 | 30/30 | PASS có giới hạn; 1211/1211 kiểm tra, 180/180 chỉ số tính lại |
| NB20 | 0/12 | Đã xây dựng notebook; 69 kiểm tra cục bộ đạt; chưa chạy dữ liệu thật |
| Tổng | 99 | 51 cấu hình benchmark 2018; 48 cấu hình M1/M2 |

NB17 cố định test 2018, loại cohort 2007–2008. NB18 đối chứng khôi phục hai năm cho 10y/full. NB19 giảm 18 xuống 10/5 đặc trưng theo MI đơn biến trên cohort 2015 (617204 khoản, 650 dương); cùng nhóm đặc trưng cho cả ba thuật toán.

## Kết quả chính
| Tiêu chí | Cấu hình | Giá trị |
|---|---|---:|
| ROC-AUC | XGB full, 18 đặc trưng, bỏ 2007–08 | 0.822708 |
| AP | XGB 10y, 18 đặc trưng, bỏ 2007–08 | 0.0125184 |
| Capture@5% | XGB 10y, 18 đặc trưng, giữ 2007–08 | 0.3418566 |
| Precision@5% | cùng cấu hình | 0.0149544 |
| LR AP cao nhất | 1y, 5 đặc trưng | 0.012246 |
| RF Capture cao nhất | 10y, 10 đặc trưng | 0.314619 |

Test 2018: 822454 khoản, 1799 dương, chọn 41125 khoản theo top 5% từng quý. XGB tốt nhất theo Capture tìm 615/1799 sự kiện. Đây là benchmark hồi cứu, không phải holdout cuối. NB14 V3 chưa có nghiệm thu mới. Holdout 2024 chưa đánh giá theo manifest.

## Bằng chứng
- [NB17 15 kết quả](../reports/nb17_15_results.csv)
- [NB18 6 kết quả](../reports/nb18_6_results.csv)
- [NB19 30 kết quả](../reports/nb19_30_results.csv)
- [NB19 xếp hạng đặc trưng](../reports/nb19_feature_ranking.csv)

Chỉ commit số liệu tổng hợp và mã nguồn; không commit dữ liệu Gold, ID khoản vay, mô hình, dự đoán từng khoản hay notebook có output. CSV được trích từ bản nghiệm thu, có thể có sai số biểu diễn thập phân nhỏ khi trích xuất. PASS có giới hạn: không có Gold gốc để đối chiếu độc lập từng ID train, chưa tái fit, MI chưa tính lại từ Gold, chưa kiểm định ý nghĩa thống kê. Không suy diễn nhân quả hay ưu thế tuyệt đối. Nhánh NB19 giữ 2007–2008 chưa chạy.

## NB20
[Thiết kế và hướng dẫn thực thi 12 cấu hình](NB20_IMBALANCE.md). Chưa nghiệm thu kết quả huấn luyện.
