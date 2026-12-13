# NB22 — Hiệu chuẩn xác suất, 13/12/2026

## Nghiệm thu
PASS ở cấp notebook, chưa kiểm toán tệp đầu ra. 6/6 mô hình refit, 18/18 phương pháp đánh giá; 76/76 kiểm tra từ hai notebook: lỗi ô chạy, mã băm nguồn nhúng, khớp mã nguồn bản bàn giao, preflight theo log, đủ phương pháp, quy tắc lựa chọn theo log loss, thứ tự khóa trước 2018, cờ tái lập, TP/Capture và các chỉ số xếp hạng ở độ chính xác hiển thị. Kaggle RF version 382245822 (356.2 giây, 89 tệp), XGB version 382245980 (1054.1 giây, T4 x2, 347 tệp), đều successful. Có cảnh báo chuyển sang đường dự đoán DMatrix vì dữ liệu CPU/booster CUDA; không phải lỗi huấn luyện. Chưa tải ZIP đầu ra riêng tư hoặc kiểm tra lại điểm dự đoán, model, bộ hiệu chuẩn, SHA tệp đầu ra/lock. CSV NB22 trích từ bảng notebook làm tròn 6 chữ số; không phải CSV gốc.

## Thiết kế
Cố định 10y 2006–2015, giữ/bỏ 2007–2008 theo cấu hình, đặc trưng và tham số đã khóa NB18/NB20/NB21. 2016 nhãn khả dụng Jan 2018: 534342 khoản, 675 dương; Q1 125465/161, Q2 207829/232, Q3 200415/281, Q4 633/1. Học hiệu chuẩn Q1–Q2 (333294/393), chọn trên Q3–Q4 (201048/282), ưu tiên log loss rồi Brier, refit trên toàn bộ 2016. Q4 rất ít do readiness, không đại diện đầy đủ cho quý. 2016 đã dùng tìm tham số NB21, không phải tập độc lập; đây là hiệu chuẩn hồi cứu tại Jan 2018, không mô phỏng dự đoán năm 2016 thực thời. Khóa phương pháp trước khi đánh giá 2018. Không đọc nhãn 2024 theo thiết kế/log.

## Phát hiện
- Platt (logistic trên logit điểm gốc) giữ AUC/AP và TP top 5% ở cả 6 cấu hình ở độ chính xác hiển thị; Log Loss giảm cả 6. XGB 10f giảm mẫu âm: 0.055386 → 0.013919, RF 10f: 0.052461 → 0.013951. Brier tương ứng 0.008452 → 0.002173 và 0.006331 → 0.002170. ECE giảm mạnh nhưng là 10 nhóm đều số lượng, không bảo đảm hiệu chuẩn từng phân nhóm.
- Isotonic giảm TP top 5% cả sáu cấu hình (2–29 sự kiện) và AP; các điểm bằng nhau do hàm không giảm có thể ảnh hưởng xếp hạng. Chọn từ 2016: Platt 5/6; isotonic 1/6 (XGB 18f không cân bằng đã tối ưu). Không đổi lựa chọn hồi tố chỉ vì kết quả 2018.
- XGB 18f trọng số vừa tham số gốc + Platt: 618 TP, Capture 0.343524, AP 0.012263, AUC 0.820876, Log Loss 0.014038. RF 10f tối ưu + Platt: 615 TP, Capture 0.341857, AP 0.012597, AUC 0.817946, Log Loss 0.013951, Brier 0.002170. XGB 10f tối ưu + Platt: 604 TP, AP 0.012813, Log Loss 0.013919. XGB 18f không cân bằng gốc + Platt: 615 TP, AUC 0.821458, ECE 0.000165, mean_score 0.002172 gần tỷ lệ thực tế 0.0021873564. Giữ các ứng viên, chưa chọn mô hình cuối.
- Mốc hằng số dùng tỷ lệ thực tế 2018 (chỉ mô tả hậu nghiệm, không phải mô hình triển khai): Brier 0.002182572, Log Loss 0.015582655. Các Brier gần nhau; không diễn giải là xác suất hoàn hảo. Hai cấu hình trọng số vừa + Platt vẫn có Brier hơi cao hơn mốc hậu nghiệm này. Cần báo cáo thêm mốc xác suất hằng học từ quá khứ.
- Không tuyên bố ý nghĩa thống kê; 2018 đã được quan sát qua nhiều vòng. NB23 cần so sánh ghép cặp trên cùng ID, bootstrap phân tầng theo quý, CI cho chênh lệch AP/AUC/Capture/Brier/Log Loss, giữ ngân sách quý; kiểm tra dự đoán gốc NB21/NB22, không chọn theo 2024. NB24 chỉ mở 2024 sau khi chốt quy trình và được nhóm phê duyệt.

## Nguồn
[18 kết quả hiển thị 2018](../reports/nb22_18_results_display.csv), [18 hàng chọn phương pháp 2016](../reports/nb22_2016_method_selection_display.csv).
Kaggle riêng tư: https://www.kaggle.com/code/nguyenminhtric/rfnb22?scriptVersionId=382245822 ; https://www.kaggle.com/code/nguyenminhtric/nb22xgb?scriptVersionId=382245980 .
Mã nhúng nb22_calibration.py SHA-256 12b91f5253b73fe84faee71ad7306d41ab078bd4ed2c7a43846d977205c90d70; nb22_runner.py f6b81d2094542054f1b4a25ae8936cddead991b9fdecb29f814b55a4bd50cfb1.
Chỉ commit bảng tổng hợp và tài liệu; không commit ID khoản vay, dự đoán, Gold, model, notebook chứa output.
