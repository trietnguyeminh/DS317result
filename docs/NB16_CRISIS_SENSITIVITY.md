# NB16 — Full History không gồm khoản vay phát sinh 2007–2008

Mục tiêu: kiểm tra độ nhạy của Full History khi bỏ đúng hai năm phát sinh 2007 và 2008. Không loại các năm đánh giá, không lọc theo nhãn, không đổi tham số, không sử dụng 2024. Đây là giả thuyết hồi cứu sau khi đã quan sát M1/M2, chưa phải kết luận nhân quả.

**Chạy:** import [notebook NB16](../notebooks/16_Full_History_Excl_2007_2008.ipynb), gắn riêng tư ds0011. Chọn MODEL=xgb và GPU T4 (T4 x2 cũng được; một worker dùng một GPU), EVAL_YEARS=[2017,2019,2021,2023]. Sau đó LR (CPU), RF (CPU, mỗi lần một năm để hạn chế timeout). Không cần stagebb hoặc NB14. Mỗi lần chạy có thư mục mới, không sửa kết quả cũ.

**Kiểm chứng:** bốn hash Gold; đối chiếu số hồ sơ và số dương của Full History gốc, tập đánh giá gốc; đếm số bỏ từng năm; tập mới = Full đủ điều kiện trừ đúng cohort 2007/2008; không trùng eval, nhãn sẵn sàng; M2 shard và tiền xử lý gốc; kiểm tra hash đầu ra; đối chiếu ID/cohort/nhãn dự đoán với Gold; tính lại metric độc lập bằng bộ đánh giá NB10; kiểm tra XGBoost không fallback CPU. Kết quả được gắn tên expanding_excl_2007_2008; nội bộ worker sử dụng expanding, nhưng root/manifest tách riêng.

**So sánh:** Original Full vs Full excl 2007/08 vs 10y theo từng năm, cùng ba thuật toán. Precision@5%, Capture@5% (Recall@5%), AP, ROC-AUC, Brier, Log Loss. Trung bình 4 năm chỉ khi đủ 4 năm/mô hình. So 2019 với M1 cần ghi chú khác biệt triển khai bộ tiền xử lý/môi trường: nhánh mới dùng worker M2 đã khóa, không bảo đảm tái tạo bitwise M1. Không được tuyên bố tác động thuần túy của loại năm khi có khác biệt phiên bản/phương pháp; nếu cần kiểm soát tuyệt đối, chạy đối chứng Full gốc bằng cùng worker/môi trường.

**Đầu ra:** /kaggle/working/nb16_crisis_runs/ chứa các run riêng tư (không công khai loan_id, model, membership); /kaggle/working/nb16_summary_{model}.zip chứa bảng tổng hợp và 4 biểu đồ mỗi lần hoàn thành các năm yêu cầu. Nếu RF chạy riêng từng năm, tải ZIP mỗi lần và giữ tên phân biệt theo năm. Chỉ dùng các run có TECHNICAL_PASS. Không coi PASS kỹ thuật là kết quả tăng điểm. Chưa chạy dữ liệu thật trong lần tạo mã.
