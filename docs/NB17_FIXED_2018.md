# NB17 — Cố định đánh giá 2018, loại 2007–2008

Đây là thiết kế thay thế theo yêu cầu nhóm; không xóa 48 kết quả cũ. Chỉ dùng dữ liệu Gold ds0011 đúng SHA-256. Mốc fit 2018-01; giữ quy ước Y-3, train kết thúc 2015; từng nhãn kết thúc +3 tháng <= 2018-01. 1y=2015; 3y=2013–15; 5y=2011–15; 10y=2006–15 trừ 2007–08 (8 năm); expanding=1999–15 trừ 2007–08 (15 năm). Không bù năm bị loại. Loại theo cohort phát sinh khoản vay, không theo tháng sự kiện. Test toàn bộ Gold đủ điều kiện cohort 2018. Tất cả các mô hình cùng ID/nhãn eval, kiểm tra digest, và cùng membership train cho từng window. 2018 từng xuất hiện trong train của các nghiên cứu trước: không tuyên bố là holdout độc lập. Kiểm toán cửa sổ nhãn giao tháng 3/2020; không tự loại eval hoặc đổi nhãn.

## Kaggle
- [NB17](../notebooks/17_Fixed_2018_Exclude_2007_2008.ipynb), attach riêng tư selaninguyen/ds0011; không cần NB16, stagebb hay audit dataset.
- MODEL=xgb: T4 GPU (một GPU/worker, chạy tuần tự); MODEL=lr và rf: CPU. WINDOWS_TO_RUN mặc định đủ năm cửa sổ. RF có thể tách 1–2 cửa sổ/session; mỗi lần tải ZIP tổng hợp riêng để ghép. Giữ phiên bản thư viện nhất quán.
- Tái sử dụng bộ tiền xử lý CSR, median, UNKNOWN, one-hot, LR scaling và worker M2 đã khóa; chỉ mở rộng scope 2018/1y và loại cohort. Không resampling, không class weight, không huấn luyện 2024.
- Kết quả riêng tư tại /kaggle/working/nb17_2018_runs/. ZIP nb17_summary_<run_id>.zip chỉ có thống kê, biểu đồ, manifest và kiểm chứng theo quý, không có loan_id. Lấy cả ZIP nếu chạy partial; chỉ rows technical_pass=True được ghép.

## Tổng hợp
Giải nén các ZIP vào một thư mục, mỗi ZIP một thư mục con. Chạy python notebooks/17_merge_results.py <folder>. Cần pandas, matplotlib. Chỉ xuất đủ bốn plot sau khi xác nhận 15/15 unique, cùng digest eval, hash Gold, code, tập train. Precision@5%, AP, ROC-AUC, Recall/Capture@5%. Recall và Precision tại ngưỡng 0.5 chỉ là chẩn đoán phụ, không tối ưu trên test. Nếu khác phiên bản thư viện, cảnh báo và công bố giới hạn. Không đánh giá 2024; không chọn mô hình phát hành dựa vào 2018 đã xem.
