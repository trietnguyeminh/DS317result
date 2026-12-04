# Hướng dẫn đọc chỉ số đánh giá DS317

## 1. Bài toán và đơn vị

Nhãn y=1: khoản vay mua nhà có sự kiện quá hạn nghiêm trọng/REO trong 12 tháng đầu theo định nghĩa nhãn v3 của nhóm. y=0: không có sự kiện theo định nghĩa đó. Không đồng nhất y=1 với mọi trường hợp trễ hạn hoặc mất vốn. Điểm p = score thuộc [0,1], càng cao càng được ưu tiên kiểm tra; p=0.005 nghĩa là 0,5%, không phải 5%. Chưa hiệu chuẩn tốt thì không diễn giải điểm như xác suất thực tế đáng tin cậy.

- Stage B: 933.708 khoản vay năm 2019, 24.100 dương, 909.608 âm, tỷ lệ dương 2,5811%. Mô hình Pilot học trên 2012–2016.
- M1/M2: 48 thực nghiệm với các năm đánh giá 2017/2019/2021/2023, ba thuật toán và bốn cửa sổ. Không lấy số đo Stage B thay cho M1/M2.
- CSV lưu tỷ lệ dưới dạng số thập phân 0–1, trừ tên cột có đơn vị khác rõ ràng. Nhân 100 để hiển thị %. Số lượng TP/FP/TN/FN là số khoản vay, Lift là số lần, Log Loss là độ mất mát logarit tự nhiên, không phải phần trăm. So sánh chênh lệch hai tỷ lệ theo điểm phần trăm, không nhầm với thay đổi tương đối.

## 2. Ma trận nhầm lẫn (cần ngưỡng t)

Quy tắc: dự đoán 1 nếu p >= t; dự đoán 0 nếu p < t. Ngưỡng là quyết định gắn cờ, không thay đổi điểm p.

| Nhãn thật / nhãn dự đoán | 0 | 1 |
|---|---:|---:|
| 0 | TN: âm đúng | FP: cảnh báo nhầm |
| 1 | FN: bỏ sót | TP: dương đúng |

TP: số khoản có sự kiện và được cảnh báo. FP: số khoản không có sự kiện nhưng bị cảnh báo. TN: số khoản không có sự kiện và không cảnh báo. FN: số khoản có sự kiện nhưng bị bỏ sót. Mỗi đại lượng là số nguyên từ 0 đến N; tổng bằng N. TP+FN = số dương thực, TN+FP = số âm thực. Không so số tuyệt đối giữa hai tập có quy mô khác nhau mà không xét mẫu số.

Ví dụ giả định 1.000 khoản, 20 có sự kiện, gắn cờ 50 khoản, trong đó 8 có sự kiện: TP=8, FP=42, FN=12, TN=938. Accuracy=94,6%, nhưng mô hình luôn dự đoán 0 có Accuracy=98% và Recall=0%. Đây là lý do không dùng Accuracy một mình cho bài toán mất cân bằng.

## 3. Chỉ số theo ngưỡng và theo năng lực xử lý

| Chỉ số (tên cột) | Công thức / thang đo | Hướng tốt | Ý nghĩa |
|---|---|---|---|
| Precision | TP/(TP+FP), [0,1] | Cao | Trong hồ sơ gắn cờ, tỷ lệ thực sự có sự kiện |
| Recall / TPR | TP/(TP+FN), [0,1] | Cao | Trong toàn bộ sự kiện, tỷ lệ phát hiện được |
| Specificity / TNR | TN/(TN+FP), [0,1] | Cao | Tỷ lệ âm thật được nhận diện đúng |
| FPR | FP/(FP+TN), [0,1] | Thấp | Tỷ lệ âm thật bị gắn cờ nhầm |
| F1 | 2TP/(2TP+FP+FN), [0,1] | Cao | Trung bình điều hòa Precision và Recall |
| Accuracy | (TP+TN)/N, [0,1] | Cao, nhưng không đủ | Tỷ lệ nhãn đúng |
| flagged_rate | (TP+FP)/N, [0,1] | Theo năng lực | Khối lượng hồ sơ phải xử lý |
| prevalence / event_rate | (TP+FN)/N, [0,1] | Không tối ưu | Tỷ lệ sự kiện thực tế |
| Precision@5% | TP được chọn / k, [0,1] | Cao | Hiệu suất trong danh sách 5% ưu tiên |
| Capture@5% | TP được chọn / tổng dương, [0,1] | Cao | Tỷ lệ sự kiện bắt được với ngân sách 5% |
| Lift@5% | Precision@5% / prevalence, >=0 lần | Cao | Mức tập trung sự kiện so với chọn ngẫu nhiên (mốc 1 lần) |

Mẫu số bằng 0: báo N/A (không xác định), không tự gán 0. Ví dụ trên Precision=16%, Recall=40%, F1=22,86%, Specificity=95,71%, FPR=4,29%, flagged_rate=5%, Lift=8 lần. Chi phí minh họa = FN * chi phí bỏ sót + FP * chi phí cảnh báo nhầm. Với chi phí giả định 10 và 1, chi phí = 162 đơn vị quy ước, không phải USD thực tế.

### Quy ước Top-5% của nhóm

Với mỗi quý q có n_q hồ sơ, k_q = ceil(0.05*n_q); sắp điểm giảm dần, hòa điểm dùng loan_id tăng dần (mã chỉ để phân thứ tự, không đưa vào X). Capacity-pooled Capture = tổng TP được chọn qua quý / tổng dương qua quý. Precision pooled = tổng TP được chọn / tổng k_q; Lift pooled = Precision pooled / prevalence toàn tập.

Capture toàn năm (global ranking) chọn ceil(0.05*N) từ cả năm, khác capture theo quý. Trung bình không trọng số các quý (macro) cũng khác pooled. Trong M1/M2, `capture_at_5pct_quarterly` là chỉ số ngân sách theo quý; `capture_at_5pct_global` là xếp hạng toàn năm. NB14 báo riêng ba cách. Không nhầm Top-5% (số lượng hồ sơ) với ngưỡng xác suất 5%.

## 4. Chỉ số xếp hạng không cần một ngưỡng cố định

**AP (Average Precision; độ chính xác trung bình theo đường Precision–Recall)**: AP = sum((R_i - R_{i-1}) * P_i), với các mức recall tăng dần. Thang [0,1], lớn hơn tốt hơn. Không phải Accuracy, không phải xác suất một khách hàng, không phải diện tích PR tính bằng hình thang (trapezoidal PR-AUC). Mốc tham chiếu xếp hạng ngẫu nhiên/điểm hằng là tỷ lệ dương (xấp xỉ đối với ngẫu nhiên hữu hạn). AP đặc biệt hữu ích khi sự kiện hiếm. So AP giữa các năm cần xem prevalence từng năm.

**ROC-AUC**: diện tích dưới đường TPR theo FPR khi quét ngưỡng. Thang [0,1]; 0,5 là xếp hạng ngẫu nhiên, 1 là hoàn hảo, dưới 0,5 có thể là thứ tự đảo chiều. Có thể hiểu là xác suất một khoản dương ngẫu nhiên có điểm cao hơn một khoản âm ngẫu nhiên, tính nửa điểm cho hòa. Không phải tỷ lệ dự đoán đúng. Với dữ liệu mất cân bằng, ROC-AUC tương đối cao chưa bảo đảm Precision cao.

AP và ROC-AUC đo khả năng phân biệt/xếp hạng, không xác nhận độ tin cậy tuyệt đối của xác suất. Khi chỉ có một lớp, bộ đánh giá nhóm báo N/A cho AP/AUC theo quý.

## 5. Chỉ số xác suất và hiệu chuẩn

| Chỉ số | Công thức / thang | Hướng tốt | Giải thích |
|---|---|---|---|
| Brier Score | mean((p-y)^2), [0,1] | Thấp | Sai số bình phương giữa xác suất và nhãn; 0 là hoàn hảo |
| Log Loss | -mean(y*ln(p)+(1-y)*ln(1-p)), >=0, lý thuyết không có trần | Thấp | Phạt rất mạnh dự đoán tự tin nhưng sai |
| ECE | sum(n_b/N * abs(mean(p)_b-mean(y)_b)), [0,1] | Thấp | Độ lệch hiệu chuẩn bình quân theo nhóm |
| mean_score | mean(p), [0,1] | Gần prevalence | Chỉ kiểm tra sai lệch trung bình, không đủ đánh giá từng nhóm |
| observed_rate | mean(y) trong nhóm, [0,1] | Tham chiếu | Tỷ lệ sự kiện thật trong nhóm |

Brier/Log Loss của bộ đánh giá gốc dùng p được giới hạn vào [1e-12,1-1e-12] để tránh log(0); NB13 có cách tính log loss riêng với epsilon 1e-15. NB14 dùng quy ước gốc. ECE NB13/NB14 dùng tối đa 10 nhóm phân vị, gộp biên trùng, không tách điểm đồng hạng tùy ý; ECE phụ thuộc cách phân nhóm, không phải chỉ số tuyệt đối độc lập phương pháp. NB13 không công bố tỷ lệ quan sát ở nhóm dưới 30, ECE có thể N/A nếu không bao phủ đủ. Biểu đồ độ tin cậy: trục x = xác suất trung bình, y = tỷ lệ thực tế, đường chéo là lý tưởng; điểm phía trên đường chéo nghĩa là đánh giá thấp rủi ro. Brier và Log Loss phản ánh cả phân biệt và hiệu chuẩn, không chỉ hiệu chuẩn.

Mốc xác suất hằng nên lấy tỷ lệ dương trên tập huấn luyện hoặc tập hiệu chuẩn độc lập. Dùng tỷ lệ thực tế 2019 làm mốc hồi cứu chỉ có ý nghĩa mô tả, không phải dự báo ngoài mẫu. Brier/Log Loss không phải phần trăm chính xác; không đổi thành Accuracy bằng 1 - metric.

## 6. Đọc số liệu thực tế Stage B (Pilot, 2019)

| Chỉ số | LR | XGBoost |
|---|---:|---:|
| AP | 0,055705 | 0,054566 |
| ROC-AUC | 0,704997 | 0,689814 |
| Capture@5% theo quý | 15,1452% | 15,8174% |
| Brier | 0,025671 | 0,025638 |
| Log Loss | 0,170606 | 0,169971 |
| ECE (NB13, nhóm phân vị) | 2,4448% | 2,4170% |
| Điểm trung bình (NB13) | 0,1363% | 0,1641% |

AP LR khoảng 2,16 lần prevalence 2019 (=0,025811); đây chỉ là tỷ số AP/mốc tham chiếu, không phải Lift@5%. ROC-AUC LR ~0,705 nghĩa là khả năng xếp điểm dương cao hơn âm khoảng 70,5% (tính nửa điểm khi hòa), không phải 70,5% hồ sơ đoán đúng. Capture LR khoảng 15,15% trên 24.100 sự kiện; XGB khoảng 15,82%. Hai mô hình bắt được nhiều hơn 5% sự kiện theo mốc chọn ngẫu nhiên xấp xỉ, nhưng vẫn bỏ sót phần lớn sự kiện khi ngân sách chỉ 5%. XGB có Capture cao hơn trong Pilot dù AP/AUC thấp hơn. Tỷ lệ dương thật 2,5811% cao hơn rõ rệt mean_score; cần nghiên cứu hiệu chuẩn, không kết luận xác suất tốt.

NB11–NB13 và 45 ca kiểm thử chứng minh tái lập/kiểm soát chức năng, không chứng minh độ chính xác dự đoán. Sai số tái lập = abs(score_new-score_saved), thang 0–1, yêu cầu <=1e-8 trên 1.024 mẫu; 45/45 PASS là số ca đạt yêu cầu kiểm thử, không phải Accuracy 100%. SHAP/đóng góp LR ở thang log-odds, không phải điểm phần trăm hay tác động nhân quả. NB14 đang nghiên cứu; chưa công bố hiệu quả sau hiệu chuẩn trong tài liệu này.

## 7. Đọc kết quả M1/M2

Dùng AP và Capture@5% theo quý để xem khả năng ưu tiên khoản vay; ROC-AUC bổ trợ, Brier/Log Loss xem chất lượng xác suất. So cùng năm, cùng tập đánh giá và cùng quy tắc top-k; lấy trung bình các năm khi báo cáo, kèm số liệu từng năm và độ biến thiên. Không lấy AP năm này so với năm khác mà bỏ qua tỷ lệ sự kiện. Không trộn kết quả Pilot và M1/M2. Giữ 2024 là tập kiểm tra cuối cùng.

Nguồn: [bộ đánh giá gốc](https://github.com/huynndacoder/DS317-Team2/blob/main/scripts/model/train_baseline.py), [cấu hình baseline](https://github.com/huynndacoder/DS317-Team2/blob/main/configs/baseline.yaml), NB10 kiểm chứng M1/M2, [NB13](../notebooks/13_Stage_B_Diagnostics.ipynb), [product_controls.py](../product_controls.py).
