"""Local-only DS317 research demonstration."""
import os
import hashlib
import json
import numpy as np
from pathlib import Path
import pandas as pd
import streamlit as st
from stage_b import load_system, NUMERIC, CATEGORICAL, LABELS, RUN_ID, GOLD_HASHES, PILOT_HASHES
from diagnostics import baseline_values, synthetic_cases
from product_controls import read_audit, quality_check, label_category, batch_predict

ROOT = Path(__file__).resolve().parent
GOLD_DIR = Path(os.getenv("GOLD_DIR", str(ROOT / "output/research")))
PILOT_DIR = Path(os.getenv("PILOT_DIR", str(ROOT / "output/baseline/run")))
st.set_page_config(page_title="Mortgage Risk | DS317", page_icon="🏠", layout="wide")
st.title("Mortgage Risk")
st.caption("DS317 · Stage B · Rủi ro quá hạn nghiêm trọng/REO trong 12 tháng")
st.sidebar.header("Nghiên cứu Stage B")
st.sidebar.write("Huấn luyện: 2012–2016 · Đánh giá: 2019")
st.sidebar.write("Freddie Mac, Mỹ · 18 đặc trưng")
st.sidebar.warning("Chỉ phục vụ nghiên cứu; không dùng để quyết định cấp tín dụng.")
if st.sidebar.button("Kiểm chứng lại mô hình"):
    st.cache_resource.clear()
    st.rerun()

@st.cache_resource(show_spinner=False)
def cached(gold, pilot):
    return load_system(gold, pilot)

try:
    with st.spinner("Kiểm tra 9 tệp và tái tạo 1.024 dự đoán..."):
        system = cached(str(GOLD_DIR), str(PILOT_DIR))
except Exception as exc:
    st.error(f"Không thể khởi động: {exc}")
    st.info("Xem README.md để đặt đúng dữ liệu và phiên bản thư viện.")
    st.stop()

st.sidebar.success("Kiểm chứng khởi động đạt")
names = {"lr": "Logistic Regression", "xgb": "XGBoost"}
audit_path=Path(os.getenv("DIAGNOSTICS_REPORT",str(ROOT/"output/diagnostics/stage_b_diagnostics.json")))
audit=None
audit_error=None
try:
    audit=read_audit(audit_path,RUN_ID,GOLD_HASHES,PILOT_HASHES,NUMERIC,CATEGORICAL)
except Exception as exc:
    audit_error=str(exc)
if audit is None:
    st.sidebar.warning("Thiếu NB13 hợp lệ: dự đoán thông thường bị khóa.")
else:
    st.sidebar.success("Đã đọc thống kê NB13")
st.sidebar.markdown("### Ngưỡng phân loại minh họa")
wide=st.sidebar.checkbox("Mở toàn khoảng 0–100%",key="wide_threshold")
if wide:
    threshold_pct=st.sidebar.slider("Ngưỡng (%)",0.0,100.0,0.1,0.01,key="threshold_wide")
else:
    threshold_pct=st.sidebar.slider("Ngưỡng (%)",0.0,5.0,0.1,0.005,key="threshold_fine",format="%.3f%%")
threshold=threshold_pct/100
st.sidebar.caption("Dùng cùng ngưỡng cho hai mô hình để minh họa. Chưa chọn ngưỡng nghiệp vụ; năm 2019 chỉ dùng mô tả.")

def show_scores(scores, show_label=False):
    cols = st.columns(2)
    for col, (key, name) in zip(cols, names.items()):
        col.metric(name, f"{100*scores[key]:.6f}%")
        if show_label:
            col.write("Nhãn theo ngưỡng: "+str(int(scores[key]>=threshold)))
    st.bar_chart(pd.DataFrame({"Điểm xác suất (%)": {names[k]: 100*v for k,v in scores.items()}}))
    st.caption("Điểm mô hình gốc; chưa xác nhận hiệu chuẩn trên hồ sơ này. Không phải kết luận cấp tín dụng.")
    if abs(scores["lr"]-scores["xgb"]) >= .20:
        st.warning("Hai mô hình chênh ít nhất 20 điểm phần trăm. Đây là ngưỡng cảnh báo minh họa, không phải ngưỡng nghiệp vụ. Xem Phân tích mô hình.")

t1,t2,t3,t4,t5,t6 = st.tabs(["Dự đoán hồ sơ", "Ví dụ thực tế", "Hiệu quả mô hình", "Nghiệm thu", "Phân tích mô hình", "Kiểm thử CSV"])
with t1:
    st.subheader("Nhập hồ sơ giả định")
    mode=st.radio("Chế độ",["Thông thường","Thí nghiệm"],horizontal=True,key="loan_mode")
    experimental=mode=="Thí nghiệm"
    if experimental:
        st.warning("Chỉ phục vụ kiểm tra độ nhạy. Điểm đầu ra không được coi là xác suất đáng tin cậy hoặc nhãn nghiệp vụ.")
    else:
        st.caption("Cần đủ 18 trường và không nằm ngoài miền đã quan sát. Đây là kiểm soát bảo thủ cho demo, không phải quy tắc xét duyệt khoản vay.")
    defaults = dict(zip(NUMERIC, ["200000","360","4.5","80","80","35","0","1","720"]))
    preset=dict(zip(CATEGORICAL,["N","C","SF","MD","P","N","N","N","multiple"]))
    if st.button("Nạp hồ sơ mẫu TC16",key="preset16"):
        for k,v in defaults.items():
            st.session_state[k]=v
        for k,v in preset.items():
            st.session_state[k]=v if v in system["allowed"][k] else ""
        st.session_state.pop("manual_result",None)
    with st.form("loan"):
        values = {}
        st.markdown("#### Đặc trưng định lượng")
        cols = st.columns(3)
        for i, name in enumerate(NUMERIC):
            with cols[i%3]:
                values[name] = st.text_input(LABELS[name], defaults[name], key=name)
        st.markdown("#### Đặc trưng phân loại")
        cols = st.columns(3)
        for i, name in enumerate(CATEGORICAL):
            with cols[i%3]:
                values[name] = st.selectbox(LABELS[name], [""]+system["allowed"][name],
                    format_func=lambda v,k=name: label_category(k,v), key=name)
        submit = st.form_submit_button("Kiểm tra và dự đoán", type="primary", use_container_width=True)
    if submit:
        st.session_state.pop("manual_result",None)
        st.session_state.pop("diagnostic_values",None)
        st.session_state.pop("explanation",None)
        st.session_state.pop("curve",None)
        try:
            frame=system["validate"](values)
            quality=quality_check(frame,audit,NUMERIC,CATEGORICAL)
            result={"mode":mode,"quality":quality,"values":dict(values)}
            if quality["allowed"] or experimental:
                result["scores"],_=system["predict"](values)
                st.session_state["diagnostic_values"]=dict(values)
            st.session_state["manual_result"]=result
        except Exception as exc:
            st.error(str(exc))
    result=st.session_state.get("manual_result")
    if result and result["mode"]==mode:
        quality=result["quality"]
        st.caption("Kết quả của hồ sơ đã gửi gần nhất. Thay đổi thông tin cần gửi lại biểu mẫu.")
        st.metric("Thông tin được cung cấp",f"{18-quality['missing']}/18")
        for message in quality["blockers"]:
            st.warning(message)
        for message in quality["warnings"]:
            st.info(message)
        if "scores" in result:
            if experimental:
                st.warning("Kết quả thí nghiệm; không gán nhãn theo ngưỡng.")
            else:
                st.success("Qua kiểm soát dữ liệu đơn biến và tính đầy đủ; không bảo đảm xác suất đã hiệu chuẩn.")
            show_scores(result["scores"],show_label=not experimental)
            if st.button("Xem lý do dự đoán",key="manual_explain"):
                try:
                    d=system["diagnose"](values=result["values"])
                    st.session_state["manual_explanation"]=(result["values"],d)
                except Exception as exc:
                    st.session_state.pop("manual_explanation",None)
                    st.error(str(exc))
            saved=st.session_state.get("manual_explanation")
            if saved and saved[0]==result["values"]:
                for key,v in saved[1].items():
                    st.markdown("#### "+names[key]+" — đóng góp từng biến")
                    table=pd.DataFrame(v["grouped"])
                    table["abs"]=table.contribution.abs()
                    table=table.sort_values("abs",ascending=False).drop(columns="abs")
                    table["feature"]=table.feature.map(lambda x:LABELS.get(x,x))
                    st.bar_chart(table.set_index("feature")["contribution"])
                    st.caption("Đơn vị log-odds; không phải tác động nhân quả.")
        else:
            st.error("Không dự đoán ở chế độ thông thường. Bổ sung thông tin hoặc chuyển sang Thí nghiệm và gửi lại.")
        with st.expander("Đối chiếu miền huấn luyện NB13"):
            st.dataframe(pd.DataFrame(quality["numeric_detail"]),hide_index=True)
with t2:
    examples = system["examples"]
    selected = st.selectbox("Hồ sơ đánh giá năm 2019", range(len(examples)),
                            format_func=lambda i: examples[i]["title"])
    e = examples[selected]
    st.dataframe(e["features"].rename(columns=LABELS).T.rename(columns={0:"Giá trị"}))
    show_scores(e["scores"],show_label=True)
    st.info("Nhãn thực tế: "+("có sự kiện" if e["label"] else "không có sự kiện theo định nghĩa"))
    st.dataframe(pd.DataFrame([{"Mô hình": names[k], "Dự đoán mới": v,
        "Dự đoán đã lưu": e["saved"][k], "Sai số": abs(v-e["saved"][k])}
        for k,v in e["scores"].items()]), hide_index=True)
    st.caption("Mức thấp/giữa/cao là thứ hạng trong mẫu LR, không phải ngưỡng cấp tín dụng.")
with t3:
    metrics = pd.DataFrame([
        {"Mô hình":names["lr"], "AP":0.055705, "ROC-AUC":0.704997, "Capture@5% (%)":15.1452},
        {"Mô hình":names["xgb"], "AP":0.054566, "ROC-AUC":0.689814, "Capture@5% (%)":15.8174},
    ])
    st.dataframe(metrics, hide_index=True)
    st.bar_chart(metrics.set_index("Mô hình")["Capture@5% (%)"])
    st.caption("Kết quả lịch sử từ báo cáo Pilot, không phải tính lại AP/AUC trong ứng dụng.")
    st.markdown("AP đánh giá khả năng ưu tiên các khoản có sự kiện; ROC-AUC đánh giá khả năng phân biệt; Capture@5% đo tỷ lệ sự kiện bắt được trong 5% hồ sơ đứng đầu theo quý.")
    st.divider()
    st.subheader("Đánh giá theo ngưỡng — dữ liệu năm 2019")
    st.caption("Nhãn dự đoán = 1 nếu điểm ≥ ngưỡng. Dùng toàn bộ dự đoán đã lưu; không chọn ngưỡng tối ưu trên tập đánh giá.")
    threshold_results=system["threshold_metrics"](threshold)
    st.write(f"Ngưỡng hiện tại: {threshold_pct:.3f}%")
    for k,v in threshold_results.items():
        st.markdown("#### "+names[k])
        st.dataframe(pd.DataFrame([[v["tn"],v["fp"]],[v["fn"],v["tp"]]],
                     index=["Thực tế 0","Thực tế 1"],columns=["Dự đoán 0","Dự đoán 1"]))
        cols=st.columns(4)
        for col,key,label in zip(cols,["precision","recall","f1","flagged_rate"],["Precision","Recall","F1","Tỷ lệ gắn cờ"]):
            value=v[key]
            col.metric(label,"Không xác định" if value is None else f"{value:.2%}")
        st.caption("Số hồ sơ: "+str(v["n"])+" · TP="+str(v["tp"])+" · FP="+str(v["fp"])+" · TN="+str(v["tn"])+" · FN="+str(v["fn"]))
    st.markdown("#### Minh họa chi phí sai phân loại")
    st.caption("Chi phí giả định theo đơn vị quy ước, không phải tổn thất tài chính thực tế.")
    fn_cost=st.number_input("Chi phí bỏ sót một sự kiện (FN)",min_value=0.0,value=10.0,step=1.0)
    fp_cost=st.number_input("Chi phí cảnh báo nhầm (FP)",min_value=0.0,value=1.0,step=1.0)
    st.dataframe(pd.DataFrame([{"Mô hình":names[k],"Chi phí giả định":v["fn"]*fn_cost+v["fp"]*fp_cost} for k,v in threshold_results.items()]),hide_index=True)
with t4:
    report = system["report"]
    a,b,c = st.columns(3)
    a.metric("Dự đoán khớp",f"{report['total_matched']}/{report['total_tested']}")
    b.metric("Sai số tối đa",f"{max(x['max_abs_diff'] for x in report['models'].values()):.2e}")
    c.metric("SHA-256","9/9")
    st.write("Pilot run:", RUN_ID)
    st.write("Kiểm tra đầu vào:", report["input_validation_tests"])
    st.write("Số lượt đối chiếu ví dụ:", report["example_replays"])
    st.success("STAGE B RE-PREDICTION PASS")
    st.caption("45/45 ca chức năng đã đạt ở phiên bản trước theo nhật ký người kiểm thử. Phiên bản giao diện mới cần nghiệm thu riêng.")
    with st.expander("Báo cáo khởi động"):
        st.json(report)
    st.download_button("Tải báo cáo tổng hợp", data=__import__("json").dumps(report,indent=2),
                       file_name="app_acceptance.json", mime="application/json")
with t5:
    st.subheader("Chẩn đoán mô hình — chỉ đọc")
    st.caption("Phân tích độ nhạy, điền thiếu, đóng góp và phân bố dữ liệu. Không sửa trọng số, không hiệu chuẩn lại.")
    choices=["TC02 — 9 trường phân loại thiếu","Hồ sơ hợp lệ vừa dự đoán"]+[e["title"] for e in system["examples"]]
    choice=st.selectbox("Hồ sơ phân tích",choices,key="diagnostic_case")
    frame=None
    values=baseline_values(NUMERIC,CATEGORICAL)
    values["credit_score"]=550
    if choice==choices[1]:
        values=st.session_state.get("diagnostic_values")
        if values is None:
            st.info("Hãy dự đoán một hồ sơ hợp lệ trước.")
    elif choice in choices[2:]:
        frame=system["examples"][choices.index(choice)-2]["features"]
    if frame is not None or values is not None:
        if st.button("Giải thích dự đoán",key="explain"):
            try:
                d=system["diagnose"](values=values,frame=frame)
                st.session_state["explanation"]=(choice,d)
            except Exception as exc:
                st.session_state.pop("explanation",None)
                st.error(f"Chẩn đoán chưa đạt kiểm tra: {exc}")
        saved_explanation=st.session_state.get("explanation")
        if saved_explanation and saved_explanation[0]==choice:
            d=saved_explanation[1]
            show_scores({k:v["score"] for k,v in d.items()})
            for k,v in d.items():
                st.markdown("#### "+names[k])
                st.caption(v["kind"]+" · đơn vị log-odds, không phải điểm phần trăm.")
                st.dataframe(pd.DataFrame(v["imputation"]),hide_index=True)
                table=pd.DataFrame(v["grouped"])
                table["abs"]=table.contribution.abs()
                table=table.sort_values("abs",ascending=False).drop(columns="abs")
                st.bar_chart(table.set_index("feature")["contribution"])
                st.dataframe(table,hide_index=True)
                st.write({"base":v["base"],"margin":v["margin"],"reconstructed_probability":v["reconstructed_score"],
                          "absolute_error":v["reconstruction_error"]})
                with st.expander("Chi tiết từng biến sau biến đổi"):
                    st.dataframe(pd.DataFrame(v["encoded"]),hide_index=True)
            st.caption("Giá trị điền lấy từ bộ đã học. LR dùng hệ số × giá trị đã biến đổi, XGB dùng đóng góp TreeSHAP; mốc nền khác nhau và không phải quan hệ nhân quả.")
        feature=st.selectbox("Biến cần thay đổi",["credit_score","dti","ltv"],format_func=lambda x:LABELS[x])
        if feature=="ltv":
            st.caption("CLTV được tăng nếu cần để không nhỏ hơn LTV; đây là thí nghiệm kết hợp khi CLTV thay đổi.")
        if st.button("Chạy phân tích độ nhạy",key="sweep"):
            try:
                curve=pd.DataFrame(system["sensitivity"](feature,values=values,frame=frame))
                st.session_state["curve"]=(choice,feature,curve)
            except Exception as exc:
                st.session_state.pop("curve",None)
                st.error(str(exc))
        saved_curve=st.session_state.get("curve")
        if saved_curve and saved_curve[:2]==(choice,feature):
            curve=saved_curve[2].set_index("value")*100
            st.line_chart(curve)
            st.line_chart(curve[["xgb"]])
            st.dataframe(curve)
            st.caption("Một hồ sơ cố định; không đại diện tác động trung bình toàn bộ dữ liệu. Không khẳng định quan hệ nhân quả.")
    if st.button("Chạy TC01–TC13 tự động",key="batch"):
        cases=synthetic_cases(system["predict"],NUMERIC,CATEGORICAL)
        st.session_state["cases"]=cases
    if "cases" in st.session_state:
        cases=st.session_state["cases"]
        st.write(f"Kiểm tra chức năng: {sum(c['pass'] for c in cases)}/{len(cases)}")
        st.dataframe(pd.DataFrame(cases),hide_index=True)
        st.caption("PASS ở hồ sơ hợp lệ chỉ xác nhận dự đoán trong miền hợp lệ; không khẳng định điểm rủi ro đúng.")
    st.divider()
    st.subheader("Phân bố dữ liệu và hiệu chuẩn")
    audit_path=Path(os.getenv("DIAGNOSTICS_REPORT",str(ROOT/"output/diagnostics/stage_b_diagnostics.json")))
    if not audit_path.is_file():
        st.info("Chạy NB13 trên Kaggle, tải stage_b_diagnostics.json vào output/diagnostics/. Chưa có dữ liệu để kết luận ngoài phân bố hoặc hiệu chuẩn.")
    else:
        try:
            audit=json.loads(audit_path.read_text(encoding="utf-8"))
            if not (audit["schema"]=="ds317-stage-b-diagnostics-v1" and audit["run_id"]==RUN_ID
                    and audit["train_n"]==2688363 and audit["eval_n"]==933708 and audit["eval_positive"]==24100
                    and audit["gold_hashes"]==GOLD_HASHES and audit["pilot_hashes"]==PILOT_HASHES
                    and audit["retrained"] is False and audit["holdout_2024_evaluated"] is False):
                raise ValueError("Báo cáo không đúng phạm vi Pilot Stage B")
            st.caption("Báo cáo tổng hợp cục bộ từ NB13; kiểm tra nguồn gốc khai báo, không thay thế việc nghiệm thu notebook.")
            st.dataframe(pd.DataFrame(audit["numeric_train"]),hide_index=True)
            st.dataframe(pd.DataFrame(audit["categorical_train"]),hide_index=True)
            st.bar_chart(pd.DataFrame(audit["train_fico"]).set_index("band")["n"])
            st.dataframe(pd.DataFrame(audit["train_missing"]),hide_index=True)
            st.markdown("#### Tỷ lệ sự kiện và điểm dự đoán theo FICO (2019)")
            st.dataframe(pd.DataFrame(audit["eval_fico"]),hide_index=True)
            st.dataframe(pd.DataFrame(audit["eval_missing"]),hide_index=True)
            st.caption(audit["missing_definition"])
            if "tc02_category_contrast" in audit:
                st.markdown("#### Đối chứng TC02 — giữ nguyên biến định lượng")
                st.dataframe(pd.DataFrame(audit["tc02_category_contrast"]),hide_index=True)
                st.caption("Thay toàn bộ 9 mã phân loại bằng mã của một hồ sơ lịch sử đầy đủ để kiểm tra độ nhạy, không phải đề xuất tự điền hồ sơ thật.")
            if "tc02_xgb_leaf_sweep" in audit:
                st.markdown("#### Kiểm tra nút cuối XGBoost khi FICO thay đổi")
                st.dataframe(pd.DataFrame(audit["tc02_xgb_leaf_sweep"]),hide_index=True)
                st.caption("Số cây đổi nút cuối so với mức FICO trước đó; 0 nghĩa là giữ nguyên nút cuối ở các mức đã thử.")
            for k,c in audit["calibration"].items():
                st.markdown("#### "+names[k]+" — biểu đồ độ tin cậy")
                st.write({x:c[x] for x in ["n","base_rate","mean_score","brier","log_loss","ece_quantile","ece_coverage"]})
                table=pd.DataFrame(c["quantile_bins"])
                points=table[["mean_prediction","observed_rate"]].dropna().copy()
                points["ideal"]=points["mean_prediction"]
                st.line_chart(points.set_index("mean_prediction")[["observed_rate","ideal"]])
                st.dataframe(table,hide_index=True)
                with st.expander("Các khoảng xác suất cố định, bao gồm vùng điểm cao"):
                    st.dataframe(pd.DataFrame(c["fixed_bins"]),hide_index=True)
            st.warning("Chỉ đánh giá độ tin cậy trên dự đoán gốc 2019; không fit bộ hiệu chuẩn trên tập này. Các nhóm dưới 30 mẫu không hiển thị tỷ lệ sự kiện.")
        except Exception as exc:
            st.error(f"Báo cáo chẩn đoán chưa hợp lệ: {exc}")
with t6:
    st.subheader("Kiểm tra và dự đoán hàng loạt")
    st.caption("CSV giả định tối đa 200 hồ sơ, đủ tên 18 cột. Không sử dụng hồ sơ cá nhân thật; xử lý cục bộ, không tự lưu dữ liệu.")
    batch_mode=st.radio("Chế độ CSV",["Thông thường","Thí nghiệm"],horizontal=True,key="batch_mode")
    if batch_mode=="Thí nghiệm":
        st.warning("Chỉ kiểm tra hành vi mô hình; hồ sơ ngoài miền vẫn có thể trả điểm thí nghiệm.")
    sample={**dict(zip(NUMERIC,[200000,360,4.5,80,80,35,0,1,720])),
            **dict(zip(CATEGORICAL,["N","C","SF","MD","P","N","N","N","multiple"]))}
    st.download_button("Tải CSV mẫu TC16",pd.DataFrame([sample]).to_csv(index=False),
                       file_name="stage_b_input_template.csv",mime="text/csv")
    uploaded=st.file_uploader("Chọn tệp CSV kiểm thử",type=["csv"],key="batch_csv")
    if uploaded is not None and st.button("Chạy CSV",key="run_batch"):
        st.session_state.pop("batch_result",None)
        try:
            if uploaded.size>2_000_000:
                raise ValueError("Tệp vượt 2 MB.")
            data=pd.read_csv(uploaded,dtype=str,keep_default_na=False,nrows=201)
            result=batch_predict(data,system,audit,NUMERIC,CATEGORICAL,experimental=batch_mode=="Thí nghiệm")
            st.session_state["batch_result"]=(batch_mode,hashlib.sha256(uploaded.getvalue()).hexdigest(),result)
        except Exception as exc:
            st.error(str(exc))
    saved=st.session_state.get("batch_result")
    if uploaded is not None and saved and saved[:2]==(batch_mode,hashlib.sha256(uploaded.getvalue()).hexdigest()):
        result=saved[2]
        st.dataframe(result,hide_index=True)
        st.write(result.status.value_counts().to_dict())
        st.download_button("Tải kết quả CSV",result.to_csv(index=False),file_name="stage_b_batch_results.csv",mime="text/csv")
        st.caption("LR/XGB trong CSV dùng thang 0–1. INVALID = sai dữ liệu; BLOCKED = không qua chính sách; EXPERIMENT = điểm thí nghiệm; PREDICT = qua kiểm soát.")
st.caption("Không huấn luyện lại · Không đánh giá 2024 · Không lưu hồ sơ nhập mới ra đĩa.")
