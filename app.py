"""Local-only DS317 research demonstration."""
import os
from pathlib import Path
import pandas as pd
import streamlit as st
from stage_b import load_system, NUMERIC, CATEGORICAL, LABELS, RUN_ID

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

def show_scores(scores):
    cols = st.columns(2)
    for col, (key, name) in zip(cols, names.items()):
        col.metric(name, f"{100*scores[key]:.6f}%")
    st.bar_chart(pd.DataFrame({"Điểm xác suất (%)": {names[k]: 100*v for k,v in scores.items()}}))
    st.caption("Điểm mô hình, không phải kết luận chắc chắn. Chưa hiệu chuẩn tại Việt Nam.")

t1,t2,t3,t4 = st.tabs(["Dự đoán hồ sơ", "Ví dụ thực tế", "Hiệu quả mô hình", "Nghiệm thu"])
with t1:
    st.subheader("Nhập hồ sơ giả định")
    st.caption("Bỏ trống trường không biết để sử dụng bộ điền thiếu gốc; các giá trị mặc định chỉ là minh họa.")
    defaults = dict(zip(NUMERIC, ["200000","360","4.5","80","80","35","0","1","720"]))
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
                    format_func=lambda v: v or "Không biết / thiếu", key=name)
        submit = st.form_submit_button("Dự đoán rủi ro", type="primary", use_container_width=True)
    if submit:
        try:
            scores, missing = system["predict"](values)
            show_scores(scores)
            if missing:
                st.warning(f"Đã dùng bộ điền thiếu cho {missing}/18 trường.")
        except Exception as exc:
            st.error(str(exc))
with t2:
    examples = system["examples"]
    selected = st.selectbox("Hồ sơ đánh giá năm 2019", range(len(examples)),
                            format_func=lambda i: examples[i]["title"])
    e = examples[selected]
    st.dataframe(e["features"].rename(columns=LABELS).T.rename(columns={0:"Giá trị"}))
    show_scores(e["scores"])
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
    with st.expander("Báo cáo khởi động"):
        st.json(report)
    st.download_button("Tải báo cáo tổng hợp", data=__import__("json").dumps(report,indent=2),
                       file_name="app_acceptance.json", mime="application/json")
st.caption("Không huấn luyện lại · Không đánh giá 2024 · Không lưu hồ sơ nhập mới.")
