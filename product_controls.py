"""Research-only quality gates and descriptive threshold evaluation.

Do not modify the fitted estimators or their original inference path.
"""
import math
import json
from pathlib import Path
import numpy as np
import pandas as pd

POLICY_VERSION = "stage-b-quality-v1"
RARE_COUNT = 30
RARE_SHARE = .001
MISSING_CODES = {"", "UNKNOWN", "NA", "N/A", "NULL", "NAN"}

def is_missing(value, categorical=False):
    if value is None or pd.isna(value):
        return True
    return str(value).strip().upper() in (MISSING_CODES if categorical else {""})

def read_audit(path, run_id, gold_hashes, pilot_hashes, numeric, categorical):
    """Check provenance declarations and completeness; no claim of signed authenticity."""
    audit = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {"schema":"ds317-stage-b-diagnostics-v1", "run_id":run_id,
                "train_n":2688363,"eval_n":933708,"eval_positive":24100,
                "gold_hashes":gold_hashes,"pilot_hashes":pilot_hashes,
                "retrained":False,"holdout_2024_evaluated":False}
    if any(audit.get(k)!=v for k,v in expected.items()):
        raise ValueError("NB13 không đúng nguồn hoặc phạm vi Stage B.")
    stats = {v["feature"]:v for v in audit["numeric_train"]}
    if set(stats)!=set(numeric) or len(audit["numeric_train"])!=len(numeric):
        raise ValueError("NB13 thiếu thống kê biến định lượng.")
    for v in stats.values():
        q=v["quantiles"]
        numbers=[v["min"],*q,v["max"]]
        if len(q)!=7 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in numbers) or numbers!=sorted(numbers):
            raise ValueError("NB13 có thống kê không hợp lệ.")
    cats=audit["categorical_train"]
    if {v["feature"] for v in cats}!=set(categorical):
        raise ValueError("NB13 thiếu thống kê biến phân loại.")
    bands=audit["train_fico"]
    if {v["band"] for v in bands}!={"<580","580–619","620–659","660–699","700–739","740–779","780–819","820+","missing"} or len(bands)!=9 or any(int(v["n"])<0 for v in bands) or sum(int(v["n"]) for v in bands)!=audit["train_n"]:
        raise ValueError("NB13 không khớp phân bố FICO.")
    missing=audit["train_missing"]
    if len({int(v["missing"]) for v in missing})!=len(missing) or any(not 0<=int(v["missing"])<=len(categorical) or int(v["n"])<0 for v in missing) or sum(int(v["n"]) for v in missing)!=audit["train_n"]:
        raise ValueError("NB13 không khớp thống kê dữ liệu thiếu.")
    return audit

def fico_band(value):
    for limit,label in [(580,"<580"),(620,"580–619"),(660,"620–659"),(700,"660–699"),(740,"700–739"),(780,"740–779"),(820,"780–819")]:
        if value<limit:
            return label
    return "820+"

def quality_check(frame, audit, numeric, categorical):
    """Conservative demo policy, not a lender's eligibility rule or a joint OOD detector."""
    if len(frame)!=1:
        raise ValueError("Kiểm tra một hồ sơ mỗi lần.")
    row=frame.iloc[0]
    blockers=[]; warnings=[]; detail=[]
    missing=[f for f in [*numeric,*categorical] if is_missing(row[f],f in categorical)]
    if missing:
        blockers.append("Thiếu hoặc không rõ "+str(len(missing))+"/18 trường: "+", ".join(missing))
    if audit is None:
        blockers.append("Chưa có báo cáo NB13 hợp lệ để kiểm tra miền huấn luyện.")
    else:
        stats={v["feature"]:v for v in audit["numeric_train"]}
        for f in numeric:
            if f in missing:
                continue
            x=float(row[f]);v=stats[f];q=v["quantiles"]
            iqr=q[4]-q[2]
            outside=x<v["min"] or x>v["max"]
            tail=x<q[0] or x>q[-1]
            iqr_flag=iqr>0 and (x<q[2]-1.5*iqr or x>q[4]+1.5*iqr)
            detail.append({"feature":f,"value":x,"train_min":v["min"],"train_max":v["max"],
                           "p01":q[0],"p99":q[-1],"iqr_flag":bool(iqr_flag),"outside":bool(outside)})
            if outside:
                blockers.append(f"{f}: {x:g} ngoài khoảng quan sát [{v['min']:g}, {v['max']:g}].")
            elif tail or iqr_flag:
                warnings.append(f"{f}: thuộc vùng biên hoặc ngoại lai theo phân vị/IQR.")
        if "credit_score" not in missing:
            band=fico_band(float(row["credit_score"]))
            count=next(int(v["n"]) for v in audit["train_fico"] if v["band"]==band)
            share=count/audit["train_n"]
            if count<RARE_COUNT or share<RARE_SHARE:
                blockers.append(f"FICO nhóm {band}: chỉ {count:,} hồ sơ huấn luyện ({share:.4%}); hỗ trợ dữ liệu thấp.")
        ncat=sum(f in missing for f in categorical)
        if ncat:
            warnings.append("NB13 chỉ đếm NULL/rỗng; kiểm tra giao diện còn coi UNKNOWN và một số mã không rõ là thiếu.")
    return {"allowed":not blockers,"missing":len(missing),"blockers":blockers,"warnings":warnings,
            "numeric_detail":detail,"policy":POLICY_VERSION}

class ThresholdIndex:
    """Exact confusion counts on frozen labeled predictions, including ties."""
    def __init__(self, y, scores):
        y=np.asarray(y);s=np.asarray(scores,dtype=float)
        if y.ndim!=1 or s.shape!=y.shape or not len(y) or not np.isin(y,[0,1]).all() or not np.isfinite(s).all() or not ((s>=0)&(s<=1)).all():
            raise ValueError("Invalid threshold population")
        order=np.argsort(s,kind="stable")
        self.scores=s[order]
        self.positive=np.r_[0,np.cumsum(y[order],dtype=np.int64)]
        self.n=len(y)
        self.pos=int(self.positive[-1])
    def evaluate(self, threshold):
        t=float(threshold)
        if not math.isfinite(t) or not 0<=t<=1:
            raise ValueError("Ngưỡng phải nằm trong [0,1].")
        j=int(np.searchsorted(self.scores,t,side="left"))
        fn=int(self.positive[j]);tp=self.pos-fn;tn=j-fn;fp=self.n-j-tp
        def ratio(a,b):
            return a/b if b else None
        return {"threshold":t,"n":self.n,"tp":tp,"fp":fp,"tn":tn,"fn":fn,
                "precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),
                "f1":ratio(2*tp,2*tp+fp+fn),"specificity":ratio(tn,tn+fp),
                "accuracy":ratio(tp+tn,self.n),"flagged_rate":ratio(tp+fp,self.n)}

def label_category(field, value):
    if not value:
        return "Không biết / thiếu"
    if str(value).upper() in MISSING_CODES:
        return f"{value} — Không rõ"
    flags={"first_time_homebuyer_flag","prepayment_penalty_flag","super_conforming_flag","harp_indicator"}
    translations={"Y":"Có","N":"Không"} if field in flags else {}
    if field=="number_of_borrowers":
        translations={"single":"Một người vay","multiple":"Nhiều người vay"}
    # Preserve the original code and avoid inventing a codebook for other fields.
    return f"{value} — {translations[value]}" if value in translations else str(value)

def batch_predict(data, system, audit, numeric, categorical, experimental=False):
    fields=list(numeric)+list(categorical)
    if len(data)>200 or len(data)==0:
        raise ValueError("CSV phải có từ 1 đến 200 dòng.")
    if not set(fields)<=set(data.columns):
        raise ValueError("CSV thiếu cột: "+", ".join(sorted(set(fields)-set(data.columns))))
    rows=[]
    for i, row in enumerate(data[fields].to_dict("records"),1):
        result={"row":i,"mode":"experiment" if experimental else "standard"}
        try:
            frame=system["validate"](row)
        except (ValueError,RuntimeError) as exc:
            result.update(status="INVALID",reason=str(exc))
            rows.append(result);continue
        quality=quality_check(frame,audit,numeric,categorical)
        result["missing"]=quality["missing"]
        if not quality["allowed"] and not experimental:
            result.update(status="BLOCKED",reason="; ".join(quality["blockers"]))
        else:
            try:
                scores,_=system["predict"](row)
                result.update(status="EXPERIMENT" if experimental else "PREDICT",
                              lr=scores["lr"],xgb=scores["xgb"],
                              reason="; ".join(quality["blockers"]+quality["warnings"]))
            except Exception as exc:
                result.update(status="ERROR",reason=str(exc))
        rows.append(result)
    return pd.DataFrame(rows)
