"""Combine aggregate NB17 verified_results.csv files after all 15 experiments.
Usage: python 17_merge_results.py <folder containing extracted summary folders>"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src=Path(sys.argv[1])
files=sorted(src.rglob("verified_results.csv"))
if not files: raise RuntimeError("No verified_results.csv")
df=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
models=["lr","xgb","rf"];windows=["1y","3y","5y","10y","expanding"]
expected={(m,w) for m in models for w in windows}
if len(df)!=15 or set(zip(df.model,df.window))!=expected or df.duplicated(["model","window"]).any():
    raise RuntimeError("Require exactly 15 unique verified experiments; remove duplicate run folders")
if not df.technical_pass.astype(str).str.lower().eq("true").all() or not df.year.eq(2018).all():
    raise RuntimeError("Unverified or wrong year")
if not df.protocol_id.eq("NB17_fixed_2018_exclude_2007_2008_Yminus3_v1").all():
    raise RuntimeError("Wrong protocol")
for key in ["evaluation_digest","gold_fingerprint","driver_sha256","base_sha256","m2_sha256","n","n_pos"]:
    if df[key].isna().any() or df[key].nunique()!=1: raise RuntimeError("Inconsistent "+key)
for w,g in df.groupby("window"):
    for key in ["train_n","train_positive","removed_n","removed_positive","actual_years"]:
        if g[key].nunique()!=1: raise RuntimeError("Inconsistent training population "+w+" "+key)
out=src/"nb17_combined";out.mkdir(exist_ok=True)
df.to_csv(out/"all_15_results.csv",index=False)
if df.packages_json.nunique()>1: print("WARNING: package versions differ; disclose in report")
names={"lr":"Logistic Regression","xgb":"XGBoost","rf":"Random Forest"}
labels=["1 year","3 years","5 years","10 years","Full History"]
for field,title in [("precision_at_5pct_quarterly","Precision@5%"),("average_precision","Average Precision"),("roc_auc","ROC-AUC"),("capture_at_5pct_quarterly","Recall / Capture@5%")]:
    fig,ax=plt.subplots(figsize=(9,5))
    for m in models:
        d=df[df.model==m].set_index("window").reindex(windows)
        ax.plot(labels,d[field]*(1 if field=="roc_auc" else 100),marker="o",label=names[m])
    ax.set(title=title+" — fixed 2018 evaluation",xlabel="Nominal training window (2007–2008 excluded)",ylabel="Score (0–1)" if field=="roc_auc" else "%")
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/(field+".png"),dpi=220);plt.close(fig)
print("15/15 verified aggregate rows:",out)
