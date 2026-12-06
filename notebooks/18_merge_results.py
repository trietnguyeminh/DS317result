"""NB18 aggregate comparison from the six verified rows. Usage: python 18_merge_results.py ROOT"""
import sys,json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REF=json.loads("[{\"model\":\"lr\",\"window\":\"10y\",\"train_n\":3535618,\"train_positive\":5291,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":550,\"capture_at_5pct_quarterly\":0.3057254030016676,\"precision_at_5pct_quarterly\":0.0133738601823708,\"average_precision\":0.0108642624828661,\"roc_auc\":0.809487512328858,\"brier\":0.0021738451782383,\"log_loss\":0.0141976338305306,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"},{\"model\":\"lr\",\"window\":\"expanding\",\"train_n\":7405572,\"train_positive\":20744,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":515,\"capture_at_5pct_quarterly\":0.2862701500833796,\"precision_at_5pct_quarterly\":0.0125227963525835,\"average_precision\":0.0101586210113861,\"roc_auc\":0.8049772130356333,\"brier\":0.0021752983334384,\"log_loss\":0.0143291165410349,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"},{\"model\":\"xgb\",\"window\":\"10y\",\"train_n\":3535618,\"train_positive\":5291,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":598,\"capture_at_5pct_quarterly\":0.3324068927181767,\"precision_at_5pct_quarterly\":0.0145410334346504,\"average_precision\":0.0125183939050007,\"roc_auc\":0.8215420020537089,\"brier\":0.0021818383595289,\"log_loss\":0.0140440870203765,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"},{\"model\":\"xgb\",\"window\":\"expanding\",\"train_n\":7405572,\"train_positive\":20744,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":595,\"capture_at_5pct_quarterly\":0.3307392996108949,\"precision_at_5pct_quarterly\":0.0144680851063829,\"average_precision\":0.0122819679515055,\"roc_auc\":0.8227077430852332,\"brier\":0.0021768517182288,\"log_loss\":0.0140603536042301,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"},{\"model\":\"rf\",\"window\":\"10y\",\"train_n\":3535618,\"train_positive\":5291,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":540,\"capture_at_5pct_quarterly\":0.3001667593107281,\"precision_at_5pct_quarterly\":0.0131306990881458,\"average_precision\":0.0106992296014369,\"roc_auc\":0.8065746185760884,\"brier\":0.002174029518416,\"log_loss\":0.014237751952516,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"},{\"model\":\"rf\",\"window\":\"expanding\",\"train_n\":7405572,\"train_positive\":20744,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":552,\"capture_at_5pct_quarterly\":0.3068371317398555,\"precision_at_5pct_quarterly\":0.0134224924012158,\"average_precision\":0.0109003771919969,\"roc_auc\":0.8074864889932937,\"brier\":0.0021736950600681,\"log_loss\":0.0141899105905178,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"}]")
root=Path(sys.argv[1]); fs=sorted(root.rglob("verified_results.csv"))
if not fs: raise RuntimeError("No verified_results.csv found")
df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True)
df=df[df.protocol_id=="NB18_fixed_2018_restore_2007_2008_Yminus3_v1"].copy()
expected={(m,w) for m in ("lr","xgb","rf") for w in ("10y","expanding")}
assert len(df)==6 and set(zip(df.model,df.window))==expected,"Need exactly six unique NB18 runs"
assert df.technical_pass.astype(str).str.lower().eq("true").all()
assert df.year.eq(2018).all() and df.n.eq(822454).all() and df.n_pos.eq(1799).all()
assert df.quarterly_total_selected.eq(41125).all()
assert df.evaluation_digest.eq(REF[0]["evaluation_digest"]).all()
assert df.gold_fingerprint.eq(REF[0]["gold_fingerprint"]).all()
assert df.base_sha256.eq("f44accd9b16d0fedb543e64dd9ac876a23943272623541cc20809f820d01b974").all()
assert df.m2_sha256.eq("5335ff389f8134bb0e9aa20cf4ffcaff7470c216847144aec1020fe244004699").all()
assert df.restored_n.eq(978047).all() and df.restored_positive.eq(13283).all()
assert df.removed_n.eq(0).all() and df.removed_positive.eq(0).all()
assert df.packages_json.nunique()==1 and df.driver_sha256.nunique()==1
fields=["average_precision","roc_auc","precision_at_5pct_quarterly","capture_at_5pct_quarterly","brier","log_loss"]
for _,r in df.iterrows():
    b=next(a for a in REF if (a["model"],a["window"])==(r.model,r.window))
    assert r.train_n==b["train_n"]+978047 and r.train_positive==b["train_positive"]+13283
    for f in fields:
        assert abs(r["nb17_"+f]-b[f])<1e-12
        assert abs(r["delta_keep_minus_drop_"+f]-(r[f]-b[f]))<1e-12
out=root/"nb18_combined";out.mkdir(exist_ok=True)
df.to_csv(out/"six_paired_results.csv",index=False)
names={"lr":"Logistic Regression","xgb":"XGBoost","rf":"Random Forest"}
for f in fields:
    fig,ax=plt.subplots(figsize=(10,5))
    order=[(m,w) for m in ("lr","xgb","rf") for w in ("10y","expanding")]
    g=df.set_index(["model","window"]).loc[order]
    x=list(range(6));scale=100 if f in ("average_precision","precision_at_5pct_quarterly","capture_at_5pct_quarterly") else 1
    ax.bar([i-.18 for i in x],g["nb17_"+f]*scale,.36,label="NB17: exclude")
    ax.bar([i+.18 for i in x],g[f]*scale,.36,label="NB18: keep")
    ax.set_xticks(x,[names[m]+"\n"+("10 years" if w=="10y" else "Full") for m,w in order],fontsize=8)
    ax.set_title(f+" — test 2018");ax.legend();fig.tight_layout();fig.savefig(out/(f+".png"),dpi=200);plt.close(fig)
print("6/6 aggregate comparisons passed; raw prediction review remains separate:",out)
