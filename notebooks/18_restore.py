"""NB18: fixed 2018 evaluation, restore origination cohorts 2007/08 for two nominal windows."""
import os, sys, json, gc, shutil, subprocess, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import ds317_base as R
import m2_runner as M

YEAR = 2018
WINDOWS = ("10y", "expanding")
MODELS = ("lr", "xgb", "rf")
EXCLUDED = ()
PROTOCOL = "NB18_fixed_2018_restore_2007_2008_Yminus3_v1"
# Override only the scope of the frozen M2 worker and helper functions.
# The original embedded sources are not edited.
R.YEARS = M.YEARS = (YEAR,)
R.WINDOWS = M.WINDOWS = WINDOWS
LOCAL = Path(os.environ["NB18_LOCAL"])
M.RUN_ROOT = LOCAL / "runs"
DRIVE_OUT = Path(os.environ["NB18_OUT"])
DATA_DIR = Path(os.environ["NB18_DATA_DIR"])
PLATFORM = os.environ["NB18_PLATFORM"]
REFERENCE = json.loads("[{\"model\":\"lr\",\"window\":\"10y\",\"train_n\":3535618,\"train_positive\":5291,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":550,\"capture_at_5pct_quarterly\":0.3057254030016676,\"precision_at_5pct_quarterly\":0.0133738601823708,\"average_precision\":0.0108642624828661,\"roc_auc\":0.809487512328858,\"brier\":0.0021738451782383,\"log_loss\":0.0141976338305306,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"},{\"model\":\"lr\",\"window\":\"expanding\",\"train_n\":7405572,\"train_positive\":20744,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":515,\"capture_at_5pct_quarterly\":0.2862701500833796,\"precision_at_5pct_quarterly\":0.0125227963525835,\"average_precision\":0.0101586210113861,\"roc_auc\":0.8049772130356333,\"brier\":0.0021752983334384,\"log_loss\":0.0143291165410349,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"},{\"model\":\"xgb\",\"window\":\"10y\",\"train_n\":3535618,\"train_positive\":5291,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":598,\"capture_at_5pct_quarterly\":0.3324068927181767,\"precision_at_5pct_quarterly\":0.0145410334346504,\"average_precision\":0.0125183939050007,\"roc_auc\":0.8215420020537089,\"brier\":0.0021818383595289,\"log_loss\":0.0140440870203765,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"},{\"model\":\"xgb\",\"window\":\"expanding\",\"train_n\":7405572,\"train_positive\":20744,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":595,\"capture_at_5pct_quarterly\":0.3307392996108949,\"precision_at_5pct_quarterly\":0.0144680851063829,\"average_precision\":0.0122819679515055,\"roc_auc\":0.8227077430852332,\"brier\":0.0021768517182288,\"log_loss\":0.0140603536042301,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"},{\"model\":\"rf\",\"window\":\"10y\",\"train_n\":3535618,\"train_positive\":5291,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":540,\"capture_at_5pct_quarterly\":0.3001667593107281,\"precision_at_5pct_quarterly\":0.0131306990881458,\"average_precision\":0.0106992296014369,\"roc_auc\":0.8065746185760884,\"brier\":0.002174029518416,\"log_loss\":0.014237751952516,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"},{\"model\":\"rf\",\"window\":\"expanding\",\"train_n\":7405572,\"train_positive\":20744,\"n\":822454,\"n_pos\":1799,\"quarterly_total_selected\":41125,\"quarterly_total_tp\":552,\"capture_at_5pct_quarterly\":0.3068371317398555,\"precision_at_5pct_quarterly\":0.0134224924012158,\"average_precision\":0.0109003771919969,\"roc_auc\":0.8074864889932937,\"brier\":0.0021736950600681,\"log_loss\":0.0141899105905178,\"evaluation_digest\":\"1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625\",\"gold_fingerprint\":\"9d170eac2293e14422779e602a9298e5d334d29e531b71d9576365f3380f91f4\"}]")
FIELDS = ("average_precision","roc_auc","precision_at_5pct_quarterly","capture_at_5pct_quarterly","brier","log_loss")
PIN = {"numpy":"2.1.3","pandas":"2.3.3","scipy":"1.16.3","sklearn":"1.6.1","duckdb":"1.3.2","xgboost":"3.4.1","pyarrow":"23.0.1"}
EXPECTED_EVAL_DIGEST = "1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625"
EXPECTED = {
    "10y": (4513665, 18574, 978047, 13283),
    "expanding": (8383619, 34027, 978047, 13283),
}

def persist_summary(out):
    local = Path(shutil.make_archive(str(out), "zip", root_dir=out))
    DRIVE_OUT.mkdir(parents=True, exist_ok=True)
    dest = DRIVE_OUT / local.name
    tmp = dest.with_suffix(".zip.tmp")
    shutil.copyfile(local, tmp)
    require(R.sha256(local) == R.sha256(tmp), "Drive copy checksum mismatch")
    os.replace(tmp, dest)
    print("SAVED TO DRIVE:", dest, flush=True)

def persist_private_predictions(root, key):
    # Private audit evidence; not included in shareable aggregate summary.
    if os.environ.get("NB18_SAVE_PRIVATE_PREDICTIONS","1") != "1":
        return
    src = root / "predictions" / f"{key}.parquet"
    dest = DRIVE_OUT / "private_predictions" / root.name / src.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.tmp")
    shutil.copyfile(src,tmp)
    require(R.sha256(src)==R.sha256(tmp),"Prediction copy checksum mismatch")
    os.replace(tmp,dest)
    print("PRIVATE PREDICTIONS SAVED:",dest,flush=True)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def audit(data, root):
    con = R.connect(data, root)
    try:
        # No training labels from later cohorts or 2024 are selected.
        con.execute("""CREATE TEMP TABLE scoped AS
            SELECT s.loan_id,s.cohort,s.label_window_start,s.label_window_end,t.label_12m
            FROM (SELECT loan_id,cohort,label_window_start,label_window_end FROM split
                  WHERE CAST(SUBSTR(cohort,1,4) AS INTEGER) BETWEEN 1999 AND 2015
                     OR CAST(SUBSTR(cohort,1,4) AS INTEGER)=2018) s
            LEFT JOIN target t USING(loan_id)""")
        bad = con.execute("""SELECT count(*) FROM scoped
          WHERE loan_id IS NULL OR CAST(loan_id AS VARCHAR)=''
             OR cohort IS NULL OR NOT regexp_full_match(cohort,'[0-9]{4}Q[1-4]')
             OR label_window_start IS NULL OR MOD(label_window_start,100) NOT BETWEEN 1 AND 12
             OR label_window_end IS NULL OR MOD(label_window_end,100) NOT BETWEEN 1 AND 12
             OR label_12m IS NULL OR label_12m NOT IN (0,1)""").fetchone()[0]
        require(bad==0, f"Invalid scoped rows: {bad}")
        require(con.execute(f"SELECT count(*) FROM scoped WHERE {R.sql_month_index('label_window_end')}-{R.sql_month_index('label_window_start')}!=11").fetchone()[0]==0,"Invalid label duration")
        R.require_unique(con,"scoped","all scoped")
        evaluation = "SELECT * FROM scoped WHERE cohort LIKE '2018Q%'"
        en, ep = R.require_unique(con,f"({evaluation})","2018 evaluation")
        require(0<ep<en,"Eval requires both classes")
        ev = dict(year=YEAR,n=en,n_pos=ep)
        columns = "loan_id,cohort,label_window_end"
        def export(query, name):
            path = root/"membership"/name
            con.execute(f"COPY (SELECT {columns} FROM ({query}) ORDER BY loan_id) TO {R.sql_quote(str(path))} (FORMAT PARQUET)")
            M.equal_sets(con,f"SELECT * FROM {M.sql_path(path)}",f"SELECT {columns} FROM ({query})")
        export(evaluation,"2018_evaluation.parquet")
        # Audit whether 2018 cohort windows touch the pandemic period.
        exposure = con.execute("""SELECT cohort,count(*) n,sum(label_12m) positives,
            count(*) FILTER (WHERE label_window_end>=202003) AS windows_end_mar2020_or_later,
            count(*) FILTER (WHERE label_window_start<=202002 AND label_window_end>=202003) AS windows_straddle_mar2020,
            count(*) FILTER (WHERE label_window_start>=202003) AS windows_start_mar2020_or_later
            FROM scoped WHERE cohort LIKE '2018Q%' GROUP BY cohort ORDER BY cohort""").fetchdf()
        exposure.to_csv(root/"metrics/eval_2018_label_window_audit.csv",index=False)
        # Stable digest of ID/cohort/label, independent of model or parquet metadata.
        cur=con.execute(f"SELECT loan_id,cohort,label_12m FROM ({evaluation}) ORDER BY loan_id")
        h=hashlib.sha256()
        while True:
            batch=cur.fetchmany(65536)
            if not batch: break
            for loan,cohort,label in batch:
                h.update((json.dumps([str(loan),str(cohort),int(label)],ensure_ascii=False,separators=(",",":"))+"\n").encode("utf8"))
        eval_digest=h.hexdigest()
        records={}
        for w in WINDOWS:
            begin,end=R.bounds(YEAR,w)
            original=f"""SELECT * FROM scoped WHERE CAST(SUBSTR(cohort,1,4) AS INTEGER) BETWEEN {begin} AND {end}
                AND {R.sql_month_index('label_window_end')}+3 <= {R.month_index(201801)}"""
            removed=f"SELECT * FROM ({original}) WHERE SUBSTR(cohort,1,4) IN ('2007','2008')"
            without=f"SELECT * FROM ({original}) WHERE SUBSTR(cohort,1,4) NOT IN ('2007','2008')"
            filtered=original  # actual NB18 fit population: retain both years
            on,op=R.require_unique(con,f"({original})",w+" original")
            tn,tp=on,op
            bn,bp=R.require_unique(con,f"({without})",w+" NB17 reference population")
            dn,dp=con.execute(f"SELECT count(*),coalesce(sum(label_12m),0) FROM ({removed})").fetchone()
            require(tn==bn+dn and tp==bp+dp and 0<tp<tn,"Counts or training classes invalid")
            ref=next(r for r in REFERENCE if r["window"]==w)
            require((bn,bp)==(ref["train_n"],ref["train_positive"]),"NB17 population reconstruction mismatch")
            require((tn,tp,int(dn),int(dp))==EXPECTED[w],"Restored population differs from accepted NB17 audit")
            for yr in ("2007","2008"):
                require(con.execute(f"SELECT count(*) FROM ({filtered}) WHERE SUBSTR(cohort,1,4)='{yr}'").fetchone()[0]>0,"Missing restored cohort "+yr)
            restored=con.execute(f"SELECT SUBSTR(cohort,1,4) AS origination_year,count(*) n,sum(label_12m) positives FROM ({removed}) GROUP BY 1 ORDER BY 1").fetchdf()
            restored.to_csv(root/"metrics"/f"{w}_restored_by_year.csv",index=False)
            require(con.execute(f"SELECT count(*) FROM ({filtered}) JOIN ({evaluation}) USING(loan_id)").fetchone()[0]==0,"Leakage overlap")
            require(con.execute(f"SELECT count(*) FROM ({filtered}) WHERE {R.sql_month_index('label_window_end')}+3>{R.month_index(201801)}").fetchone()[0]==0,"Forbidden cohort or immature labels")
            export(filtered,f"2018_{w}_full.parquet")
            years=[i[0] for i in con.execute(f"SELECT DISTINCT SUBSTR(cohort,1,4) FROM ({filtered}) ORDER BY 1").fetchall()]
            expected=[str(i) for i in range(begin,end+1) if i not in EXCLUDED]
            require(years==expected,f"Unexpected coverage of training years: {w} {years}")
            records[w]=dict(year=YEAR,window=w,start=begin,end=end,fit_date=201801,
                            n=tn,n_pos=tp,fit_n=tn,fit_positive=tp,sampled=False,
                            overlap=0,not_ready=0,original_n=on,original_positive=op,
                            removed_n=0,removed_positive=0,restored_n=int(dn),restored_positive=int(dp),nb17_train_n=bn,nb17_train_positive=bp,actual_years=",".join(years),
                            actual_year_count=len(years))
        pd.DataFrame(records.values()).to_csv(root/"metrics/population_audit.csv",index=False)
        M.atomic_json(root/"membership/2018_checks.json",dict(evaluation=ev,windows=list(records.values()),eval_digest=eval_digest))
        print(pd.DataFrame(records.values())[["window","actual_years","fit_n","fit_positive","restored_n","restored_positive"]].to_string(index=False),flush=True)
        print("2018 EVAL:",ev,"digest",eval_digest,flush=True)
        print(exposure.to_string(index=False),flush=True)
        return ev,records,eval_digest
    finally:
        con.close()

def plots(frame,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names={"lr":"Logistic Regression","xgb":"XGBoost","rf":"Random Forest"}
    metrics={"precision_at_5pct_quarterly":"Precision@5%","average_precision":"Average Precision",
             "roc_auc":"ROC-AUC","capture_at_5pct_quarterly":"Recall / Capture@5%",
             "brier":"Brier score","log_loss":"Log loss"}
    for field,title in metrics.items():
        for model,g in frame.groupby("model"):
            g=g.set_index("window").reindex(WINDOWS).dropna(subset=[field])
            if not len(g): continue
            scale=100 if field in ("precision_at_5pct_quarterly","average_precision","capture_at_5pct_quarterly") else 1
            x=np.arange(len(g))
            fig,ax=plt.subplots(figsize=(8,5))
            ax.bar(x-.18,g["nb17_"+field]*scale,.36,label="NB17: exclude 2007–2008")
            ax.bar(x+.18,g[field]*scale,.36,label="NB18: keep 2007–2008")
            ax.set_xticks(x,["10 years" if w=="10y" else "Full History" for w in g.index])
            ax.set_title(names[model]+" — "+title+" (test 2018)")
            ax.set_ylabel("%" if scale==100 else "Score")
            ax.legend();ax.grid(axis="y",alpha=.2);fig.tight_layout()
            fig.savefig(out/(field+".png"),dpi=180);plt.close(fig)

def main(model,selected):
    require(model in MODELS and selected and len(set(selected))==len(selected) and set(selected)<=set(WINDOWS),"Invalid model or windows")
    require(PLATFORM in ("kaggle","colab"),"Invalid runtime")
    require(PLATFORM!="colab" or model in ("lr","rf"),"Colab notebook supports CPU models only")
    import importlib
    actual={k:importlib.import_module(k).__version__ for k in PIN}
    require(actual==PIN,f"Library versions differ from accepted NB17: {actual}")
    if model=="xgb":
        require(shutil.which("nvidia-smi") is not None,"Enable GPU T4 in Kaggle before running XGBoost")
        gpu=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.total","--format=csv,noheader"],text=True).splitlines()
        require(any(x.split(",")[0].strip()=="0" and "T4" in x for x in gpu),"GPU 0 must be Tesla T4")
    data=DATA_DIR
    hashes=R.verify_inputs(data)
    root,m=M.create_run(YEAR,model,hashes)
    out=LOCAL/("nb18_summary_"+root.name)
    out.mkdir()
    m.update(protocol_id=PROTOCOL, protocol_status="RETROSPECTIVE_PENDING_GROUP_APPROVAL",
             excluded_origination_years=list(EXCLUDED), requested_windows=selected,
             fixed_test_year=YEAR, fit_date=201801, holdout_2024_evaluated=False,
             original_models_modified=False, driver_sha256=R.sha256(Path(__file__)),
             execution_platform=PLATFORM, reference_eval_digest=EXPECTED_EVAL_DIGEST, reference_protocol="NB17_fixed_2018_exclude_2007_2008_Yminus3_v1", restored_origination_years=[2007,2008], reference_sha256=hashlib.sha256(json.dumps(REFERENCE,sort_keys=True).encode()).hexdigest())
    M.atomic_json(root/"manifest.json",m)
    results=[]
    errors={}
    try:
        ev,records,digest=audit(data,root)
        require((ev["n"],ev["n_pos"])==(822454,1799),"Different 2018 evaluation population")
        require(digest==EXPECTED_EVAL_DIGEST,"2018 evaluation digest differs from accepted XGB/LR")
        for w, rr in records.items():
            require((rr["fit_n"],rr["fit_positive"],rr["restored_n"],rr["restored_positive"])==EXPECTED[w],
                    "Training population differs from restored NB18 expectation: "+w)
        m.update(evaluation=ev,evaluation_digest=digest,
                 membership_hashes={p.name:R.sha256(p) for p in (root/"membership").glob("*")})
        M.atomic_json(root/"manifest.json",m)
        pd.DataFrame(REFERENCE).to_csv(out/"nb17_reference.csv",index=False)
        for name in ["population_audit.csv","eval_2018_label_window_audit.csv",*[f"{w}_restored_by_year.csv" for w in WINDOWS]]:
            shutil.copy2(root/"metrics"/name,out/name)
        train_paths,eval_paths=M.build_shards(data,root,YEAR,ev,records)
        meta=pd.concat([arr.select(["loan_id","cohort","label_12m"]).to_pandas()
                        for arr in R.v2_batches(eval_paths)],ignore_index=True)
        R.validate_frame(meta,"evaluation metadata")
        require((len(meta),int(meta.label_12m.sum()))==(ev["n"],ev["n_pos"]),"Evaluation metadata mismatch")
        meta.to_parquet(root/"scratch/eval_meta.parquet",index=False)
        del meta;gc.collect()
        env={**os.environ,"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","MKL_NUM_THREADS":"2"}
        env["CUDA_VISIBLE_DEVICES"]="0" if model=="xgb" else ""
        if model=="xgb":
            inventory=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.total","--format=csv,noheader"],text=True)
            require("T4" in inventory,"Choose Kaggle T4 GPU")
            m["gpu_inventory"]=inventory.splitlines()
        for w in selected:
            key=f"{YEAR}_{w}_{model}"
            work=root/"scratch"/key
            try:
                rr=records[w]
                begin,end=R.bounds(YEAR,w)
                paths=[p for p in train_paths if begin<=int(p.stem.split("_")[1][:4])<=end]
                require({2007,2008}.issubset({int(p.stem.split("_")[1][:4]) for p in paths}),"Restored cohorts missing in training shards")
                work=M.prepare(paths,eval_paths,root,YEAR,model,w,rr,ev)
                with (root/"logs"/f"{key}.log").open("w") as log:
                    import time
                    started=time.monotonic()
                    proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"worker",str(root),str(work)],env=env,stdout=log,stderr=subprocess.STDOUT)
                    try:
                        while True:
                            try:
                                proc.wait(timeout=60)
                                break
                            except subprocess.TimeoutExpired:
                                print("NB18 running:",key,"elapsed minutes:",round((time.monotonic()-started)/60,1),flush=True)
                    except BaseException:
                        proc.terminate()
                        try: proc.wait(timeout=15)
                        except subprocess.TimeoutExpired: proc.kill();proc.wait()
                        raise
                if proc.returncode:
                    print((root/"logs"/f"{key}.log").read_text(errors="replace")[-6000:],flush=True)
                require(proc.returncode==0,"Worker failed")
                M.check_done(root,key,model)
                res=M.read_json(root/"logs"/f"{key}_resource.json")
                if model=="xgb":
                    cfg=M.read_json(root/"models"/f"{key}_booster_config.json")
                    require(str(res["device"]).startswith("cuda") and res["physical_gpu"]=="0" and str(cfg["learner"]["generic_param"]["device"]).startswith("cuda"),"GPU fallback")
                pred=pd.read_parquet(root/"predictions"/f"{key}.parquet")
                R.validate_frame(pred,"saved prediction")
                require((len(pred),int(pred.label_12m.sum()))==(ev["n"],ev["n_pos"]),"Prediction count mismatch")
                con=R.connect(data,root)
                try:
                    con.register("pred_check",pred[["loan_id","cohort","label_12m"]])
                    M.equal_sets(con,"SELECT * FROM pred_check",
                         "SELECT s.loan_id,s.cohort,t.label_12m FROM split s JOIN target t USING(loan_id) WHERE s.cohort LIKE '2018Q%'")
                finally:
                    con.close()
                saved=M.read_json(root/"metrics"/f"{key}_pooled.json")
                actual,quarter=M.independent_metrics(pred)
                M.compare_metrics(actual,saved)
                require((saved["train_n"],saved["train_positive"])==(rr["fit_n"],rr["fit_positive"]),"Saved train count mismatch")
                pd.DataFrame(quarter).to_csv(out/f"{key}_quarter.csv",index=False)
                # Optional threshold-based diagnostic; fixed 0.5, never optimized on 2018.
                positive=pred.label_12m.to_numpy()==1
                flagged=pred.score.to_numpy()>=.5
                tp=int((positive&flagged).sum())
                row={**saved,"protocol_id":PROTOCOL,"evaluation_digest":digest,
                     "gold_fingerprint":hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
                     "driver_sha256":m["driver_sha256"],"base_sha256":m["source_sha256"],
                     "m2_sha256":m["m2_source_sha256"],
                     "actual_years":rr["actual_years"],"actual_year_count":rr["actual_year_count"],
                     "removed_n":0,"removed_positive":0,"restored_n":rr["restored_n"],"restored_positive":rr["restored_positive"],
                     "nb17_train_n":rr["nb17_train_n"],"nb17_train_positive":rr["nb17_train_positive"],
                     "condition":"keep_2007_2008",
                     "precision_at_fixed_0_5":tp/int(flagged.sum()) if flagged.any() else None,
                     "recall_at_fixed_0_5":tp/int(positive.sum()),
                     "selected_at_fixed_0_5":int(flagged.sum()),
                     "device":res["device"],"packages_json":json.dumps(m["packages"],sort_keys=True),
                     "technical_pass":True}
                ref=next(r for r in REFERENCE if r["model"]==model and r["window"]==w)
                require(row["gold_fingerprint"]==ref["gold_fingerprint"],"Reference Gold fingerprint mismatch")
                require(row["evaluation_digest"]==ref["evaluation_digest"] and row["quarterly_total_selected"]==ref["quarterly_total_selected"],"Reference evaluation or review budget mismatch")
                for field in FIELDS:
                    row["nb17_"+field]=ref[field]
                    row["delta_keep_minus_drop_"+field]=row[field]-ref[field]
                row["nb17_quarterly_total_tp"]=ref["quarterly_total_tp"]
                row["delta_keep_minus_drop_tp"]=row["quarterly_total_tp"]-ref["quarterly_total_tp"]
                M.atomic_json(root/"metrics"/f"{key}_nb18_verified.json",row)
                persist_private_predictions(root,key)
                results.append(row)
                pd.DataFrame(results).to_csv(out/"verified_results.csv",index=False)
                print("NB18 TECHNICAL PASS",key,flush=True)
                del pred
            except Exception as exc:
                errors[w]=repr(exc)
                print("FAILED",key,repr(exc),flush=True)
                import traceback;traceback.print_exc()
            finally:
                shutil.rmtree(work,ignore_errors=True)
                gc.collect()
                m.update(completed_windows=[x["window"] for x in results],window_errors=errors)
                M.atomic_json(root/"manifest.json",m)
                shutil.copy2(root/"manifest.json",out/"manifest.json")
                persist_summary(out)
        m["status"]="TECHNICAL_PASS" if len(results)==len(selected) else "PARTIAL_OR_FAILED"
        if results:
            plots(pd.DataFrame(results),out)
    except BaseException as exc:
        m.update(status="FAILED",error=repr(exc))
        raise
    finally:
        m.update(completed_windows=[x["window"] for x in results],window_errors=errors)
        M.atomic_json(root/"manifest.json",m)
        shutil.copy2(root/"manifest.json",out/"manifest.json")
        persist_summary(out)
        shutil.rmtree(root/"scratch",ignore_errors=True)
        shutil.rmtree(root/"duckdb_tmp",ignore_errors=True)
        print("NB18",m["status"],len(results),"/",len(selected),"SUMMARY:",str(out)+".zip",flush=True)
    require(len(results)==len(selected),"Some windows failed; retain summary ZIP and logs")

if __name__=="__main__":
    if sys.argv[1]=="worker":
        M.worker(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        main(sys.argv[1],sys.argv[2:])
