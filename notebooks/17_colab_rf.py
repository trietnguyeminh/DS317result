"""NB17: fixed 2018 evaluation, five nominal windows, exclude origination cohorts 2007/08."""
import os, sys, json, gc, shutil, subprocess, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import ds317_base as R
import m2_runner as M

YEAR = 2018
WINDOWS = ("1y", "3y", "5y", "10y", "expanding")
MODELS = ("lr", "xgb", "rf")
EXCLUDED = (2007, 2008)
PROTOCOL = "NB17_fixed_2018_exclude_2007_2008_Yminus3_v1"
# Override only the scope of the frozen M2 worker and helper functions.
# The original embedded sources are not edited.
R.YEARS = M.YEARS = (YEAR,)
R.WINDOWS = M.WINDOWS = WINDOWS
M.RUN_ROOT = Path("/content/ds317_nb17_rf/runs")
DRIVE_OUT = Path(os.environ["NB17_DRIVE_OUT"])
DATA_DIR = Path(os.environ["NB17_DATA_DIR"])
EXPECTED_EVAL_DIGEST = "1465ecbf8830ebdff3f235fd041c32916f1498ff2d1a216f9e1055cdb0bbd625"
EXPECTED = {
    "1y": (617204, 650, 0, 0),
    "3y": (1648621, 1443, 0, 0),
    "5y": (2268516, 1842, 0, 0),
    "10y": (3535618, 5291, 978047, 13283),
    "expanding": (7405572, 20744, 978047, 13283),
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
    if os.environ.get("NB17_SAVE_PRIVATE_PREDICTIONS","1") != "1":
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
            filtered=f"SELECT * FROM ({original}) WHERE SUBSTR(cohort,1,4) NOT IN ('2007','2008')"
            on,op=R.require_unique(con,f"({original})",w+" original")
            tn,tp=R.require_unique(con,f"({filtered})",w+" filtered")
            dn,dp=con.execute(f"SELECT count(*),coalesce(sum(label_12m),0) FROM ({removed})").fetchone()
            require(on==tn+dn and op==tp+dp and 0<tp<tn,"Counts or training classes invalid")
            require(con.execute(f"SELECT count(*) FROM ({filtered}) JOIN ({evaluation}) USING(loan_id)").fetchone()[0]==0,"Leakage overlap")
            require(con.execute(f"SELECT count(*) FROM ({filtered}) WHERE SUBSTR(cohort,1,4) IN ('2007','2008') OR {R.sql_month_index('label_window_end')}+3>{R.month_index(201801)}").fetchone()[0]==0,"Forbidden cohort or immature labels")
            export(filtered,f"2018_{w}_full.parquet")
            years=[i[0] for i in con.execute(f"SELECT DISTINCT SUBSTR(cohort,1,4) FROM ({filtered}) ORDER BY 1").fetchall()]
            expected=[str(i) for i in range(begin,end+1) if i not in EXCLUDED]
            require(years==expected,f"Unexpected coverage of training years: {w} {years}")
            records[w]=dict(year=YEAR,window=w,start=begin,end=end,fit_date=201801,
                            n=tn,n_pos=tp,fit_n=tn,fit_positive=tp,sampled=False,
                            overlap=0,not_ready=0,original_n=on,original_positive=op,
                            removed_n=int(dn),removed_positive=int(dp),actual_years=",".join(years),
                            actual_year_count=len(years))
        pd.DataFrame(records.values()).to_csv(root/"metrics/population_audit.csv",index=False)
        M.atomic_json(root/"membership/2018_checks.json",dict(evaluation=ev,windows=list(records.values()),eval_digest=eval_digest))
        print(pd.DataFrame(records.values())[["window","actual_years","fit_n","fit_positive","removed_n","removed_positive"]].to_string(index=False),flush=True)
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
    labels=["1 year","3 years","5 years","10 years","Full History"]
    metrics={"precision_at_5pct_quarterly":"Precision@5%","average_precision":"Average Precision",
             "roc_auc":"ROC-AUC","capture_at_5pct_quarterly":"Recall / Capture@5%"}
    for field,title in metrics.items():
        fig,ax=plt.subplots(figsize=(9,5))
        for model in MODELS:
            d=frame[frame.model==model].set_index("window").reindex(WINDOWS)
            if d[field].notna().any():
                ax.plot(labels,d[field]*100 if field!="roc_auc" else d[field],marker="o",label=names[model])
        ax.set_title(title+" — fixed 2018 evaluation")
        ax.set_ylabel("Score (0–1)" if field=="roc_auc" else "%")
        ax.set_xlabel("Nominal training window (2007–2008 excluded)")
        ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
        fig.savefig(out/(field+".png"),dpi=180); plt.close(fig)

def main(model,selected):
    require(model in MODELS and selected and len(set(selected))==len(selected) and set(selected)<=set(WINDOWS),"Invalid model or windows")
    require(model=="rf","Colab notebook is RF only")
    data=DATA_DIR
    hashes=R.verify_inputs(data)
    root,m=M.create_run(YEAR,model,hashes)
    out=Path("/content/ds317_nb17_rf")/("nb17_summary_"+root.name)
    out.mkdir()
    m.update(protocol_id=PROTOCOL, protocol_status="RETROSPECTIVE_PENDING_GROUP_APPROVAL",
             excluded_origination_years=list(EXCLUDED), requested_windows=selected,
             fixed_test_year=YEAR, fit_date=201801, holdout_2024_evaluated=False,
             original_models_modified=False, driver_sha256=R.sha256(Path(__file__)),
             execution_platform="colab_cpu", reference_eval_digest=EXPECTED_EVAL_DIGEST)
    M.atomic_json(root/"manifest.json",m)
    results=[]
    errors={}
    try:
        ev,records,digest=audit(data,root)
        require((ev["n"],ev["n_pos"])==(822454,1799),"Different 2018 evaluation population")
        require(digest==EXPECTED_EVAL_DIGEST,"2018 evaluation digest differs from accepted XGB/LR")
        for w, rr in records.items():
            require((rr["fit_n"],rr["fit_positive"],rr["removed_n"],rr["removed_positive"])==EXPECTED[w],
                    "Training population differs from accepted NB17: "+w)
        m.update(evaluation=ev,evaluation_digest=digest,
                 membership_hashes={p.name:R.sha256(p) for p in (root/"membership").glob("*")})
        M.atomic_json(root/"manifest.json",m)
        for name in ["population_audit.csv","eval_2018_label_window_audit.csv"]:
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
                require(all(int(p.stem.split("_")[1][:4]) not in EXCLUDED for p in paths),"Excluded cohort in training shards")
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
                                print("RF running:",key,"elapsed minutes:",round((time.monotonic()-started)/60,1),flush=True)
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
                     "removed_n":rr["removed_n"],"removed_positive":rr["removed_positive"],
                     "precision_at_fixed_0_5":tp/int(flagged.sum()) if flagged.any() else None,
                     "recall_at_fixed_0_5":tp/int(positive.sum()),
                     "selected_at_fixed_0_5":int(flagged.sum()),
                     "device":res["device"],"packages_json":json.dumps(m["packages"],sort_keys=True),
                     "technical_pass":True}
                M.atomic_json(root/"metrics"/f"{key}_nb17_verified.json",row)
                persist_private_predictions(root,key)
                results.append(row)
                pd.DataFrame(results).to_csv(out/"verified_results.csv",index=False)
                print("NB17 TECHNICAL PASS",key,flush=True)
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
        print("NB17",m["status"],len(results),"/",len(selected),"SUMMARY:",str(out)+".zip",flush=True)
    require(len(results)==len(selected),"Some windows failed; retain summary ZIP and logs")

if __name__=="__main__":
    if sys.argv[1]=="worker":
        M.worker(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        main(sys.argv[1],sys.argv[2:])
