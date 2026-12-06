# NB16: Full History excluding origination cohorts 2007/2008.
# Reuse frozen M2 source, isolated run root; no 2024 fit/evaluation.
import sys, os, json, shutil, gc, subprocess
from pathlib import Path
import pandas as pd
import numpy as np
import ds317_base as R
import m2_runner as M

YEARS=(2017,2019,2021,2023)
WINDOW="expanding"
EXPERIMENT="expanding_excl_2007_2008"
M.YEARS=YEARS
M.WINDOWS=(WINDOW,)
M.RUN_ROOT=Path("/kaggle/working/nb16_crisis_runs")
BASELINE=json.loads("[{\"year\":2017,\"model\":\"lr\",\"window\":\"10y\",\"train_n\":4475911,\"train_positive\":20025,\"n\":769387,\"n_pos\":2876,\"average_precision\":0.0206340168852134,\"roc_auc\":0.8055630315751352,\"capture_at_5pct_quarterly\":0.2952016689847009,\"precision_at_5pct_quarterly\":0.0220679975046787,\"brier\":0.0037092901322032,\"log_loss\":0.0242800859460608},{\"year\":2017,\"model\":\"lr\",\"window\":\"expanding\",\"train_n\":7766362,\"train_positive\":33377,\"n\":769387,\"n_pos\":2876,\"average_precision\":0.0179270715494426,\"roc_auc\":0.7910610749835705,\"capture_at_5pct_quarterly\":0.2639082058414465,\"precision_at_5pct_quarterly\":0.0197286338116032,\"brier\":0.0037022377822417,\"log_loss\":0.0229483362703105},{\"year\":2017,\"model\":\"xgb\",\"window\":\"10y\",\"train_n\":4475911,\"train_positive\":20025,\"n\":769387,\"n_pos\":2876,\"average_precision\":0.018864271647722,\"roc_auc\":0.8073437025107475,\"capture_at_5pct_quarterly\":0.2986787204450626,\"precision_at_5pct_quarterly\":0.0223279268039093,\"brier\":0.0037129593476659,\"log_loss\":0.0238832724906599},{\"year\":2017,\"model\":\"xgb\",\"window\":\"expanding\",\"train_n\":7766362,\"train_positive\":33377,\"n\":769387,\"n_pos\":2876,\"average_precision\":0.01985021902937,\"roc_auc\":0.8072213717068646,\"capture_at_5pct_quarterly\":0.3153685674547983,\"precision_at_5pct_quarterly\":0.0235755874402162,\"brier\":0.0037119967346929,\"log_loss\":0.0238270874689204},{\"year\":2017,\"model\":\"rf\",\"window\":\"10y\",\"train_n\":4475911,\"train_positive\":20025,\"n\":769387,\"n_pos\":2876,\"average_precision\":0.0154175505398883,\"roc_auc\":0.7919494758731103,\"capture_at_5pct_quarterly\":0.2774687065368567,\"precision_at_5pct_quarterly\":0.0207423580786026,\"brier\":0.0037046719753725,\"log_loss\":0.0226749845272236},{\"year\":2017,\"model\":\"rf\",\"window\":\"expanding\",\"train_n\":7766362,\"train_positive\":33377,\"n\":769387,\"n_pos\":2876,\"average_precision\":0.014784670239774,\"roc_auc\":0.7885649525729094,\"capture_at_5pct_quarterly\":0.2677329624478442,\"precision_at_5pct_quarterly\":0.0200145560407569,\"brier\":0.0037099901796318,\"log_loss\":0.0230691391817765},{\"year\":2019,\"model\":\"lr\",\"window\":\"10y\",\"train_n\":4719613,\"train_positive\":17584,\"n\":933708,\"n_pos\":24100,\"average_precision\":0.0504523140514219,\"roc_auc\":0.6723288077704057,\"capture_at_5pct_quarterly\":0.1689211618257261,\"precision_at_5pct_quarterly\":0.0871958533241946,\"brier\":0.0256444087097104,\"log_loss\":0.173129128783565},{\"year\":2019,\"model\":\"lr\",\"window\":\"expanding\",\"train_n\":9094224,\"train_positive\":35395,\"n\":933708,\"n_pos\":24100,\"average_precision\":0.0544036021736649,\"roc_auc\":0.6903545862179983,\"capture_at_5pct_quarterly\":0.162655601659751,\"precision_at_5pct_quarterly\":0.0839616175462645,\"brier\":0.0255802299800512,\"log_loss\":0.1588648835341406},{\"year\":2019,\"model\":\"xgb\",\"window\":\"10y\",\"train_n\":4719613,\"train_positive\":17584,\"n\":933708,\"n_pos\":24100,\"average_precision\":0.0558242908668408,\"roc_auc\":0.6975227174144343,\"capture_at_5pct_quarterly\":0.1638174273858921,\"precision_at_5pct_quarterly\":0.0845613433858807,\"brier\":0.0256361405590675,\"log_loss\":0.1670493105516937},{\"year\":2019,\"model\":\"xgb\",\"window\":\"expanding\",\"train_n\":9094224,\"train_positive\":35395,\"n\":933708,\"n_pos\":24100,\"average_precision\":0.05734695094924,\"roc_auc\":0.6992784838444474,\"capture_at_5pct_quarterly\":0.1682572614107884,\"precision_at_5pct_quarterly\":0.0868531528444139,\"brier\":0.0256446993291384,\"log_loss\":0.1664941614036505},{\"year\":2019,\"model\":\"rf\",\"window\":\"10y\",\"train_n\":4719613,\"train_positive\":17584,\"n\":933708,\"n_pos\":24100,\"average_precision\":0.0530204236406006,\"roc_auc\":0.6804718350061406,\"capture_at_5pct_quarterly\":0.1461825726141079,\"precision_at_5pct_quarterly\":0.0754583618917066,\"brier\":0.0256093145956242,\"log_loss\":0.1576661668444274},{\"year\":2019,\"model\":\"rf\",\"window\":\"expanding\",\"train_n\":9094224,\"train_positive\":35395,\"n\":933708,\"n_pos\":24100,\"average_precision\":0.0535404173963331,\"roc_auc\":0.6808196790238326,\"capture_at_5pct_quarterly\":0.1517842323651452,\"precision_at_5pct_quarterly\":0.078349897189856,\"brier\":0.0256247592711525,\"log_loss\":0.1585059981406152},{\"year\":2021,\"model\":\"lr\",\"window\":\"10y\",\"train_n\":5333424,\"train_positive\":8976,\"n\":1356217,\"n_pos\":6728,\"average_precision\":0.0158486188436941,\"roc_auc\":0.7649151054467617,\"capture_at_5pct_quarterly\":0.214179548156956,\"precision_at_5pct_quarterly\":0.0212496129060799,\"brier\":0.0049385118546297,\"log_loss\":0.0331517059213033},{\"year\":2021,\"model\":\"lr\",\"window\":\"expanding\",\"train_n\":10686082,\"train_positive\":40070,\"n\":1356217,\"n_pos\":6728,\"average_precision\":0.0147626254566372,\"roc_auc\":0.7468142692707389,\"capture_at_5pct_quarterly\":0.1988703923900119,\"precision_at_5pct_quarterly\":0.0197307300959992,\"brier\":0.0049323170401909,\"log_loss\":0.0320272701216597},{\"year\":2021,\"model\":\"xgb\",\"window\":\"10y\",\"train_n\":5333424,\"train_positive\":8976,\"n\":1356217,\"n_pos\":6728,\"average_precision\":0.0148013595035344,\"roc_auc\":0.7547398984133379,\"capture_at_5pct_quarterly\":0.1935196195005945,\"precision_at_5pct_quarterly\":0.0191998584342235,\"brier\":0.0049380920340371,\"log_loss\":0.0335493387371944},{\"year\":2021,\"model\":\"xgb\",\"window\":\"expanding\",\"train_n\":10686082,\"train_positive\":40070,\"n\":1356217,\"n_pos\":6728,\"average_precision\":0.0146315977968639,\"roc_auc\":0.7577326357360639,\"capture_at_5pct_quarterly\":0.1906956004756242,\"precision_at_5pct_quarterly\":0.0189196761682863,\"brier\":0.00493545499237,\"log_loss\":0.0326252592644051},{\"year\":2021,\"model\":\"rf\",\"window\":\"10y\",\"train_n\":5333424,\"train_positive\":8976,\"n\":1356217,\"n_pos\":6728,\"average_precision\":0.0119690898060672,\"roc_auc\":0.7297509096275715,\"capture_at_5pct_quarterly\":0.1581450653983353,\"precision_at_5pct_quarterly\":0.0156902068924837,\"brier\":0.0049315197464941,\"log_loss\":0.0313221362182036},{\"year\":2021,\"model\":\"rf\",\"window\":\"expanding\",\"train_n\":10686082,\"train_positive\":40070,\"n\":1356217,\"n_pos\":6728,\"average_precision\":0.0131326731958879,\"roc_auc\":0.735091814753144,\"capture_at_5pct_quarterly\":0.178359096313912,\"precision_at_5pct_quarterly\":0.0176957220591921,\"brier\":0.0049262049435493,\"log_loss\":0.0306692448654131},{\"year\":2023,\"model\":\"lr\",\"window\":\"10y\",\"train_n\":6617810,\"train_positive\":45076,\"n\":776712,\"n_pos\":4325,\"average_precision\":0.0188932011743012,\"roc_auc\":0.76625530699438,\"capture_at_5pct_quarterly\":0.2173410404624277,\"precision_at_5pct_quarterly\":0.0242037232535983,\"brier\":0.0055276463878002,\"log_loss\":0.0321457099656044},{\"year\":2023,\"model\":\"lr\",\"window\":\"expanding\",\"train_n\":12732913,\"train_positive\":77261,\"n\":776712,\"n_pos\":4325,\"average_precision\":0.0187621478419163,\"roc_auc\":0.7648153331084568,\"capture_at_5pct_quarterly\":0.2117919075144508,\"precision_at_5pct_quarterly\":0.0235857558513788,\"brier\":0.0057306601276071,\"log_loss\":0.0345775140391655},{\"year\":2023,\"model\":\"xgb\",\"window\":\"10y\",\"train_n\":6617810,\"train_positive\":45076,\"n\":776712,\"n_pos\":4325,\"average_precision\":0.0220188997246522,\"roc_auc\":0.7922994290105149,\"capture_at_5pct_quarterly\":0.2460115606936416,\"precision_at_5pct_quarterly\":0.0273965548317326,\"brier\":0.0055729347888447,\"log_loss\":0.0320941373695859},{\"year\":2023,\"model\":\"xgb\",\"window\":\"expanding\",\"train_n\":12732913,\"train_positive\":77261,\"n\":776712,\"n_pos\":4325,\"average_precision\":0.016655232605012,\"roc_auc\":0.7574032710892606,\"capture_at_5pct_quarterly\":0.2004624277456647,\"precision_at_5pct_quarterly\":0.0223240724051806,\"brier\":0.0103119439290753,\"log_loss\":0.050377181483132},{\"year\":2023,\"model\":\"rf\",\"window\":\"10y\",\"train_n\":6617810,\"train_positive\":45076,\"n\":776712,\"n_pos\":4325,\"average_precision\":0.0189100057165772,\"roc_auc\":0.7546745016879624,\"capture_at_5pct_quarterly\":0.2180346820809248,\"precision_at_5pct_quarterly\":0.0242809691788758,\"brier\":0.0057059341766442,\"log_loss\":0.0379838224209188},{\"year\":2023,\"model\":\"rf\",\"window\":\"expanding\",\"train_n\":12732913,\"train_positive\":77261,\"n\":776712,\"n_pos\":4325,\"average_precision\":0.0138771027762966,\"roc_auc\":0.7179516927447591,\"capture_at_5pct_quarterly\":0.1653179190751445,\"precision_at_5pct_quarterly\":0.0184102788577902,\"brier\":0.0062706466051249,\"log_loss\":0.0408253691852568}]")

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def run_one(data, hashes, year, model):
    require(year in YEARS and model in ("lr","xgb","rf"),"Invalid experiment")
    orig=next(x for x in BASELINE if x["year"]==year and x["model"]==model and x["window"]=="expanding")
    root, manifest=M.create_run(year,model,hashes)
    manifest.update(experiment=EXPERIMENT, excluded_origination_years=[2007,2008],
                    windows=[EXPERIMENT], status="STARTED",
                    reference_full=orig, original_models_modified=False,
                    holdout_2024_evaluated=False, train_cap=None,
                    protocol_status="EXPLORATORY_POST_HOC_PENDING_GROUP_APPROVAL")
    M.atomic_json(root/"manifest.json",manifest)
    con=None
    try:
        con=R.connect(data,root)
        # Source selection matches M1/M2 readiness and eligible Gold snapshot.
        con.execute(f"""CREATE TEMP TABLE scoped AS
            SELECT s.loan_id,s.cohort,s.label_window_end,t.label_12m
            FROM (SELECT loan_id,cohort,label_window_end FROM split
                  WHERE CAST(SUBSTR(cohort,1,4) AS INTEGER) BETWEEN 1999 AND {year-3}
                     OR CAST(SUBSTR(cohort,1,4) AS INTEGER)={year}) s
            LEFT JOIN target t USING(loan_id)""")
        invalid=con.execute("""SELECT count(*) FROM scoped
            WHERE loan_id IS NULL OR CAST(loan_id AS VARCHAR)=''
            OR cohort IS NULL OR NOT regexp_full_match(cohort,'[0-9]{4}Q[1-4]')
            OR label_window_end IS NULL OR MOD(label_window_end,100) NOT BETWEEN 1 AND 12
            OR label_12m IS NULL OR label_12m NOT IN (0,1)""").fetchone()[0]
        require(invalid==0,f"Invalid Gold scoped rows: {invalid}")
        full=f"""SELECT * FROM scoped
            WHERE CAST(SUBSTR(cohort,1,4) AS INTEGER) BETWEEN 1999 AND {year-3}
            AND {R.sql_month_index('label_window_end')}+3 <= {R.month_index(year*100+1)}"""
        removed=f"SELECT * FROM ({full}) WHERE SUBSTR(cohort,1,4) IN ('2007','2008')"
        train=f"SELECT * FROM ({full}) WHERE SUBSTR(cohort,1,4) NOT IN ('2007','2008')"
        evalq=f"SELECT * FROM scoped WHERE cohort LIKE '{year}Q%'"
        fn,fp=R.require_unique(con,f"({full})","original full")
        tn,tp=R.require_unique(con,f"({train})","filtered full")
        en,ep=R.require_unique(con,f"({evalq})","evaluation")
        dn,dp=con.execute(f"SELECT count(*),coalesce(sum(label_12m),0) FROM ({removed})").fetchone()
        require((fn,fp,en,ep)==(orig["train_n"],orig["train_positive"],orig["n"],orig["n_pos"]),"Original reference population mismatch")
        require(dn>0 and fn==tn+dn and fp==tp+dp and 0<tp<tn and 0<ep<en,"Filtered population mismatch")
        require(con.execute(f"SELECT count(*) FROM ({train}) JOIN ({evalq}) USING(loan_id)").fetchone()[0]==0,"Train/eval overlap")
        require(con.execute(f"SELECT count(*) FROM ({train}) WHERE SUBSTR(cohort,1,4) IN ('2007','2008') OR {R.sql_month_index('label_window_end')}+3>{year*12+1}").fetchone()[0]==0,"Excluded cohort or immature label")
        counts=con.execute(f"""SELECT SUBSTR(cohort,1,4) AS origination_year,
              count(*) AS n,sum(label_12m) AS positives
              FROM ({removed}) GROUP BY 1 ORDER BY 1""").fetchdf()
        counts.to_csv(root/"metrics/removed_by_year.csv",index=False)
        print("REMOVED:",year,model,counts.to_string(index=False),flush=True)
        print("FULL",fn,fp,"FILTERED",tn,tp,"EVAL",en,ep,flush=True)
        for query,name in [(train,f"{year}_expanding_full.parquet"),(evalq,f"{year}_evaluation.parquet")]:
            path=root/"membership"/name
            con.execute(f"COPY (SELECT loan_id,cohort,label_window_end FROM ({query}) ORDER BY loan_id) TO {R.sql_quote(str(path))} (FORMAT PARQUET)")
            M.equal_sets(con,f"SELECT * FROM {M.sql_path(path)}",f"SELECT loan_id,cohort,label_window_end FROM ({query})")
        manifest.update(full_n=fn,full_positive=fp,removed_n=int(dn),removed_positive=int(dp),
                        train_n=tn,train_positive=tp,evaluation_n=en,evaluation_positive=ep,
                        membership_hashes={p.name:R.sha256(p) for p in (root/"membership").glob("*.parquet")})
        M.atomic_json(root/"manifest.json",manifest)
        con.close(); con=None
        rr=dict(year=year,window=WINDOW,start=1999,end=year-3,fit_date=year*100+1,
                n=tn,n_pos=tp,overlap=0,not_ready=0,fit_n=tn,fit_positive=tp,sampled=False)
        ev=dict(year=year,n=en,n_pos=ep)
        # Original M2 shard builder verifies exact cohort subsets and counts.
        train_paths,eval_paths=M.build_shards(data,root,year,ev,{WINDOW:rr})
        require(all(int(p.stem.split("_")[1][:4]) not in (2007,2008) for p in train_paths),"Excluded shard present")
        meta=pd.concat([arr.select(["loan_id","cohort","label_12m"]).to_pandas()
                        for arr in R.v2_batches(eval_paths)],ignore_index=True)
        R.validate_frame(meta,"evaluation")
        require((len(meta),int(meta.label_12m.sum()))==(en,ep),"Eval meta mismatch")
        meta.to_parquet(root/"scratch/eval_meta.parquet",index=False)
        del meta; gc.collect()
        work=M.prepare(train_paths,eval_paths,root,year,model,WINDOW,rr,ev)
        env={**os.environ,"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","MKL_NUM_THREADS":"2"}
        env["CUDA_VISIBLE_DEVICES"]="0" if model=="xgb" else ""
        if model=="xgb":
            inventory=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.total","--format=csv,noheader"],text=True)
            require("T4" in inventory,"Use Kaggle T4 for comparable GPU experiment")
            manifest["gpu_inventory"]=inventory.splitlines()
        key=f"{year}_{WINDOW}_{model}"
        # New process bounds peak memory; same frozen M2 worker.
        with (root/"logs"/f"{key}.log").open("w") as log:
            proc=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"worker",str(root),str(work)],env=env,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:
            print((root/"logs"/f"{key}.log").read_text(errors="replace")[-6000:],flush=True)
        require(proc.returncode==0,"Training worker failed")
        M.check_done(root,key,model)
        resource=M.read_json(root/"logs"/f"{key}_resource.json")
        if model=="xgb":
            cfg=M.read_json(root/"models"/f"{key}_booster_config.json")
            require(str(resource["device"]).startswith("cuda") and str(resource["physical_gpu"])=="0" and str(cfg["learner"]["generic_param"]["device"]).startswith("cuda"),"GPU fallback")
        pred=pd.read_parquet(root/"predictions"/f"{key}.parquet")
        R.validate_frame(pred,"saved evaluation")
        require((len(pred),int(pred.label_12m.sum()))==(en,ep),"Prediction population mismatch")
        # Check IDs, cohorts AND labels against Gold evaluation independently.
        con=R.connect(data,root)
        con.register("pred_check",pred[["loan_id","cohort","label_12m"]])
        expected=f"""SELECT s.loan_id,s.cohort,t.label_12m
                    FROM split s JOIN target t USING(loan_id)
                    WHERE s.cohort LIKE '{year}Q%'"""
        M.equal_sets(con,"SELECT * FROM pred_check",expected)
        con.close(); con=None
        saved=M.read_json(root/"metrics"/f"{key}_pooled.json")
        actual,quarter=M.independent_metrics(pred)
        M.compare_metrics(actual,saved)
        pd.DataFrame(quarter).to_csv(root/"metrics/independent_quarter.csv",index=False)
        row={**saved,"window":EXPERIMENT,"removed_n":int(dn),"removed_positive":int(dp),
             "original_full_n":fn,"original_full_positive":fp,"technical_pass":True}
        for name in ("average_precision","roc_auc","capture_at_5pct_quarterly","precision_at_5pct_quarterly","brier","log_loss"):
            row["delta_vs_full_"+name]=row[name]-orig[name]
        M.atomic_json(root/"metrics/nb16_verified.json",row)
        manifest.update(status="TECHNICAL_PASS",technical_pass=True,verified_metrics=True,
                        gpu_worker_device=resource["device"],result_hash=R.sha256(root/"metrics/nb16_verified.json"))
        print("NB16 TECHNICAL PASS",year,model,flush=True)
        return row
    except BaseException as exc:
        manifest.update(status="FAILED",technical_pass=False,error=repr(exc))
        raise
    finally:
        if con is not None: con.close()
        M.atomic_json(root/"manifest.json",manifest)
        shutil.rmtree(root/"scratch",ignore_errors=True)
        shutil.rmtree(root/"duckdb_tmp",ignore_errors=True)

def main(model,years):
    require(model in ("lr","xgb","rf") and years and len(set(years))==len(years) and set(years)<=set(YEARS),"Invalid run configuration")
    data,hashes=M.get_data()
    out=Path("/kaggle/working/nb16_summary_"+model)
    out.mkdir(exist_ok=True)
    result=[]
    for year in years:
        result.append(run_one(data,hashes,year,model))
        # Preserve completed results if a later year fails.
        pd.DataFrame(result).to_csv(out/"verified_results.csv",index=False)
    pd.DataFrame([b for b in BASELINE if b["model"]==model and b["year"] in years]).to_csv(out/"original_reference.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frame=pd.concat([pd.DataFrame(result),pd.DataFrame([b for b in BASELINE if b["model"]==model and b["year"] in years])],ignore_index=True)
    order=["10y","expanding",EXPERIMENT]
    for key in ("average_precision","roc_auc","precision_at_5pct_quarterly","capture_at_5pct_quarterly"):
        fig,ax=plt.subplots(figsize=(8,5))
        frame.pivot(index="year",columns="window",values=key).reindex(columns=order).plot.bar(ax=ax)
        ax.set_title(model+" — "+key)
        ax.set_xlabel("Evaluation year"); ax.set_ylabel(key); ax.tick_params(axis="x",rotation=0)
        fig.tight_layout(); fig.savefig(out/(key+".png"),dpi=180); plt.close(fig)
    shutil.make_archive(str(out),"zip",root_dir=out)
    print("NB16 REQUESTED RUNS PASS",len(result),"/",len(years),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="worker":
        M.worker(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        main(sys.argv[1],[int(v) for v in sys.argv[2:]])
