"""Read-only Stage B diagnostics. No fitting, no holdout evaluation.
All contribution values are log-odds, not causal effects or percentage points.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
import duckdb

FICO_GRID = [300, 450, 500, 550, 600, 650, 700, 720, 750, 800, 850]
DTI_GRID = [10, 20, 30, 35, 40, 45, 50, 60, 65]
LTV_GRID = [50, 60, 70, 80, 85, 90, 95, 100]
FICO_EDGES = [-np.inf, 580, 620, 660, 700, 740, 780, 820, np.inf]
FICO_NAMES = ["<580","580–619","620–659","660–699","700–739","740–779","780–819","820+"]
PROB_EDGES = [0,.001,.005,.01,.025,.05,.1,.2,.5,.9,1.0000001]

def check(ok, message):
    if not ok:
        raise RuntimeError(message)

def scalar(v):
    if pd.isna(v):
        return None
    return v.item() if isinstance(v, np.generic) else v

def baseline_values(numeric, categorical):
    values = dict(zip(numeric, [200000,360,4.5,80,80,35,0,1,720]))
    values.update(dict.fromkeys(categorical))
    return values

def explain_profile(bundles, predict_saved, frame, numeric, categorical):
    """Read the actual fitted imputer output, and reconstruct both margins."""
    check(len(frame)==1, "Explain one profile at a time")
    fields = list(numeric)+list(categorical)
    output = {}
    for name in ("lr","xgb"):
        pre = bundles[name]["preprocessor"]
        model = bundles[name]["model"]
        X = frame[list(pre.feature_names_in_)].copy()
        Xt = pre.transform(X)
        rows = []
        for block, pipe, cols in pre.transformers_:
            if block not in ("num","cat"):
                continue
            cols = list(cols)
            raw = X[cols]
            value = raw
            found = False
            for step, transformer in pipe.steps:
                value = transformer.transform(value)
                if hasattr(transformer,"statistics_") and hasattr(transformer,"missing_values"):
                    check(value.shape==(1,len(cols)), "Imputer altered column count; inspect fitted pipeline")
                    arr = value.toarray() if hasattr(value,"toarray") else np.asarray(value)
                    for i,col in enumerate(cols):
                        rows.append({
                            "feature":col, "raw":scalar(raw.iloc[0,i]),
                            "raw_dtype":str(raw.dtypes.iloc[i]),
                            "imputer_output":scalar(arr[0,i]),
                            "fitted_fill":scalar(transformer.statistics_[i]),
                            "missing_marker":str(transformer.missing_values),
                            "strategy":str(transformer.strategy),
                            "changed": scalar(raw.iloc[0,i]) != scalar(arr[0,i]),
                        })
                    found = True
                    break
            check(found, f"No fitted imputer found in {name}/{block}")
        check({v["feature"] for v in rows}==set(fields), "Imputer trace incomplete")
        names = list(pre.get_feature_names_out())
        check(len(names)==Xt.shape[1], "Transformed feature names mismatch")
        score = float(predict_saved(name,X)[0])
        dense = Xt.toarray() if hasattr(Xt,"toarray") else np.asarray(Xt)
        if name=="lr":
            coef = np.asarray(model.coef_[0],dtype=float)
            base = float(model.intercept_[0])
            contribution = dense[0].astype(float)*coef
            margin = float(base+contribution.sum())
            check(abs(float(expit(margin))-score)<=1e-8, "LR contribution reconstruction failed")
            detail = [{"encoded_feature":str(k),"transformed_value":float(v),
                       "coefficient":float(w),"contribution":float(c)}
                      for k,v,w,c in zip(names,dense[0],coef,contribution)]
            kind = "LR coefficient × transformed value"
        else:
            import xgboost as xgb
            booster = model.get_booster()
            d = xgb.DMatrix(Xt, missing=getattr(model,"missing",np.nan),
                            feature_names=booster.feature_names)
            best = getattr(model,"best_iteration",None)
            iteration_range = (0,int(best)+1) if best is not None else (0,0)
            phi = np.asarray(booster.predict(d,pred_contribs=True,iteration_range=iteration_range))
            raw_margin = float(np.asarray(booster.predict(d,output_margin=True,iteration_range=iteration_range)).reshape(-1)[0])
            check(phi.shape==(1,len(names)+1), "Unexpected XGBoost contribution shape")
            base = float(phi[0,-1])
            contribution = phi[0,:-1].astype(float)
            margin = float(base+contribution.sum())
            check(abs(margin-raw_margin)<=1e-4 and abs(float(expit(margin))-score)<=2e-6,
                  "Tree contribution reconstruction failed")
            detail = [{"encoded_feature":str(k),"transformed_value":float(v),
                       "contribution":float(c)} for k,v,c in zip(names,dense[0],contribution)]
            kind = "XGBoost native TreeSHAP (log-odds)"
        grouped = dict.fromkeys(fields,0.0)
        for k,c in zip(names,contribution):
            # Match actual fitted transformed names, including one-hot suffixes.
            key = str(k).split("__",1)[-1]
            options = [f for f in fields if key==f or key.startswith(f+"_")]
            check(bool(options), f"Unmapped transformed feature: {k}")
            grouped[max(options,key=len)] += float(c)
        check(abs(base+sum(grouped.values())-margin)<=1e-8, "Grouping changed margin")
        output[name] = {"score":score,"base":base,"margin":margin,
                        "reconstructed_score":float(expit(margin)),
                        "reconstruction_error":abs(float(expit(margin))-score),
                        "kind":kind,"imputation":rows,"encoded":detail,
                        "grouped":[{"feature":k,"contribution":v} for k,v in grouped.items()]}
    return output

def sweep(frame,predict_saved,feature,grid):
    """One-at-a-time conditional sensitivity, not population partial dependence."""
    check(len(frame)==1,"Sweep expects one profile")
    records=[]
    for value in grid:
        X=frame.copy()
        X.loc[:,feature]=value
        if feature=="ltv":
            # Joint experiment: CLTV moves with LTV if necessary to preserve validity.
            previous=X["cltv"].iloc[0]
            if pd.notna(previous):
                X.loc[:,"cltv"]=max(float(previous),value)
        records.append({"value":value,"lr":float(predict_saved("lr",X)[0]),
                        "xgb":float(predict_saved("xgb",X)[0])})
    return records

def categorical_contrast(frame, reference, predict_saved, categorical):
    """Same numeric values; insert observed categories as a controlled contrast.
    Not a recommendation to fill real applications with somebody else's data.
    """
    check(len(frame)==len(reference)==1,"Contrast requires one row each")
    check(not reference[list(categorical)].isna().any(axis=None),"Reference must have all categories")
    filled=frame.copy()
    for c in categorical:
        filled[c]=reference[c].iloc[0]
    out=[]
    for name in ("lr","xgb"):
        a=float(predict_saved(name,frame)[0])
        b=float(predict_saved(name,filled)[0])
        out.append({"model":name,"original_score":a,"reference_categories_score":b,"difference":b-a})
    return out

def leaf_sweep(bundle, frame, grid):
    """Check whether native XGB traverses different leaves for the tested FICO values."""
    import xgboost as xgb
    pre=bundle["preprocessor"]; model=bundle["model"]; booster=model.get_booster()
    best=getattr(model,"best_iteration",None)
    iteration_range=(0,int(best)+1) if best is not None else (0,0)
    last=None; out=[]
    for fico in grid:
        X=frame[list(pre.feature_names_in_)].copy()
        X["credit_score"]=fico
        d=xgb.DMatrix(pre.transform(X),missing=getattr(model,"missing",np.nan),feature_names=booster.feature_names)
        leaves=np.asarray(booster.predict(d,pred_leaf=True,iteration_range=iteration_range)).reshape(-1)
        out.append({"fico":fico,"n_trees":int(len(leaves)),
                    "changed_leaves_vs_previous":None if last is None else int(np.count_nonzero(leaves!=last))})
        last=leaves
    return out

def synthetic_cases(predict, numeric, categorical):
    base=baseline_values(numeric,categorical)
    modifications=[
      ("TC01",{}),("TC02",{"credit_score":550}),("TC03",{"dti":50}),
      ("TC04",{"ltv":95,"cltv":95,"mi_percentage":30}),
      ("TC05",{"credit_score":800,"dti":20}),
      ("TC06",{"credit_score":550,"dti":50,"ltv":95,"cltv":95,"mi_percentage":30}),
      ("TC07",{"credit_score":9999}),("TC08",{"original_upb":-200000}),
      ("TC09",{"dti":999}),("TC10",{"ltv":95,"cltv":70}),
      ("TC11",{"credit_score":None,"dti":None}),
      ("TC12",dict.fromkeys(base)),("TC13",{"original_upb":"abc"}),
    ]
    reject={"TC07","TC08","TC09","TC10","TC12","TC13"}
    results=[]
    for case,mod in modifications:
        try:
            scores,missing=predict({**base,**mod})
            valid=all(np.isfinite(v) and 0<=v<=1 for v in scores.values())
            results.append({"case":case,"pass":bool(valid and case not in reject),
                            "lr":scores["lr"],"xgb":scores["xgb"],"missing":missing,"status":"predicted"})
        except ValueError as exc:
            results.append({"case":case,"pass":case in reject,"status":"rejected","reason":str(exc)})
        except Exception as exc:
            results.append({"case":case,"pass":False,"status":"unexpected_error","reason":str(exc)})
    return results

def calibration_table(y,p,minimum=30):
    """Descriptive reliability on frozen 2019 predictions; never fit calibration here."""
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    check(len(y)==len(p) and np.isin(y,[0,1]).all() and np.isfinite(p).all()
          and ((p>=0)&(p<=1)).all(),"Invalid calibration population")
    clipped=np.clip(p,1e-15,1-1e-15)
    def bins(index):
        records=[]
        for k in np.unique(index):
            mask=index==k;n=int(mask.sum())
            records.append({"bin":int(k),"n":n,"score_min":float(p[mask].min()),
                "score_max":float(p[mask].max()),"mean_prediction":float(p[mask].mean()),
                "observed_rate":float(y[mask].mean()) if n>=minimum else None})
        return records
    fixed=bins(np.searchsorted(PROB_EDGES,p,side="right")-1)
    # Quantile bin edges may collapse for tied scores; never split identical scores arbitrarily.
    edges=np.unique(np.quantile(p,np.linspace(0,1,11)))
    index=np.searchsorted(edges[1:-1],p,side="right")
    quantile=bins(index)
    ece=sum(row["n"]/len(y)*abs(row["mean_prediction"]-row["observed_rate"])
            for row in quantile if row["observed_rate"] is not None)
    covered=sum(row["n"] for row in quantile if row["observed_rate"] is not None)
    return {"n":len(y),"base_rate":float(y.mean()),"mean_score":float(p.mean()),
            "brier":float(np.mean((p-y)**2)),
            "log_loss":float(-np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped))),
            "ece_quantile":float(ece) if covered==len(y) else None,
            "ece_coverage":covered/len(y),"quantile_bins":quantile,"fixed_bins":fixed}

def audit_population(gold,pilot,numeric,categorical,run_id,train_n,eval_n,eval_pos):
    """Use only pinned train_refit and development_test populations. Export aggregates."""
    con=duckdb.connect()
    con.execute("SET threads=2")
    con.execute("SET memory_limit='2GB'")
    fields=list(numeric)+list(categorical)
    def q(x):
        return '"'+x.replace('"','""')+'"'
    train_q=", ".join("'"+str(year)+"Q"+str(k)+"'" for year in range(2012,2017) for k in range(1,5))
    eval_q="'2019Q1','2019Q2','2019Q3','2019Q4'"
    def fnum(c):
        return "TRY_CAST("+q(c)+" AS DOUBLE)"
    def nullnum(c):
        x=fnum(c)
        return f"({x} IS NULL OR NOT isfinite({x}))"
    missing_cat=" + ".join(f"CAST(({q(c)} IS NULL OR trim(CAST({q(c)} AS VARCHAR))='') AS INTEGER)" for c in categorical)
    fico=fnum("credit_score")
    fico_bin=f"CASE WHEN {nullnum('credit_score')} THEN 'missing' "
    for limit,label in zip([580,620,660,700,740,780,820],FICO_NAMES):
        fico_bin+=f"WHEN {fico} < {limit} THEN '{label}' "
    fico_bin+="ELSE '820+' END"
    try:
        for view,name in [("f","features.parquet"),("s","split.parquet"),("m","membership.parquet"),("t","target.parquet")]:
            con.from_parquet(str(gold[name])).create_view(view)
        cols=", ".join("f."+q(c) for c in fields)
        con.execute(f"""CREATE TEMP TABLE train AS SELECT f.loan_id, {cols}
            FROM f JOIN m ON f.loan_id=m.loan_id JOIN s ON f.loan_id=s.loan_id
            WHERE m.role='train_refit' AND s.cohort IN ({train_q})""")
        n,unique=con.execute("SELECT count(*),count(DISTINCT loan_id) FROM train").fetchone()
        check(n==train_n and unique==train_n, f"Train population mismatch: {n}/{unique}, expected {train_n}; inspect roles, do not substitute another window")
        train_stats=[]
        for c in numeric:
            v=fnum(c);missing=nullnum(c)
            row=con.execute(f"""SELECT count(*) FILTER(WHERE {missing}),
                min({v}) FILTER(WHERE NOT {missing}),
                approx_quantile({v},[0.01,0.05,0.25,0.5,0.75,0.95,0.99]) FILTER(WHERE NOT {missing}),
                max({v}) FILTER(WHERE NOT {missing}) FROM train""").fetchone()
            train_stats.append({"feature":c,"missing_nonfinite":int(row[0]),"min":row[1],
                "quantiles":row[2],"max":row[3]})
        cats=[]
        for c in categorical:
            nulls,blanks=con.execute(f"""SELECT count(*) FILTER(WHERE {q(c)} IS NULL),
                count(*) FILTER(WHERE trim(CAST({q(c)} AS VARCHAR))='') FROM train""").fetchone()
            cats.append({"feature":c,"null":int(nulls),"blank":int(blanks)})
        train_fico=con.execute(f"SELECT {fico_bin} AS band,count(*) AS n FROM train GROUP BY band ORDER BY band").fetchdf()
        train_missing=con.execute(f"SELECT ({missing_cat}) AS missing,count(*) AS n FROM train GROUP BY missing ORDER BY missing").fetchdf()
        con.execute("DROP TABLE train")
        for name in ("lr","xgb"):
            con.from_parquet(str(pilot[f"development_test_{name}.parquet"])).create_view("p_"+name)
        eval_cols=", ".join("f."+q(c) for c in ["credit_score"]+list(categorical))
        con.execute(f"""CREATE TEMP TABLE evaluation AS SELECT f.loan_id, {eval_cols},
            t.label_12m AS y, p_lr.score AS lr, p_xgb.score AS xgb,
            (p_lr.label_12m=t.label_12m AND p_xgb.label_12m=t.label_12m
             AND CAST(p_lr.cohort AS VARCHAR)=CAST(s.cohort AS VARCHAR)
             AND CAST(p_xgb.cohort AS VARCHAR)=CAST(s.cohort AS VARCHAR)) AS aligned
            FROM f JOIN m ON f.loan_id=m.loan_id JOIN s ON f.loan_id=s.loan_id
            JOIN t ON f.loan_id=t.loan_id
            JOIN p_lr ON CAST(f.loan_id AS VARCHAR)=CAST(p_lr.loan_id AS VARCHAR)
            JOIN p_xgb ON CAST(f.loan_id AS VARCHAR)=CAST(p_xgb.loan_id AS VARCHAR)
            WHERE m.role='development_test' AND s.cohort IN ({eval_q})""")
        n,unique,pos,aligned=con.execute("SELECT count(*),count(DISTINCT loan_id),sum(y),count(*) FILTER(WHERE aligned) FROM evaluation").fetchone()
        check((n,unique,int(pos),aligned)==(eval_n,eval_n,eval_pos,eval_n),"Evaluation population mismatch")
        def strata(expr,label):
            df=con.execute(f"""SELECT {expr} AS {label},count(*) AS n,
              CASE WHEN count(*)>=30 THEN avg(y) END AS observed_rate,
              CASE WHEN count(*)>=30 THEN avg(lr) END AS lr,
              CASE WHEN count(*)>=30 THEN avg(xgb) END AS xgb
              FROM evaluation GROUP BY {label} ORDER BY {label}""").fetchdf()
            return json.loads(df.to_json(orient="records",double_precision=12))
        p=con.execute("SELECT y,lr,xgb FROM evaluation").fetchdf()
        return {"schema":"ds317-stage-b-diagnostics-v1","run_id":run_id,
            "train_n":train_n,"eval_n":eval_n,"eval_positive":eval_pos,
            "training_years":"2012-2016","evaluation_year":2019,
            "numeric_train":train_stats,"categorical_train":cats,
            "train_fico":json.loads(train_fico.to_json(orient="records")),
            "train_missing":json.loads(train_missing.to_json(orient="records")),
            "eval_fico":strata(fico_bin,"band"),"eval_missing":strata("("+missing_cat+")","missing"),
            "calibration":{name:calibration_table(p.y,p[name]) for name in ("lr","xgb")},
            "missing_definition":"categorical SQL NULL or blank; encoded sentinels are not counted as missing here; inspect fitted imputer separately",
            "retrained":False,"holdout_2024_evaluated":False}
    finally:
        con.close()
