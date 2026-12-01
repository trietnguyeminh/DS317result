"""Acceptance for the new presentation policy; keep original 45 tests separate."""
import os
from pathlib import Path
import numpy as np
from stage_b import load_system, NUMERIC,CATEGORICAL,RUN_ID,GOLD_HASHES,PILOT_HASHES,ATOL
from product_controls import read_audit,quality_check,batch_predict
from diagnostics import baseline_values
import pandas as pd

root=Path(__file__).resolve().parent
system=load_system(os.getenv("GOLD_DIR",str(root/"output/research")),
                   os.getenv("PILOT_DIR",str(root/"output/baseline/run")))
audit=read_audit(os.getenv("DIAGNOSTICS_REPORT",str(root/"output/diagnostics/stage_b_diagnostics.json")),
                 RUN_ID,GOLD_HASHES,PILOT_HASHES,NUMERIC,CATEGORICAL)
base=baseline_values(NUMERIC,CATEGORICAL)
full={**base,**dict(zip(CATEGORICAL,["N","C","SF","MD","P","N","N","N","multiple"]))}
cases=[("TC16",full,True),("TC18",{**full,"credit_score":550},False),
       ("TC02",{**base,"credit_score":550},False),("TC26",{**full,"channel":None},False),
       ("FICO600",{**full,"credit_score":600},False),("FICO650",{**full,"credit_score":650},True)]
for name,values,expected in cases:
    frame=system["validate"](values)
    quality=quality_check(frame,audit,NUMERIC,CATEGORICAL)
    assert quality["allowed"]==expected,(name,quality)
    print(name,"PASS","standard allowed" if expected else "standard blocked")
assert not quality_check(system["validate"](full),None,NUMERIC,CATEGORICAL)["allowed"]
for name,values,lr,xgb in [("TC16",full,.00038564418029973297,.00034310808405280113),
                            ("TC02",{**base,"credit_score":550},.9721560847082142,.006357287522405386)]:
    scores,_=system["predict"](values)
    assert abs(scores["lr"]-lr)<=ATOL and abs(scores["xgb"]-xgb)<=ATOL,name
    print(name,"RAW REPLAY PASS")
for t in [0,.001,.01,1]:
    for name,v in system["threshold_metrics"](t).items():
        assert v["tp"]+v["fp"]+v["tn"]+v["fn"]==933708
        assert v["tp"]+v["fn"]==24100
        assert v["fp"]+v["tn"]==909608
        if t==0:
            assert v["tp"]==24100 and v["fp"]==909608
print("QUALITY POLICY AND THRESHOLD COUNTS PASS")
data=pd.DataFrame([full,{**full,"credit_score":550},{**full,"original_upb":-1}])
assert batch_predict(data,system,audit,NUMERIC,CATEGORICAL).status.tolist()==["PREDICT","BLOCKED","INVALID"]
assert batch_predict(data,system,audit,NUMERIC,CATEGORICAL,True).status.tolist()==["EXPERIMENT","EXPERIMENT","INVALID"]
print("BATCH POLICY PASS")
print("PRODUCT CORE PASS — manual UI acceptance remains separate")
