"""Local diagnostics acceptance. Original core must pass first."""
import os
import json
from pathlib import Path
from stage_b import load_system, NUMERIC,CATEGORICAL
from diagnostics import baseline_values,synthetic_cases,FICO_GRID

root=Path(__file__).resolve().parent
system=load_system(os.getenv("GOLD_DIR",str(root/"output/research")),
                   os.getenv("PILOT_DIR",str(root/"output/baseline/run")))
base=baseline_values(NUMERIC,CATEGORICAL)
base["credit_score"]=550
d=system["diagnose"](values=base)
curve=system["sensitivity"]("credit_score",values=base)
cases=synthetic_cases(system["predict"],NUMERIC,CATEGORICAL)
assert len(curve)==len(FICO_GRID)
assert all(c["pass"] for c in cases)
for name in ("lr","xgb"):
    assert abs(d[name]["score"]-system["predict"](base)[0][name])<=1e-8
    assert len(d[name]["imputation"])==18
    assert len(d[name]["grouped"])==18
    assert abs(d[name]["score"]-next(x[name] for x in curve if x["value"]==550))<=1e-8
# Also require explanation reconstruction on each actual historical example.
for e in system["examples"]:
    system["diagnose"](frame=e["features"])
report={"core_match":system["report"]["total_matched"],"tc02":d,"fico_sweep":curve,"cases":cases,
        "historical_explanation_checks":len(system["examples"])*2,"diagnostics_technical_pass":True,
        "retrained":False,"holdout_2024_evaluated":False}
dest=root/"output/diagnostics"
dest.mkdir(parents=True,exist_ok=True)
(dest/"local_diagnostics_acceptance.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
print("DIAGNOSTICS TECHNICAL PASS — manual UI review still required")
print("Report:",dest/"local_diagnostics_acceptance.json")
