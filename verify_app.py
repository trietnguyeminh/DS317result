"""Replay Stage B without a browser; requires private inputs locally."""
import json
import os
from pathlib import Path
from stage_b import load_system, NUMERIC, CATEGORICAL

root = Path(__file__).resolve().parent
system = load_system(os.getenv("GOLD_DIR",str(root/"output/research")),
                     os.getenv("PILOT_DIR",str(root/"output/baseline/run")))
values = dict(zip(NUMERIC, ["200000","360","4.5","80","80","35","0","1","720"]))
values.update(dict.fromkeys(CATEGORICAL))
scores, missing = system["predict"](values)
assert all(0 <= v <= 1 for v in scores.values())
report = system["report"]
report["synthetic_manual_input_pass"] = True
print(json.dumps(report, indent=2))
print("APP CORE PASS (UI manual test still required)")
