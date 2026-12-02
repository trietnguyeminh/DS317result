# DS317 NB14 V3 — complete standalone cell. Attach ds0011 and stagebb, CPU.
from pathlib import Path
_nb14_out = Path("/kaggle/working/nb14_calibration")
_nb14_out.mkdir(parents=True, exist_ok=True)
for _p in _nb14_out.iterdir():
    if _p.is_file() and (_p.name.startswith(("nb14_", "reliability_", "comparison_")) or _p.name=="mean_probability_comparison.png"):
        _p.unlink()
Path("/kaggle/working/nb14_results.zip").unlink(missing_ok=True)


# ============================================================
# DS317 - NB11 V2
# STAGE B MODEL RELOAD & INFERENCE VERIFICATION
# ============================================================

import hashlib
import json
import pickle
import platform
import warnings
import zipfile
import tempfile
import shutil
import importlib.metadata as metadata

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from IPython.display import display


# ============================================================
# 1. CONFIGURATION
# ============================================================

OUTPUT = Path("/kaggle/working/nb14_original_verification")
OUTPUT.mkdir(parents=True, exist_ok=True)

GOLD_SLUG = "ds0011"
PILOT_SLUG = "stagebb"

RUN_ID = "20261115_112427"
SEED = 42
N_SAMPLE = 512
ATOL = 1e-8

TRAIN_N = 2688363
EVAL_N = 933708
EVAL_POS = 24100

MODELS = ["lr", "xgb"]

QUARTERS = [
    "2019Q1",
    "2019Q2",
    "2019Q3",
    "2019Q4",
]

NUMERIC = [
    "original_upb",
    "original_loan_term",
    "original_interest_rate",
    "ltv",
    "cltv",
    "dti",
    "mi_percentage",
    "number_of_units",
    "credit_score",
]

CATEGORICAL = [
    "first_time_homebuyer_flag",
    "channel",
    "property_type",
    "property_state",
    "occupancy_status",
    "prepayment_penalty_flag",
    "super_conforming_flag",
    "harp_indicator",
    "number_of_borrowers",
]

FEATURES = NUMERIC + CATEGORICAL

GOLD_HASHES = {
    "features.parquet":
        "57341229dc971f050470be07e8a960c5ca76dd9a1371922d9b6fd19d625e609b",
    "target.parquet":
        "375ec163e7283af5f5435b19535f0944d1be8f598afa867f319cc9a76cbb40d6",
    "split.parquet":
        "7725a1c5167929b45744a63e07f6b27e9d12aa7f3ac833a796789370ec31cabc",
    "membership.parquet":
        "7f066977389df1a746e4e9534601685d1a8e70064a692df335c9738cbc5b247e",
}

PILOT_HASHES = {
    "stage_b_lr.pkl":
        "50b8f87b573c1f51533debb3d23fe25148d76232b6ae1ad0fb8e71151c981829",
    "stage_b_xgb.pkl":
        "d4151088a65fa56cdd2f172125f1bba09be476629942cd6371cd98c82c648c72",
    "development_test_lr.parquet":
        "f438a4461e7f6750b8df0501b2bea50c0a5a3d720733aa4cadb45f69306bbc6f",
    "development_test_xgb.parquet":
        "a498925f02c85bc6fe420049679d9b2f0a6817b991ab8fb31568b919be095904",
    "run_manifest.json":
        "bd56801aebac10f5ebb352c45252fe40973cc55d3952ffac984a123a44999479",
}

# Remove stale acceptance outputs from previous runs.
for filename in [
    "stage_b_verification.json",
    "stage_b_acceptance.csv",
    "stage_b_demo_examples_aggregate.csv",
    "stage_b_baseline_metrics.csv",
    "demo_acceptance.json",
]:
    (OUTPUT / filename).unlink(missing_ok=True)


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(8 * 1024**2), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def stream_sha256(stream):
    h = hashlib.sha256()

    for chunk in iter(
        lambda: stream.read(8 * 1024**2), b""
    ):
        h.update(chunk)

    return h.hexdigest()


def locate_dataset(slug):

    root = Path("/kaggle/input")

    candidates = sorted(set(
        p.resolve()
        for p in root.rglob(slug)
        if p.is_dir()
    ))

    require(
        len(candidates) == 1,
        f"Missing or ambiguous dataset: {slug}; "
        f"candidates={candidates}"
    )

    print("DATASET FOUND:", candidates[0])

    return candidates[0]


def is_html(path):

    with open(path, "rb") as f:
        header = f.read(4096).lower().lstrip()

    return (
        header.startswith(b"<!doctype html")
        or header.startswith(b"<html")
        or b"<html" in header
    )


# Temporary directory for verified archive members.
# Do not export model binaries into notebook outputs.

verified_temp = tempfile.TemporaryDirectory(
    prefix="stage_b_verified_"
)

CACHE = Path(verified_temp.name)


# ============================================================
# 3. VERIFY GOLD DATA
# ============================================================

def verify_gold(root):

    result = {}

    for name, expected_hash in GOLD_HASHES.items():

        candidates = sorted(
            p for p in root.rglob(name)
            if p.is_file()
        )

        valid = [
            p for p in candidates
            if sha256(p) == expected_hash
        ]

        require(
            len(valid) >= 1,
            f"Missing verified Gold artifact: {name}"
        )

        result[name] = valid[0]

        print(
            "PASS GOLD SHA-256:",
            name,
            valid[0].stat().st_size,
            "bytes"
        )

    print("GOLD VERIFIED:", len(result), "/ 4")

    return result


# ============================================================
# 4. VERIFY STAGE B FILES
# ============================================================

def verify_pilot(root):

    result = {}
    diagnostics = []

    files = sorted(
        p for p in root.rglob("*")
        if p.is_file()
    )

    archives = []

    print("\n" + "=" * 60)
    print("STAGE B INPUT INVENTORY")
    print("Root:", root)
    print("Total files:", len(files))
    print("=" * 60)

    # Display file inventory.
    for p in files[:200]:
        print(
            str(p.relative_to(root)),
            f"({p.stat().st_size:,} bytes)"
        )

    if len(files) > 200:
        print("Additional files:", len(files) - 200)

    # --------------------------------------------------------
    # A. Check files with their original names first.
    # --------------------------------------------------------

    for name, expected_hash in PILOT_HASHES.items():

        candidates = [
            p for p in files
            if p.name == name
        ]

        for p in candidates:

            if is_html(p):
                diagnostics.append({
                    "file": str(p.relative_to(root)),
                    "reason": "HTML_PREVIEW_NOT_REAL_FILE"
                })
                continue

            actual_hash = sha256(p)

            if actual_hash == expected_hash:

                result[name] = p

                print(
                    "PASS PILOT SHA-256:",
                    name,
                    "->",
                    p.relative_to(root)
                )

                break

            diagnostics.append({
                "file": str(p.relative_to(root)),
                "reason": "SHA256_MISMATCH",
                "actual_sha256": actual_hash,
            })

    # --------------------------------------------------------
    # B. Find renamed files by content hash.
    # --------------------------------------------------------

    if len(result) < len(PILOT_HASHES):

        reverse_hash = {
            digest: name
            for name, digest in PILOT_HASHES.items()
        }

        for p in files:

            if len(result) == len(PILOT_HASHES):
                break

            if p in result.values():
                continue

            if zipfile.is_zipfile(p):
                archives.append(p)
                continue

            if is_html(p):

                print(
                    "SKIP HTML PREVIEW:",
                    p.relative_to(root)
                )

                diagnostics.append({
                    "file": str(p.relative_to(root)),
                    "reason": "HTML_PREVIEW_NOT_REAL_FILE"
                })

                continue

            # Stage B required artifacts are small.
            if p.stat().st_size > 256 * 1024**2:
                continue

            actual_hash = sha256(p)

            name = reverse_hash.get(actual_hash)

            if name is None or name in result:
                continue

            result[name] = p

            print(
                "PASS RENAMED FILE:",
                name,
                "->",
                p.relative_to(root)
            )

    # --------------------------------------------------------
    # C. Search ZIP archives.
    # --------------------------------------------------------

    if len(result) < len(PILOT_HASHES):

        for p in files:
            if p not in archives and zipfile.is_zipfile(p):
                archives.append(p)

        for archive in archives:

            if len(result) == len(PILOT_HASHES):
                break

            print("SEARCH ZIP:", archive.relative_to(root))

            with zipfile.ZipFile(archive) as z:

                for member in z.infolist():

                    if member.is_dir():
                        continue

                    if member.file_size > 256 * 1024**2:
                        continue

                    basename = Path(member.filename).name

                    if basename in result:
                        continue

                    with z.open(member) as stream:
                        digest = stream_sha256(stream)

                    name = reverse_hash.get(digest)

                    if name is None or name in result:
                        continue

                    destination = CACHE / name

                    # Extract only hash-verified content,
                    # not arbitrary archive paths.
                    with z.open(member) as src:
                        with destination.open("wb") as dst:
                            shutil.copyfileobj(src, dst)

                    require(
                        sha256(destination) == PILOT_HASHES[name],
                        f"Extraction integrity failure: {name}"
                    )

                    result[name] = destination

                    print(
                        "PASS ZIP MEMBER:",
                        name,
                        "->",
                        member.filename
                    )

                    if len(result) == len(PILOT_HASHES):
                        break

    missing = sorted(
        set(PILOT_HASHES) - set(result)
    )

    print("\nPILOT VERIFIED:", len(result), "/ 5")
    print("MISSING:", missing)

    integrity_report = {
        "dataset": PILOT_SLUG,
        "verified_files": sorted(result),
        "missing_files": missing,
        "diagnostics": diagnostics,
        "pass": not missing,
    }

    (OUTPUT / "pilot_input_integrity.json").write_text(
        json.dumps(integrity_report, indent=2),
        encoding="utf-8"
    )

    require(
        not missing,
        f"Missing verified Stage B artifacts: {missing}. "
        "Check pilot_input_integrity.json."
    )

    return result


# ============================================================
# 5. ENVIRONMENT CHECK
# ============================================================

original_versions = {
    "numpy": "2.5.3",
    "pandas": "3.0.6",
    "scikit-learn": "1.9.1",
    "xgboost": "3.4.1",
    "duckdb": "1.5.6",
    "pyarrow": "26.0.0",
}

runtime = {
    "python": platform.python_version()
}

for package in original_versions:

    try:
        runtime[package] = metadata.version(package)

    except metadata.PackageNotFoundError:
        runtime[package] = "MISSING"

print("Current environment:")
print(json.dumps(runtime, indent=2))

version_differences = {}

for package, version in original_versions.items():

    if runtime[package] != version:

        version_differences[package] = {
            "current": runtime[package],
            "original": version
        }

if version_differences:

    print("\nWARNING: Environment differs from original.")
    print(json.dumps(version_differences, indent=2))

    print(
        "Model compatibility will be checked by "
        "strict re-prediction verification."
    )


# ============================================================
# 6. LOAD AND VERIFY DATASETS
# ============================================================

gold_root = locate_dataset(GOLD_SLUG)
pilot_root = locate_dataset(PILOT_SLUG)

gold = verify_gold(gold_root)
pilot = verify_pilot(pilot_root)

print("\nPASS: All 9 required input artifacts verified.")


# ============================================================
# 7. VERIFY ORIGINAL PILOT MANIFEST
# ============================================================

manifest = json.loads(
    pilot["run_manifest.json"].read_text(
        encoding="utf-8"
    )
)

require(
    manifest["run_id"] == RUN_ID,
    "Wrong original pilot run ID"
)

require(
    manifest["holdout_evaluated"] is False,
    "Original pilot used holdout"
)

require(
    manifest["roles"]["train_refit"] == TRAIN_N,
    "Wrong training population"
)

require(
    manifest["roles"]["development_test"] == EVAL_N,
    "Wrong evaluation population"
)

require(
    manifest["development_test_year"] == 2019,
    "Wrong development year"
)

require(
    manifest["features"]["numeric"] == NUMERIC,
    "Wrong numeric feature schema"
)

require(
    manifest["features"]["categorical"] == CATEGORICAL,
    "Wrong categorical feature schema"
)

print("PASS: Original Pilot manifest")
print("RUN ID:", manifest["run_id"])


# ============================================================
# 8. RELOAD ORIGINAL STAGE B MODELS
# ============================================================

bundles = {}
load_warnings = {}

for name in MODELS:

    model_path = pilot[f"stage_b_{name}.pkl"]

    print("\nLOADING:", name.upper())

    try:

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            # Only deserialize trusted files after
            # verification against frozen SHA-256.
            require(
                sha256(model_path)
                == PILOT_HASHES[f"stage_b_{name}.pkl"],
                "Model integrity failure"
            )

            with open(model_path, "rb") as f:
                bundle = pickle.load(f)

        load_warnings[name] = [
            str(w.message)
            for w in captured
        ]

    except Exception as exc:

        print("MODEL LOAD FAILED:", name)
        print("ERROR TYPE:", type(exc).__name__)
        print("ERROR:", str(exc))
        print("ENVIRONMENT:", runtime)

        raise RuntimeError(
            f"Cannot reload original Stage B {name}. "
            "Check Python/scikit-learn compatibility. "
            "Do not retrain or modify original model."
        ) from exc

    require(
        isinstance(bundle, dict),
        "Invalid model bundle"
    )

    require(
        {"model", "preprocessor"} <= set(bundle),
        "Model or preprocessor missing"
    )

    require(
        list(bundle["model"].classes_) == [0, 1],
        "Unexpected class order"
    )

    require(
        set(bundle["preprocessor"].feature_names_in_)
        == set(FEATURES),
        "Unexpected preprocessing feature schema"
    )

    bundles[name] = bundle

    print("PASS LOAD MODEL:", name)

    for message in load_warnings[name]:
        print("LOAD WARNING:", message)


# Verify LR preprocessing was fitted on Stage B train.

scaler = (
    bundles["lr"]["preprocessor"]
    .named_transformers_["num"]
    .named_steps["scale"]
)

n_seen = np.asarray(scaler.n_samples_seen_)

require(
    np.all(n_seen == TRAIN_N),
    "LR scaler training population mismatch"
)

print("PASS: Stage B scaler population =", TRAIN_N)



# ============================================================
# 9. INFERENCE FUNCTION - V3 COMPATIBILITY FIX
# ============================================================

from scipy.special import expit

INFERENCE_METHODS = {
    "lr": "saved_binary_logistic_sigmoid",
    "xgb": "native_predict_proba",
}


def predict_saved(name, X):

    require(
        name in bundles,
        "Unknown model"
    )

    bundle = bundles[name]

    preprocessor = bundle["preprocessor"]
    model = bundle["model"]

    expected_order = list(
        preprocessor.feature_names_in_
    )

    require(
        set(expected_order) == set(FEATURES),
        "Unexpected input feature schema"
    )

    require(
        np.array_equal(
            np.asarray(model.classes_),
            np.array([0, 1])
        ),
        "Unexpected model class order"
    )

    # Preserve original fitted feature order.

    X = X[expected_order].copy()

    # Use original saved preprocessing.
    # No fit or fit_transform.

    transformed = preprocessor.transform(X)

    if name == "lr":

        # Binary Logistic Regression.
        # Use the exact saved coefficients and intercept.
        # Avoid the removed multi_class attribute.

        coef = np.asarray(
            model.coef_,
            dtype=np.float64
        )

        intercept = np.asarray(
            model.intercept_,
            dtype=np.float64
        )

        require(
            coef.ndim == 2 and coef.shape[0] == 1,
            "Expected binary Logistic Regression"
        )

        require(
            intercept.shape == (1,),
            "Unexpected intercept shape"
        )

        require(
            transformed.shape[1] == coef.shape[1],
            "LR transformed feature dimension mismatch"
        )

        require(
            np.isfinite(coef).all()
            and np.isfinite(intercept).all(),
            "Nonfinite model coefficients"
        )

        logits = np.asarray(
            transformed @ coef[0] + intercept[0],
            dtype=np.float64
        ).reshape(-1)

        require(
            np.isfinite(logits).all(),
            "Nonfinite LR logits"
        )

        # Numerically stable sigmoid.
        probabilities = expit(logits)

    elif name == "xgb":

        probabilities = np.asarray(
            model.predict_proba(transformed)[:, 1],
            dtype=np.float64
        )

    else:
        raise ValueError(f"Unsupported model: {name}")

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    require(
        probabilities.shape == (len(X),),
        "Prediction shape mismatch"
    )

    require(
        np.isfinite(probabilities).all(),
        "Nonfinite probabilities"
    )

    require(
        (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all(),
        "Probability outside [0, 1]"
    )

    return probabilities


print("PASS: Stage B inference compatibility layer")

print(
    json.dumps(
        INFERENCE_METHODS,
        indent=2
    )
)

# ============================================================
# 10. READ SAVED DEVELOPMENT PREDICTIONS
# ============================================================

predictions = {}

for name in MODELS:

    p = pd.read_parquet(
        pilot[f"development_test_{name}.parquet"]
    )

    required_columns = {
        "loan_id",
        "cohort",
        "label_12m",
        "score",
        "model_name",
        "run_id",
        "stage",
    }

    require(
        required_columns <= set(p.columns),
        "Saved prediction schema mismatch"
    )

    require(
        p["loan_id"].notna().all(),
        "Null loan ID"
    )

    p["loan_id"] = p["loan_id"].astype(str)

    require(len(p) == EVAL_N, "Wrong prediction count")

    require(
        p["loan_id"].is_unique,
        "Duplicate prediction IDs"
    )

    require(
        p["label_12m"].isin([0, 1]).all(),
        "Invalid labels"
    )

    require(
        int(p["label_12m"].sum()) == EVAL_POS,
        "Wrong positive count"
    )

    require(
        p["stage"].eq("B").all(),
        "Wrong model stage"
    )

    require(
        p["run_id"].astype(str).eq(RUN_ID).all(),
        "Wrong prediction run ID"
    )

    expected_model_name = {
        "lr": "logistic_regression",
        "xgb": "xgboost"
    }[name]

    require(
        p["model_name"].eq(expected_model_name).all(),
        "Wrong prediction model identity"
    )

    require(
        set(p["cohort"].astype(str)) == set(QUARTERS),
        "Unexpected evaluation cohorts"
    )

    scores = p["score"].to_numpy(dtype=float)

    require(
        np.isfinite(scores).all()
        and ((scores >= 0) & (scores <= 1)).all(),
        "Invalid saved predictions"
    )

    predictions[name] = p.set_index(
        "loan_id",
        drop=False
    )

    print(
        "PASS SAVED PREDICTIONS:",
        name.upper(),
        len(p),
        "rows"
    )


# Compare the complete evaluation population.

lr_pred = predictions["lr"]
xgb_pred = predictions["xgb"]

require(
    set(lr_pred.index) == set(xgb_pred.index),
    "LR and XGB use different evaluation IDs"
)

aligned_xgb = xgb_pred.reindex(lr_pred.index)

require(
    np.array_equal(
        lr_pred["label_12m"].to_numpy(),
        aligned_xgb["label_12m"].to_numpy()
    ),
    "LR/XGB evaluation label mismatch"
)

require(
    np.array_equal(
        lr_pred["cohort"].astype(str).to_numpy(),
        aligned_xgb["cohort"].astype(str).to_numpy()
    ),
    "LR/XGB evaluation cohort mismatch"
)

del aligned_xgb

print("PASS: Identical LR/XGB evaluation population")


# ============================================================
# 11. FETCH ORIGINAL 2019 EXAMPLES
# ============================================================

con = duckdb.connect()

con.execute("SET memory_limit='2GB'")
con.execute("SET threads=2")


def fetch_examples(ids):

    ids = [str(i) for i in ids]

    require(
        len(ids) == len(set(ids)),
        "Duplicate sampled IDs"
    )

    con.register(
        "demo_ids",
        pd.DataFrame({"loan_id": ids})
    )

    columns = ", ".join(
        f'f."{c}"'
        for c in FEATURES
    )

    query = f"""
        SELECT
            CAST(f.loan_id AS VARCHAR) AS loan_id,
            {columns},
            t.label_12m,
            s.cohort
        FROM read_parquet(?) f

        INNER JOIN demo_ids d
          ON CAST(f.loan_id AS VARCHAR) = d.loan_id

        INNER JOIN read_parquet(?) t
          ON f.loan_id = t.loan_id

        INNER JOIN read_parquet(?) s
          ON f.loan_id = s.loan_id

        INNER JOIN read_parquet(?) m
          ON f.loan_id = m.loan_id

        WHERE m.role = 'development_test'
          AND s.cohort IN (
              '2019Q1',
              '2019Q2',
              '2019Q3',
              '2019Q4'
          )
    """

    try:

        df = con.execute(
            query,
            [
                str(gold["features.parquet"]),
                str(gold["target.parquet"]),
                str(gold["split.parquet"]),
                str(gold["membership.parquet"]),
            ]
        ).fetchdf()

    finally:
        con.unregister("demo_ids")

    require(
        len(df) == len(ids),
        "Missing or duplicated Gold examples"
    )

    require(
        df["loan_id"].is_unique,
        "Duplicate Gold example IDs"
    )

    df = df.set_index("loan_id").loc[ids]

    return df


# ============================================================
# 12. VERIFY 512 EXAMPLES PER MODEL
# ============================================================

results = {}
sample_features = {}

for name in MODELS:

    print("\nVERIFYING:", name.upper())

    sample = predictions[name].sample(
        n=N_SAMPLE,
        random_state=SEED
    )

    features = fetch_examples(
        sample.index.tolist()
    )

    require(
        np.array_equal(
            features["label_12m"].to_numpy(),
            sample["label_12m"].to_numpy()
        ),
        "Sample label mismatch"
    )

    require(
        np.array_equal(
            features["cohort"].astype(str).to_numpy(),
            sample["cohort"].astype(str).to_numpy()
        ),
        "Sample cohort mismatch"
    )

    try:

        scores = predict_saved(name, features)

    except Exception as exc:

        print("INFERENCE FAILED:", name)
        print("ERROR:", type(exc).__name__, str(exc))

        raise

    saved = sample["score"].to_numpy(dtype=float)

    errors = np.abs(scores - saved)

    matched = int((errors <= ATOL).sum())

    results[name] = {
        "sampled": N_SAMPLE,
        "matched": matched,
        "mismatched": N_SAMPLE - matched,
        "max_abs_diff": float(errors.max()),
        "mean_abs_diff": float(errors.mean()),
        "atol": ATOL,
        "rtol": 0,
        "seed": SEED,
        "pass": matched == N_SAMPLE,
    }

    sample_features[name] = features

    print(json.dumps(results[name], indent=2))


# ============================================================
# 13. EXPORT AGGREGATE VERIFICATION RESULTS
# ============================================================

all_pass = (
    set(results) == set(MODELS)
    and all(r["pass"] for r in results.values())
)

report = {
    "stage": "B",
    "run_id": RUN_ID,
    "pilot_dataset": PILOT_SLUG,
    "gold_dataset": GOLD_SLUG,
    "training_years": "2012-2016",
    "evaluation_year": 2019,
    "training_rows": TRAIN_N,
    "evaluation_rows": EVAL_N,
    "evaluation_positive": EVAL_POS,
    "features": len(FEATURES),
    "gold_integrity_pass": True,
    "pilot_integrity_pass": True,
    "models": results,
    "runtime": runtime,
    "original_dependency_versions": original_versions,
    "version_differences": version_differences,
    "model_load_warnings": load_warnings,
    "model_reprediction_verified_stage_b": all_pass,
    "total_matched": sum(
        r["matched"] for r in results.values()
    ),
    "total_tested": N_SAMPLE * len(MODELS),
    "retrained": False,
    "holdout_2024_evaluated": False,
    "inference_methods": INFERENCE_METHODS,
    "compatibility_adapter_used": True,
}

(OUTPUT / "stage_b_verification.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

acceptance = pd.DataFrame([
    {"model": name, **result}
    for name, result in results.items()
])

acceptance.to_csv(
    OUTPUT / "stage_b_acceptance.csv",
    index=False
)

display(acceptance)

print("\n" + "=" * 60)
print("STAGE B VERIFICATION SUMMARY")
print("=" * 60)

print("Gold inputs: 4/4")
print("Pilot inputs: 5/5")
print("Models reloaded:", len(bundles), "/ 2")

print(
    "Predictions matched:",
    report["total_matched"],
    "/",
    report["total_tested"]
)

print("STAGE B VERIFICATION PASS:", all_pass)

print("OUTPUT:", OUTPUT)

require(
    all_pass,
    "Stage B re-prediction failed. "
    "Review stage_b_verification.json."
)


# Original verification connection is no longer needed.
con.close()


# =====================================================
# NB14 — STAGE B PROBABILITY CALIBRATION
# Requires the verified NB11 V3 first code cell.
# Original models frozen. No 2024 evaluation.
# =====================================================

import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)

from scipy.special import logit
from IPython.display import display, FileLink

OUT = Path("/kaggle/working/nb14_calibration")
OUT.mkdir(parents=True, exist_ok=True)

PASS_FILE = OUT / "nb14_acceptance.json"
PASS_FILE.unlink(missing_ok=True)

CAL_QUARTERS = ["2017Q1", "2017Q2", "2017Q3"]
EVAL_QUARTERS = ["2019Q1", "2019Q2", "2019Q3", "2019Q4"]

EPS = 1e-12
SEED = 42
REPORTING_LAG_MONTHS = 3
FIT_MONTH = 2019 * 12 + 1

# =====================================================
# 1. REQUIRE ORIGINAL NB11 VERIFICATION
# =====================================================

def check(condition, message):
    if not condition:
        raise RuntimeError(message)


check(all_pass, "Original NB11 verification failed.")
original_replay = {k: dict(v) for k, v in results.items()}
check(str(RUN_ID) == "20261115_112427",
      "Unexpected Stage B run")

check(len(FEATURES) == 18,
      "Expected 18 original features")

check(set(predictions) == {"lr", "xgb"},
      "Original predictions missing")

# Exact readiness rule from configs/baseline.yaml and train_baseline.py:
# month_index(label_window_end) + reporting lag <= 2019-01.
# The calibration window is exploratory; never use the 2019 labels for fitting.
print("PASS: Original NB11 core")
print("Calibration candidate cohorts:", CAL_QUARTERS)
print("Readiness cutoff: 2019-01, reporting lag: 3 months")

# =====================================================
# 2. AUDIT CALIBRATION POPULATION
# =====================================================

con = duckdb.connect()
con.execute("SET threads=2")
con.execute("SET memory_limit='2GB'")

cal_scores = {"lr": [], "xgb": []}
cal_labels = []
cal_cohorts = []

quarter_sql = ", ".join(
    f"'{q}'" for q in CAL_QUARTERS
)

cols = ", ".join(
    f'f."{c}"' for c in FEATURES
)

try:
    for view, filename in [
        ("f", "features.parquet"),
        ("t", "target.parquet"),
        ("s", "split.parquet"),
        ("m", "membership.parquet")
    ]:
        con.from_parquet(
            str(gold[filename])
        ).create_view(view)

    # Gold label_window_end is YYYYMM, not necessarily close to the
    # origination cohort (modified/converted loans may pay much later).
    # Never impose a cohort-based upper bound on this field.
    # Require a valid calendar month and then apply the original
    # per-loan label-readiness rule. Quarantine unparseable values.
    con.execute(f"""
        CREATE TEMP TABLE candidate_raw AS
        SELECT loan_id, cohort, split,
               CAST(label_window_end AS VARCHAR) AS end_text,
               TRY_CAST(label_window_end AS BIGINT) AS end_ym
        FROM s
        WHERE cohort IN ({quarter_sql})
    """)
    con.execute(f"""
        CREATE TEMP TABLE candidate_audited AS
        SELECT *,
               CASE
                 WHEN end_ym IS NULL
                   OR NOT regexp_full_match(trim(end_text), '[0-9]{{6}}')
                   OR end_ym // 100 NOT BETWEEN 1000 AND 9999
                   OR end_ym % 100 NOT BETWEEN 1 AND 12
                   THEN 'INVALID_DATE'
                 WHEN (end_ym // 100) * 12 + (end_ym % 100)
                       + {REPORTING_LAG_MONTHS} > {FIT_MONTH}
                   THEN 'NOT_READY'
                 ELSE 'READY'
               END AS readiness_status
        FROM candidate_raw
    """)
    raw_n, raw_unique, null_ids = con.execute("""
        SELECT count(*), count(DISTINCT loan_id),
               count(*) FILTER (WHERE loan_id IS NULL)
        FROM candidate_raw
    """).fetchone()

    readiness = con.execute("""
        SELECT cohort, count(*) AS candidate_n,
               count(*) FILTER (WHERE readiness_status='READY') AS ready_n,
               count(*) FILTER (WHERE readiness_status='NOT_READY') AS not_ready_n,
               count(*) FILTER (WHERE readiness_status='INVALID_DATE') AS invalid_date_n,
               min(end_ym) FILTER (WHERE readiness_status!='INVALID_DATE') AS min_end_ym,
               max(end_ym) FILTER (WHERE readiness_status!='INVALID_DATE') AS max_end_ym
        FROM candidate_audited
        GROUP BY cohort ORDER BY cohort
    """).fetchdf()
    end_years = con.execute("""
        SELECT cohort, end_ym // 100 AS label_end_year,
               readiness_status, count(*) AS n
        FROM candidate_audited
        WHERE readiness_status != 'INVALID_DATE'
        GROUP BY 1,2,3 ORDER BY 1,2,3
    """).fetchdf()
    split_counts = con.execute("""
        SELECT cohort, split, readiness_status, count(*) AS n
        FROM candidate_audited
        GROUP BY 1,2,3 ORDER BY 1,2,3
    """).fetchdf()
    print("2017 candidates:", raw_n, "distinct IDs:", raw_unique,
          "null IDs:", null_ids)
    print("Readiness audit by cohort:")
    display(readiness)
    print("Label-end year distribution:")
    display(end_years)
    print("Original split and readiness:")
    display(split_counts)

    # Persist aggregate diagnostics even if a later gate fails.
    readiness.to_csv(OUT / "nb14_label_readiness.csv", index=False)
    end_years.to_csv(OUT / "nb14_label_end_years.csv", index=False)
    split_counts.to_csv(OUT / "nb14_candidate_split_audit.csv", index=False)

    check(raw_n > 0, "No 2017 candidate rows in Gold split")
    check(null_ids == 0, f"Null candidate loan IDs: {null_ids}")
    check(raw_n == raw_unique,
          f"Duplicate candidate loan IDs: {raw_n-raw_unique}")
    invalid_end = int(readiness["invalid_date_n"].sum())
    not_ready_n = int(readiness["not_ready_n"].sum())
    ready_n = int(readiness["ready_n"].sum())
    check(raw_n == invalid_end + not_ready_n + ready_n,
          "Readiness categories do not cover the full population")
    print("Excluded malformed/unknown label dates:", invalid_end)
    print("Excluded valid dates not ready by 2019-01:", not_ready_n)
    print("Eligible by exact readiness:", ready_n)

    con.execute("""
        CREATE TEMP TABLE candidate_ids AS
        SELECT loan_id, cohort, end_ym
        FROM candidate_audited
        WHERE readiness_status='READY'
    """)
    n, distinct_n = con.execute("""
        SELECT count(*), count(DISTINCT loan_id)
        FROM candidate_ids
    """).fetchone()
    check(n > 0, "No calibration rows with labels ready by 2019-01")
    check(n == distinct_n == ready_n, "Ready population count mismatch")
    # Gold single split and independent membership must agree that these
    # are outside the original Pilot roles. Neither is used as a feature.
    unexpected_split = con.execute("""
        SELECT count(*) FROM candidate_audited
        WHERE readiness_status='READY'
          AND (split IS NULL OR CAST(split AS VARCHAR)!='embargoed')
    """).fetchone()[0]
    check(unexpected_split == 0,
          f"Ready candidate rows not marked embargoed: {unexpected_split}")

    roles = con.execute("""
        SELECT
            COALESCE(
                CAST(m.role AS VARCHAR),
                '<no membership>'
            ) AS role,
            count(*) AS n
        FROM candidate_ids c
        LEFT JOIN m ON c.loan_id = m.loan_id
        GROUP BY 1
        ORDER BY 1
    """).fetchdf()

    print("Candidate membership roles:")
    display(roles)

    # The original Pilot membership defines train_tune, validation,
    # train_refit, development_test and holdout. Candidate 2017 rows
    # must not have ANY original membership; fail on unknown roles too.
    overlap = con.execute("""
        SELECT count(DISTINCT c.loan_id)
        FROM candidate_ids c
        JOIN m ON c.loan_id = m.loan_id
    """).fetchone()[0]

    check(
        overlap == 0,
        f"Calibration role overlap: {overlap}"
    )

    # Ensure the 2017 candidate IDs do not occur
    # in the original 2019 prediction files.

    for name in ("lr", "xgb"):
        view = "saved_" + name

        con.from_parquet(
            str(pilot[
                f"development_test_{name}.parquet"
            ])
        ).create_view(view)

        overlap_eval = con.execute(f"""
            SELECT count(DISTINCT c.loan_id)
            FROM candidate_ids c
            JOIN {view} p
              ON CAST(c.loan_id AS VARCHAR)
                 = CAST(p.loan_id AS VARCHAR)
        """).fetchone()[0]

        check(
            overlap_eval == 0,
            f"Calibration/evaluation overlap: {name}"
        )

    population = con.execute("""
        SELECT
            c.cohort,
            count(*) AS n,
            count(DISTINCT c.loan_id) AS unique_n,
            count(*) FILTER (
                WHERE t.label_12m IN (0,1)
            ) AS valid_labels,
            sum(t.label_12m) AS positives
        FROM candidate_ids c
        JOIN t ON c.loan_id = t.loan_id
        JOIN f ON c.loan_id = f.loan_id
        GROUP BY c.cohort
        ORDER BY c.cohort
    """).fetchdf()

    check(
        set(population["cohort"].astype(str)) == set(CAL_QUARTERS),
        "No ready labeled cases in one candidate quarter"
    )

    check(
        int(population["n"].sum()) == n
        and int(population["unique_n"].sum()) == n
        and int(population["valid_labels"].sum()) == n,
        "Calibration feature/label population mismatch"
    )

    positive_n = int(population["positives"].sum())

    check(n == int(readiness["ready_n"].sum()), "Readiness count mismatch")
    # Conservative minimum support for the exploratory fit.
    check(
        positive_n >= 100 and n - positive_n >= 100,
        "Insufficient calibration class support"
    )

    display(population)

    # =================================================
    # 3. PREDICT CALIBRATION DATA IN CHUNKS
    # =================================================

    cursor = con.execute(f"""
        SELECT
            {cols},
            t.label_12m,
            c.cohort
        FROM candidate_ids c
        JOIN f ON c.loan_id = f.loan_id
        JOIN t ON c.loan_id = t.loan_id
        ORDER BY c.loan_id
    """)

    processed = 0

    while True:
        chunk = cursor.fetch_df_chunk(32)

        if chunk.empty:
            break

        X = chunk[FEATURES].copy()

        for name in ("lr", "xgb"):
            score = np.asarray(
                predict_saved(name, X),
                dtype=float
            )

            check(
                len(score) == len(chunk)
                and np.isfinite(score).all()
                and ((score >= 0) & (score <= 1)).all(),
                "Invalid calibration scores"
            )

            cal_scores[name].append(score)

        cal_labels.append(
            chunk["label_12m"].to_numpy(dtype=int)
        )

        cal_cohorts.append(
            chunk["cohort"].astype(str).to_numpy()
        )

        processed += len(chunk)

        print(
            f"Calibration inference: {processed:,}/{n:,}"
        )

finally:
    con.close()

y_cal = np.concatenate(cal_labels)
cohort_cal = np.concatenate(cal_cohorts)

cal_scores = {
    name: np.concatenate(parts)
    for name, parts in cal_scores.items()
}

check(
    len(y_cal) == n
    and int(y_cal.sum()) == positive_n,
    "Calibration inference count mismatch"
)

print("PASS: Calibration population audit")
print("Calibration samples:", len(y_cal))
print("Calibration positives:", int(y_cal.sum()))
print("Calibration event rate:", float(y_cal.mean()))

# =====================================================
# 4. FIT ONLY THE OUTPUT CALIBRATORS
# =====================================================

def to_logit(p):
    return logit(
        np.clip(np.asarray(p, dtype=float), EPS, 1-EPS)
    ).reshape(-1, 1)


calibrators = {}
calibration_parameters = {}

for name in ("lr", "xgb"):

    # Sigmoid calibration on original model log-odds.
    # No class reweighting. No evaluation-label fitting.
    platt = LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=2000,
        random_state=SEED
    )

    platt.fit(
        to_logit(cal_scores[name]),
        y_cal
    )

    slope = float(platt.coef_[0, 0])

    # A negative slope would reverse the ranking.
    check(
        slope > 0,
        f"Nonpositive sigmoid slope: {name}"
    )

    isotonic = IsotonicRegression(
        y_min=0,
        y_max=1,
        increasing=True,
        out_of_bounds="clip"
    )

    isotonic.fit(
        cal_scores[name],
        y_cal
    )

    calibrators[name] = {
        "platt": platt,
        "isotonic": isotonic
    }

    calibration_parameters[name] = {
        "platt_slope": slope,
        "platt_intercept": float(platt.intercept_[0]),
        "isotonic_knots": int(
            len(isotonic.X_thresholds_)
        ),
        "calibration_score_min": float(
            cal_scores[name].min()
        ),
        "calibration_score_max": float(
            cal_scores[name].max()
        )
    }

print("PASS: Calibration fit completed")
display(pd.DataFrame(calibration_parameters).T)

# =====================================================
# 5. METRICS
# =====================================================

def reliability_bins(y, p, n_bins=10):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    edges = np.unique(
        np.quantile(p, np.linspace(0, 1, n_bins+1))
    )

    group = np.searchsorted(
        edges[1:-1], p, side="right"
    )

    records = []

    for i in np.unique(group):
        mask = group == i

        records.append({
            "bin": int(i),
            "n": int(mask.sum()),
            "mean_score": float(p[mask].mean()),
            "observed_rate": float(y[mask].mean()),
            "min_score": float(p[mask].min()),
            "max_score": float(p[mask].max())
        })

    return pd.DataFrame(records)


def capture_at_5(y, p, cohort, ids):
    # Original evaluator: ceil(5% per quarter), score DESC, loan_id ASC.
    # Capacity-pooled capture = sum(TP selected) / sum(positives).

    captured = 0
    selected = 0

    for q in EVAL_QUARTERS:
        mask = cohort == q
        yy, pp, ii = y[mask], p[mask], ids[mask]

        k = math.ceil(0.05 * len(yy))

        order = np.lexsort((ii, -pp))
        captured += int(yy[order[:k]].sum())
        selected += k

    return captured / int(y.sum()), selected


def evaluate(y, p, cohort, ids):

    check(
        np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all(),
        "Invalid evaluation scores"
    )

    reliability = reliability_bins(y, p)

    ece = float((
        reliability["n"] / len(y)
        * abs(
            reliability["mean_score"]
            - reliability["observed_rate"]
        )
    ).sum())

    capture, selected = capture_at_5(
        y, p, cohort, ids
    )

    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "event_rate": float(y.mean()),
        "mean_score": float(p.mean()),
        "ap": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "capture_5_exploratory": float(capture),
        "capture_5_global": float(y[np.lexsort((ids, -p))[:math.ceil(.05*len(y))]].sum()/y.sum()),
        "capture_5_macro_quarter": float(np.mean([y[cohort==q][np.lexsort((ids[cohort==q],-p[cohort==q]))[:math.ceil(.05*int((cohort==q).sum()))]].sum()/y[cohort==q].sum() for q in EVAL_QUARTERS if y[cohort==q].sum()>0])),
        "selected_5": int(selected),
        "brier": float(brier_score_loss(y, np.clip(p, EPS, 1-EPS))),
        "log_loss": float(log_loss(
            y, np.clip(p, EPS, 1-EPS),
            labels=[0, 1]
        )),
        "ece": ece
    }, reliability


# =====================================================
# 6. EVALUATE FROZEN 2019 PREDICTIONS
# =====================================================

results = []
reliability_results = []

for name in ("lr", "xgb"):

    saved = predictions[name]

    y = saved["label_12m"].to_numpy(dtype=int)
    p = saved["score"].to_numpy(dtype=float)

    cohort = saved["cohort"].astype(str).to_numpy()
    ids = saved["loan_id"].astype(str).to_numpy()

    check(
        len(y) == 933708
        and int(y.sum()) == 24100
        and len(set(ids)) == len(ids)
        and set(cohort) == set(EVAL_QUARTERS),
        "Incorrect Stage B evaluation population"
    )

    methods = {
        "original": p,
        "platt": calibrators[name]["platt"]
            .predict_proba(to_logit(p))[:, 1],
        "isotonic": calibrators[name]["isotonic"]
            .predict(p)
    }

    for method, score in methods.items():

        score = np.asarray(score, dtype=float)

        metrics, reliability = evaluate(
            y, score, cohort, ids
        )

        metrics["model"] = name
        metrics["method"] = method

        metrics["below_calibration_score_range"] = int(
            (p < cal_scores[name].min()).sum()
        )

        metrics["above_calibration_score_range"] = int(
            (p > cal_scores[name].max()).sum()
        )

        results.append(metrics)

        reliability["model"] = name
        reliability["method"] = method
        reliability_results.append(reliability)

metrics = pd.DataFrame(results)
reliability = pd.concat(
    reliability_results, ignore_index=True
)

# =====================================================
# 7. COMPARE WITH ORIGINAL BASELINE
# =====================================================

for metric in [
    "ap", "roc_auc", "capture_5_exploratory",
    "brier", "log_loss", "ece"
]:

    original = metrics.loc[
        metrics.method == "original"
    ].set_index("model")[metric]

    metrics[f"delta_{metric}"] = (
        metrics[metric] - metrics.model.map(original)
    )

# Numerical invariant for a strictly increasing
# sigmoid transformation, apart from floating-point ties.

for name in ("lr", "xgb"):

    table = metrics[
        metrics.model == name
    ].set_index("method")

    print(name.upper(), "Platt ranking difference:")

    print(
        table.loc["platt",
                  ["delta_ap", "delta_roc_auc"]]
    )

display(metrics.round(8))

metrics.to_csv(
    OUT / "nb14_metrics.csv", index=False
)

reliability.to_csv(
    OUT / "nb14_reliability.csv", index=False
)

population.to_csv(
    OUT / "nb14_calibration_population.csv",
    index=False
)
readiness.to_csv(OUT / "nb14_label_readiness.csv", index=False)

# =====================================================
# 8. VISUAL EVIDENCE
# =====================================================

# Figure 1: reliability curves, one per model.

for name in ("lr", "xgb"):

    fig, ax = plt.subplots(figsize=(7, 6))

    subset = reliability[
        reliability.model == name
    ]

    limit = max(
        subset.mean_score.max(),
        subset.observed_rate.max()
    ) * 1.1

    limit = min(1.0, max(0.01, limit))

    ax.plot(
        [0, limit], [0, limit],
        linestyle="--", label="Ideal"
    )

    for method in ["original", "platt", "isotonic"]:

        rows = subset[subset.method == method]

        ax.plot(
            rows.mean_score,
            rows.observed_rate,
            marker="o",
            label=method
        )

    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed event rate",
        title=f"Reliability diagram — {name.upper()}",
        xlim=(0, limit),
        ylim=(0, limit)
    )

    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT / f"reliability_{name}.png",
        dpi=180, bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

# Figures 2–6: metric comparisons.

for metric in [
    "brier", "log_loss", "ece",
    "ap", "roc_auc", "capture_5_exploratory"
]:

    fig, ax = plt.subplots(figsize=(8, 5))

    metrics.pivot(
        index="method",
        columns="model",
        values=metric
    ).reindex([
        "original", "platt", "isotonic"
    ]).plot.bar(ax=ax)

    ax.set_title(f"2019 comparison — {metric}")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / f"comparison_{metric}.png",
        dpi=180, bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

# Figure 7: predicted mean vs observed event rate.

fig, ax = plt.subplots(figsize=(9, 5))

metrics.pivot(
    index="method",
    columns="model",
    values="mean_score"
).reindex([
    "original", "platt", "isotonic"
]).mul(100).plot.bar(ax=ax)

ax.axhline(
    100 * 24100 / 933708,
    linestyle="--",
    label="2019 observed rate"
)

ax.set_ylabel("Probability (%)")
ax.set_title("Mean prediction versus observed rate")
ax.tick_params(axis="x", rotation=0)
ax.legend()
fig.tight_layout()

fig.savefig(
    OUT / "mean_probability_comparison.png",
    dpi=180, bbox_inches="tight"
)

plt.show()
plt.close(fig)

# =====================================================
# 9. ACCEPTANCE AND RESEARCH REPORT
# =====================================================

report = {
    "run_id": str(RUN_ID),
    "original_nb11_verification_pass": True,
    "calibration_quarters": CAL_QUARTERS,
    "label_readiness_cutoff": "2019-01",
    "reporting_lag_months": REPORTING_LAG_MONTHS,
    "calibration_candidate_readiness": json.loads(readiness.to_json(orient="records")),
    "candidate_rows": int(raw_n),
    "not_ready_excluded": not_ready_n,
    "invalid_label_date_excluded": invalid_end,
    "null_candidate_ids": int(null_ids),
    "duplicate_candidate_ids": int(raw_n - raw_unique),
    "candidate_split_audit": json.loads(split_counts.to_json(orient="records")),
    "label_end_year_distribution": json.loads(end_years.to_json(orient="records")),
    "original_membership_overlap": int(overlap),
    "original_replay": original_replay,
    "calibration_samples": int(len(y_cal)),
    "calibration_positives": int(y_cal.sum()),
    "calibration_event_rate": float(y_cal.mean()),
    "calibration_roles": json.loads(
        roles.to_json(orient="records")
    ),
    "calibration_parameters": calibration_parameters,
    "calibrator_fit_only": True,
    "m2_2017_evaluation_overlap_possible": True,
    "scope_note": "2017 is used separately in M2; this is Pilot Stage B retrospective only, not a re-evaluation of M2.",
    "evaluation_year": 2019,
    "evaluation_samples": 933708,
    "evaluation_positives": 24100,
    "original_models_retrained": False,
    "holdout_2024_evaluated": False,
    "original_model_files_modified": False,
    "evaluation_labels_used_for_calibrator_fit": False,
    "research_status": "retrospective_exploratory",
    "protocol_approval_pending": True,
    "calibration_label_maturity_rule":
        "Valid YYYYMM then month_index(label_window_end) + 3 <= month_index(2019-01); original Pilot configuration",
    "invalid_date_policy": "Excluded and counted; never infer label availability from cohort.",
    "capture_definition": "capacity-pooled quarterly ceil(5%), score DESC, loan_id ASC; global and macro reported separately",
    "gold_hashes": GOLD_HASHES,
    "pilot_hashes": PILOT_HASHES,
    "metrics": json.loads(
        metrics.to_json(orient="records")
    ),
    "technical_pass": True
}

PASS_FILE.write_text(
    json.dumps(report, indent=2, allow_nan=False),
    encoding="utf-8"
)

print("=" * 60)
print("NB14 CALIBRATION TECHNICAL PASS")
print("Original models unchanged.")
print("2024 remains untouched.")
print("Scientific improvement must be assessed separately.")
print("Calibration protocol still requires approval.")
print("=" * 60)

# Only aggregate files are included; no loan IDs, predictions per row or pickle.
import shutil
archive = shutil.make_archive("/kaggle/working/nb14_results", "zip", root_dir=OUT)
display(FileLink(archive))
for path in sorted(OUT.iterdir()):
    display(FileLink(str(path)))

