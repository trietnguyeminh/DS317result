"""Stage B inference, adapted from executed NB11 V3. No training."""
import hashlib
import json
import pickle
import platform
import warnings
import importlib.metadata as metadata
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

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


LABELS = {
    "original_upb": "Số tiền vay (USD)",
    "original_loan_term": "Thời hạn vay (tháng)",
    "original_interest_rate": "Lãi suất (%/năm)",
    "ltv": "Tỷ lệ vay / giá trị tài sản (%)",
    "cltv": "Tổng tỷ lệ vay / giá trị tài sản (%)",
    "dti": "Tỷ lệ nợ / thu nhập (%)",
    "mi_percentage": "Tỷ lệ bảo hiểm khoản vay (%)",
    "number_of_units": "Số căn",
    "credit_score": "Điểm tín dụng FICO",
    "first_time_homebuyer_flag": "Mua nhà lần đầu",
    "channel": "Kênh cấp khoản vay",
    "property_type": "Loại bất động sản",
    "property_state": "Bang tại Mỹ",
    "occupancy_status": "Mục đích sử dụng tài sản",
    "prepayment_penalty_flag": "Phạt trả trước",
    "super_conforming_flag": "Cờ Super Conforming",
    "harp_indicator": "Cờ chương trình HARP",
    "number_of_borrowers": "Nhóm số người vay",
}

# Conservative demo input domain for 2019.
# None as an upper bound means no fixed upper bound.
BOUNDS = {
    "original_upb": (1, None),
    "original_loan_term": (60, 480),
    "original_interest_rate": (0.000001, None),
    "ltv": (1, 998),
    "cltv": (1, 998),
    "dti": (0, 65),
    "mi_percentage": (0, 55),
    "number_of_units": (1, 4),
    "credit_score": (300, 850),
}

INTEGER_FIELDS = {
    "original_loan_term",
    "number_of_units",
    "credit_score",
}




def verified_files(root, expected):
    root = Path(root)
    require(root.is_dir(), f"Missing directory: {root}")
    found = {}
    for name, digest in expected.items():
        matches = [p for p in sorted(root.rglob(name)) if p.is_file() and sha256(p) == digest]
        require(bool(matches), f"Missing or wrong SHA-256: {name} in {root}")
        found[name] = matches[0]
    return found


def load_portable_xgb(directory):
    """Load only an export personally generated from the verified NB11 on Linux.

    The manifest checks transfer integrity, not authenticity of an untrusted export.
    Original input hashes and independent replay remain mandatory.
    """
    from xgboost import XGBClassifier

    directory = Path(directory)
    path = directory / "portable_manifest.json"
    require(path.is_file(), f"Missing portable manifest: {path}")
    m = json.loads(path.read_text(encoding="utf-8"))
    require(
        m.get("format") == "ds317-stage-b-xgb-ubj-v1"
        and m.get("run_id") == RUN_ID
        and m.get("source_sha256") == PILOT_HASHES["stage_b_xgb.pkl"]
        and m.get("source_manifest_sha256") == PILOT_HASHES["run_manifest.json"]
        and m.get("export_replay", {}).get("matched") == N_SAMPLE
        and m.get("export_replay", {}).get("sampled") == N_SAMPLE
        and m.get("export_replay", {}).get("atol") == ATOL
        and m.get("export_replay", {}).get("seed") == SEED
        and m.get("export_replay", {}).get("max_abs_diff", float("inf")) <= ATOL,
        "Portable XGB manifest does not match the original verified run"
    )
    expected_names = {"stage_b_xgb.ubj", "stage_b_xgb_preprocessor.pkl"}
    hashes = m.get("files", {})
    require(set(hashes) == expected_names, "Wrong portable files")
    for filename in expected_names:
        candidate = directory / filename
        require(candidate.is_file() and sha256(candidate) == hashes[filename],
                f"Portable checksum mismatch: {filename}")
    model = XGBClassifier()
    model.load_model(str(directory / "stage_b_xgb.ubj"))
    # As with the original pickle, only load an export made by the user/team.
    # A self-generated checksum is not a signature.
    with (directory / "stage_b_xgb_preprocessor.pkl").open("rb") as f:
        preprocessor = pickle.load(f)
    return {"model": model, "preprocessor": preprocessor}


def load_system(gold_dir, pilot_dir, portable_dir=None):
    """Reverify trusted artifacts and replay 512 predictions per model before serving."""
    gold = verified_files(gold_dir, GOLD_HASHES)
    pilot = verified_files(pilot_dir, PILOT_HASHES)
    portable_dir = Path(portable_dir) if portable_dir is not None else Path(pilot_dir) / "portable_xgb"
    portable_used = False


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

                if name == "xgb" and portable_dir.exists():
                    bundle = load_portable_xgb(portable_dir)
                    portable_used = True
                    print("XGB LOAD FORMAT: UBJSON (portable)")
                else:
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
                "For XGB input stream corrupted, export portable_xgb on Kaggle "
                "using notebooks/12_Export_Portable_XGB.ipynb, then extract "
                "into output/baseline/run/portable_xgb. Check README. "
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
    # The connection is local to startup; close even on failure.
    con = duckdb.connect()

    con.execute("SET memory_limit='2GB'")
    con.execute("SET threads=2")
    try:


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
            "xgb_load_format": "ubjson" if portable_used else "original_pickle",
        }

        require(all_pass, "Stage B replay failed")
        # Use low/median/high LR examples and one observed positive.
        lr = predictions["lr"]
        ranked = lr.loc[sample_features["lr"].index].sort_values("score")
        positive = lr[lr.label_12m == 1].sample(n=1, random_state=SEED)
        chosen = {
            "Điểm thấp trong mẫu": ranked.index[0],
            "Điểm giữa trong mẫu": ranked.index[len(ranked)//2],
            "Điểm cao trong mẫu": ranked.index[-1],
            "Có sự kiện thực tế": positive.index[0],
        }
        examples = []
        for title, lid in chosen.items():
            row = fetch_examples([lid])
            actual, saved = {}, {}
            for name in MODELS:
                record = predictions[name].loc[lid]
                require(int(row.label_12m.iloc[0]) == int(record.label_12m)
                        and str(row.cohort.iloc[0]) == str(record.cohort), "Example metadata mismatch")
                actual[name] = float(predict_saved(name, row)[0])
                saved[name] = float(record.score)
                require(abs(actual[name] - saved[name]) <= ATOL, "Example replay mismatch")
            examples.append({"title": title, "features": row[FEATURES].reset_index(drop=True),
                             "label": int(row.label_12m.iloc[0]), "scores": actual, "saved": saved})
    finally:
        con.close()

    vocab = {}
    for name in MODELS:
        pre = bundles[name]["preprocessor"]
        encoder = pre.named_transformers_["cat"].named_steps["ohe"]
        order = next(cols for key, _, cols in pre.transformers_ if key == "cat")
        require(set(order) == set(CATEGORICAL) and len(order) == len(encoder.categories_), "Category schema mismatch")
        vocab[name] = {col: {str(v) for v in vals if not pd.isna(v)}
                       for col, vals in zip(order, encoder.categories_)}
    allowed_categories = {col: sorted(vocab["lr"][col] & vocab["xgb"][col]) for col in CATEGORICAL}

    def validate_input(values):
        require(
            set(values) == set(FEATURES),
            "Input must contain exactly 18 features",
        )

        clean = {}

        for name in NUMERIC:
            raw = values[name]

            if raw is None or pd.isna(raw) or str(raw).strip() == "":
                clean[name] = np.nan
                continue

            try:
                value = float(raw)
            except (ValueError, TypeError):
                raise ValueError(f"{LABELS[name]} phải là số.")

            lo, hi = BOUNDS[name]

            if not np.isfinite(value):
                raise ValueError(f"{LABELS[name]} không hợp lệ.")

            if value < lo or (hi is not None and value > hi):
                raise ValueError(
                    f"{LABELS[name]} nằm ngoài miền dữ liệu demo."
                )

            if name in INTEGER_FIELDS and not value.is_integer():
                raise ValueError(f"{LABELS[name]} phải là số nguyên.")

            clean[name] = value

        if (
            np.isfinite(clean["ltv"])
            and np.isfinite(clean["cltv"])
            and clean["cltv"] < clean["ltv"]
        ):
            raise ValueError("CLTV không được nhỏ hơn LTV.")

        for name in CATEGORICAL:
            raw = values[name]

            if raw is None or pd.isna(raw) or str(raw).strip() == "":
                clean[name] = np.nan
                continue

            value = str(raw).strip()

            if value not in allowed_categories[name]:
                raise ValueError(
                    f"{LABELS[name]} không thuộc tập mã đã học."
                )

            clean[name] = value

        if all(pd.isna(v) for v in clean.values()):
            raise ValueError("Không được để trống toàn bộ hồ sơ.")

        return pd.DataFrame([clean], columns=FEATURES)



    def predict_custom(values):
        X = validate_input(values)
        return {name: float(predict_saved(name, X)[0]) for name in MODELS}, int(X.isna().sum().sum())

    blank = dict.fromkeys(FEATURES)
    def rejects(values):
        try:
            validate_input(values)
        except (ValueError, RuntimeError):
            return True
        return False
    tests = {
        "missing_feature": rejects({}),
        "all_missing": rejects(blank),
        "invalid_credit_score": rejects({**blank, "credit_score": 9999}),
        "invalid_dti": rejects({**blank, "dti": 999}),
        "negative_loan": rejects({**blank, "original_upb": -100}),
        "invalid_category": rejects({**blank, "property_state": "INVALID"}),
        "invalid_ltv_relationship": rejects({**blank, "ltv": 90, "cltv": 70}),
    }
    require(all(tests.values()), "Input validation failed")
    report["input_validation_tests"] = tests
    report["example_replays"] = len(examples) * len(MODELS)
    report["application_startup_pass"] = True
    # Diagnostics remain separate from the already accepted inference core.
    from diagnostics import explain_profile, sweep, FICO_GRID, DTI_GRID, LTV_GRID
    def diagnose(values=None, frame=None):
        X = validate_input(values) if frame is None else frame[FEATURES].copy()
        return explain_profile(bundles, predict_saved, X, NUMERIC, CATEGORICAL)
    def sensitivity(feature, values=None, frame=None):
        X = validate_input(values) if frame is None else frame[FEATURES].copy()
        grid = {"credit_score":FICO_GRID,"dti":DTI_GRID,"ltv":LTV_GRID}[feature]
        return sweep(X,predict_saved,feature,grid)
    # Descriptive metrics use the pinned 2019 predictions already validated above.
    from product_controls import ThresholdIndex
    threshold_indexes={name:ThresholdIndex(predictions[name]["label_12m"].to_numpy(),
                                          predictions[name]["score"].to_numpy(dtype=float))
                       for name in MODELS}
    def threshold_metrics(threshold):
        return {name:index.evaluate(threshold) for name,index in threshold_indexes.items()}
    return {"predict": predict_custom, "allowed": allowed_categories, "examples": examples,
            "report": report,"diagnose":diagnose,"sensitivity":sensitivity,
            "validate":validate_input,"threshold_metrics":threshold_metrics}
