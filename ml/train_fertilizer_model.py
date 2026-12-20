"""Train and compare fertilizer recommendation models for AgriAstra (Phase 4).

Dataset:
    Fertilizer Prediction Dataset
    - Original Kaggle page: https://www.kaggle.com/datasets/gdabhishek/fertilizer-prediction
      (listed license: Unknown)
    - Verified identical Hugging Face mirror used for download:
      https://huggingface.co/datasets/kaifahmad/Fertilizer-Prediction
      (dataset card license: Apache 2.0)
    Stored locally at: ml/data/Fertilizer_Prediction.csv

Preprocessing (inside sklearn Pipeline to prevent data leakage):
    - Numeric features: temperature, humidity, moisture, nitrogen, phosphorus, potassium
    - Categorical features: soil_type, crop_type (OneHotEncoder(handle_unknown="ignore"))
    - LabelEncoder fitted strictly on training target labels

Models compared:
    1. Random Forest Classifier
    2. XGBoost Classifier
    3. Logistic Regression (with StandardScaler on numeric features)

Artifacts saved in ml/models/ (kept separate from Crop Recommendation artifacts):
    - fertilizer_model.joblib
    - fertilizer_label_encoder.joblib
    - fertilizer_model_metadata.json
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Fertilizer_Prediction.csv"
MODELS_DIR = BASE_DIR / "models"

NUMERIC_FEATURES = [
    "temperature",
    "humidity",
    "moisture",
    "nitrogen",
    "phosphorus",
    "potassium",
]
CATEGORICAL_FEATURES = [
    "soil_type",
    "crop_type",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "fertilizer_name"

RAW_COLUMN_MAP = {
    "temparature": "temperature",
    "temperature": "temperature",
    "humidity": "humidity",
    "moisture": "moisture",
    "soil type": "soil_type",
    "crop type": "crop_type",
    "nitrogen": "nitrogen",
    "phosphorous": "phosphorus",
    "phosphorus": "phosphorus",
    "potassium": "potassium",
    "fertilizer name": "fertilizer_name",
}

RANDOM_STATE = 42
TEST_SIZE = 0.2


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file for dataset traceability."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_clean_dataset(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load CSV, normalize raw header quirks, validate schema, and compute stats."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    normalized_cols = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in RAW_COLUMN_MAP:
            normalized_cols[col] = RAW_COLUMN_MAP[key]
    df = df.rename(columns=normalized_cols)

    expected = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = expected - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()

    # Clean whitespace in categorical and target strings while preserving canonical names
    for col in CATEGORICAL_FEATURES + [TARGET_COLUMN]:
        df[col] = df[col].astype(str).str.strip()

    initial_rows = len(df)
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    duplicate_rows = int(df.duplicated().sum())
    feature_duplicate_rows = int(df.duplicated(subset=FEATURE_COLUMNS).sum())

    df = df.dropna().drop_duplicates().reset_index(drop=True)

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="raise")

    soil_types = sorted(df["soil_type"].unique().tolist())
    crop_types = sorted(df["crop_type"].unique().tolist())

    # Per-fertilizer numeric profiles computed purely from the real CSV
    fertilizer_profiles: dict[str, dict[str, dict[str, float]]] = {}
    for fert_name, group in df.groupby(TARGET_COLUMN):
        fert_entry: dict[str, dict[str, float]] = {}
        for col in NUMERIC_FEATURES:
            fert_entry[col] = {
                "min": round(float(group[col].min()), 2),
                "max": round(float(group[col].max()), 2),
                "mean": round(float(group[col].mean()), 2),
            }
        fertilizer_profiles[str(fert_name)] = fert_entry

    stats = {
        "source_name": "Fertilizer Prediction Dataset (G D Abhishek, Kaggle / mirrored on Hugging Face)",
        "source_url": "https://www.kaggle.com/datasets/gdabhishek/fertilizer-prediction",
        "mirror_url": "https://huggingface.co/datasets/kaifahmad/Fertilizer-Prediction/resolve/main/Fertilizer%20Prediction.csv",
        "license": "Apache 2.0 on Hugging Face mirror (kaifahmad/Fertilizer-Prediction); listed as Unknown on original Kaggle card",
        "filename": path.name,
        "sha256": sha256_file(path),
        "initial_rows": initial_rows,
        "final_rows": int(len(df)),
        "missing_values_before_cleaning": missing_counts,
        "duplicate_rows_removed": duplicate_rows,
        "feature_only_duplicate_rows": feature_duplicate_rows,
        "num_classes": int(df[TARGET_COLUMN].nunique()),
        "class_counts": {k: int(v) for k, v in sorted(df[TARGET_COLUMN].value_counts().items())},
        "soil_types": soil_types,
        "crop_types": crop_types,
        "feature_ranges": {
            col: {
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2),
                "mean": round(float(df[col].mean()), 2),
            }
            for col in NUMERIC_FEATURES
        },
        "fertilizer_profiles": fertilizer_profiles,
        "header_normalizations": {
            "Temparature": "temperature",
            "Humidity ": "humidity",
            "Phosphorous": "phosphorus",
            "Soil Type": "soil_type",
            "Crop Type": "crop_type",
            "Fertilizer Name": "fertilizer_name",
        },
        "limitations": [
            "Small dataset (99 rows across 7 fertilizer classes) with mild class imbalance (7 to 22 samples per class).",
            "The 20% held-out test set has only 20 rows, so 5-fold Stratified CV on the training set is used as the primary selection metric.",
            "In this benchmark dataset, high N/P/K input values correlate with nutrient-matched fertilizers (e.g., high N -> Urea, high P -> DAP) rather than deficiency deficits; always validate dosages with a local soil test.",
            "Larger 8,000-row and 100,000-row Kaggle variants were audited and rejected because their 5-fold CV accuracy (~14-15%) matched random guessing (1/7 = 14.3%).",
        ],
    }
    return df, stats


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Build leak-free Pipelines with preprocessing fitted strictly per fold/split."""
    tree_preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    linear_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    return {
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", tree_preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            steps=[
                ("preprocessor", tree_preprocessor),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.1,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        eval_metric="mlogloss",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", linear_preprocessor),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate_pipeline(
    name: str,
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: list[str],
    cv: StratifiedKFold,
) -> dict:
    """Run stratified CV on training set, fit full train set, and score test set."""
    cv_scores = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring=("accuracy", "f1_macro"),
        n_jobs=1,
    )

    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names)))).tolist()
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    return {
        "name": name,
        "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
        "cv_accuracy_std": round(float(np.std(cv_scores["test_accuracy"])), 4),
        "cv_f1_macro_mean": round(float(np.mean(cv_scores["test_f1_macro"])), 4),
        "cv_f1_macro_std": round(float(np.std(cv_scores["test_f1_macro"])), 4),
        "test_accuracy": round(acc, 4),
        "test_precision_macro": round(prec_macro, 4),
        "test_recall_macro": round(rec_macro, 4),
        "test_f1_macro": round(f1_macro, 4),
        "confusion_matrix": cm,
        "classification_report": report,
        "estimator": pipeline,
    }


def main() -> None:
    print("Loading and validating fertilizer dataset...")
    df, dataset_stats = load_and_clean_dataset(DATA_PATH)
    print(f"Dataset loaded: {dataset_stats['final_rows']} rows, {dataset_stats['num_classes']} classes")
    print(f"SHA-256: {dataset_stats['sha256']}")

    x = df[FEATURE_COLUMNS]
    y_raw = df[TARGET_COLUMN]

    # Stratified split first to prevent any leakage
    x_train, x_test, y_train_raw, y_test_raw = train_test_split(
        x,
        y_raw,
        test_size=TEST_SIZE,
        stratify=y_raw,
        random_state=RANDOM_STATE,
    )

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)
    class_names = [str(c) for c in label_encoder.classes_]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("\nTraining and evaluating candidate pipelines...")
    results = []
    for name, pipeline in build_candidate_pipelines().items():
        print(f"\n--- {name} ---")
        result = evaluate_pipeline(
            name=name,
            pipeline=pipeline,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            class_names=class_names,
            cv=cv,
        )
        print(
            f"5-Fold CV Accuracy: {result['cv_accuracy_mean']:.4f} (+/- {result['cv_accuracy_std']:.4f}) | "
            f"CV Macro F1: {result['cv_f1_macro_mean']:.4f} (+/- {result['cv_f1_macro_std']:.4f})"
        )
        print(
            f"Test Accuracy: {result['test_accuracy']:.4f} | "
            f"Precision: {result['test_precision_macro']:.4f} | "
            f"Recall: {result['test_recall_macro']:.4f} | "
            f"Macro F1: {result['test_f1_macro']:.4f}"
        )
        results.append(result)

    # Primary selection on 5-fold CV Macro F1 (far less variance than a 20-row test split)
    winner = max(
        results,
        key=lambda r: (
            r["cv_f1_macro_mean"],
            r["test_f1_macro"],
            r["cv_accuracy_mean"],
            r["test_accuracy"],
        ),
    )

    print(f"\nSelected model: {winner['name']}")
    print("\nClassification Report (Selected Model on Held-Out Test Set):")
    print(winner["classification_report"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "fertilizer_model.joblib"
    encoder_path = MODELS_DIR / "fertilizer_label_encoder.joblib"
    metadata_path = MODELS_DIR / "fertilizer_model_metadata.json"

    joblib.dump(winner["estimator"], model_path)
    joblib.dump(label_encoder, encoder_path)

    serializable_results = {
        r["name"]: {
            k: v
            for k, v in r.items()
            if k not in {"estimator", "classification_report", "name"}
        }
        for r in results
    }

    metadata = {
        "selected_model": winner["name"],
        "selection_criterion": (
            "Highest 5-fold Stratified CV Macro F1-score on training set "
            "(tie-break: test Macro F1, CV Accuracy, test Accuracy)"
        ),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "classes": class_names,
        "split": {
            "method": "Stratified train/test split",
            "test_size": TEST_SIZE,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "random_state": RANDOM_STATE,
            "cv_folds": 5,
        },
        "dataset": dataset_stats,
        "model_comparison": serializable_results,
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved artifacts to {MODELS_DIR}:")
    print(f" - {model_path.name} ({model_path.stat().st_size // 1024} KB)")
    print(f" - {encoder_path.name} ({encoder_path.stat().st_size} bytes)")
    print(f" - {metadata_path.name} ({metadata_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
