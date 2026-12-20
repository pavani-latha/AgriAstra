"""Train and compare crop recommendation models for AgriAstra.

Dataset:
    Crop Recommendation Dataset (Atharva Ingle, Kaggle, Apache 2.0 License)
    Stored locally at: ml/data/Crop_recommendation.csv

Models compared:
    1. Random Forest Classifier
    2. XGBoost Classifier

Evaluation metrics:
    - 5-fold Stratified Cross-Validation (Macro F1 & Accuracy) on training set
    - Held-out Test Set: Accuracy, Macro Precision, Macro Recall, Macro F1-score,
      and Confusion Matrix

Artifacts saved in ml/models/:
    - crop_model.joblib
    - crop_label_encoder.joblib
    - crop_model_metadata.json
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Crop_recommendation.csv"
MODELS_DIR = BASE_DIR / "models"

FEATURE_COLUMNS = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]
TARGET_COLUMN = "label"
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
    """Load CSV dataset, validate required columns, and run basic cleaning."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    expected_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_columns = expected_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    # Keep only expected columns in canonical order
    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.lower()

    initial_rows = len(df)
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    duplicate_rows = int(df.duplicated().sum())

    # Drop any rows with missing values or exact duplicates (safe no-op if clean)
    df = df.dropna().drop_duplicates().reset_index(drop=True)

    # Ensure numeric types for feature columns
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")

    stats = {
        "source_name": "Crop Recommendation Dataset (Atharva Ingle, Kaggle)",
        "source_url": "https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset",
        "mirror_url": "https://raw.githubusercontent.com/PAIshanMadusha/crop-recommendation-model/main/dataset/Crop_recommendation.csv",
        "license": "Apache 2.0",
        "filename": path.name,
        "sha256": sha256_file(path),
        "initial_rows": initial_rows,
        "final_rows": int(len(df)),
        "missing_values_before_cleaning": missing_counts,
        "duplicate_rows_removed": duplicate_rows,
        "num_classes": int(df[TARGET_COLUMN].nunique()),
        "class_counts": {k: int(v) for k, v in sorted(df[TARGET_COLUMN].value_counts().items())},
        "feature_ranges": {
            col: {
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2),
                "mean": round(float(df[col].mean()), 2),
            }
            for col in FEATURE_COLUMNS
        },
    }
    return df, stats


def build_models() -> dict[str, object]:
    """Instantiate candidate tree-based classifiers (no scaling required)."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }


def evaluate_model(
    name: str,
    model: object,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: list[str],
    cv: StratifiedKFold,
) -> dict:
    """Run stratified CV on training set, fit full train set, and score test set."""
    cv_scores = cross_validate(
        model,
        x_train,
        y_train,
        cv=cv,
        scoring=("accuracy", "f1_macro"),
        n_jobs=1,
    )

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(
        y_test,
        y_pred,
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
        "estimator": model,
    }


def main() -> None:
    print("Loading and validating dataset...")
    df, dataset_stats = load_and_clean_dataset(DATA_PATH)
    print(f"Dataset loaded: {dataset_stats['final_rows']} rows, {dataset_stats['num_classes']} classes")
    print(f"SHA-256: {dataset_stats['sha256']}")

    x = df[FEATURE_COLUMNS]
    y_raw = df[TARGET_COLUMN]

    # Stratified split first to prevent any data leakage
    x_train, x_test, y_train_raw, y_test_raw = train_test_split(
        x,
        y_raw,
        test_size=TEST_SIZE,
        stratify=y_raw,
        random_state=RANDOM_STATE,
    )

    # Fit LabelEncoder strictly on training labels
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)
    class_names = [str(c) for c in label_encoder.classes_]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("\nTraining and evaluating candidate models...")
    results = []
    for name, model in build_models().items():
        print(f"\n--- {name} ---")
        result = evaluate_model(
            name=name,
            model=model,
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

    # Select winning model objectively from measured results:
    # 1. Highest test Macro F1-score
    # 2. Tie-break: highest 5-fold CV Macro F1 mean
    # 3. Tie-break: highest test Accuracy
    winner = max(
        results,
        key=lambda r: (r["test_f1_macro"], r["cv_f1_macro_mean"], r["test_accuracy"]),
    )

    print(f"\nSelected model: {winner['name']}")
    print("\nClassification Report (Selected Model on Held-Out Test Set):")
    print(winner["classification_report"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "crop_model.joblib"
    encoder_path = MODELS_DIR / "crop_label_encoder.joblib"
    metadata_path = MODELS_DIR / "crop_model_metadata.json"

    joblib.dump(winner["estimator"], model_path)
    joblib.dump(label_encoder, encoder_path)

    # Strip non-JSON estimator objects before saving metadata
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
        "selection_criterion": "Highest held-out test Macro F1-score (tie-break: 5-fold CV Macro F1 mean, then test Accuracy)",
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
