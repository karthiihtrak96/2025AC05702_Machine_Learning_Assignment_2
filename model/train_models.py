"""Train and export the five classifiers required for Assignment 2.

Run from the repository root:
    python model/train_models.py
"""
from __future__ import annotations

import json
import platform
import re
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (  # noqa: E402
    calculate_metrics,
    classification_report_table,
    positive_class_probability,
)
from src.project_config import (  # noqa: E402
    CLASS_LABELS,
    DATA_DIR,
    MANIFEST_PATH,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_DISPLAY_ORDER,
    MODEL_FILES,
    POSITIVE_LABEL,
    REPORTS_DIR,
    SEED,
    STUDENT_ID,
    TARGET_COLUMN,
    TEST_DATA_PATH,
)


def slugify_feature(name: str) -> str:
    """Convert scikit-learn feature labels into stable snake_case CSV headers."""
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower())
    return normalized.strip("_")


def load_public_dataset() -> tuple[pd.DataFrame, list[str]]:
    """Load the UCI Breast Cancer Wisconsin (Diagnostic) copy shipped by scikit-learn."""
    bundle = load_breast_cancer(as_frame=True)
    features = bundle.data.copy()
    features.columns = [slugify_feature(column) for column in features.columns]

    # scikit-learn encodes malignant=0 and benign=1. The project remaps malignant
    # to 1 so precision/recall/F1 describe the clinically important positive class.
    target = (bundle.target == 0).astype(int).rename(TARGET_COLUMN)
    complete = pd.concat([features, target], axis=1)
    return complete, list(features.columns)


def build_models() -> dict[str, object]:
    """Return original, reproducible model pipelines.

    Scaling is included only where distance or coefficient optimization depends on
    feature magnitude. Tree-based classifiers receive the original measurements.
    """
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=0.75,
                        class_weight="balanced",
                        max_iter=4000,
                        random_state=SEED,
                        solver="liblinear",
                    ),
                ),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=5,
            min_samples_leaf=4,
            min_samples_split=8,
            random_state=SEED,
        ),
        "K-Nearest Neighbors": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                (
                    "classifier",
                    KNeighborsClassifier(
                        metric="minkowski",
                        n_neighbors=9,
                        p=2,
                        weights="distance",
                    ),
                ),
            ]
        ),
        "Gaussian Naive Bayes": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("classifier", GaussianNB(var_smoothing=1e-9)),
            ]
        ),
        "Random Forest (Ensemble)": RandomForestClassifier(
            class_weight="balanced_subsample",
            max_depth=7,
            max_features="sqrt",
            min_samples_leaf=2,
            n_estimators=400,
            n_jobs=-1,
            random_state=SEED,
        ),
    }


def save_confusion_matrix(model_name: str, y_true: pd.Series, y_pred: np.ndarray) -> None:
    """Save a compact confusion matrix for the PDF/report assets."""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(4.8, 4.1))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[CLASS_LABELS[0], CLASS_LABELS[1]],
    )
    display.plot(ax=axis, cmap="Blues", colorbar=False, values_format="d")
    axis.set_title(model_name)
    figure.tight_layout()
    output_name = MODEL_FILES[model_name].replace(".joblib", ".png")
    figure.savefig(REPORTS_DIR / "confusion_matrices" / output_name, dpi=170, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "confusion_matrices").mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "classification_reports").mkdir(parents=True, exist_ok=True)

    complete, feature_names = load_public_dataset()
    X = complete.loc[:, feature_names]
    y = complete[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )

    complete.to_csv(DATA_DIR / "full_dataset.csv", index=False)
    test_frame = X_test.copy()
    test_frame[TARGET_COLUMN] = y_test
    test_frame.to_csv(TEST_DATA_PATH, index=False)

    split_manifest = pd.DataFrame(index=complete.index)
    split_manifest["split"] = "train"
    split_manifest.loc[X_test.index, "split"] = "test"
    split_manifest.index.name = "source_row_index"
    split_manifest.sort_index().to_csv(DATA_DIR / "split_manifest.csv")

    metrics_rows: list[dict[str, float | str]] = []
    models = build_models()
    for model_name in MODEL_DISPLAY_ORDER:
        model = models[model_name]
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = positive_class_probability(model, X_test, POSITIVE_LABEL)
        metrics = calculate_metrics(y_test, predictions, probabilities, POSITIVE_LABEL)

        joblib.dump(model, MODEL_DIR / MODEL_FILES[model_name], compress=3)
        metrics_rows.append({"ML Model Name": model_name, **metrics})

        report = classification_report_table(y_test, predictions)
        report_name = MODEL_FILES[model_name].replace(".joblib", ".csv")
        report.to_csv(REPORTS_DIR / "classification_reports" / report_name)
        save_confusion_matrix(model_name, y_test, predictions)

    metrics_frame = pd.DataFrame(metrics_rows)
    metrics_frame.to_csv(METRICS_PATH, index=False, float_format="%.10f")

    class_counts = complete[TARGET_COLUMN].value_counts().sort_index()
    profile = {
        "dataset_name": "Breast Cancer Wisconsin (Diagnostic)",
        "uci_dataset_id": 17,
        "doi": "10.24432/C5DW2B",
        "instances": int(complete.shape[0]),
        "features": int(len(feature_names)),
        "missing_values": int(complete.isna().sum().sum()),
        "duplicates": int(complete.duplicated().sum()),
        "target_column": TARGET_COLUMN,
        "target_mapping": {"0": CLASS_LABELS[0], "1": CLASS_LABELS[1]},
        "class_counts": {str(int(label)): int(count) for label, count in class_counts.items()},
        "train_instances": int(X_train.shape[0]),
        "test_instances": int(X_test.shape[0]),
        "test_fraction": 0.20,
        "stratified_split": True,
        "random_state": SEED,
        "student_id": STUDENT_ID,
    }
    (DATA_DIR / "dataset_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")

    manifest = {
        "student_id": STUDENT_ID,
        "dataset_name": profile["dataset_name"],
        "feature_names": feature_names,
        "target_column": TARGET_COLUMN,
        "positive_label": POSITIVE_LABEL,
        "class_labels": {str(key): value for key, value in CLASS_LABELS.items()},
        "model_files": MODEL_FILES,
        "model_order": MODEL_DISPLAY_ORDER,
        "training": {
            "random_state": SEED,
            "train_instances": int(X_train.shape[0]),
            "test_instances": int(X_test.shape[0]),
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(metrics_frame.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved models and test data under: {PROJECT_ROOT}")


if __name__ == "__main__":
    main()
