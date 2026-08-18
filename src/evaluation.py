"""Validation and evaluation helpers shared by training, tests and the app."""
from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def positive_class_probability(model: object, features: pd.DataFrame, positive_label: int = 1) -> np.ndarray:
    """Return probabilities for ``positive_label`` from a fitted classifier.

    The explicit class lookup is safer than assuming the positive class is always
    stored in column 1 of ``predict_proba``.
    """
    if not hasattr(model, "predict_proba"):
        raise TypeError("The selected model does not expose predict_proba().")

    probabilities = np.asarray(model.predict_proba(features))
    classes = np.asarray(getattr(model, "classes_", []))
    positions = np.flatnonzero(classes == positive_label)
    if positions.size != 1:
        raise ValueError(f"Positive label {positive_label!r} is absent or duplicated in model.classes_.")
    return probabilities[:, int(positions[0])]


def calculate_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_probability: Iterable[float],
    positive_label: int = 1,
) -> OrderedDict[str, float]:
    """Calculate the six metrics required by the assignment brief."""
    true_values = np.asarray(list(y_true))
    predicted_values = np.asarray(list(y_pred))
    probabilities = np.asarray(list(y_probability), dtype=float)

    if true_values.size == 0:
        raise ValueError("Metrics cannot be calculated on an empty dataset.")
    if not (true_values.size == predicted_values.size == probabilities.size):
        raise ValueError("y_true, y_pred and y_probability must have identical lengths.")
    if np.unique(true_values).size < 2:
        raise ValueError("AUC requires both target classes to be present in the uploaded test data.")

    return OrderedDict(
        Accuracy=float(accuracy_score(true_values, predicted_values)),
        AUC=float(roc_auc_score(true_values, probabilities)),
        Precision=float(
            precision_score(true_values, predicted_values, pos_label=positive_label, zero_division=0)
        ),
        Recall=float(recall_score(true_values, predicted_values, pos_label=positive_label, zero_division=0)),
        F1=float(f1_score(true_values, predicted_values, pos_label=positive_label, zero_division=0)),
        MCC=float(matthews_corrcoef(true_values, predicted_values)),
    )


def classification_report_table(
    y_true: Iterable[int], y_pred: Iterable[int], target_names: tuple[str, str] = ("Benign", "Malignant")
) -> pd.DataFrame:
    """Return a presentation-ready classification report DataFrame."""
    report = classification_report(
        list(y_true),
        list(y_pred),
        labels=[0, 1],
        target_names=list(target_names),
        output_dict=True,
        zero_division=0,
    )
    table = pd.DataFrame(report).transpose()
    numeric_columns = [column for column in ["precision", "recall", "f1-score", "support"] if column in table]
    table[numeric_columns] = table[numeric_columns].astype(float)
    return table


def validate_uploaded_frame(
    frame: pd.DataFrame,
    feature_names: list[str],
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series | None, list[str]]:
    """Validate and coerce an uploaded CSV.

    Returns ``(X, y_or_none, extra_columns)``. A missing target is allowed so the
    application can still provide prediction-only output, while metric tabs clearly
    explain that labels are required for evaluation.
    """
    if frame.empty:
        raise ValueError("The uploaded CSV contains no rows.")

    clean = frame.copy()
    clean.columns = [str(column).strip() for column in clean.columns]

    duplicate_columns = clean.columns[clean.columns.duplicated()].tolist()
    if duplicate_columns:
        raise ValueError(f"Duplicate columns found: {duplicate_columns}")

    missing_features = [feature for feature in feature_names if feature not in clean.columns]
    if missing_features:
        preview = ", ".join(missing_features[:8])
        suffix = " ..." if len(missing_features) > 8 else ""
        raise ValueError(f"Missing {len(missing_features)} required feature column(s): {preview}{suffix}")

    feature_frame = clean.loc[:, feature_names].apply(pd.to_numeric, errors="coerce")
    bad_columns = feature_frame.columns[feature_frame.isna().any()].tolist()
    if bad_columns:
        preview = ", ".join(bad_columns[:8])
        suffix = " ..." if len(bad_columns) > 8 else ""
        raise ValueError(
            "All feature values must be numeric and non-missing. "
            f"Invalid values were found in: {preview}{suffix}"
        )

    target: pd.Series | None = None
    if target_column in clean.columns:
        target_numeric = pd.to_numeric(clean[target_column], errors="coerce")
        if target_numeric.isna().any():
            raise ValueError(f"Target column '{target_column}' contains non-numeric or missing values.")
        target = target_numeric.astype(int)
        invalid_targets = sorted(set(target.unique()) - {0, 1})
        if invalid_targets:
            raise ValueError(
                f"Target column '{target_column}' must contain only 0 (Benign) and 1 (Malignant); "
                f"found {invalid_targets}."
            )

    allowed = set(feature_names) | {target_column}
    extra_columns = [column for column in clean.columns if column not in allowed]
    return feature_frame, target, extra_columns
