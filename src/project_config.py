"""Central project constants.

Keeping paths and labels in one module prevents the training script and Streamlit
application from silently drifting apart.
"""
from __future__ import annotations

from pathlib import Path

STUDENT_ID = "2025AC05702"
SEED = 5702
TARGET_COLUMN = "diagnosis"
POSITIVE_LABEL = 1
CLASS_LABELS = {0: "Benign", 1: "Malignant"}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "model"
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
TEST_DATA_PATH = PROJECT_ROOT / "test_data.csv"
METRICS_PATH = PROJECT_ROOT / "metrics.csv"
MANIFEST_PATH = MODEL_DIR / "manifest.json"

MODEL_DISPLAY_ORDER = [
    "Logistic Regression",
    "Decision Tree",
    "K-Nearest Neighbors",
    "Gaussian Naive Bayes",
    "Random Forest (Ensemble)",
]

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "K-Nearest Neighbors": "knn.joblib",
    "Gaussian Naive Bayes": "gaussian_naive_bayes.joblib",
    "Random Forest (Ensemble)": "random_forest.joblib",
}

METRIC_COLUMNS = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
