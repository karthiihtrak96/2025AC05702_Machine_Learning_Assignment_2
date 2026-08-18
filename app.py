"""Interactive evaluation app for ML Assignment 2 (BITS ID 2025AC05702)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (  # noqa: E402
    calculate_metrics,
    classification_report_table,
    positive_class_probability,
    validate_uploaded_frame,
)
from src.project_config import (  # noqa: E402
    CLASS_LABELS,
    MANIFEST_PATH,
    METRIC_COLUMNS,
    MODEL_DIR,
    POSITIVE_LABEL,
    STUDENT_ID,
    TARGET_COLUMN,
    TEST_DATA_PATH,
)

st.set_page_config(
    page_title=f"Diagnostic Model Workbench | {STUDENT_ID}",
    page_icon="ML",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.5rem; padding-bottom: 2.5rem;}
      .hero {
        padding: 1.2rem 1.4rem;
        border: 1px solid #cbd5e1;
        border-radius: 14px;
        background: linear-gradient(135deg, #ecfeff 0%, #f8fafc 72%);
        margin-bottom: 1rem;
      }
      .hero h1 {margin: 0 0 0.25rem 0; font-size: 2rem; color: #0f172a;}
      .hero p {margin: 0; color: #334155;}
      .small-note {
        border-left: 4px solid #0f766e;
        padding: 0.65rem 0.85rem;
        background: #f0fdfa;
        border-radius: 6px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_manifest() -> dict:
    """Load the feature contract and model file map generated during training."""
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_model_artifacts(model_files: tuple[tuple[str, str], ...]) -> dict[str, object]:
    """Load trusted model files once per app process."""
    return {name: joblib.load(MODEL_DIR / filename) for name, filename in model_files}


@st.cache_data
def load_bundled_test_data() -> pd.DataFrame:
    return pd.read_csv(TEST_DATA_PATH)


def build_confusion_figure(y_true: pd.Series, y_pred: pd.Series, model_name: str):
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5.2, 4.2))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[CLASS_LABELS[0], CLASS_LABELS[1]],
    )
    display.plot(ax=axis, cmap="Blues", colorbar=False, values_format="d")
    axis.set_title(f"{model_name} - confusion matrix")
    figure.tight_layout()
    return figure


def metric_grid(metrics: dict[str, float]) -> None:
    first_row = st.columns(3)
    second_row = st.columns(3)
    for column, metric_name in zip(first_row + second_row, METRIC_COLUMNS, strict=True):
        column.metric(metric_name, f"{metrics[metric_name]:.4f}")


def evaluate_one(model: object, features: pd.DataFrame, target: pd.Series | None):
    predictions = pd.Series(model.predict(features).astype(int), index=features.index, name="prediction")
    probabilities = pd.Series(
        positive_class_probability(model, features, POSITIVE_LABEL),
        index=features.index,
        name="malignant_probability",
    )
    metrics = None if target is None else calculate_metrics(target, predictions, probabilities, POSITIVE_LABEL)
    return predictions, probabilities, metrics


try:
    manifest = load_manifest()
    model_files = tuple((name, manifest["model_files"][name]) for name in manifest["model_order"])
    models = load_model_artifacts(model_files)
except Exception as exc:  # pragma: no cover - defensive deployment path
    st.error("The model artifacts could not be loaded. Re-run `python model/train_models.py` and redeploy.")
    st.exception(exc)
    st.stop()

feature_names: list[str] = manifest["feature_names"]

st.markdown(
    f"""
    <div class="hero">
      <h1>Diagnostic Classification Workbench</h1>
      <p>BITS ID <strong>{STUDENT_ID}</strong> | Five classifiers | Reproducible test evaluation</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='small-note'><strong>Educational use only.</strong> This application demonstrates "
    "classification workflows and must not be used for medical diagnosis or treatment decisions.</div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Evaluation controls")
    selected_model_name = st.selectbox("Select a model", options=manifest["model_order"], index=0)
    st.divider()
    st.subheader("Test-data CSV")
    bundled = load_bundled_test_data()
    st.download_button(
        "Download expected test_data.csv",
        data=bundled.to_csv(index=False).encode("utf-8"),
        file_name="test_data.csv",
        mime="text/csv",
        use_container_width=True,
    )
    uploaded_file = st.file_uploader(
        "Upload test data",
        type=["csv"],
        help=f"Use the 30 feature columns. Include '{TARGET_COLUMN}' to calculate metrics.",
    )
    use_bundled = st.checkbox("Use bundled test data when no file is uploaded", value=True)
    st.divider()
    st.caption(f"Dataset: {manifest['dataset_name']}")
    st.caption(f"Positive class: {POSITIVE_LABEL} = {CLASS_LABELS[POSITIVE_LABEL]}")
    st.caption(f"Training seed derived from ID: {manifest['training']['random_state']}")

if uploaded_file is not None:
    try:
        raw_frame = pd.read_csv(uploaded_file)
        data_origin = f"Uploaded file: {uploaded_file.name}"
    except Exception as exc:
        st.error("The uploaded file could not be parsed as CSV.")
        st.exception(exc)
        st.stop()
elif use_bundled:
    raw_frame = bundled.copy()
    data_origin = "Bundled assignment test_data.csv"
else:
    st.info("Upload a CSV or enable the bundled test data to begin.")
    st.stop()

try:
    features, target, extra_columns = validate_uploaded_frame(raw_frame, feature_names, TARGET_COLUMN)
except ValueError as exc:
    st.error(str(exc))
    with st.expander("Expected feature columns"):
        st.code("\n".join(feature_names))
    st.stop()

if extra_columns:
    st.warning(f"Ignoring extra column(s): {', '.join(extra_columns)}")

summary_columns = st.columns(4)
summary_columns[0].metric("Rows", f"{len(features):,}")
summary_columns[1].metric("Required features", len(feature_names))
summary_columns[2].metric("Ground-truth labels", "Available" if target is not None else "Missing")
summary_columns[3].metric("Data source", "Upload" if uploaded_file is not None else "Bundled")
st.caption(data_origin)

selected_model = models[selected_model_name]
predictions, probabilities, selected_metrics = evaluate_one(selected_model, features, target)

selected_tab, comparison_tab, guide_tab = st.tabs(
    ["Selected model", "All-model comparison", "Dataset and CSV guide"]
)

with selected_tab:
    st.subheader(selected_model_name)
    if selected_metrics is None:
        st.info(
            f"Predictions are available, but '{TARGET_COLUMN}' is absent. Add the true 0/1 labels to calculate "
            "Accuracy, AUC, Precision, Recall, F1, MCC and the confusion matrix."
        )
    else:
        metric_grid(selected_metrics)
        matrix_column, report_column = st.columns([0.92, 1.08])
        with matrix_column:
            figure = build_confusion_figure(target, predictions, selected_model_name)
            st.pyplot(figure, use_container_width=True)
            plt.close(figure)
        with report_column:
            st.markdown("#### Classification report")
            report_table = classification_report_table(target, predictions)
            styled_report = report_table.style.format(
                {"precision": "{:.4f}", "recall": "{:.4f}", "f1-score": "{:.4f}", "support": "{:.0f}"}
            )
            st.dataframe(styled_report, use_container_width=True)

    st.markdown("#### Prediction preview")
    preview = raw_frame.copy()
    preview["predicted_diagnosis"] = predictions.map(CLASS_LABELS)
    preview["malignant_probability"] = probabilities.round(6)
    if target is not None:
        preview["actual_diagnosis"] = target.map(CLASS_LABELS)
        preview["prediction_correct"] = predictions.eq(target)
    st.dataframe(preview.head(30), use_container_width=True, hide_index=True)
    st.download_button(
        "Download predictions",
        data=preview.to_csv(index=False).encode("utf-8"),
        file_name=f"{selected_model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_predictions.csv",
        mime="text/csv",
    )

with comparison_tab:
    st.subheader("Performance of all five models")
    if target is None:
        st.info(f"Add '{TARGET_COLUMN}' to the uploaded CSV to compare evaluation metrics across models.")
    else:
        comparison_rows = []
        for model_name in manifest["model_order"]:
            model_predictions, model_probabilities, model_metrics = evaluate_one(models[model_name], features, target)
            comparison_rows.append({"ML Model Name": model_name, **model_metrics})

        comparison = pd.DataFrame(comparison_rows)
        formatted = comparison.style.format({column: "{:.4f}" for column in METRIC_COLUMNS})
        st.dataframe(formatted, use_container_width=True, hide_index=True)

        chart_frame = comparison.set_index("ML Model Name")[["AUC", "F1", "MCC"]]
        st.markdown("#### Discrimination and balanced-performance indicators")
        st.bar_chart(chart_frame, use_container_width=True)

        best_auc = comparison.loc[comparison["AUC"].idxmax(), "ML Model Name"]
        best_f1 = comparison.loc[comparison["F1"].idxmax(), "ML Model Name"]
        st.caption(f"Highest AUC on this CSV: {best_auc}. Highest F1 on this CSV: {best_f1}.")

with guide_tab:
    st.subheader("Dataset contract")
    st.write(
        "The project uses the Breast Cancer Wisconsin (Diagnostic) dataset. Each row contains 30 numeric "
        "measurements derived from a digitized fine-needle aspirate image. The target mapping used by this "
        "project is 0 = Benign and 1 = Malignant."
    )
    st.markdown("#### Required CSV schema")
    schema = pd.DataFrame(
        {
            "Column": feature_names + [TARGET_COLUMN],
            "Role": ["Feature"] * len(feature_names) + ["Optional target for evaluation"],
            "Expected values": ["Numeric, non-missing"] * len(feature_names) + ["0 or 1"],
        }
    )
    st.dataframe(schema, use_container_width=True, hide_index=True)
    st.markdown(
        "The uploaded file may omit the target for prediction-only use. For assignment evaluation, upload the "
        "bundled `test_data.csv`, which includes the ground-truth target and therefore enables all six metrics."
    )
