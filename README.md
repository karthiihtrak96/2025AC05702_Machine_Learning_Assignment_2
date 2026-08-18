# Diagnostic Classification Workbench

**Student name:** `KARTHIKEYAN RADHAKRISHNAN`  
**Student ID:** 2025AC05702  
**Course:** Machine Learning - Assignment 2  
**GitHub Repository:** `https://github.com/karthiihtrak96/2025AC05702_Machine_Learning_Assignment_2`  
**Live Streamlit Application:** `https://2025ac05702-machine-learning-a2.streamlit.app/`

> This repository contains an original, reproducible implementation of the five classification models explicitly listed in the assignment brief. The application is for educational demonstration only and is not a medical device.

## A. Problem statement

The objective is to classify a breast-mass sample as **benign** or **malignant** from numeric characteristics computed from a digitized image of a fine-needle aspirate. Early and reliable discrimination is important in the underlying domain, but this project is limited to demonstrating a machine-learning workflow: dataset preparation, model training, evaluation, comparison, interactive testing, and cloud deployment.

All five classifiers are trained on the same training partition and evaluated on the same held-out test partition. The positive class used for Precision, Recall and F1 is **1 = Malignant**.

## B. Dataset description

The project uses the **Breast Cancer Wisconsin (Diagnostic)** dataset from the UCI Machine Learning Repository.

- UCI dataset page: https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic
- DOI: https://doi.org/10.24432/C5DW2B
- Instances: **569**
- Input features: **30 numeric features**
- Target: `diagnosis`
- Target mapping: **0 = Benign, 1 = Malignant**
- Class distribution: **357 Benign, 212 Malignant**
- Missing values: **0**
- Duplicate rows: **0**

The features describe cell-nucleus properties such as radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension. Mean, standard-error and worst-value variants produce 30 input columns.

### Data preparation

1. Feature names were converted to stable snake-case CSV headers.
2. The original scikit-learn target was remapped so that malignant is the positive class (`1`).
3. A stratified 80:20 train-test split was created with `random_state=5702`, derived from the final four digits of the student ID.
4. The resulting split contains **455 training rows** and **114 test rows**.
5. Standard scaling is fitted only on the training data inside pipelines for Logistic Regression, KNN and Gaussian Naive Bayes. Decision Tree and Random Forest use the original feature scale.
6. The exact held-out rows, including the target, are stored in `test_data.csv` for app evaluation.

## C. GitHub repository link

`https://github.com/karthiihtrak96/2025AC05702_Machine_Learning_Assignment_2`

The repository contains:

```text
2025AC05702_ML_Assignment_2/
|-- START_HERE.md
|-- app.py
|-- requirements.txt
|-- README.md
|-- test_data.csv
|-- metrics.csv
|-- model/
|   |-- train_models.py
|   |-- logistic_regression.joblib
|   |-- decision_tree.joblib
|   |-- knn.joblib
|   |-- gaussian_naive_bayes.joblib
|   |-- random_forest.joblib
|   `-- manifest.json
|-- src/
|-- data/
|-- reports/
|-- tests/
|-- assets/
```

## D. Models used and evaluation metrics

The following five classifiers were implemented on the same dataset and test split:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors Classifier
4. Gaussian Naive Bayes Classifier
5. Random Forest Classifier (Ensemble)

### Comparison table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9825 | 0.9970 | 0.9762 | 0.9762 | 0.9762 | 0.9623 |
| Decision Tree | 0.9386 | 0.9816 | 0.8723 | 0.9762 | 0.9213 | 0.8750 |
| K-Nearest Neighbors | 0.9737 | 0.9937 | 1.0000 | 0.9286 | 0.9630 | 0.9442 |
| Gaussian Naive Bayes | 0.9561 | 0.9964 | 0.9744 | 0.9048 | 0.9383 | 0.9058 |
| Random Forest (Ensemble) | 0.9737 | 0.9983 | 1.0000 | 0.9286 | 0.9630 | 0.9442 |

All values were calculated on the bundled 114-row held-out `test_data.csv`. AUC uses the malignant-class probability returned by `predict_proba`; the other metrics use a decision threshold of 0.50.

## E. Observations about model performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Produced the best balanced result at the 0.50 threshold: 98.25% accuracy, 97.62% recall, 97.62% F1 and the highest MCC (0.9623). Its confusion matrix contains only one false positive and one false negative, showing that the standardized linear boundary generalizes very well on this dataset. |
| Decision Tree | Matched Logistic Regression's recall (0.9762), missing only one malignant case, but generated six false positives. This reduced precision to 0.8723 and made it the weakest model on accuracy, F1 and MCC. The result illustrates the higher variance of a single tree even after depth and leaf-size controls. |
| K-Nearest Neighbors | Achieved perfect precision because it generated no false positives. It missed three malignant cases, so recall was lower at 0.9286. Scaling was essential because KNN depends directly on distances between observations. |
| Gaussian Naive Bayes | Ranked cases very well, with AUC 0.9964, but missed four malignant cases at the default threshold. Its lower recall and F1 are consistent with the simplifying conditional-independence assumption, which is strong for correlated geometric measurements. |
| Random Forest (Ensemble) | Achieved the highest AUC (0.9983) and perfect precision. Its threshold predictions matched KNN on this test split: no false positives and three false negatives. The ensemble ranks malignant cases extremely well, although its 0.50-threshold recall is below Logistic Regression. |

## Overall winner for this dataset

**Logistic Regression is selected as the overall winner.**

Random Forest has the highest AUC, but Logistic Regression gives the strongest overall threshold-based balance: highest Accuracy, Recall, F1 and MCC, with only two total errors. It also has the best average rank across the six required metrics. For this particular split, the simpler standardized linear model therefore provides the most balanced final classification performance.

## Streamlit application

**Live app:** `https://2025ac05702-machine-learning-a2.streamlit.app/`

The application includes all four marked requirements:

- CSV upload option and a download button for the expected `test_data.csv`
- Model-selection dropdown covering all five classifiers
- Display of Accuracy, AUC, Precision, Recall, F1 and MCC
- Confusion matrix and classification report

It also provides an all-model comparison table, prediction preview, downloadable predictions, schema validation and clear messages when a target column is absent.

## Reproduce the results locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python model/train_models.py
pytest -q
python -m streamlit run app.py
```

The exported model artifacts were created with Python 3.13 and scikit-learn 1.8.0. Use the pinned `requirements.txt` to avoid model-version mismatch warnings.

## Deployment

Push the repository to GitHub, create a Streamlit Community Cloud application, choose the repository and branch, set `app.py` as the entry point.

## BITS Virtual Lab proof

Run the repository inside BITS Virtual Lab and capture one screenshot showing the virtual-lab desktop together with the terminal command and the working local Streamlit frontend. Save it as:

```text
assets/bits_lab_screenshot.png
```
```

The final command refuses to run while the name, either public link or the screenshot is missing. See `START_HERE.md` for the complete handoff sequence.
