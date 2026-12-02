from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")
MODELS_DIR = Path("models")
RESULTS_FILE = REPORTS_DIR / "results.csv"

METRIC_COLUMNS = [
    "model",
    "threshold",
    "recall",
    "precision",
    "f1",
    "pr_auc",
    "roc_auc",
]


def append_or_replace_result(row: dict) -> None:
    if RESULTS_FILE.exists():
        results = pd.read_csv(RESULTS_FILE)
    else:
        results = pd.DataFrame(columns=METRIC_COLUMNS)

    for column in METRIC_COLUMNS:
        if column not in results.columns:
            results[column] = pd.NA

    results = results.loc[results["model"] != row["model"], METRIC_COLUMNS].copy()
    if results.empty:
        results = pd.DataFrame([row], columns=METRIC_COLUMNS)
    else:
        results = pd.concat(
            [results, pd.DataFrame([row], columns=METRIC_COLUMNS)],
            ignore_index=True,
        )
    results.to_csv(RESULTS_FILE, index=False)


def main() -> None:
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logistic_regression",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    recall = recall_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    pr_auc = average_precision_score(y_test, probabilities)
    roc_auc = roc_auc_score(y_test, probabilities)
    no_skill_pr_auc = y_test.mean()
    matrix = confusion_matrix(y_test, predictions)

    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(matrix)
    print("No-skill PR-AUC (failure rate):", no_skill_pr_auc)
    print("Baseline PR-AUC:", pr_auc)
    print("Baseline ROC-AUC:", roc_auc)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    row = {
        "model": "baseline_logreg",
        "threshold": 0.5,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
    }
    append_or_replace_result(row)

    joblib.dump(pipeline, MODELS_DIR / "baseline.joblib")
    pd.DataFrame({"probability_failure": probabilities}).to_csv(
        REPORTS_DIR / "baseline_test_proba.csv",
        index=False,
    )

    print("Metrics:")
    print(pd.DataFrame([row]).to_string(index=False))


if __name__ == "__main__":
    main()
