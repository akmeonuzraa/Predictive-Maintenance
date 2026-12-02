import json
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict


TARGET_RECALL = 0.85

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

    model_params = dict(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        is_unbalance=True,
        random_state=42,
        verbose=-1,
    )
    oof_model = LGBMClassifier(**model_params)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_proba = cross_val_predict(
        oof_model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)
    valid = recall[:-1] >= TARGET_RECALL
    if valid.any():
        candidates = pd.DataFrame(
            {
                "threshold": thresholds,
                "precision": precision[:-1],
                "recall": recall[:-1],
            }
        )
        eligible = candidates.loc[valid]
        chosen = eligible.loc[eligible["threshold"].idxmax()]
    else:
        chosen = pd.Series(
            {
                "threshold": 0.0,
                "precision": precision.max(),
                "recall": recall.max(),
            }
        )

    chosen_threshold = float(chosen["threshold"])
    oof_predictions = (oof_proba >= chosen_threshold).astype(int)
    oof_precision = precision_score(y_train, oof_predictions, zero_division=0)
    oof_recall = recall_score(y_train, oof_predictions, zero_division=0)

    print("Chosen threshold:", chosen_threshold)
    print("OOF precision:", oof_precision)
    print("OOF recall:", oof_recall)

    lgbm = LGBMClassifier(**model_params)
    lgbm.fit(X_train, y_train)

    test_proba = lgbm.predict_proba(X_test)[:, 1]
    test_predictions = (test_proba >= chosen_threshold).astype(int)

    lightgbm_row = {
        "model": "lightgbm",
        "threshold": chosen_threshold,
        "recall": recall_score(y_test, test_predictions, zero_division=0),
        "precision": precision_score(y_test, test_predictions, zero_division=0),
        "f1": f1_score(y_test, test_predictions, zero_division=0),
        "pr_auc": average_precision_score(y_test, test_proba),
        "roc_auc": roc_auc_score(y_test, test_proba),
    }
    matrix = confusion_matrix(y_test, test_predictions)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    append_or_replace_result(lightgbm_row)

    joblib.dump(lgbm, MODELS_DIR / "lgbm.joblib")
    pd.DataFrame({"probability_failure": test_proba}).to_csv(
        REPORTS_DIR / "lgbm_test_proba.csv",
        index=False,
    )
    with (MODELS_DIR / "threshold.json").open("w", encoding="utf-8") as handle:
        json.dump({"threshold": chosen_threshold}, handle)

    print("\nLightGBM confusion matrix [[TN, FP], [FN, TP]]:")
    print(matrix)

    results = pd.read_csv(RESULTS_FILE)
    print("\nBaseline vs LightGBM:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
