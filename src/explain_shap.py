import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


DATA_DIR = Path("data/processed")
MODELS_DIR = Path("models")
FIGURES_DIR = Path("reports/figures")


def as_failure_shap_values(shap_values) -> np.ndarray:
    print("SHAP values type:", type(shap_values).__name__)
    print("SHAP values shape:", np.asarray(shap_values).shape)

    if isinstance(shap_values, list):
        if len(shap_values) != 2:
            raise AssertionError(f"Expected 2 SHAP arrays, got {len(shap_values)}")
        result = np.asarray(shap_values[1])
    else:
        result = np.asarray(shap_values)
        if result.ndim == 3:
            if result.shape[2] != 2:
                raise AssertionError(f"Unexpected SHAP 3D shape: {result.shape}")
            result = result[:, :, 1]

    if result.ndim != 2:
        raise AssertionError(f"Expected 2D SHAP values, got shape {result.shape}")
    return result


def expected_value_scalar(explainer) -> float:
    expected = np.asarray(explainer.expected_value)
    if expected.size != 1:
        if expected.ndim >= 1 and expected.shape[-1] == 2:
            return float(expected.reshape(-1)[1])
        raise AssertionError(f"Unexpected expected value shape: {expected.shape}")
    return float(expected.reshape(-1)[0])


def main() -> None:
    model = joblib.load(MODELS_DIR / "lgbm.joblib")
    with (MODELS_DIR / "threshold.json").open("r", encoding="utf-8") as handle:
        threshold = float(json.load(handle)["threshold"])

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    vehicle_train = pd.read_csv(DATA_DIR / "vehicle_id_train.csv").iloc[:, 0]
    vehicle_test = pd.read_csv(DATA_DIR / "vehicle_id_test.csv").iloc[:, 0]

    X_all = pd.concat([X_train, X_test], ignore_index=True)
    vehicle_all = pd.concat([vehicle_train, vehicle_test], ignore_index=True)
    split_all = pd.Series(
        ["train"] * len(X_train) + ["test"] * len(X_test),
        name="split",
    )

    risk = model.predict_proba(X_all)[:, 1]
    alert = risk >= threshold

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_all)
    shap_values = as_failure_shap_values(raw_shap)
    assert shap_values.shape == (10000, X_all.shape[1]), (
        f"SHAP shape assertion failed: {shap_values.shape}"
    )

    expected_value = expected_value_scalar(explainer)
    model_raw = np.log(risk / (1.0 - risk))
    rng = np.random.default_rng(42)
    random_rows = rng.choice(len(X_all), size=3, replace=False)
    max_error = 0.0
    for row in random_rows:
        reconstructed = expected_value + shap_values[row].sum()
        error = abs(reconstructed - model_raw[row])
        max_error = max(max_error, error)
        assert error <= 1e-3, (
            f"SHAP log-odds mismatch at row {row}: error={error:.6f}"
        )
    print("SHAP values shape:", shap_values.shape)
    print("Max SHAP log-odds sanity-check error:", max_error)

    medians = X_all.median(numeric_only=True)
    records = []
    for row in range(len(X_all)):
        positive = np.where(shap_values[row] > 0)[0]
        if len(positive) >= 3:
            ranked = positive[np.argsort(shap_values[row, positive])[::-1][:3]]
        else:
            ranked = np.argsort(shap_values[row])[::-1]
            ranked = ranked[:3]

        record = {
            "vehicle_id": vehicle_all.iloc[row],
            "split": split_all.iloc[row],
            "risk": risk[row],
            "alert": bool(alert[row]),
        }
        for driver_number, feature_index in enumerate(ranked, start=1):
            feature_name = X_all.columns[feature_index]
            actual = X_all.iloc[row, feature_index]
            record[f"driver_{driver_number}"] = feature_name
            record[f"driver_{driver_number}_dir"] = (
                "high" if actual >= medians[feature_name] else "low"
            )
            record[f"driver_{driver_number}_value"] = actual
            record[f"driver_{driver_number}_shap"] = shap_values[row, feature_index]

        record.update(X_all.iloc[row].to_dict())
        records.append(record)

    predictions = pd.DataFrame(records).sort_values("risk", ascending=False)
    predictions.to_csv("data/predictions.csv", index=False)

    with (MODELS_DIR / "shap_meta.json").open("w", encoding="utf-8") as handle:
        json.dump({"expected_value": expected_value}, handle)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    shap.summary_plot(
        shap_values,
        X_all,
        plot_type="bar",
        show=False,
    )
    plt.gcf().savefig(FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    print("\nHighest-risk trucks:")
    print(
        predictions[
            [
                "vehicle_id",
                "risk",
                "driver_1",
                "driver_1_dir",
                "driver_2",
                "driver_2_dir",
                "driver_3",
                "driver_3_dir",
            ]
        ].head(5).to_string(index=False)
    )
    print("\nNumber of alerts:", int(predictions["alert"].sum()))
    print(
        "Alerts in test split:",
        int(predictions.loc[predictions["split"] == "test", "alert"].sum()),
    )


if __name__ == "__main__":
    main()
