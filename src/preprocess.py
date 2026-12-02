from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


DATA = Path("data/processed/fleet.csv")
OUTPUT_DIR = Path("data/processed")

COLUMN_MAP = {
    "Type": "type",
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "failure",
}

FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
DROP_FROM_FEATURES = {"UDI", "Product ID", "vehicle_id", "failure", *FAILURE_MODES}


def prepare_data():
    df = pd.read_csv(DATA).rename(columns=COLUMN_MAP)

    df["type"] = df["type"].map({"L": 0, "M": 1, "H": 2})

    # Optional engineered features. Remove this block if comparing against base sensors only.
    df["temp_diff"] = df["process_temp"] - df["air_temp"]
    df["power"] = df["torque"] * df["rpm"] * (2 * np.pi / 60)

    failure_modes = df[
        ["vehicle_id", "failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
    ].copy()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    failure_modes.to_csv(OUTPUT_DIR / "failure_modes.csv", index=False)

    feature_columns = [
        column
        for column in df.columns
        if column not in DROP_FROM_FEATURES
        and column not in {"TWF", "HDF", "PWF", "OSF", "RNF"}
    ]
    X = df[feature_columns]
    y = df["failure"]
    vehicle_ids = df["vehicle_id"]

    train_index, test_index = train_test_split(
        df.index,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    X_train = X.loc[train_index].copy()
    X_test = X.loc[test_index].copy()
    y_train = y.loc[train_index].copy()
    y_test = y.loc[test_index].copy()
    vehicle_id_train = vehicle_ids.loc[train_index].copy()
    vehicle_id_test = vehicle_ids.loc[test_index].copy()

    X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)
    y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)
    vehicle_id_train.to_csv(OUTPUT_DIR / "vehicle_id_train.csv", index=False)
    vehicle_id_test.to_csv(OUTPUT_DIR / "vehicle_id_test.csv", index=False)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        vehicle_id_train,
        vehicle_id_test,
    )


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, vehicle_id_train, vehicle_id_test = prepare_data()
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("Feature columns:", list(X_train.columns))
    print("y_train failure rate:", y_train.mean())
    print("y_test failure rate:", y_test.mean())
