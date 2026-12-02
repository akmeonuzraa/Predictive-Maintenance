from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DATA = Path("data/processed/fleet.csv")
FIGURES = Path("reports/figures")
SENSOR_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FAILURE_FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def main() -> None:
    df = pd.read_csv(DATA)

    print("Shape:", df.shape)
    print("\nDtypes:")
    print(df.dtypes)
    print("\nDataFrame info:")
    df.info()

    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nDuplicated rows:", df.duplicated().sum())

    print("\nNumeric description:")
    print(df.describe(include="number"))

    print("\nType counts:")
    print(df["Type"].value_counts().sort_index())

    print("\nMachine failure counts:")
    print(df["Machine failure"].value_counts())
    print("\nMachine failure proportions:")
    print(df["Machine failure"].value_counts(normalize=True))

    print("\nFailure counts for failure flags:")
    print(df[FAILURE_FLAGS].sum())
    failures = df["Machine failure"].eq(1)
    none_flagged = failures & df[FAILURE_FLAGS].sum(axis=1).eq(0)
    print("\nFailures with none of TWF/HDF/PWF/OSF/RNF flagged:", int(none_flagged.sum()))

    print("\nMean numeric sensor values by Machine failure:")
    print(df.groupby("Machine failure")[SENSOR_COLUMNS].mean())

    FIGURES.mkdir(parents=True, exist_ok=True)

    failure_counts = df["Machine failure"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["No failure (0)", "Failure (1)"], failure_counts.values, color=["steelblue", "tomato"])
    ax.set_title("Machine Failure Class Balance")
    ax.set_xlabel("Machine failure")
    ax.set_ylabel("Row count")
    fig.tight_layout()
    fig.savefig(FIGURES / "class_balance.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(len(SENSOR_COLUMNS), 1, figsize=(8, 14), sharex=False)
    for ax, column in zip(axes, SENSOR_COLUMNS):
        df.boxplot(column=column, by="Machine failure", ax=ax)
        ax.set_title(column)
        ax.set_xlabel("Machine failure")
    fig.suptitle("Sensor Distributions by Machine Failure", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES / "sensor_boxplots_by_failure.png", dpi=150)
    plt.close(fig)

    print("\nSaved figures:")
    print(FIGURES / "class_balance.png")
    print(FIGURES / "sensor_boxplots_by_failure.png")


if __name__ == "__main__":
    main()
