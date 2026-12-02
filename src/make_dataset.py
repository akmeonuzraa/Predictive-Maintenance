from pathlib import Path

import pandas as pd


RAW_DATA = Path("data/raw/ai4i2020.csv")
PROCESSED_DATA = Path("data/processed/fleet.csv")


def main() -> None:
    df = pd.read_csv(RAW_DATA)
    df.insert(0, "vehicle_id", [f"TRK-{index:03d}" for index in range(1, len(df) + 1)])

    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA, index=False)

    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("First 3 rows:")
    print(df.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
