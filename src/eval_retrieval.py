from pathlib import Path

import pandas as pd

from retrieval import drivers_from_row, retrieve


PREDICTIONS = Path("data/predictions.csv")
FAILURE_MODES = Path("data/processed/failure_modes.csv")


def true_modes(row):
    return {
        mode
        for mode in ("TWF", "HDF", "PWF", "OSF")
        if int(row[mode]) == 1
    }


def main() -> None:
    predictions = pd.read_csv(PREDICTIONS)
    modes = pd.read_csv(FAILURE_MODES)
    merged = predictions.merge(modes, on="vehicle_id", how="inner")
    evaluated = merged[
        (merged["failure"] == 1)
        & ((merged[["TWF", "HDF", "PWF", "OSF"]].sum(axis=1) > 0))
    ].copy()

    modes_to_score = ("TWF", "HDF", "PWF", "OSF")
    evaluations = {
        diverse: {
            "overall_hits": 0,
            "mode_hits": {mode: 0 for mode in modes_to_score},
        }
        for diverse in (False, True)
    }
    mode_totals = {mode: 0 for mode in modes_to_score}

    for _, row in evaluated.iterrows():
        drivers = drivers_from_row(row)
        expected_modes = true_modes(row)
        for mode in expected_modes:
            mode_totals[mode] += 1

        for diverse in (False, True):
            results = retrieve(drivers, k=3, diverse=diverse)
            retrieved_modes = {result["mode"] for result in results}
            current = evaluations[diverse]
            current["overall_hits"] += int(bool(retrieved_modes & expected_modes))
            for mode in expected_modes:
                if mode in retrieved_modes:
                    current["mode_hits"][mode] += 1

    print("Trucks evaluated:", len(evaluated))
    print("\nHit rate@3 comparison:")
    print("mode | diverse=False | diverse=True")
    print("---|---:|---:")
    for mode in ("overall",) + modes_to_score:
        if mode == "overall":
            denominator = len(evaluated)
            values = [
                evaluations[diverse]["overall_hits"]
                for diverse in (False, True)
            ]
        else:
            denominator = mode_totals[mode]
            values = [
                evaluations[diverse]["mode_hits"][mode]
                for diverse in (False, True)
            ]
        rates = [value / denominator if denominator else 0.0 for value in values]
        print(
            f"{mode} | {rates[0]:.3f} ({values[0]}/{denominator}) "
            f"| {rates[1]:.3f} ({values[1]}/{denominator})"
        )

    print("\nSample trucks:")
    selected = []
    for mode in ("TWF", "HDF", "PWF"):
        for _, row in evaluated[evaluated[mode] == 1].iterrows():
            results = retrieve(drivers_from_row(row), k=3, diverse=True)
            if mode in {result["mode"] for result in results}:
                selected.append((mode, row, drivers_from_row(row), results))
                break

    for label, row, drivers, results in selected:
        print(
            f"{row['vehicle_id']} | true={sorted(true_modes(row))} "
            f"| drivers={drivers}"
        )
        print(
            "top3:",
            [(r["id"], r["mode"], round(r["score"], 4)) for r in results],
        )


if __name__ == "__main__":
    main()
