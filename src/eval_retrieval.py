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

    hits = 0
    hit_counts = {mode: 0 for mode in ("TWF", "HDF", "PWF", "OSF")}
    mode_totals = {mode: 0 for mode in ("TWF", "HDF", "PWF", "OSF")}
    all_scores = []

    for _, row in evaluated.iterrows():
        drivers = drivers_from_row(row)
        results = retrieve(drivers, k=3)
        retrieved_modes = {result["mode"] for result in results}
        expected_modes = true_modes(row)
        truck_hit = bool(retrieved_modes & expected_modes)
        hits += int(truck_hit)
        all_scores.extend(result["score"] for result in results)

        for mode in expected_modes:
            mode_totals[mode] += 1
            if mode in retrieved_modes:
                hit_counts[mode] += 1

    overall_hit_rate = hits / len(evaluated) if len(evaluated) else 0.0
    print("Overall hit rate@3:", overall_hit_rate)
    print("Trucks evaluated:", len(evaluated))
    print("\nPer-mode hit rate@3:")
    for mode in ("TWF", "HDF", "PWF", "OSF"):
        rate = hit_counts[mode] / mode_totals[mode] if mode_totals[mode] else 0.0
        print(f"{mode}: {rate:.3f} ({hit_counts[mode]}/{mode_totals[mode]})")

    print("\nSample trucks:")
    selected = []
    for mode in ("TWF", "HDF", "PWF"):
        for _, row in evaluated[evaluated[mode] == 1].iterrows():
            results = retrieve(drivers_from_row(row), k=3)
            if mode in {result["mode"] for result in results}:
                selected.append((mode, row, results))
                break

    for label, row, results in selected:
        print(
            f"{row['vehicle_id']} | true={sorted(true_modes(row))} "
            f"| drivers={drivers}"
        )
        print(
            "top3:",
            [(r["id"], r["mode"], round(r["score"], 4)) for r in results],
        )

    top_scores = pd.Series(all_scores)
    print("\nTop-3 retrieval scores:")
    print(f"min={top_scores.min():.6f}")
    print(f"median={top_scores.median():.6f}")


if __name__ == "__main__":
    main()
