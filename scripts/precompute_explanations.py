import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DATA_PATH = ROOT / "data" / "predictions.csv"
CACHE_PATH = ROOT / "data" / "explanations_cache.json"
THRESHOLD_PATH = ROOT / "models" / "threshold.json"
sys.path.insert(0, str(SRC))

from explain_llm import explain


def selected_trucks(limit=None):
    predictions = pd.read_csv(DATA_PATH)
    threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"]
    top_risk = predictions.nlargest(20, "risk")["vehicle_id"].tolist()
    just_above = (
        predictions[predictions["risk"] > threshold]
        .nsmallest(5, "risk")["vehicle_id"]
        .tolist()
    )
    just_below = (
        predictions[predictions["risk"] < threshold]
        .nlargest(3, "risk")["vehicle_id"]
        .tolist()
    )
    ordered = list(dict.fromkeys(top_risk + just_above + just_below))
    return ordered[:limit] if limit is not None else ordered


def main():
    parser = argparse.ArgumentParser(
        description="Resumably precompute localized explanations."
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit to this many selected trucks (use 2 for a small test run).",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    cache = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    jobs = [
        (vehicle_id, language)
        for vehicle_id in selected_trucks(args.limit)
        for language in ("fr", "en", "ar")
        if f"{vehicle_id}|{language}" not in cache
    ]
    total = len(jobs)
    completed = 0
    started = time.perf_counter()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    if total == 0:
        print("No missing explanation cache entries.")
        return

    for vehicle_id, language in jobs:
        key = f"{vehicle_id}|{language}"
        try:
            result = explain(vehicle_id, language)
            cache[key] = result
            CACHE_PATH.write_text(
                json.dumps(cache, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"FAILED {key}: {type(exc).__name__}: {exc}")
        completed += 1
        elapsed = time.perf_counter() - started
        average = elapsed / completed
        eta = average * (total - completed)
        print(
            f"[{completed}/{total}] {key} | elapsed {elapsed:.1f}s | "
            f"ETA {eta:.1f}s"
        )


if __name__ == "__main__":
    main()
