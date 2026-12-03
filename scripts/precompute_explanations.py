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
sys.path.insert(0, str(ROOT))

from backend import LEVELS, level
from explain_llm import arabic_has_disallowed_latin_words, explain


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


def trucks_for_cache_coverage(predictions, cache, initial_trucks, minimum_per_level=4):
    selected = list(dict.fromkeys(initial_trucks))
    cached_trucks = list(
        dict.fromkeys(key.rsplit("|", 1)[0] for key in cache if "|" in key)
    )
    for vehicle_id in cached_trucks:
        if vehicle_id in predictions["vehicle_id"].values and vehicle_id not in selected:
            selected.append(vehicle_id)

    risk_ranks = predictions["risk"].rank(method="first", ascending=False)
    assigned_levels = {
        str(row.vehicle_id): level(
            float(row.risk), int(risk_ranks.loc[row.Index]), len(predictions)
        )
        for row in predictions.itertuples()
    }
    ranked = predictions.sort_values("risk", ascending=False, kind="stable")
    for risk_level in LEVELS:
        current_count = sum(
            assigned_levels.get(vehicle_id) == risk_level
            for vehicle_id in selected
        )
        needed = max(0, minimum_per_level - current_count)
        if needed:
            candidates = [
                str(vehicle_id)
                for vehicle_id in ranked["vehicle_id"]
                if assigned_levels[str(vehicle_id)] == risk_level
                and str(vehicle_id) not in selected
            ]
            selected.extend(candidates[:needed])
    return selected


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

    predictions = pd.read_csv(DATA_PATH)
    trucks = trucks_for_cache_coverage(
        predictions, cache, selected_trucks(args.limit)
    )
    if len(trucks) != len(set(trucks)):
        raise ValueError("Selected truck ids must be unique")
    missing_keys = [
        f"{vehicle_id}|{language}"
        for vehicle_id in trucks
        for language in ("fr", "en", "ar")
        if f"{vehicle_id}|{language}" not in cache
    ]
    new_jobs = [
        (vehicle_id, language)
        for vehicle_id in trucks
        for language in ("fr", "en", "ar")
        if f"{vehicle_id}|{language}" not in cache
    ]
    print(f"Selected {len(trucks)} unique trucks; missing cache keys: {missing_keys}")
    print(f"New explanation calls: {len(new_jobs)}")
    print("Arabic repair calls will be counted after missing source-language entries are filled.")
    jobs = [
        *new_jobs,
    ]
    total = len(jobs)
    completed = 0
    started = time.perf_counter()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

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

    repair_keys = []
    for vehicle_id in trucks:
        french = cache.get(f"{vehicle_id}|fr")
        arabic = cache.get(f"{vehicle_id}|ar")
        if (
            french is not None
            and arabic is not None
            and not arabic.get("_guardrail")
            and arabic_has_disallowed_latin_words(arabic)
        ):
            repair_keys.append(vehicle_id)
    print(f"Existing Arabic entries failing validation: {len(repair_keys)}")
    for offset, vehicle_id in enumerate(repair_keys, 1):
        key = f"{vehicle_id}|ar"
        try:
            cache[key] = explain(vehicle_id, "ar")
            CACHE_PATH.write_text(
                json.dumps(cache, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"FAILED {key}: {type(exc).__name__}: {exc}")
        print(f"[Arabic repair {offset}/{len(repair_keys)}] {key}")

    print(f"Final cache entries: {len(cache)}")


if __name__ == "__main__":
    main()
