import json
import os
import time
from pathlib import Path

import pandas as pd

from explain_llm import explain
from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    predictions = pd.read_csv(Path("data/predictions.csv"))
    trucks = predictions.nlargest(3, "risk")["vehicle_id"].tolist()
    latencies = []
    failures = []

    for language in ("fr", "ar"):
        for truck_id in trucks:
            started = time.perf_counter()
            try:
                result = explain(truck_id, language)
                latency = time.perf_counter() - started
                latencies.append(latency)
                assert set(result) == {
                    "severity",
                    "probable_cause",
                    "recommended_action",
                    "urgency",
                    "sources",
                    "_retrieval",
                }
                assert result["severity"] in {"low", "medium", "high", "critical"}
                retrieved_ids = {entry["id"] for entry in result["_retrieval"]}
                assert set(result["sources"]) <= retrieved_ids
                if language == "ar":
                    answer = " ".join(
                        result[field]
                        for field in ("probable_cause", "recommended_action", "urgency")
                    )
                    assert any("\u0600" <= char <= "\u06ff" for char in answer), (
                        f"Arabic text missing for {truck_id}"
                    )
                print(
                    json.dumps(
                        {
                            "truck_id": truck_id,
                            "language": language,
                            "latency_seconds": round(latency, 3),
                            "result": result,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
            except Exception as exc:
                failures.append((truck_id, language, exc))
                message = str(exc)
                secret = os.getenv("ANTHROPIC_API_KEY")
                if secret:
                    message = message.replace(secret, "[redacted]")
                print(
                    json.dumps(
                        {
                            "truck_id": truck_id,
                            "language": language,
                            "error": type(exc).__name__,
                            "message": message,
                        },
                        ensure_ascii=False,
                    )
                )

    if latencies:
        print(f"Average latency seconds: {sum(latencies) / len(latencies):.3f}")
    if failures:
        raise SystemExit(f"{len(failures)} explanation call(s) failed")


if __name__ == "__main__":
    main()
