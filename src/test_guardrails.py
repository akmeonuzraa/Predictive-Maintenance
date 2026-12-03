import json
import time
from pathlib import Path

import pandas as pd

import explain_llm
from explain_llm import MIN_SCORE, explain, load_predictions, load_threshold
from retrieval import drivers_from_row, retrieve


LOG_PATH = Path("logs/explain.log")
REQUIRED_KEYS = {
    "severity",
    "severity_label",
    "probable_cause",
    "recommended_action",
    "urgency",
    "sources",
}


def main() -> None:
    predictions = load_predictions()
    threshold = load_threshold()
    alerted = predictions[predictions["risk"] >= threshold]
    top_scores = []
    for _, row in alerted.iterrows():
        docs = retrieve(drivers_from_row(row), k=3, diverse=True)
        top_scores.append(float(docs[0]["score"]) if docs else 0.0)
    distribution = pd.Series(top_scores)
    print("Alert-only top-1 retrieval score distribution:")
    print(distribution.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]))
    print(f"MIN_SCORE={MIN_SCORE:.3f} (5th percentile={distribution.quantile(0.05):.6f})")

    low_risk = predictions[predictions["risk"] < threshold]
    if low_risk.empty:
        raise AssertionError("No below-threshold truck is available for testing")
    below_id = str(low_risk.index[0])

    if LOG_PATH.exists():
        log_offset = LOG_PATH.stat().st_size
    else:
        log_offset = 0

    below_latencies = []
    for language in ("fr", "en", "ar"):
        started = time.perf_counter()
        result = explain(below_id, language)
        latency = time.perf_counter() - started
        below_latencies.append(latency)
        assert REQUIRED_KEYS <= set(result)
        assert result["_guardrail"] == "below_threshold"
        assert result["severity"] == "low"
        assert not result["sources"]
        assert latency < 0.5, f"Below-threshold response took {latency:.3f}s"
        print(
            f"below_threshold {language}: {json.dumps(result, ensure_ascii=True, separators=(',', ':'))} "
            f"latency={latency:.4f}s"
        )

    high_risk_id = str(predictions["risk"].idxmax())
    original_retrieve = explain_llm.retrieve
    explain_llm.retrieve = lambda *args, **kwargs: [
        {
            "id": "forced_low_score",
            "mode": "TWF",
            "title": "low score test",
            "text": "test",
            "score": 0.0,
        }
    ]
    try:
        started = time.perf_counter()
        insufficient = explain(high_risk_id, "en")
        insufficient_latency = time.perf_counter() - started
    finally:
        explain_llm.retrieve = original_retrieve

    assert REQUIRED_KEYS <= set(insufficient)
    assert insufficient["_guardrail"] == "insufficient_info"
    assert insufficient["severity"] == "medium"
    assert insufficient_latency < 0.5
    print(
        "insufficient_info en: "
        f"{json.dumps(insufficient, ensure_ascii=True, separators=(',', ':'))} "
        f"latency={insufficient_latency:.4f}s"
    )

    normal = explain(high_risk_id, "en")
    assert REQUIRED_KEYS <= set(normal)
    assert "_guardrail" not in normal
    assert normal["severity"] in {"low", "medium", "high", "critical"}
    retrieved_ids = {document["id"] for document in normal["_retrieval"]}
    assert set(normal["sources"]) <= retrieved_ids
    print(
        "normal en: "
        f"{json.dumps(normal, ensure_ascii=True, separators=(',', ':'))}"
    )

    for handler in explain_llm._get_logger().handlers:
        handler.flush()
    with LOG_PATH.open("r", encoding="utf-8") as handle:
        handle.seek(log_offset)
        new_logs = handle.read()
    assert new_logs.count("guardrail=below_threshold llm_called=False") == 3
    assert "guardrail=insufficient_info llm_called=False" in new_logs
    assert "guardrail=none llm_called=True" in new_logs
    print("Guardrail log assertions: PASS")
    print(
        f"Guardrail latency max: {max(below_latencies + [insufficient_latency]):.4f}s"
    )


if __name__ == "__main__":
    main()
