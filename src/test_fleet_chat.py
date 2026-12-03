import time

import pandas as pd

import fleet_chat
from fleet_chat import _detect_language, _matches_language, ask_fleet, build_facts
from backend import classify_risks
from explain_llm import load_predictions


QUESTIONS = [
    "Which truck should I inspect first?",
    "How many critical alerts?",
    "Quel camion dois-je inspecter en premier ?",
    "Combien d'alertes critiques ?",
    "Give me the details of TRK-5395",
    "ما هي الشاحنة التي يجب فحصها أولاً؟",
    "What's the weather in Agadir?",
]


def main() -> None:
    predictions = load_predictions()
    assert _detect_language(QUESTIONS[0]) == "en"
    assert _detect_language(QUESTIONS[2]) == "fr"
    assert _detect_language(QUESTIONS[5]) == "ar"
    highest_risk_id = str(predictions["risk"].idxmax())
    critical_count = int((classify_risks(predictions["risk"]) == "critical").sum())

    for question in QUESTIONS:
        started = time.perf_counter()
        answer = ask_fleet(question)
        latency = time.perf_counter() - started
        assert _matches_language(answer, _detect_language(question)), (
            f"Answer did not match language for: {question}"
        )
        print(f"Q: {question}\nA: {answer}\nlatency: {latency:.3f}s\n")

    first_answer = ask_fleet(QUESTIONS[0])
    assert highest_risk_id in first_answer
    critical_answer = ask_fleet(QUESTIONS[1])
    assert str(critical_count) in critical_answer

    facts = build_facts("Give me the details of TRK-5395")
    truck = facts["truck_lookup"]
    actual = predictions.loc[truck["vehicle_id"]]
    assert truck["risk_pct"] == round(float(actual["risk"] * 100), 3)
    assert truck["rank"] == int(predictions["risk"].rank(method="first", ascending=False).loc[truck["vehicle_id"]])
    assert truck["drivers"][0]["name"] == actual["driver_1"]
    details_answer = ask_fleet(QUESTIONS[4])
    assert "TRK-5395" in details_answer
    assert str(truck["risk_pct"]) in details_answer
    assert str(truck["rank"]) in details_answer
    for driver in truck["drivers"]:
        assert driver["name"] in details_answer
        assert driver["direction"] in details_answer

    refusal = ask_fleet(QUESTIONS[6])
    assert refusal == fleet_chat.REFUSALS["en"]
    assert "TRK-" not in refusal

    original_call = fleet_chat.call_llm
    fleet_chat._cache.clear()
    fleet_chat.call_llm = lambda *args, **kwargs: (
        "Truck TRK-5395 has 1234567 unknown failures."
    )
    try:
        guarded = ask_fleet("Give me a summary of fleet risk", language="en")
    finally:
        fleet_chat.call_llm = original_call
    assert guarded.startswith(f"Inspect {highest_risk_id} first")
    assert "1234567" not in guarded
    print(f"Number-guard fallback: {guarded}")


if __name__ == "__main__":
    main()
