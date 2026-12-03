import sys
import time

import pandas as pd

sys.path[:0] = [".", "src"]

from backend import ask_fleet, format_risk_pct


QUESTIONS = (
    "Which truck should I inspect first?",
    "Combien d'alertes critiques ?",
    "ما هي الشاحنة التي يجب فحصها أولاً؟",
    "Give me the details of TRK-5395",
    "Is the fleet getting worse?",
    "Quel est le camion avec le risque le plus faible?",
    "Which truck has the lowest risk?",
    "ما هي الشاحنة الأقل خطرا؟",
    "What is the average risk?",
    "Top 3 riskiest trucks",
)
LOWEST_QUESTIONS = {
    "Quel est le camion avec le risque le plus faible?",
    "Which truck has the lowest risk?",
    "ما هي الشاحنة الأقل خطرا؟",
}
predictions = pd.read_csv("data/predictions.csv")
lowest_row = predictions.loc[predictions["risk"].idxmin()]
lowest_id = str(lowest_row["vehicle_id"])
lowest_risk = format_risk_pct(float(lowest_row["risk"]))


for question in QUESTIONS:
    started = time.time()
    answer = ask_fleet(question)
    print(f"Q: {question}\nA: {answer}\nlatency: {time.time() - started:.3f}s\n")
    if question in LOWEST_QUESTIONS:
        passed = lowest_id in answer and lowest_risk in answer
        print(f"{'PASS' if passed else 'FAIL'}: lowest is {lowest_id} at {lowest_risk}")
        assert passed, f"Expected lowest truck {lowest_id} at {lowest_risk}"
