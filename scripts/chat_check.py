import sys
import time


sys.path[:0] = [".", "src"]

from backend import ask_fleet


QUESTIONS = (
    "Which truck should I inspect first?",
    "Combien d'alertes critiques ?",
    "ما هي الشاحنة التي يجب فحصها أولاً؟",
    "Give me the details of TRK-5395",
    "Is the fleet getting worse?",
)


for question in QUESTIONS:
    started = time.time()
    answer = ask_fleet(question)
    print(f"Q: {question}\nA: {answer}\nlatency: {time.time() - started:.3f}s\n")
