import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DATA_PATH = ROOT / "data" / "predictions.csv"
CACHE_PATH = ROOT / "data" / "explanations_cache.json"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

load_dotenv(ROOT / ".env", override=False)


def load_predictions():
    predictions = pd.read_csv(DATA_PATH)
    for index in range(1, 4):
        name_column = f"driver_{index}"
        shap_column = f"driver_{index}_shap"
        if name_column in predictions and shap_column in predictions:
            predictions[name_column] = predictions.apply(
                lambda row: (
                    f"{row[name_column]} (+{float(row[shap_column]):.2f})"
                    if pd.notna(row[name_column]) and pd.notna(row[shap_column])
                    else ""
                ),
                axis=1,
            )
    return predictions


def _localized_severity_label(code, language):
    labels = {
        "fr": {"low": "Faible", "medium": "Moyenne", "high": "Élevée", "critical": "Critique"},
        "en": {"low": "Low", "medium": "Medium", "high": "High", "critical": "Critical"},
        "ar": {"low": "منخفضة", "medium": "متوسطة", "high": "مرتفعة", "critical": "حرجة"},
    }
    return labels.get(language, {}).get(code)


def _normalize_explanation(result, language):
    if not isinstance(result, dict):
        return None
    severity_code = result.get("severity_code", result.get("severity"))
    severity = result.get("severity_label") or result.get("severity")
    if severity_code in {"low", "medium", "high", "critical"}:
        severity = result.get("severity_label") or _localized_severity_label(
            severity_code, language
        )
    if not all(
        isinstance(result.get(key), str)
        for key in ("probable_cause", "recommended_action", "urgency")
    ):
        return None
    if not isinstance(severity, str):
        return None
    return {
        "severity": severity,
        "probable_cause": result["probable_cause"],
        "recommended_action": result["recommended_action"],
        "urgency": result["urgency"],
        "severity_code": severity_code,
        "guardrail": result.get("guardrail", result.get("_guardrail")),
    }


def explain(vehicle_id, language):
    try:
        if language not in {"fr", "en", "ar"}:
            return None
        cache_key = f"{vehicle_id}|{language}"
        if CACHE_PATH.exists():
            import json

            with CACHE_PATH.open("r", encoding="utf-8") as handle:
                cached = json.load(handle)
            if cache_key in cached:
                return _normalize_explanation(cached[cache_key], language)

        if os.getenv("LLM_PROVIDER", "ollama").strip().lower() == "none":
            return None

        from explain_llm import explain as explain_with_llm

        result = explain_with_llm(vehicle_id, language)
        return _normalize_explanation(result, language)
    except Exception:
        return None


def ask_fleet(question):
    try:
        from fleet_chat import (
            REFUSALS,
            _detect_language,
            _fallback_answer,
            _in_scope,
            ask_fleet as ask_with_llm,
            build_facts,
        )

        language = _detect_language(question)
        if os.getenv("LLM_PROVIDER", "ollama").strip().lower() == "none":
            if not _in_scope(question, language):
                return REFUSALS[language]
            return _fallback_answer(question, build_facts(question), language)
        return ask_with_llm(question)
    except Exception:
        return "I can only help with this fleet's data."
