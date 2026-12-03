import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DATA_PATH = ROOT / "data" / "predictions.csv"
CACHE_PATH = ROOT / "data" / "explanations_cache.json"
THRESHOLD_PATH = ROOT / "models" / "threshold.json"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

load_dotenv(ROOT / ".env", override=False)

LEVELS = {
    "critical": {
        "top_fraction": 0.01,
        "color": "c",
        "labels": {"fr": "Critique", "en": "Critical", "ar": "حرج"},
    },
    "high": {
        "minimum_risk": 0.50,
        "color": "h",
        "labels": {"fr": "Élevé", "en": "High", "ar": "مرتفع"},
    },
    "medium": {
        "minimum_risk": "alert_threshold",
        "color": "h",
        "labels": {"fr": "Moyen", "en": "Medium", "ar": "متوسط"},
    },
    "low": {
        "minimum_risk": 0.0,
        "color": "l",
        "labels": {"fr": "Faible", "en": "Low", "ar": "منخفض"},
    },
}


@lru_cache(maxsize=1)
def alert_threshold():
    with THRESHOLD_PATH.open("r", encoding="utf-8") as handle:
        return float(json.load(handle)["threshold"])


@lru_cache(maxsize=1)
def critical_risk_cutoff():
    risks = pd.to_numeric(pd.read_csv(DATA_PATH)["risk"], errors="raise")
    if risks.empty:
        raise ValueError("Cannot determine critical risk cutoff for an empty fleet")
    top_count = max(1, math.ceil(len(risks) * LEVELS["critical"]["top_fraction"]))
    return float(risks.nlargest(top_count).min())


def level(risk, rank=None, fleet_size=None):
    value = float(risk)
    if not math.isfinite(value):
        return "low"
    if rank is not None and fleet_size is not None:
        top_count = max(1, math.ceil(fleet_size * LEVELS["critical"]["top_fraction"]))
        if rank <= top_count:
            return "critical"
    elif value >= critical_risk_cutoff():
        return "critical"
    if value >= LEVELS["high"]["minimum_risk"]:
        return "high"
    if value >= alert_threshold():
        return "medium"
    return "low"


def classify_risks(risks):
    values = pd.Series(risks)
    ranks = values.rank(method="first", ascending=False)
    fleet_size = len(values)
    return pd.Series(
        [
            level(value, rank, fleet_size)
            for value, rank in zip(values, ranks)
        ],
        index=values.index,
    )


def level_label(risk_level, language):
    return LEVELS[risk_level]["labels"][language]


def level_color(risk_level):
    return LEVELS[risk_level]["color"]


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


def has_cached_explanation(vehicle_id, language):
    if not CACHE_PATH.exists():
        return False
    with CACHE_PATH.open("r", encoding="utf-8") as handle:
        return f"{vehicle_id}|{language}" in json.load(handle)


def explanation_unavailable_reason(vehicle_id, language):
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "none" and not has_cached_explanation(vehicle_id, language):
        return "not_precomputed"
    return None


def _normalize_explanation(result, language):
    if not isinstance(result, dict):
        return None
    defaults = {
        "en": (
            "No failure signal detected",
            "No action required, routine monitoring",
            "Not urgent",
        ),
        "fr": (
            "Aucun signal de panne détecté",
            "Aucune action requise, surveillance habituelle",
            "Aucune urgence",
        ),
        "ar": (
            "لم يتم رصد أي إشارة عطل",
            "لا يلزم أي إجراء، مراقبة اعتيادية",
            "غير مستعجل",
        ),
    }
    fallback_fields = dict(zip(
        ("probable_cause", "recommended_action", "urgency"),
        defaults[language],
    ))
    normalized_fields = {}
    for key, fallback in fallback_fields.items():
        value = result.get(key)
        if value is None or (
            isinstance(value, str)
            and value.strip() in {"", "None", "none", "nan", "NaN"}
        ):
            value = fallback
        if not isinstance(value, str):
            return None
        normalized_fields[key] = value
    severity_code = result.get("severity_code", result.get("severity"))
    severity = result.get("severity_label") or result.get("severity")
    if severity_code in {"low", "medium", "high", "critical"}:
        severity = result.get("severity_label") or _localized_severity_label(
            severity_code, language
        )
    if not isinstance(severity, str):
        return None
    return {
        "severity": severity,
        **normalized_fields,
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
