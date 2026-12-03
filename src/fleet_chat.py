import json
import logging
import re
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if __package__:
    from .explain_llm import call_llm, load_predictions
else:
    from explain_llm import call_llm, load_predictions

from backend import (
    LEVELS,
    alert_threshold,
    classify_risks,
    level,
    level_label,
)


LOG_PATH = ROOT / "logs" / "fleet_chat.log"
CRITICAL_RISK_FRACTION = LEVELS["critical"]["top_fraction"]
HIGH_RISK = LEVELS["high"]["minimum_risk"]
ALERT_THRESHOLD = alert_threshold()
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)?%?")
TRUCK_PATTERN = re.compile(r"\bTRK-(\d+)\b", re.IGNORECASE)
_cache = {}
_logger = None

SYSTEM_PROMPT = """You are an assistant for a truck fleet. Answer ONLY from the supplied pandas-computed facts. Never invent trucks, numbers, or causes. If the question is not about this fleet's data, answer in one sentence that you can only help with this fleet data. For fleet questions, answer in 2 to 4 short sentences. Reply in the language of the question (fr, en or ar) unless a language is given. Always cite truck IDs exactly as written in the facts. Use the supplied facts as the only source; do not perform text-to-SQL or infer facts that are not present."""

SCOPE_TERMS = {
    "en": (
        "fleet", "truck", "vehicle", "risk", "failure", "alert", "critical",
        "inspect", "maintenance", "driver", "details", "how many",
    ),
    "fr": (
        "flotte", "camion", "véhicule", "risque", "panne", "alerte", "critique",
        "inspect", "entretien", "conducteur", "détail", "combien",
    ),
    "ar": (
        "أسطول", "الشاحنة", "شاحنة", "مركبة", "مخاطر", "عطل", "أعطال",
        "إنذار", "فحص", "صيانة", "سائق",
    ),
}

REFUSALS = {
    "fr": "Je peux uniquement aider avec les données de cette flotte.",
    "en": "I can only help with this fleet's data.",
    "ar": "يمكنني المساعدة فقط في بيانات هذا الأسطول.",
}

FALLBACKS = {
    "en": {
        "critical": "The fleet has {count} critical-risk trucks.",
        "truck": "{truck} ranks {rank} with a risk of {risk}% ({level}); its top drivers are {drivers}.",
        "top": "Inspect {truck} first: its risk is {risk}%. The fleet has {critical} critical-risk trucks.",
        "summary": "The fleet has {fleet_size} trucks: {critical} critical, {high} high, and {medium} medium risk. The riskiest is {truck} at {risk}%.",
    },
    "fr": {
        "critical": "La flotte compte {count} camions à risque critique.",
        "truck": "{truck} est au rang {rank}, avec un risque de {risk} % ({level}) ; ses principaux facteurs sont {drivers}.",
        "top": "Inspectez d'abord {truck} : son risque est de {risk} %. La flotte compte {critical} camions à risque critique.",
        "summary": "La flotte compte {fleet_size} camions : {critical} à risque critique, {high} élevé et {medium} moyen. Le plus risqué est {truck}, à {risk} %.",
    },
    "ar": {
        "critical": "يوجد في الأسطول {count} شاحنات ذات مخاطر حرجة.",
        "truck": "الشاحنة {truck} في المرتبة {rank} بمخاطر {risk}% ({level})؛ أبرز العوامل: {drivers}.",
        "top": "افحص الشاحنة {truck} أولاً؛ مستوى المخاطر {risk}%. يوجد {critical} شاحنات ذات مخاطر حرجة.",
        "summary": "يضم الأسطول {fleet_size} شاحنة: {critical} حرجة، و{high} مرتفعة، و{medium} متوسطة المخاطر. الأعلى خطراً هي {truck} بنسبة {risk}%.",
    },
}

def _get_logger():
    global _logger
    if _logger is None:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        _logger = logging.getLogger("fleet_chat")
        _logger.setLevel(logging.INFO)
        _logger.propagate = False
        if not _logger.handlers:
            handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            _logger.addHandler(handler)
    return _logger


def _detect_language(question):
    if any("\u0600" <= char <= "\u06ff" for char in question):
        return "ar"
    lowered = question.lower()
    if re.search(
        r"\b(camion|flotte|véhicule|risque|risques|panne|alertes?|critique|"
        r"inspecter|inspectez|entretien|conducteur|détail|combien|quel|quelle|"
        r"dois|premier|première)\b|[éèàçù]",
        lowered,
    ):
        return "fr"
    return "en"


def _risk_level(risk, rank=None, fleet_size=None):
    return level(risk, rank, fleet_size)


def _drivers(row):
    return [
        {
            "name": str(row[f"driver_{index}"]),
            "direction": str(row[f"driver_{index}_dir"]),
        }
        for index in range(1, 4)
    ]


def build_facts(question):
    predictions = load_predictions()
    threshold = ALERT_THRESHOLD
    risk = predictions["risk"]
    risk_levels = classify_risks(risk)
    fleet_size = len(predictions)
    sorted_fleet = predictions.sort_values(
        ["risk"], ascending=False, kind="stable"
    )
    top10 = sorted_fleet.head(10)
    top50 = sorted_fleet.head(50)

    driver_counts = (
        top50[[f"driver_{index}" for index in range(1, 4)]]
        .stack()
        .value_counts()
        .rename_axis("driver")
        .reset_index(name="count")
        .sort_values(["count", "driver"], ascending=[False, True], kind="stable")
    )
    most_frequent = (
        {"name": str(driver_counts.iloc[0]["driver"]), "count": int(driver_counts.iloc[0]["count"])}
        if not driver_counts.empty
        else {"name": "—", "count": 0}
    )

    facts = {
        "fleet_size": fleet_size,
        "critical_risk_top_fraction_pct": CRITICAL_RISK_FRACTION * 100,
        "high_risk_threshold_pct": HIGH_RISK * 100,
        "model_alert_threshold_pct": round(threshold * 100, 4),
        "n_critical": int((risk_levels == "critical").sum()),
        "n_high": int((risk_levels == "high").sum()),
        "n_medium": int((risk_levels == "medium").sum()),
        "n_low": int((risk_levels == "low").sum()),
        "level_counts": {
            name: int((risk_levels == name).sum()) for name in LEVELS
        },
        "n_model_alerts": int((risk >= threshold).sum()),
        "mean_risk_pct": round(float(risk.mean() * 100), 3),
        "riskiest_trucks": [
            {
                "vehicle_id": str(vehicle_id),
                "risk_pct": round(float(row["risk"] * 100), 3),
                "drivers": _drivers(row),
            }
            for vehicle_id, row in top10.iterrows()
        ],
        "top50_most_frequent_driver": most_frequent,
        "top_risk_sample_size": 50,
    }

    requested = TRUCK_PATTERN.search(question)
    if requested:
        requested_number = int(requested.group(1))
        numeric_ids = predictions.index.to_series().str.extract(
            r"(?i)^TRK-(\d+)$", expand=False
        )
        matches = numeric_ids.astype("int64", errors="ignore") == requested_number
        if matches.any():
            canonical_id = str(predictions.index[matches.to_numpy()][0])
            row = predictions.loc[canonical_id]
            rank = int(risk.rank(method="first", ascending=False).loc[canonical_id])
            raw_level = _risk_level(float(row["risk"]), rank, fleet_size)
            facts["truck_lookup"] = {
                "requested_id": requested.group(0),
                "exists": True,
                "vehicle_id": canonical_id,
                "risk_pct": round(float(row["risk"] * 100), 3),
                "rank": rank,
                "level": level_label(raw_level, "en"),
                "drivers": _drivers(row),
            }
        else:
            facts["truck_lookup"] = {
                "requested_id": requested.group(0),
                "exists": False,
            }
    return facts


def _in_scope(question, language):
    if TRUCK_PATTERN.search(question):
        return True
    lowered = question.lower()
    return any(term in lowered for lang_terms in SCOPE_TERMS.values() for term in lang_terms)


def _number_value(token):
    try:
        return Decimal(token.rstrip("%").replace(",", ".")).normalize()
    except InvalidOperation:
        return None


def _allowed_numbers(facts):
    encoded = json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
    allowed = {
        value
        for match in NUMBER_PATTERN.findall(encoded)
        if (value := _number_value(match)) is not None
    }
    for key in ("critical_risk_top_fraction_pct", "high_risk_threshold_pct",
                "model_alert_threshold_pct", "mean_risk_pct"):
        value = _number_value(str(facts[key]))
        if value is not None:
            allowed.add((value / Decimal(100)).normalize())
    allowed.update(Decimal(rank) for rank in range(1, 11))
    return allowed


def _has_only_fact_numbers(answer, facts):
    allowed = _allowed_numbers(facts)
    return all(
        (value := _number_value(number)) is not None and value in allowed
        for number in NUMBER_PATTERN.findall(answer)
    )


def _matches_language(answer, language):
    if answer.lstrip().startswith(("{", "[")):
        return False
    has_arabic = any("\u0600" <= char <= "\u06ff" for char in answer)
    french_markers = re.search(
        r"\b(camion|flotte|risque|risques|panne|alertes?|inspecter|"
        r"inspectez|il y a|je vous|la flotte|en premier|dans les)\b|[éèàçù]",
        answer.lower(),
    )
    if language == "ar":
        return has_arabic and not french_markers
    if has_arabic:
        return False
    return not french_markers if language == "en" else bool(french_markers)


def _matches_key_facts(answer, question, facts, language):
    if not _matches_language(answer, language):
        return False
    lowered = question.lower()
    if "truck_lookup" in facts and facts["truck_lookup"]["exists"]:
        lookup = facts["truck_lookup"]
        required = [
            lookup["vehicle_id"],
            str(lookup["risk_pct"]),
            str(lookup["rank"]),
            *(
                value
                for driver in lookup["drivers"]
                for value in (driver["name"], driver["direction"])
            ),
        ]
        return all(value.lower() in answer.lower() for value in required)

    asks_first = any(
        term in lowered
        for term in ("inspect", "inspecter", "en premier", "أولاً", "أولا")
    )
    if asks_first:
        top_id = facts["riskiest_trucks"][0]["vehicle_id"]
        first_sentence = re.split(r"[.!?؟]", answer, maxsplit=1)[0]
        mentioned = TRUCK_PATTERN.findall(first_sentence)
        if not mentioned or f"TRK-{mentioned[0]}".upper() != top_id.upper():
            return False

    asks_critical_count = any(
        term in lowered
        for term in ("critical", "critique", "alertes critiques", "الحرجة", "حرجة")
    )
    if asks_critical_count and str(facts["n_critical"]) not in answer:
        return False
    return True


def _fallback_answer(question, facts, language):
    templates = FALLBACKS[language]
    lookup = facts.get("truck_lookup")
    lowered = question.lower()
    if lookup and not lookup["exists"]:
        if language == "fr":
            return f"Le camion {lookup['requested_id']} n'existe pas dans les données de cette flotte."
        if language == "ar":
            return f"الشاحنة {lookup['requested_id']} غير موجودة في بيانات هذا الأسطول."
        return f"Truck {lookup['requested_id']} does not exist in this fleet's data."
    if lookup and lookup["exists"]:
        driver_text = ", ".join(
            f"{driver['name']} {driver['direction']}" for driver in lookup["drivers"]
        )
        return templates["truck"].format(
            truck=lookup["vehicle_id"],
            rank=lookup["rank"],
            risk=lookup["risk_pct"],
            level=level_label(
                _risk_level(
                    lookup["risk_pct"] / 100,
                    lookup["rank"],
                    facts["fleet_size"],
                ),
                language,
            ),
            drivers=driver_text,
        )
    if any(term in lowered for term in ("critical", "critique", "حرجة", "حرج")):
        return templates["critical"].format(count=facts["n_critical"])
    return _summary_answer(facts, language)


def _summary_answer(facts, language):
    templates = FALLBACKS[language]
    top = facts["riskiest_trucks"][0]
    return templates["summary"].format(
        fleet_size=facts["fleet_size"],
        critical=facts["n_critical"],
        high=facts["n_high"],
        medium=facts["n_medium"],
        truck=top["vehicle_id"],
        risk=top["risk_pct"],
    )


def _deterministic_answer(question, facts, language):
    normalized = question.lower().strip()
    if TRUCK_PATTERN.search(normalized):
        return _fallback_answer(question, facts, language)
    if any(term in normalized for term in (
        "first", "highest", "riskiest", "premier", "plus risqué", "أولا", "أولاً", "الأخطر"
    )):
        top = facts["riskiest_trucks"][0]
        return FALLBACKS[language]["top"].format(
            truck=top["vehicle_id"],
            risk=top["risk_pct"],
            critical=facts["n_critical"],
        )
    if (
        any(term in normalized for term in ("critical", "critique", "حرج"))
        and any(term in normalized for term in ("how many", "count", "number", "combien", "nombre", "كم"))
    ):
        return FALLBACKS[language]["critical"].format(count=facts["n_critical"])
    if any(term in normalized for term in ("summary", "overview", "résumé", "resume", "ملخص")):
        return _summary_answer(facts, language)
    return None


def ask_fleet(question, language=None) -> str:
    started = time.perf_counter()
    question = str(question or "").strip()
    normalized = question.lower()
    resolved_language = _detect_language(question)
    if resolved_language not in {"fr", "en", "ar"}:
        raise ValueError("language must be 'fr', 'en', or 'ar'")
    cache_key = (normalized, resolved_language)
    cached = _cache.get(cache_key)
    if cached is not None:
        _get_logger().info(
            "question=%r language=%s path=fast latency_seconds=%.4f "
            "guard_triggered=False llm_called=False cache_hit=True",
            question,
            resolved_language,
            time.perf_counter() - started,
        )
        return cached

    guard_triggered = False
    llm_called = False
    path = "fast"

    try:
        facts = build_facts(question)
        answer = _deterministic_answer(question, facts, resolved_language)
        if answer is None:
            path = "llm"
            payload = json.dumps(
                {"question": question, "language": resolved_language, "facts": facts},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            try:
                llm_called = True
                answer = call_llm(
                    SYSTEM_PROMPT,
                    [{"role": "user", "content": payload}],
                    num_predict=150,
                    structured=False,
                    timeout=30,
                ).strip()
                if (
                    not answer
                    or not _has_only_fact_numbers(answer, facts)
                    or not _matches_key_facts(
                        answer, question, facts, resolved_language
                    )
                ):
                    guard_triggered = True
                    answer = _fallback_answer(question, facts, resolved_language)
            except Exception:
                guard_triggered = True
                _get_logger().exception(
                    "Fleet chat LLM failed; using facts-only template"
                )
                answer = _summary_answer(facts, resolved_language)

        if not answer:
            answer = _summary_answer(facts, resolved_language)
        _cache[cache_key] = answer
        return answer
    finally:
        _get_logger().info(
            "question=%r language=%s path=%s latency_seconds=%.4f guard_triggered=%s "
            "llm_called=%s cache_hit=False",
            question,
            resolved_language,
            path,
            time.perf_counter() - started,
            guard_triggered,
            llm_called,
        )
