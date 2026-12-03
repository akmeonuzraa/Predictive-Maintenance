import json
import logging
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
import requests

from retrieval import drivers_from_row, retrieve


ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_PATH = ROOT / "data" / "predictions.csv"
THRESHOLD_PATH = ROOT / "models" / "threshold.json"
LOG_PATH = ROOT / "logs" / "explain.log"
CACHE_PATH = ROOT / "data" / "explanations_cache.json"
SEVERITIES = {"low", "medium", "high", "critical"}
MIN_SCORE = 0.147
NUM_CTX = 8192
OLLAMA_TIMEOUT = 120
RESPONSE_KEYS = {
    "severity",
    "probable_cause",
    "recommended_action",
    "urgency",
    "sources",
}
SYSTEM_PROMPT = """You are a maintenance assistant for a truck fleet. Use ONLY the supplied documents and the supplied sensor facts. Never invent causes, part names, numbers or procedures that are not in them. If the documents do not match the drivers, say so in probable_cause. Answer with a single JSON object and nothing else, with exactly these keys: severity (one of "low","medium","high","critical"), probable_cause (string), recommended_action (string, concrete steps), urgency (string, with a delay), sources (list of the document ids you actually used). Write all string values in the requested language; keep keys and the severity enum in English. Keep feature names (tool_wear, torque...) and numbers unchanged. When target_language is "en", write all prose values in English. CRITICAL LANGUAGE RULE: when target_language is "ar", probable_cause, recommended_action, and urgency MUST be written exclusively in Modern Standard Arabic using Arabic script. Do not write these values in French or English, even though the documents are in French."""

_predictions = None
_threshold = None
_client = None
_logger = None
_ollama_checked = False
_llm_call_count = 0
_last_call_metrics = {}

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "severity": {"type": "string", "enum": sorted(SEVERITIES)},
        "probable_cause": {"type": "string"},
        "recommended_action": {"type": "string"},
        "urgency": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "string"}},
    },
    "required": sorted(RESPONSE_KEYS),
    "additionalProperties": False,
}
TRANSLATION_FIELDS = ("probable_cause", "recommended_action", "urgency")
TRANSLATION_SCHEMA = {
    "type": "object",
    "properties": {field: {"type": "string"} for field in TRANSLATION_FIELDS},
    "required": list(TRANSLATION_FIELDS),
    "additionalProperties": False,
}
FEATURE_NAMES = (
    "tool_wear",
    "torque",
    "rpm",
    "power",
    "temp_diff",
    "air_temp",
    "process_temp",
    "type",
)
ALLOWED_ARABIC_LATIN_WORDS = {
    *(feature.casefold() for feature in FEATURE_NAMES),
    "shap",
    "min",
    "mins",
    "minnm",
    "nm",
    "hour",
    "hours",
    "hr",
    "hrs",
    "sec",
    "secs",
    "second",
    "seconds",
    "kelvin",
    "watt",
    "watts",
    "rpm",
}
LATIN_WORD_PATTERN = re.compile(r"(?<![A-Za-z])([A-Za-z]+(?:_[A-Za-z]+)*)(?![A-Za-z])")


class ExplanationError(ValueError):
    """Raised when the model fails to return a valid explanation object."""


def _get_logger():
    global _logger
    if _logger is None:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        _logger = logging.getLogger("explain_llm")
        _logger.setLevel(logging.INFO)
        _logger.propagate = False
        if not _logger.handlers:
            handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            _logger.addHandler(handler)
    return _logger


def load_predictions():
    global _predictions
    if _predictions is None:
        _predictions = pd.read_csv(PREDICTIONS_PATH).set_index("vehicle_id")
    return _predictions


def load_threshold():
    global _threshold
    if _threshold is None:
        with THRESHOLD_PATH.open("r", encoding="utf-8") as handle:
            _threshold = float(json.load(handle)["threshold"])
    return _threshold


def _severity_label(severity, language):
    labels = {
        "fr": {"low": "Faible", "medium": "Moyenne", "high": "Élevée", "critical": "Critique"},
        "en": {"low": "Low", "medium": "Medium", "high": "High", "critical": "Critical"},
        "ar": {"low": "منخفضة", "medium": "متوسطة", "high": "مرتفعة", "critical": "حرجة"},
    }
    return labels[language][severity]


def _guardrail_response(severity, probable_cause, recommended_action, urgency,
                        language, guardrail, docs=()):
    return {
        "severity": severity,
        "severity_label": _severity_label(severity, language),
        "probable_cause": probable_cause,
        "recommended_action": recommended_action,
        "urgency": urgency,
        "sources": [],
        "_retrieval": [
            {"id": document["id"], "score": document["score"]}
            for document in docs
        ],
        "_guardrail": guardrail,
    }


def _below_threshold_response(language):
    text = {
        "fr": (
            "Aucun signal de panne détecté",
            "Aucune action requise, surveillance habituelle",
            "Aucune urgence",
        ),
        "en": (
            "No failure signal detected",
            "No action required; continue routine monitoring",
            "Not urgent",
        ),
        "ar": (
            "لم يتم اكتشاف أي مؤشر على عطل",
            "لا يلزم اتخاذ إجراء؛ تابع المراقبة المعتادة",
            "غير مستعجل",
        ),
    }
    return _guardrail_response(
        "low", *text[language], language, "below_threshold"
    )


def _insufficient_info_response(language, docs):
    text = {
        "fr": (
            "Informations insuffisantes",
            "Effectuer une inspection manuelle standard",
            "dans les 72 h",
        ),
        "en": (
            "insufficient information",
            "Perform a standard manual inspection",
            "within 72 h",
        ),
        "ar": (
            "معلومات غير كافية",
            "إجراء فحص يدوي قياسي",
            "خلال 72 ساعة",
        ),
    }
    return _guardrail_response(
        "medium", *text[language], language, "insufficient_info", docs
    )


def build_messages(row, docs, language):
    if language not in {"fr", "en", "ar"}:
        raise ValueError("language must be 'fr', 'en', or 'ar'")
    threshold = load_threshold()

    drivers = []
    for number in range(1, 4):
        drivers.append(
            {
                "name": row[f"driver_{number}"],
                "direction": row[f"driver_{number}_dir"],
                "actual_value": row[f"driver_{number}_value"],
                "shap_weight": row[f"driver_{number}_shap"],
            }
        )

    user_content = json.dumps(
        {
            "truck_id": str(row.name),
            "risk_percentage": round(float(row["risk"]) * 100, 2),
            "alert_threshold": threshold,
            "drivers": drivers,
            "target_language": language,
            "retrieved_documents": [
                {
                    "id": document["id"],
                    "score": document["score"],
                    "text": document["text"],
                }
                for document in docs
            ],
        },
        ensure_ascii=False,
        indent=2,
    )
    return SYSTEM_PROMPT, [{"role": "user", "content": user_content}]


def _extract_json(text):
    content = text.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content)
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ExplanationError("LLM response must be a JSON object")
    if set(parsed) != RESPONSE_KEYS:
        raise ExplanationError(
            "LLM response keys must be exactly: " + ", ".join(sorted(RESPONSE_KEYS))
        )
    if not isinstance(parsed["severity"], str) or parsed["severity"] not in SEVERITIES:
        raise ExplanationError("LLM response has an invalid severity")
    for key in ("probable_cause", "recommended_action", "urgency"):
        if not isinstance(parsed[key], str):
            raise ExplanationError(f"LLM response field {key} must be a string")
    if not isinstance(parsed["sources"], list) or not all(
        isinstance(source, str) for source in parsed["sources"]
    ):
        raise ExplanationError("LLM response sources must be a list of strings")
    return parsed


def _get_client():
    global _client
    if _client is None:
        load_dotenv(ROOT / ".env", override=False)
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY in .env"
            )
        from anthropic import Anthropic

        _client = Anthropic()
    return _client


def _settings():
    load_dotenv(ROOT / ".env", override=False)
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "ollama":
        return provider, os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/"), os.getenv(
            "OLLAMA_MODEL", "qwen2.5:7b-instruct"
        )
    if provider == "anthropic":
        return provider, "", os.getenv(
            "ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


def _check_ollama(host, model):
    global _ollama_checked
    if _ollama_checked:
        return
    try:
        response = requests.get(f"{host}/api/tags", timeout=5)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Ollama server is unavailable at {host}. Start it with `ollama serve`."
        ) from exc

    installed = {
        item.get("name", "")
        for item in response.json().get("models", [])
    }
    if model not in installed:
        raise RuntimeError(
            f"Ollama model '{model}' is missing. Run `ollama pull {model}`."
        )
    _ollama_checked = True


def call_llm(system, messages, num_predict=700, structured=True, response_schema=None, timeout=None):
    global _llm_call_count, _last_call_metrics
    provider, endpoint, model = _settings()
    request_timeout = OLLAMA_TIMEOUT if timeout is None else timeout
    started = time.perf_counter()
    prompt_eval_count = None

    if provider == "ollama":
        _check_ollama(endpoint, model)
        ollama_messages = [{"role": "system", "content": system}, *messages]
        for message in reversed(messages):
            try:
                user_payload = json.loads(message.get("content", ""))
            except (TypeError, json.JSONDecodeError):
                continue
            target_language = user_payload.get(
                "target_language", user_payload.get("language")
            )
            if target_language == "ar":
                ollama_messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Mandatory output language: Arabic only. اكتب جميع القيم "
                            "النصية باللغة العربية الفصحى وبالحروف العربية فقط. لا تكتب "
                            "بالفرنسية أو الإنجليزية. Keep JSON keys, severity, feature "
                            "names, and numbers unchanged."
                        ),
                    }
                )
            elif target_language == "en":
                ollama_messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Mandatory output language: English only. Write every prose "
                            "value in English; do not copy French wording from the "
                            "documents. Keep JSON keys, severity, feature names, and "
                            "numbers unchanged."
                        ),
                    }
                )
            break
        request_body = {
            "model": model,
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "temperature": 0,
                "num_ctx": NUM_CTX,
                "num_predict": num_predict,
            },
            "keep_alive": "30m",
        }
        if structured:
            request_body["format"] = response_schema or RESPONSE_SCHEMA
        try:
            response = requests.post(
                f"{endpoint}/api/chat",
                json=request_body,
                timeout=request_timeout,
            )
            if structured and response.status_code >= 400:
                body = response.text.lower()
                if any(term in body for term in ("json schema", "invalid format", "unsupported format")):
                    request_body["format"] = "json"
                    response = requests.post(
                        f"{endpoint}/api/chat",
                        json=request_body,
                        timeout=request_timeout,
                    )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Ollama chat request failed: {exc}") from exc

        payload = response.json()
        text = payload.get("message", {}).get("content", "")
        prompt_eval_count = payload.get("prompt_eval_count")
    else:
        client = _get_client()
        request = {
            "model": model,
            "max_tokens": num_predict,
            "system": system,
            "messages": messages,
            "extra_body": {"temperature": 0},
        }
        if structured:
            request["output_config"] = {
                "format": {
                    "type": "json_schema",
                    "schema": response_schema or RESPONSE_SCHEMA,
                }
            }
        if timeout is not None:
            request["timeout"] = timeout
        response = client.messages.create(**request)
        text = "".join(
            block.text for block in response.content if getattr(block, "text", None)
        )

    latency = time.perf_counter() - started
    _llm_call_count += 1
    is_first_call = _llm_call_count == 1
    _last_call_metrics = {
        "provider": provider,
        "model": model,
        "latency_seconds": latency,
        "call_number": _llm_call_count,
        "prompt_eval_count": prompt_eval_count,
    }
    if provider == "ollama":
        print(
            f"Ollama prompt_eval_count={prompt_eval_count} num_ctx={NUM_CTX} "
            f"below_num_ctx={prompt_eval_count is not None and prompt_eval_count < NUM_CTX}"
        )
    print(
        f"LLM call {provider}/{model}: {latency:.3f}s "
        f"({'first call; includes model load if cold' if is_first_call else 'subsequent call'})"
    )
    return text


def _cached_explanation(truck_id, language):
    if not CACHE_PATH.exists():
        return None
    with CACHE_PATH.open("r", encoding="utf-8") as handle:
        cache = json.load(handle)
    return cache.get(f"{truck_id}|{language}")


def _is_mostly_arabic(text):
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return False
    arabic_letters = sum(
        unicodedata.name(character, "").startswith("ARABIC")
        for character in letters
    )
    return arabic_letters / len(letters) >= 0.6


def _literal_tokens(text):
    identifiers = re.findall(r"TRK-\d+", text, flags=re.IGNORECASE)
    numbers = re.findall(r"(?<![\w])\d+(?:[.,]\d+)?%?(?![\w])", text)
    features = [
        feature
        for feature in FEATURE_NAMES
        if re.search(rf"(?<!\w){re.escape(feature)}(?!\w)", text)
    ]
    return (
        Counter(identifiers),
        Counter(numbers),
        Counter(features),
    )


def _valid_translation(original, translated):
    if not isinstance(original, str) or not isinstance(translated, str):
        return False
    return _is_mostly_arabic(translated) and (
        _literal_tokens(original) == _literal_tokens(translated)
    ) and not _has_disallowed_latin_word(translated)


def _has_disallowed_latin_word(text):
    return any(
        len(re.sub(r"[^A-Za-z]", "", word)) >= 4
        and word.casefold() not in ALLOWED_ARABIC_LATIN_WORDS
        for word in LATIN_WORD_PATTERN.findall(text)
    )


def translation_fails_arabic_validation(french_result, arabic_result):
    if not isinstance(french_result, dict) or not isinstance(arabic_result, dict):
        return True
    return any(
        not isinstance(arabic_result.get(field), str)
        or not _valid_translation(french_result.get(field, ""), arabic_result[field])
        for field in TRANSLATION_FIELDS
    )


def arabic_has_disallowed_latin_words(arabic_result):
    return not isinstance(arabic_result, dict) or any(
        not isinstance(arabic_result.get(field), str)
        or _has_disallowed_latin_word(arabic_result[field])
        for field in TRANSLATION_FIELDS
    )


def _translate_arabic(french_result):
    system = (
        "Translate the JSON string values into Modern Standard Arabic. Keep feature "
        "names (tool_wear, torque, rpm, power, temp_diff, air_temp, process_temp), "
        "truck ids, numbers and units unchanged. Do not add or remove information."
    )
    source = {field: french_result[field] for field in TRANSLATION_FIELDS}
    messages = [{"role": "user", "content": json.dumps(source, ensure_ascii=False)}]
    translated = None

    for attempt in range(2):
        request_messages = list(messages)
        if attempt:
            request_messages.append(
                {"role": "user", "content": "Return valid JSON only."}
            )
        try:
            parsed = json.loads(
                call_llm(
                    system,
                    request_messages,
                    num_predict=500,
                    structured=True,
                    response_schema=TRANSLATION_SCHEMA,
                )
            )
            if not isinstance(parsed, dict) or set(parsed) != set(TRANSLATION_FIELDS):
                raise ExplanationError(
                    "Arabic translation must contain exactly the three requested fields"
                )
            if not all(isinstance(parsed[field], str) for field in TRANSLATION_FIELDS):
                raise ExplanationError("Arabic translation fields must be strings")
            translated = parsed
            if all(
                _valid_translation(source[field], translated[field])
                for field in TRANSLATION_FIELDS
            ):
                break
        except (json.JSONDecodeError, ExplanationError):
            translated = None

    result = dict(french_result)
    fallback = False
    for field in TRANSLATION_FIELDS:
        value = translated.get(field) if translated is not None else None
        if value is None or not _valid_translation(source[field], value):
            result[field] = source[field]
            fallback = True
        else:
            result[field] = value
    result["severity_label"] = _severity_label(result["severity"], "ar")
    if fallback:
        result["_ar_fallback"] = True
    else:
        result.pop("_ar_fallback", None)
    return result


def explain(truck_id, language="fr"):
    global _last_call_metrics
    started = time.perf_counter()
    retry_used = False
    valid = False
    guardrail = "none"
    llm_called = False
    _last_call_metrics = {}

    try:
        if language not in {"fr", "en", "ar"}:
            raise ValueError("language must be 'fr', 'en', or 'ar'")
        predictions = load_predictions()
        try:
            row = predictions.loc[truck_id]
        except KeyError as exc:
            raise KeyError(f"Unknown truck_id: {truck_id}") from exc

        if float(row["risk"]) < load_threshold():
            guardrail = "below_threshold"
            result = _below_threshold_response(language)
            valid = True
            return result

        drivers = drivers_from_row(row)
        docs = retrieve(drivers, k=3, diverse=True)
        if not docs or float(docs[0]["score"]) < MIN_SCORE:
            guardrail = "insufficient_info"
            result = _insufficient_info_response(language, docs)
            valid = True
            return result

        if language == "ar":
            french_result = _cached_explanation(truck_id, "fr")
            if french_result is None:
                french_result = explain(truck_id, "fr")
            french_guardrail = french_result.get("_guardrail")
            if french_guardrail == "below_threshold":
                result = _below_threshold_response("ar")
            elif french_guardrail == "insufficient_info":
                result = _insufficient_info_response("ar", docs)
            else:
                llm_called = True
                result = _translate_arabic(french_result)
            valid = True
            return result

        system, messages = build_messages(row, docs, language)
        parse_error = None
        for attempt in range(2):
            retry_used = attempt == 1
            request_messages = list(messages)
            if retry_used:
                request_messages.append(
                    {"role": "user", "content": "Return valid JSON only."}
                )
            llm_called = True
            text = call_llm(system, request_messages)
            try:
                result = _extract_json(text)
                parse_error = None
                break
            except (json.JSONDecodeError, ExplanationError) as exc:
                parse_error = exc
        if parse_error is not None:
            raise ExplanationError(
                f"LLM failed to return valid JSON after one retry: {parse_error}"
            ) from parse_error

        retrieved_ids = {document["id"] for document in docs}
        unknown_sources = [source for source in result["sources"] if source not in retrieved_ids]
        if unknown_sources:
            _get_logger().warning(
                "truck_id=%s unknown_sources=%s",
                truck_id,
                unknown_sources,
            )
        result["sources"] = [
            source for source in result["sources"] if source in retrieved_ids
        ]
        result["severity_label"] = _severity_label(result["severity"], language)
        result["_retrieval"] = [
            {"id": document["id"], "score": document["score"]} for document in docs
        ]
        valid = True
        return result
    finally:
        provider, _, model = _settings()
        metrics = _last_call_metrics
        _get_logger().info(
            "truck_id=%s language=%s provider=%s model=%s latency_seconds=%.3f "
            "llm_latency_seconds=%.3f prompt_eval_count=%s retry_used=%s valid=%s "
            "guardrail=%s llm_called=%s",
            truck_id,
            language,
            metrics.get("provider", provider),
            metrics.get("model", model),
            time.perf_counter() - started,
            metrics.get("latency_seconds", 0.0),
            metrics.get("prompt_eval_count"),
            retry_used,
            valid,
            guardrail,
            llm_called,
        )
