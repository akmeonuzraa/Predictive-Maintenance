import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "data" / "explanations_cache.json"
DEFAULTS = {
    "en": {
        "probable_cause": "No failure signal detected",
        "recommended_action": "No action required, routine monitoring",
        "urgency": "Not urgent",
    },
    "fr": {
        "probable_cause": "Aucun signal de panne détecté",
        "recommended_action": "Aucune action requise, surveillance habituelle",
        "urgency": "Aucune urgence",
    },
    "ar": {
        "probable_cause": "لم يتم رصد أي إشارة عطل",
        "recommended_action": "لا يلزم أي إجراء، مراقبة اعتيادية",
        "urgency": "غير مستعجل",
    },
}
INVALID_VALUES = {"", "none", "nan"}


def main():
    with CACHE_PATH.open("r", encoding="utf-8") as handle:
        cache = json.load(handle)

    patched = []
    for key, explanation in cache.items():
        language = key.rsplit("|", 1)[-1]
        if language not in DEFAULTS or not isinstance(explanation, dict):
            continue
        fields = []
        for field, fallback in DEFAULTS[language].items():
            value = explanation.get(field)
            if value is None or (
                isinstance(value, str) and value.strip().casefold() in INVALID_VALUES
            ):
                explanation[field] = fallback
                fields.append(field)
        if fields:
            patched.append(f"{key}: {', '.join(fields)}")

    CACHE_PATH.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\n".join(patched) if patched else "No cache entries required patching.")


if __name__ == "__main__":
    main()
