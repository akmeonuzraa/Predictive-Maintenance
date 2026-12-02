from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


KB_DIR = Path("kb")

_vectorizer = None
_document_matrix = None
_documents = None


def load_kb():
    documents = []
    for path in sorted(KB_DIR.glob("*.md")):
        if path.name == "README.md":
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        fields = {}
        for line in lines:
            if ":" in line:
                key, value = line.split(":", 1)
                fields[key.strip()] = value.strip()
        documents.append(
            {
                "id": path.stem,
                "mode": fields.get("Mode de panne", ""),
                "title": lines[0].lstrip("# ").strip() if lines else path.stem,
                "text": "\n".join(lines),
            }
        )
    return documents


def build_index():
    global _vectorizer, _document_matrix, _documents
    if _documents is not None:
        return _vectorizer, _document_matrix, _documents

    _documents = load_kb()
    _vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        token_pattern=r"(?u)\b\w[\w_]*\b",
    )
    _document_matrix = _vectorizer.fit_transform(
        [document["text"] for document in _documents]
    )
    return _vectorizer, _document_matrix, _documents


def build_query(drivers):
    return " ".join(
        f"{name} {direction}"
        for name, direction in drivers
    )


def retrieve(drivers, k=3, min_score=0.0, diverse=True):
    vectorizer, document_matrix, documents = build_index()
    query = build_query(drivers)
    scores = cosine_similarity(
        vectorizer.transform([query]),
        document_matrix,
    )[0]

    ranked = sorted(
        range(len(documents)),
        key=lambda index: (-scores[index], documents[index]["id"]),
    )
    results = []
    seen_modes = set()
    for index in ranked:
        score = float(scores[index])
        if score < min_score:
            continue
        result = dict(documents[index])
        if diverse and result["mode"] in seen_modes:
            continue
        result["score"] = score
        results.append(result)
        seen_modes.add(result["mode"])
        if len(results) >= k:
            break
    return results


def drivers_from_row(row):
    return [
        (row[f"driver_{number}"], row[f"driver_{number}_dir"])
        for number in range(1, 4)
    ]
