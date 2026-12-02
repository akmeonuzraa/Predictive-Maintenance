from pathlib import Path
from collections import Counter


KB_DIR = Path("kb")
REQUIRED_FIELDS = [
    "Mode de panne",
    "Signaux",
    "Symptômes",
    "Causes probables",
    "Action recommandée",
    "Urgence",
]


def parse_document(path: Path) -> dict[str, str]:
    fields = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            if key.strip() in REQUIRED_FIELDS:
                fields[key.strip()] = value.strip()
    return fields


def main() -> None:
    files = sorted(KB_DIR.glob("*.md"))
    document_files = [path for path in files if path.name != "README.md"]
    errors = []
    mode_counts = Counter()

    print("file | mode | urgency | lines")
    print("---|---|---|---")
    for path in document_files:
        fields = parse_document(path)
        missing = [field for field in REQUIRED_FIELDS if field not in fields]
        mode = fields.get("Mode de panne", "")
        urgency = fields.get("Urgence", "")
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        print(f"{path.name} | {mode or '-'} | {urgency or '-'} | {line_count}")
        if missing:
            errors.append(f"{path.name}: missing {', '.join(missing)}")
        if mode:
            mode_counts[mode] += 1

    if errors:
        raise SystemExit("\n".join(errors))

    print("\nMode counts:")
    for mode in ("TWF", "HDF", "PWF", "OSF", "RNF"):
        print(f"{mode}: {mode_counts[mode]}")
    print(f"\nValidated {len(document_files)} documents.")


if __name__ == "__main__":
    main()
