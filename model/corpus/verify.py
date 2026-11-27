import argparse
from pathlib import Path

from .build import Summary
from .io import formulas, normalize_formula, normalize_text, read_rows, save_json, sha256, valid_row


def verify(corpus, closed):
    import json

    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    split_files = {"closed": closed, **{key: corpus / f"{key}.jsonl"
                   for key in ("train", "validation", "synthetic_test")}}
    seen = {name: {} for name in ("id", "family", "text", "formula")}
    results = {}
    for split, path in split_files.items():
        expected = manifest["files"][split]
        if sha256(path) != expected["sha256"]:
            raise ValueError(f"Hash mismatch for {path}")
        summary = Summary()
        prefixes = {int(size): Summary() for size in expected.get("prefixes", {})}
        for count, row in enumerate(read_rows(path), 1):
            if not valid_row(row):
                raise ValueError(f"Invalid row in {path}: {row!r}")
            if split != "closed":
                family = manifest["family_split"][split].get(row["family_id"])
                if family != {key: row[key] for key in ("topic", "difficulty")}:
                    raise ValueError(f"Invalid family assignment: {row['id']}")
            keys = {
                "id": [row["id"]],
                "family": [row["family_id"]],
                "text": [normalize_text(row["text"])],
                "formula": map(normalize_formula, formulas(row)),
            }
            for kind, values in keys.items():
                for value in values:
                    if kind in {"id", "text"} and value in seen[kind]:
                        raise ValueError(f"Duplicate {kind}: {row['id']} and {seen[kind][value]}")
                    previous = seen[kind].setdefault(value, split)
                    if previous != split:
                        raise ValueError(f"Cross-split {kind}: {row['id']} and {previous}: {value}")
            summary.add(row)
            for size, prefix in prefixes.items():
                if count <= size:
                    prefix.add(row)
        actual = summary.report()
        if any(actual[key] != expected[key] for key in actual):
            raise ValueError(f"Statistics mismatch for {split}")
        for size, prefix in prefixes.items():
            if prefix.report() != expected["prefixes"][str(size)]:
                raise ValueError(f"Prefix statistics mismatch for {size}")
        results[split] = {
            "count": actual["count"],
            "topics": len(actual["by_topic"]),
            "families": actual["family_count"],
            "topic_min": min(actual["by_topic"].values()),
            "topic_max": max(actual["by_topic"].values()),
            "unique_formulas": actual["unique_formulas"],
        }
    return {"corpus": str(corpus), "cross_split_overlaps": 0, "splits": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--closed", type=Path, default=Path("evaluation/closed_v1.jsonl"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = verify(args.corpus, args.closed)
    if args.report:
        save_json(args.report, report)
    print(report)
