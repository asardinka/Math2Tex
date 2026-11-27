import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift

from .features import TextFeatures, extract_text_features


P_VALUE_THRESHOLD = 0.05
METHODS = {"topic": "chisquare", "char_count": "ks", "math_symbol_ratio": "ks"}


def write_report(
    reference: list[TextFeatures],
    current: list[TextFeatures],
    output: Path,
) -> dict:
    if not reference or not current:
        raise ValueError("Reference and current datasets must both contain observations.")

    definition = DataDefinition(
        categorical_columns=["topic"],
        numerical_columns=["char_count", "math_symbol_ratio"],
    )
    reference_data = Dataset.from_pandas(pd.DataFrame(asdict(row) for row in reference), definition)
    current_data = Dataset.from_pandas(pd.DataFrame(asdict(row) for row in current), definition)
    report = Report(
        [ValueDrift(column=column, method=method, threshold=P_VALUE_THRESHOLD) for column, method in METHODS.items()],
        include_tests=True,
    )
    snapshot = report.run(current_data=current_data, reference_data=reference_data)
    p_values = {metric["config"]["column"]: float(metric["value"]) for metric in snapshot.dict()["metrics"]}

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as temporary:
        report_file = Path(temporary.name)
    try:
        snapshot.save_html(str(report_file))
        report_file.replace(output)
    finally:
        report_file.unlink(missing_ok=True)
    return {
        "reference_size": len(reference),
        "current_size": len(current),
        "topic_drift": p_values["topic"] < P_VALUE_THRESHOLD,
        "p_values": p_values,
    }


def load_features(path: Path) -> list[TextFeatures]:
    with path.open(encoding="utf-8-sig") as source:
        return [extract_text_features(json.loads(line)["text"]) for line in source if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two text batches and save an Evidently HTML report.")
    parser.add_argument("reference", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = write_report(load_features(args.reference), load_features(args.current), args.output)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
