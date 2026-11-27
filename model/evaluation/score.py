import argparse
import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from corpus.io import answer, formulas, json_line, normalize_formula, read_rows, save_json, sha256, valid_answer
from evaluation.latex import compile_formulas

_EQUIVALENT = {
    "leq": "le", "geq": "ge", "ne": "neq", "land": "wedge", "lor": "vee",
    "lnot": "neg", "rightarrow": "to", "leftarrow": "gets",
}
_COMMAND = re.compile(r"\\([a-zA-Z]+)")


def meaning_key(latex):
    renamed = _COMMAND.sub(lambda match: "\\" + _EQUIVALENT.get(match[1], match[1]), latex)
    return normalize_formula(renamed)


def unique_index(path):
    rows = {}
    for row in read_rows(path):
        if row["id"] in rows:
            raise ValueError(f"Duplicate ID {row['id']} in {path}")
        rows[row["id"]] = row
    return rows


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(rows):
    with_formula = [row for row in rows if row["has_formula"]]
    return {
        "n": len(rows), "answered_with_formula": len(with_formula),
        **{field: rate(sum(row[field] for row in rows), len(rows)) for field in (
            "semantic", "strict", "status_correct", "valid_json",
        )},
        "compilable": rate(sum(row["compilable"] for row in with_formula), len(with_formula)),
        "manual_decisions": sum(row["manual"] for row in rows),
        "error_counts": dict(Counter(row["error"] for row in rows if row["error"])),
    }


def score(args):
    references = unique_index(args.references)
    predictions = unique_index(args.predictions)
    review = unique_index(args.review) if args.review else {}
    if set(references) != set(predictions):
        raise ValueError(f"Expected {len(references)} unique IDs, obtained {len(predictions)}; "
                         f"examples absent: {sorted(references.keys() - predictions.keys())[:5]}")
    if not set(review).issubset(references):
        raise ValueError("Review contains unknown IDs")
    unique_formulas = set()
    for prediction in predictions.values():
        pred = prediction.get("answer")
        if pred and valid_answer(pred):
            unique_formulas.update(formulas(pred))
    compiling = compile_formulas(sorted(unique_formulas), args.latex)
    rows, by_topic, by_status = [], defaultdict(list), defaultdict(list)
    for row_id, ref in references.items():
        prediction = predictions[row_id]
        pred = prediction.get("answer")
        valid = isinstance(pred, dict) and valid_answer(pred)
        equal_status = valid and ref["status"] == pred["status"]
        predicted_formulas = formulas(pred) if valid else []
        semantic = equal_status and set(map(meaning_key, predicted_formulas)) == set(
            map(meaning_key, formulas(ref))
        )
        manual = row_id in review
        if manual:
            decision = review[row_id]
            digest = hashlib.sha256(json_line(pred).encode()).hexdigest()
            if decision.get("answer_sha256") != digest or not isinstance(decision.get("semantic"), bool):
                raise ValueError(f"Review does not match answer for {row_id}")
            if decision["semantic"] and not equal_status:
                raise ValueError(f"Review cannot correct wrong status for {row_id}")
            semantic = decision["semantic"]
        compilable = all(compiling[formula] for formula in predicted_formulas)
        error = None
        if prediction.get("error"):
            error = "inference_error"
        elif not valid:
            error = "invalid_answer"
        elif not equal_status:
            error = "wrong_status"
        elif not compilable:
            error = "latex_compile"
        elif not semantic:
            error = "formula_or_scope"
        result = {
            "id": row_id, "topic": ref["topic"], "status": ref["status"],
            "semantic": bool(semantic), "strict": valid and answer(ref) == pred,
            "status_correct": equal_status, "valid_json": valid, "has_formula": bool(predicted_formulas),
            "compilable": compilable, "manual": manual, "error": error,
        }
        rows.append(result)
        by_topic[ref["topic"]].append(result)
        by_status[ref["status"]].append(result)
    topic_metrics = {topic: metrics(group) for topic, group in sorted(by_topic.items())}
    examples = []
    with args.out.with_suffix(".cases.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for result in rows:
            row_id = result["id"]
            case = {
                **result, "text": references[row_id]["text"], "reference": answer(references[row_id]),
                "answer": predictions[row_id].get("answer"), "raw": predictions[row_id].get("raw"),
            }
            stream.write(json_line(case))
            if result["error"] and sum(value["error"] == result["error"] for value in examples) < 3:
                examples.append(case)
    result = {
        "reference_sha256": sha256(args.references), "prediction_sha256": sha256(args.predictions),
        "semantic_mode": "normalized_equivalence_plus_review" if review else "normalized_equivalence_lower_bound",
        "all": metrics(rows), "by_topic": topic_metrics, "by_status": {
            status: metrics(group) for status, group in sorted(by_status.items())
        },
        "macro_by_topic": {
            field: math.fsum(group[field] for group in topic_metrics.values()) / len(topic_metrics)
            for field in ("semantic", "strict", "status_correct", "valid_json")
        },
        "error_examples": examples,
    }
    save_json(args.out, result)
    if args.run_id:
        import mlflow

        mlflow.set_tracking_uri(args.tracking_uri)
        with mlflow.start_run(run_id=args.run_id):
            summary = {f"{args.split}_macro_{key}": value for key, value in result["macro_by_topic"].items()}
            if result["all"]["compilable"] is not None:
                summary[f"{args.split}_compilable"] = result["all"]["compilable"]
            mlflow.log_metrics(summary)
            mlflow.log_artifact(str(args.out))
    print(result["all"], result["macro_by_topic"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--latex", default="pdflatex")
    parser.add_argument("--run-id")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--split", default="validation")
    score(parser.parse_args())
