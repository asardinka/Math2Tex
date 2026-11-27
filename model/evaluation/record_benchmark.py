import argparse
import json
from pathlib import Path


def record(report, run_id, tracking_uri, prefix):
    import mlflow

    results = json.loads(report.read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(tracking_uri)
    with mlflow.start_run(run_id=run_id):
        for name, group in results["groups"].items():
            metrics = {"n": group["n"], "valid_json": group["valid_json"], "length_stops": group["length_stops"]}
            for timings in ("latency_ms", "client_ms"):
                for percentile, value in (group[timings] or {}).items():
                    metrics[f"{timings}_{percentile}"] = value
            mlflow.log_metrics({f"{prefix}_{name}_{key}": value for key, value in metrics.items()})
        memory = {key: value for key, value in results["memory"].items() if isinstance(value, (int, float))}
        mlflow.log_metrics({f"{prefix}_{key}": value for key, value in memory.items()})
        mlflow.log_artifact(str(report), artifact_path="gtx1050")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--prefix", default="gtx1050")
    args = parser.parse_args()
    record(args.report, args.run_id, args.tracking_uri, args.prefix)
