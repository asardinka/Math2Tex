import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from corpus.io import save_json


def command(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], check=True)


def compare(args):
    results = []
    for size in args.sizes:
        folder = args.runs / f"qwen35-08-{size}"
        result_file = folder / "result.json"
        base = ["--base", args.base] if args.base else []
        if not result_file.exists():
            checkpoints = sorted(folder.glob("step-*/state.pt"))
            resume = ["--resume", checkpoints[-1].parent] if checkpoints else []
            command("scripts.train", "--data", args.corpus / "train.jsonl", "--size", size,
                    "--config", args.config, "--output", folder, "--tracking-uri", args.tracking_uri,
                    *base, *resume)
        result = json.loads(result_file.read_text(encoding="utf-8"))
        if result["examples"] != size or not result["complete"]:
            raise ValueError(f"Run {folder} did not finish the requested comparison")
        adapter = Path(result["checkpoint"]) / "adapter"
        tracked_adapter = args.weights / folder.name
        if not tracked_adapter.with_suffix(".dvc").exists():
            if not tracked_adapter.exists():
                shutil.copytree(adapter, tracked_adapter)
            command("dvc", "add", tracked_adapter)
        predicted = folder / "validation.predictions.jsonl"
        score_file = folder / "validation.metrics.json"
        if not score_file.exists():
            command("evaluation.predict_hf", "--adapter", adapter, "--data", args.corpus / "validation.jsonl",
                    "--out", predicted, *base)
            command("evaluation.score", "--references", args.corpus / "validation.jsonl", "--predictions", predicted,
                    "--out", score_file, "--run-id", result["mlflow_run_id"], "--tracking-uri", args.tracking_uri)
        metrics = json.loads(score_file.read_text(encoding="utf-8"))
        results.append({
            "size": size,
            **{key: result[key] for key in ("steps_completed", "tokens", "supervised_tokens", "mlflow_run_id",
                                           "training_seconds", "peak_allocated_mib")},
            **metrics["macro_by_topic"], "compilable": metrics["all"]["compilable"],
            "results": str(score_file),
        })
        save_json(args.runs / "scale-comparison.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus-v2"))
    parser.add_argument("--config", type=Path, default=Path("configs/lora-scale.json"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--sizes", type=int, nargs="+", choices=(50_000, 150_000, 500_000), default=(50_000, 150_000, 500_000))
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--base")
    compare(parser.parse_args())
