import argparse
import json
import time
from pathlib import Path

from corpus.io import save_json, sha256
from scripts.scales import command

VOLUMES = {50_000, 150_000, 500_000}


def measurements(path, runner_pid):
    import psutil

    while True:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            data = []
        if len(data) == len(VOLUMES) and {run["size"] for run in data} == VOLUMES:
            return data
        try:
            alive = runner_pid and "scripts.scales" in psutil.Process(runner_pid).cmdline()
        except psutil.NoSuchProcess:
            alive = False
        if not alive:
            raise RuntimeError("The three validation results are required to select finalists")
        time.sleep(20)


def select(args):
    runs = measurements(args.comparison, args.after_pid)
    corpus = json.loads((args.corpus / "manifest.json").read_text(encoding="utf-8"))
    closed_sha256 = sha256(args.closed)
    if closed_sha256 != corpus["files"]["closed"]["sha256"]:
        raise ValueError("Closed test is different from its frozen version")
    for run in runs:
        score = json.loads(Path(run["results"]).read_text(encoding="utf-8"))
        if score["reference_sha256"] != corpus["files"]["validation"]["sha256"]:
            raise ValueError("Validation set differs between runs")
    ranked = sorted(runs, key=lambda run: (-run["semantic"], -run["strict"], run["size"]))
    finalists = []
    for run in ranked[:2]:
        folder = args.comparison.parent / f"qwen35-08-{run['size']}"
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        adapter = Path(result["checkpoint"]) / "adapter"
        version = f"qwen35-08-{run['size'] // 1000}k-v2"
        finalists.append({**run, "version": version, "adapter": str(adapter)})
    save_json(args.comparison.parent / "finalists.json", {
        "validation_sha256": corpus["files"]["validation"]["sha256"],
        "closed_sha256": closed_sha256,
        "finalists": finalists,
    })
    for candidate in finalists:
        adapter = Path(candidate["adapter"])
        destination = args.exports / candidate["version"]
        manifest = destination / "manifest.json"
        if not manifest.exists():
            base = ["--base", args.base] if args.base else []
            command("scripts.export", "--adapter", adapter, "--out", destination,
                    "--version", candidate["version"], "--llama-cpp", args.llama_cpp,
                    "--quantize", args.quantize, *base)
        export = json.loads(manifest.read_text(encoding="utf-8"))
        if (export["train_size"] != candidate["size"]
                or export["data_sha256"] != corpus["files"]["train"]["sha256"]
                or export["adapter_sha256"] != sha256(adapter / "adapter_model.safetensors")
                or export["sha256"] != sha256(destination / export["file"])):
            raise ValueError(f"Export provenance mismatch: {destination}")
        if not destination.with_suffix(".dvc").exists():
            command("dvc", "add", destination)
        print(f"{candidate['version']} exported and verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, default=Path("runs/scale-comparison.json"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus-v2"))
    parser.add_argument("--closed", type=Path, default=Path("evaluation/closed_v1.jsonl"))
    parser.add_argument("--exports", type=Path, default=Path("exports"))
    parser.add_argument("--llama-cpp", type=Path, required=True)
    parser.add_argument("--quantize", default="llama-quantize")
    parser.add_argument("--base")
    parser.add_argument("--after-pid", type=int)
    select(parser.parse_args())
