import argparse
import json
import math
import re
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from corpus.io import json_line, read_rows, save_json, valid_answer
from settings import CONTEXT, RESPONSE_LIMIT, SYSTEM, USER_LIMIT, format_answer, messages

ANSWER_PREFIX = '{"status":"'


class Llama:
    def __init__(self, url, prompt_cache=False, prefill_answer=False):
        self.url = url.rstrip("/")
        self.prompt_cache = prompt_cache
        self.answer_prefix = ANSWER_PREFIX if prefill_answer else ""
        self.answer_prefix_tokens = self.tokenize(self.answer_prefix) if self.answer_prefix else 0

    def request(self, path, payload=None):
        data = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        request = Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            return json.load(response)

    def tokenize(self, text, special=False):
        return len(self.request("/tokenize", {
            "content": text, "add_special": False, "parse_special": special,
        })["tokens"])

    def prepare(self, text):
        tokens = self.tokenize(text)
        if tokens > USER_LIMIT:
            return None, tokens, None
        prompt = self.request("/apply-template", {
            "messages": messages(text), "chat_template_kwargs": {"enable_thinking": False},
        })["prompt"]
        return prompt, tokens, self.tokenize(prompt, special=True)

    def generate(self, text):
        begin = time.perf_counter_ns()
        prompt, tokens, prompt_tokens = self.prepare(text)
        if prompt is None:
            return {"error": "input_too_long", "user_tokens": tokens, "max_user_tokens": USER_LIMIT}
        if prompt_tokens + RESPONSE_LIMIT > CONTEXT:
            return {"error": "context_limit", "user_tokens": tokens, "prompt_tokens": prompt_tokens}
        decoding = time.perf_counter_ns()
        result = self.request("/completion", {
            "prompt": prompt + self.answer_prefix, "cache_prompt": self.prompt_cache,
            "n_predict": RESPONSE_LIMIT - self.answer_prefix_tokens,
            "temperature": 0, "stream": False,
        })
        end = time.perf_counter_ns()
        raw = self.answer_prefix + result["content"]
        return {
            "raw": raw, "answer": self.parse_answer(raw), "user_tokens": tokens, "prompt_tokens": prompt_tokens,
            "generation_tokens": (result.get("tokens_predicted") or 0) + self.answer_prefix_tokens,
            "answer_prefix_tokens": self.answer_prefix_tokens,
            "cache_tokens": result.get("timings", {}).get("cache_n"),
            "stop_type": result.get("stop_type"), "truncated": result.get("truncated", False),
            "latency_ms": (end - decoding) / 1e6, "client_ms": (end - begin) / 1e6,
        }

    @staticmethod
    def parse_answer(raw):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict) and set(parsed) == {"status", "latex", "alternatives"} and valid_answer(parsed):
            return parsed
        return None


def gpu_memory():
    try:
        nvidia = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        name, used, total = map(str.strip, nvidia.stdout.splitlines()[0].split(","))
        return name, int(used), int(total)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class MemorySampler:
    def __init__(self, pid):
        self.pid = pid
        self.stop = threading.Event()
        self.task = threading.Thread(target=self.sample, daemon=True)
        self.gpu = []
        self.rss = []

    def sample(self):
        while not self.stop.is_set():
            gpu = gpu_memory()
            if gpu:
                self.gpu.append(gpu)
            if self.pid:
                try:
                    status = Path(f"/proc/{self.pid}/status").read_text()
                    match = re.search(r"^VmRSS:\s+(\d+)", status, re.MULTILINE)
                    if match:
                        self.rss.append(int(match[1]) / 1024)
                except OSError:
                    try:
                        import psutil

                        self.rss.append(psutil.Process(self.pid).memory_info().rss / 1024 ** 2)
                    except (ImportError, OSError):
                        pass
            self.stop.wait(0.2)

    def __enter__(self):
        self.task.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.task.join()

    def summary(self):
        return {
            "gpu": self.gpu[0][0] if self.gpu else None,
            "gpu_total_mib": self.gpu[0][2] if self.gpu else None,
            "min_device_used_mib": min((value[1] for value in self.gpu), default=None),
            "peak_device_used_mib": max((value[1] for value in self.gpu), default=None),
            "peak_server_rss_mib": round(max(self.rss), 2) if self.rss else None,
            "gpu_samples": len(self.gpu),
        }


def latency(rows, key):
    ordered = sorted(row[key] for row in rows if key in row)
    if not ordered:
        return None
    return {f"p{percentile}": round(ordered[math.ceil(percentile / 100 * len(ordered)) - 1], 3)
            for percentile in (50, 95, 100)}


def run(args):
    llama = Llama(args.url, args.prompt_cache, args.prefill_answer)
    rows = []
    for filename in args.data:
        rows.extend(read_rows(filename))
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No requests to evaluate")
    groups = defaultdict(list)
    for _ in range(args.warmup):
        llama.generate("Набери сумму a и 3.")
    with MemorySampler(args.server_pid) as memory, args.out.open("w", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(rows, 1):
            target = llama.tokenize(format_answer(row))
            try:
                pred = llama.generate(row["text"])
            except (HTTPError, TimeoutError, URLError) as error:
                pred = {"error": str(error)}
            pred.update(id=row["id"], target_tokens=target)
            if "error" in pred:
                tag = pred["error"]
            elif pred["prompt_tokens"] <= 128 and target <= 64:
                tag = "short_prompt_at_most_128"
            elif pred["user_tokens"] <= 128 and target <= 64:
                tag = "short_user_at_most_128"
            elif pred["user_tokens"] >= 900:
                tag = "near_user_limit"
            elif pred["user_tokens"] > 128:
                tag = "long"
            else:
                tag = "other"
            groups[tag].append(pred)
            stream.write(json_line(pred))
            stream.flush()
            if index % 16 == 0:
                print(f"Inferred {index}/{len(rows)}", flush=True)
    report = {
        "model": args.model, "n": len(rows), "prompt_cache": args.prompt_cache,
        "answer_prefix_tokens": llama.answer_prefix_tokens,
        "memory": memory.summary(), "groups": {},
    }
    for name, predictions in groups.items():
        report["groups"][name] = {
            "n": len(predictions), "latency_ms": latency(predictions, "latency_ms"),
            "client_ms": latency(predictions, "client_ms"),
            "valid_json": sum(pred.get("answer") is not None for pred in predictions),
            "length_stops": sum(pred.get("stop_type") == "limit" for pred in predictions),
            "cached_tokens_max": max((pred.get("cache_tokens") or 0 for pred in predictions), default=0),
        }
    save_json(args.out.with_suffix(".latency.json"), report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=SYSTEM)
    parser.add_argument("--url", default="http://127.0.0.1:8095")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, action="append")
    source.add_argument("--text")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--prompt-cache", action="store_true", help="Allow reuse of overlapping prompt tokens")
    parser.add_argument("--prefill-answer", action="store_true", help="Prepend the fixed JSON field name")
    args = parser.parse_args()
    if args.text is not None:
        result = Llama(args.url, args.prompt_cache, args.prefill_answer).generate(args.text)
        print(json_line(result if "error" in result else result["answer"] or {"error": "invalid_answer"}).rstrip())
    else:
        if not args.out or not args.model:
            parser.error("--data requires --out and --model")
        run(args)
