import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from corpus.io import save_json, sha256
from settings import CONTEXT, MODELS, RESPONSE_LIMIT, USER_LIMIT, load_tokenizer


def run(args):
    import sys

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    checkpoint = args.adapter.parent
    params = json.loads((checkpoint.parent / "params.json").read_text(encoding="utf-8"))
    candidate = params["candidate"]
    model, revision = MODELS[candidate]
    if params["base"] != model or params["revision"] != revision:
        raise ValueError("The specified adapter was trained from a different model")
    args.out.mkdir(parents=True)
    with TemporaryDirectory(dir=args.out, prefix="merge-") as temp:
        stage = Path(temp)
        merged = stage / "merged"
        base = AutoModelForImageTextToText.from_pretrained(
            args.base or model, revision=None if args.base else revision, dtype=torch.bfloat16,
        )
        model_with_adapter = PeftModel.from_pretrained(base, args.adapter)
        exported = model_with_adapter.merge_and_unload(safe_merge=True)
        exported.save_pretrained(merged)
        load_tokenizer(candidate, args.base).save_pretrained(merged)
        del base, model_with_adapter, exported
        intermediate = stage / "model.BF16.gguf"
        subprocess.run([
            sys.executable, str(args.llama_cpp / "convert_hf_to_gguf.py"), str(merged),
            "--outfile", str(intermediate), "--outtype", "bf16",
        ], check=True)
        output = args.out / f"math2tex-{args.version}-Q4_K_M.gguf"
        quantized = stage / output.name
        subprocess.run([args.quantize, str(intermediate), str(quantized), "Q4_K_M"], check=True)
        quantized.rename(output)
    converter_revision = subprocess.check_output(
        ["git", "-C", str(args.llama_cpp), "rev-parse", "HEAD"], text=True,
    ).strip()
    save_json(args.out / "manifest.json", {
        "version": args.version, "format": "GGUF", "quantization": "Q4_K_M", "file": output.name,
        "bytes": output.stat().st_size, "sha256": sha256(output), "base_model": params["base"],
        "base_revision": revision, "adapter_sha256": sha256(args.adapter / "adapter_model.safetensors"),
        "train_size": params["size"], "data_sha256": params["data_sha256"], "llama_cpp_commit": converter_revision,
        "context_tokens": CONTEXT, "user_tokens": USER_LIMIT, "output_tokens": RESPONSE_LIMIT,
        "start": f"llama-server -m {output.name} -ngl 99 -c {CONTEXT} -np 1 --jinja --no-cache-prompt --cache-ram 0 --host 127.0.0.1 --port 8095",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--llama-cpp", type=Path, required=True)
    parser.add_argument("--quantize", default="llama-quantize")
    parser.add_argument("--base", help="Local snapshot of the pinned base model")
    run(parser.parse_args())
