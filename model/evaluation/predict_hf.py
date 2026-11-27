import argparse
from pathlib import Path

from corpus.io import json_line, read_rows
from scripts.infer import Llama
from settings import CONTEXT, MODELS, RESPONSE_LIMIT, USER_LIMIT, format_prompt, load_tokenizer


def run(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    name, revision = MODELS[args.candidate]
    tokenizer = load_tokenizer(args.candidate, args.base)
    tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.base or name, revision=None if args.base else revision,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda()
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    rows = [row for source in args.data for row in read_rows(source)]
    rows = rows[:args.limit] if args.limit else rows
    if not rows:
        raise ValueError("No evaluation rows")
    batch_size = args.batch
    with torch.inference_mode(), args.out.open("w", encoding="utf-8", newline="\n") as stream:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            inputs, input_counts = [], []
            for row in chunk:
                count = len(tokenizer.encode(row["text"], add_special_tokens=False))
                if count > USER_LIMIT:
                    stream.write(json_line({"id": row["id"], "error": "input_too_long", "user_tokens": count}))
                    continue
                inputs.append((row["id"], format_prompt(tokenizer, row["text"])))
                input_counts.append(count)
            if inputs:
                features = tokenizer([prompt for _, prompt in inputs], add_special_tokens=False,
                                     padding=True, return_tensors="pt").to("cuda")
                input_width = features.input_ids.shape[1]
                if input_width + RESPONSE_LIMIT > CONTEXT:
                    raise ValueError("Context budget exceeded")
                decoded = model.generate(**features, max_new_tokens=RESPONSE_LIMIT, do_sample=False,
                                         use_cache=True, eos_token_id=tokenizer.eos_token_id,
                                         pad_token_id=tokenizer.pad_token_id)
                texts = tokenizer.batch_decode(decoded[:, input_width:], skip_special_tokens=True)
                for (row_id, _), count, raw in zip(inputs, input_counts, texts, strict=True):
                    stream.write(json_line({"id": row_id, "user_tokens": count,
                                            "raw": raw, "answer": Llama.parse_answer(raw)}))
            stream.flush()
            if start % (batch_size * 4) == 0:
                print(f"Inferred {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", choices=MODELS, default="0.8b")
    parser.add_argument("--base")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args)
