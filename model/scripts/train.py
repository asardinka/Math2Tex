import argparse
import itertools
import json
import math
import time
from pathlib import Path
from random import Random
from tempfile import mkdtemp

from corpus.io import read_rows, save_json, sha256
from settings import CONTEXT, MODELS, USER_LIMIT, format_answer, format_prompt, load_tokenizer

LORA_TARGETS = r".*language_model\.layers\.\d+\..*\.(q_proj|v_proj|in_proj_qkv|in_proj_z)"


def examples(tokenizer, path, size):
    rows = list(itertools.islice(read_rows(path), size))
    if len(rows) != size:
        raise ValueError(f"Requested {size} rows from {path}; found {len(rows)}")
    encoded = []
    for start in range(0, len(rows), 512):
        chunk = rows[start:start + 512]
        prompts = [format_prompt(tokenizer, row["text"]) for row in chunk]
        responses = [format_answer(row) + tokenizer.eos_token for row in chunk]
        features = tokenizer([row["text"] for row in chunk], add_special_tokens=False)["input_ids"]
        prefix = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        targets = tokenizer(responses, add_special_tokens=False)["input_ids"]
        for row, user, prompt, target in zip(chunk, features, prefix, targets, strict=True):
            if len(user) > USER_LIMIT or len(prompt) + len(target) > CONTEXT:
                raise ValueError(f"Context budget exceeded at {row['id']}")
            encoded.append((prompt + target, len(prompt)))
        if start and start % 51_200 == 0:
            print(f"Tokenized {start:,}/{size:,}", flush=True)
    return encoded


def minibatches(dataset, seed, bucket_size, batch_size):
    rng = Random(seed)
    order = list(range(len(dataset)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), bucket_size):
        bucket = sorted(order[start:start + bucket_size], key=lambda index: len(dataset[index][0]))
        batches.extend(bucket[offset:offset + batch_size] for offset in range(0, len(bucket), batch_size))
    rng.shuffle(batches)
    return batches


def step_loss(torch, base, batch, pad, fused_loss):
    padded = ((max(len(ids) for ids, _ in batch) + 7) // 8) * 8
    inputs, attention, labels = [], [], []
    for ids, prompt in batch:
        pad_count = padded - len(ids)
        inputs.append(ids + [pad] * pad_count)
        attention.append([1] * len(ids) + [0] * pad_count)
        labels.append([-100] * (prompt - 1) + ids[prompt:] + [-100] * (pad_count + 1))
    inputs = torch.as_tensor(inputs, device="cuda", dtype=torch.int64)
    attention = torch.as_tensor(attention, device="cuda", dtype=torch.bool)
    labels = torch.as_tensor(labels, device="cuda", dtype=torch.int64)
    hidden = base.model.language_model(input_ids=inputs, attention_mask=attention, use_cache=False).last_hidden_state
    scored = labels != -100
    responses, targets = hidden[scored], labels[scored]
    if fused_loss:
        return fused_loss(base.lm_head.weight, responses, targets)
    return torch.nn.functional.cross_entropy(base.lm_head(responses).float(), targets, reduction="sum")


def enable_fused_kernels(base):
    from fla.modules.conv.causal_conv1d import causal_conv1d
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

    def convolve(x, weight, bias, activation, seq_idx):
        if seq_idx is not None:
            raise ValueError("Expected one independent sequence per batch row")
        result, _ = causal_conv1d(x=x.transpose(1, 2), weight=weight, bias=bias, activation=activation)
        return result.transpose(1, 2)

    for layer in base.model.language_model.layers:
        if hasattr(layer, "linear_attn") and layer.linear_attn.causal_conv1d_fn is None:
            layer.linear_attn.causal_conv1d_fn = convolve
    return LigerFusedLinearCrossEntropyLoss(reduction="sum")


def publish(staging, destination):
    for attempt in range(12):
        try:
            staging.replace(destination)
            return
        except PermissionError:
            if attempt == 11 or (staging.is_dir() and destination.exists()):
                raise
            time.sleep(0.15 * (attempt + 1))


def save_checkpoint(torch, model, optimizer, scheduler, output, step, mlflow_id, processed, training_seconds):
    path = output / f"step-{step:06d}"
    staging = Path(mkdtemp(prefix=f".{path.name}-", dir=output))
    model.save_pretrained(staging / "adapter")
    torch.save({
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
        "step": step, "mlflow_id": mlflow_id, "processed": processed, "training_seconds": training_seconds,
    }, staging / "state.pt")
    publish(staging, path)
    return path


def run(args):
    import mlflow
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, get_cosine_schedule_with_warmup, set_seed

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA GPU with native BF16 required for this configuration")
    if config["bucket_size"] % config["micro_batch"]:
        raise ValueError("bucket_size must be divisible by micro_batch")
    set_seed(config["seed"])
    output = args.output.resolve()
    if (output / "result.json").exists():
        raise FileExistsError(output / "result.json")
    output.mkdir(parents=True, exist_ok=True)
    if args.resume is None and any(output.glob("step-*/state.pt")):
        raise FileExistsError(f"Checkpoint exists in {output}; use --resume")
    model_id, revision = MODELS[args.candidate]
    source = args.base or model_id
    tokenizer = load_tokenizer(args.candidate, args.base)
    started = time.perf_counter()
    dataset = examples(tokenizer, args.data, args.size)
    tokenization_seconds = time.perf_counter() - started
    unpadded_tokens = sum(len(ids) for ids, _ in dataset)
    supervised_tokens = sum(len(ids) - prompt for ids, prompt in dataset)
    base = AutoModelForImageTextToText.from_pretrained(
        source, revision=None if args.base else revision, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda()
    base.config.use_cache = False
    if not any("in_proj_qkv" in name for name, _ in base.named_modules()):
        raise ValueError("Expected Qwen3.5 hybrid language layers")
    fused_loss = enable_fused_kernels(base) if config.get("fused_kernels") else None
    if args.resume:
        model = PeftModel.from_pretrained(base, args.resume / "adapter", is_trainable=True)
        state = torch.load(args.resume / "state.pt", map_location="cpu", weights_only=True)
    else:
        targets = LORA_TARGETS
        if config.get("lora_last_layers"):
            layers = base.config.text_config.num_hidden_layers
            first_layer = max(0, layers - config["lora_last_layers"])
            suffix = "|".join(str(index) for index in range(first_layer, layers))
            targets = LORA_TARGETS.replace(r"\d+", f"(?:{suffix})")
        model = get_peft_model(base, LoraConfig(
            r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
            target_modules=targets, bias="none",
        ))
        state = None
    for adapter_config in model.peft_config.values():
        adapter_config.base_model_name_or_path = model_id
        adapter_config.revision = revision
    model.train()
    model.print_trainable_parameters()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], fused=True,
                                  weight_decay=config["weight_decay"])
    epochs = [minibatches(dataset, config["seed"] + epoch, config["bucket_size"], config["micro_batch"])
              for epoch in range(config["epochs"])]
    accumulation = config["gradient_accumulation"]
    steps = sum(math.ceil(len(batches) / accumulation) for batches in epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, round(steps * config["warmup_fraction"]), steps)
    completed = state["step"] if state else 0
    limit = min(steps, completed + args.max_steps) if args.max_steps else steps
    processed = state["processed"] if state else {"examples": 0, "tokens": 0, "supervised_tokens": 0}
    earlier_seconds = state.get("training_seconds", 0.0) if state else 0.0
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    signature = {
        "candidate": args.candidate, "base": model_id, "revision": revision, "size": args.size,
        "data_sha256": sha256(args.data), "device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "linear_attention_kernel": base.model.language_model.layers[0].linear_attn.chunk_gated_delta_rule.__module__,
        "steps_planned": steps, "tokens_per_epoch": unpadded_tokens,
        "supervised_tokens_per_epoch": supervised_tokens, **config,
    }
    params = args.resume.parent / "params.json" if state else output / "params.json"
    if params.exists():
        old = json.loads(params.read_text(encoding="utf-8"))
        if old != signature:
            raise ValueError("Checkpoint and requested run use different data, model, or parameters")
    save_json(output / "params.json", signature)
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("Math2Tex")
    with mlflow.start_run(run_id=state["mlflow_id"] if state else None, run_name=output.name) as tracked:
        mlflow.log_params(signature)
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        first_examples, first_tokens = processed["examples"], processed["tokens"]
        step, recent_loss, logged = 0, 0., completed
        last_checkpoint = args.resume
        tail_begin = None
        tail_examples = tail_tokens = 0
        for batches in epochs:
            for start in range(0, len(batches), accumulation):
                step += 1
                if step <= completed:
                    continue
                if step > limit:
                    break
                group = [[dataset[index] for index in indices]
                         for indices in batches[start:start + accumulation]]
                target_count = sum(len(ids) - prompt for batch in group for ids, prompt in batch)
                recent = 0.
                optimizer.zero_grad(set_to_none=True)
                for batch in group:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = step_loss(torch, base, batch, tokenizer.pad_token_id, fused_loss) / target_count
                    loss.backward()
                    recent += loss.detach().item()
                    processed["examples"] += len(batch)
                    processed["tokens"] += sum(len(ids) for ids, _ in batch)
                torch.nn.utils.clip_grad_norm_(parameters, config["max_gradient_norm"])
                optimizer.step()
                scheduler.step()
                processed["supervised_tokens"] += target_count
                recent_loss += recent
                if step == completed + min(5, max(1, (limit - completed) // 3)):
                    torch.cuda.synchronize()
                    tail_begin = time.perf_counter()
                    tail_examples, tail_tokens = processed["examples"], processed["tokens"]
                if step == limit or step % config["log_every"] == 0 or step == completed + 1:
                    average = recent_loss / (step - logged)
                    mlflow.log_metrics({"train_loss": average, "learning_rate": scheduler.get_last_lr()[0]}, step=step)
                    print(f"step {step}/{steps} loss={average:.4f} rows={processed['examples']:,} "
                          f"elapsed={time.perf_counter() - begin:.1f}s", flush=True)
                    recent_loss, logged = 0., step
                if step == limit or step % config["checkpoint_every"] == 0:
                    last_checkpoint = save_checkpoint(
                        torch, model, optimizer, scheduler, output, step, tracked.info.run_id, processed,
                        earlier_seconds + time.perf_counter() - begin,
                    )
            if step >= limit:
                break
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        memory_unit = 1024 ** 2
        measured = {
            "training_seconds": earlier_seconds + elapsed, "session_training_seconds": elapsed,
            "tokenization_seconds": tokenization_seconds,
            "steps_completed": limit, **processed,
            "this_session_examples_per_second": (processed["examples"] - first_examples) / elapsed,
            "this_session_tokens_per_second": (processed["tokens"] - first_tokens) / elapsed,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / memory_unit,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / memory_unit,
        }
        if tail_begin is not None:
            steady_elapsed = time.perf_counter() - tail_begin
            measured["steady_examples_per_second"] = (processed["examples"] - tail_examples) / steady_elapsed
            measured["steady_tokens_per_second"] = (processed["tokens"] - tail_tokens) / steady_elapsed
        mlflow.log_metrics(measured)
        result = {
            **measured, "checkpoint": str(last_checkpoint), "mlflow_run_id": tracked.info.run_id,
            "complete": limit == steps,
        }
        result_file = output / ("result.json" if result["complete"] else "partial.json")
        staging = result_file.with_suffix(".pending")
        save_json(staging, result)
        publish(staging, result_file)
        mlflow.log_artifact(str(result_file))
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", choices=MODELS, default="0.8b")
    parser.add_argument("--base", help="Local snapshot of the pinned candidate")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/lora.json"))
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.size < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("size and max-steps must be positive")
    run(args)
