#!/usr/bin/env bash
set -euo pipefail

server=$1
weights=$2
label=$3
out=$4
shift 4
port=${MATH2TEX_PORT:-8095}
cache_options=(--no-cache-prompt --cache-ram 0)
if [[ ${1:-} == --prompt-cache ]]; then
    cache_options=(--cache-prompt --cache-ram 64)
fi
mkdir -p "$out"

"$server" --version > "$out/$label.server-version.txt" 2>&1
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv \
    > "$out/$label.gpu-before.csv"
sha256sum "$weights" > "$out/$label.weights.sha256"
"$server" -m "$weights" -ngl 99 -c 1536 -np 1 --jinja "${cache_options[@]}" \
    --host 127.0.0.1 --port "$port" > "$out/$label.server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
for ((remaining=100; remaining>0; remaining--)); do
    if curl -fs "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
        break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        cat "$out/$label.server.log" >&2
        exit 1
    fi
    sleep 0.2
done
kill -0 "$server_pid"
curl -fs "http://127.0.0.1:$port/health" >/dev/null
python3 -m scripts.infer --url "http://127.0.0.1:$port" --out "$out/$label.predictions.jsonl" \
    --model "$label" --server-pid "$server_pid" "$@"
