#!/usr/bin/env bash
# Start a temporary local vLLM server (OpenAI-compatible API) on explicitly assigned GPUs.
#
#   GPUS=3 MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 PORT=8015 scripts/serve_vllm.sh
#   GPUS=5,6 TP=2 MODEL=... scripts/serve_vllm.sh        # tensor parallel when one GPU is not enough
#
# Settings (environment):
#   GPUS        required: the GPU index(es) assigned to you. Check `nvidia-smi` first; never take all
#               GPUs, and remember that --gpu-memory-utilization limits memory, it reserves nothing.
#   MODEL       required: HF model id or local path
#   PORT        default 8015
#   SERVED_NAME name used in API requests (default: MODEL); must equal `model` in the runner config
#   MAX_LEN     max model length (prompt + output), default 8192; raise only if requests need it
#   DTYPE       default bfloat16; QUANT sets --quantization (e.g. fp8)
#   GPU_UTIL    fraction of GPU memory for weights + KV cache, default 0.85
#   TP          tensor parallel size, default 1
#   DP          data parallel size, default 1: DP replicas behind one endpoint, each on TP GPUs
#               (the number of GPUS must equal TP x DP), e.g. GPUS=1,3,5,6 DP=4
#   MAX_SEQS    --max-num-seqs (concurrent sequences in a batch), default: vLLM's
#   MAX_BATCHED --max-num-batched-tokens (prefill chunk budget), default: vLLM's
#   REVISION    HF revision to load (record it as model_revision in the runner config)
#   API_KEY_ENV name of an env var holding a key the server should require (optional)
#   VLLM        the vllm executable, default `vllm` (e.g. "uvx vllm" or a venv path)
#   SERVER_RECORD  optional path: write a JSON server record there (host, GPUs, model, ...), which the
#               teacher benchmark uses for GPU-hours (scripts/teacher_routes_bench.py run --server-record)
# Extra arguments are passed to `vllm serve` (e.g. --reasoning-parser qwen3, --no-enable-prefix-caching).
#
# The server binds to 127.0.0.1 only. Stop it (Ctrl-C) when you are done.
set -euo pipefail

: "${GPUS:?set GPUS to the GPU index(es) assigned to you, e.g. GPUS=3}"
: "${MODEL:?set MODEL to a HF model id or path}"
PORT=${PORT:-8015}
MAX_LEN=${MAX_LEN:-8192}
DTYPE=${DTYPE:-bfloat16}
GPU_UTIL=${GPU_UTIL:-0.85}
TP=${TP:-1}
DP=${DP:-1}
VLLM=${VLLM:-vllm}

n_gpus=$(awk -F, '{print NF}' <<<"$GPUS")
if [[ "$n_gpus" != "$((TP * DP))" ]]; then
    echo "GPUS=$GPUS has $n_gpus GPU(s) but TP=$TP x DP=$DP; set TP and DP to match" >&2
    exit 1
fi

echo "Current GPU usage (check that GPU(s) $GPUS are free):" >&2
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader >&2 || true

args=(serve "$MODEL" --host 127.0.0.1 --port "$PORT" --dtype "$DTYPE" --max-model-len "$MAX_LEN"
      --gpu-memory-utilization "$GPU_UTIL" --tensor-parallel-size "$TP"
      --served-model-name "${SERVED_NAME:-$MODEL}")
[[ "$DP" != 1 ]] && args+=(--data-parallel-size "$DP")
[[ -n "${QUANT:-}" ]] && args+=(--quantization "$QUANT")
[[ -n "${MAX_SEQS:-}" ]] && args+=(--max-num-seqs "$MAX_SEQS")
[[ -n "${MAX_BATCHED:-}" ]] && args+=(--max-num-batched-tokens "$MAX_BATCHED")
[[ -n "${REVISION:-}" ]] && args+=(--revision "$REVISION")
if [[ -n "${API_KEY_ENV:-}" ]]; then
    args+=(--api-key "${!API_KEY_ENV:?$API_KEY_ENV is not set}")
fi

echo "CUDA_VISIBLE_DEVICES=$GPUS $VLLM ${args[*]} $*" | sed 's/--api-key [^ ]*/--api-key ***/' >&2
if [[ -n "${SERVER_RECORD:-}" ]]; then
    gpu_type=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "${GPUS%%,*}" 2>/dev/null || echo unknown)
    mkdir -p "$(dirname "$SERVER_RECORD")"
    cat > "$SERVER_RECORD" <<EOF
{"host": "$(hostname)", "gpus": $n_gpus, "gpu_ids": "$GPUS", "gpu_type": "$gpu_type", "tp": $TP, "dp": $DP,
 "model": "$MODEL", "served_model_name": "${SERVED_NAME:-$MODEL}", "revision": "${REVISION:-}",
 "quantization": "${QUANT:-}", "dtype": "$DTYPE", "port": $PORT, "max_model_len": $MAX_LEN,
 "started": "$(date -Is)"}
EOF
    echo "server record: $SERVER_RECORD" >&2
fi
CUDA_VISIBLE_DEVICES="$GPUS" exec $VLLM "${args[@]}" "$@"
