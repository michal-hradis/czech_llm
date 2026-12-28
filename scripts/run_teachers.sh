#!/usr/bin/env bash
# Teacher selection (#6, docs/teachers.md): serve one candidate model with vLLM, run its benchmark
# configurations through the runner (#5), export the predictions, score them and write the judge
# requests. The judge itself runs afterwards (docs/teachers.md, "Workflow").
#
#   GPUS=6 PORT=8016 scripts/run_teachers.sh gemma-4-31b                  # every config of the server
#   GPUS=6,7 PORT=8016 scripts/run_teachers.sh qwen4-35b-a3b qwen4-35b-a3b.nothink
#
# Settings (environment):
#   GPUS     required: GPU index(es) assigned to you (TP = their count)
#   PORT     default 8016
#   RUN_DIR  default $CZECH_CORPUS_DATA/runs/teachers; requests.jsonl must exist there
#            (uv run czech-bench requests --version bench-0.2 --all --out $RUN_DIR/requests.jsonl)
#   VENVS    directory with the vLLM environments, default ../ (vllm-venv, vllm-nightly-venv)
# A config whose run directory is complete is skipped by the runner (resume); the server is stopped
# at the end, also on error.
set -euo pipefail

server=${1:?usage: scripts/run_teachers.sh <server> [config ...]}
shift
: "${GPUS:?set GPUS to the GPU index(es) assigned to you}"
: "${CZECH_CORPUS_DATA:?set CZECH_CORPUS_DATA}"
PORT=${PORT:-8016}
RUN_DIR=${RUN_DIR:-$CZECH_CORPUS_DATA/runs/teachers}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VENVS=${VENVS:-$(cd "$ROOT/.." && pwd)}
REL=$VENVS/vllm-venv/bin/vllm             # vLLM 0.35.0 (release)
NIGHTLY=$VENVS/vllm-nightly-venv/bin/vllm # vLLM 0.36 nightly: Qwen4 is not in the release
NO_MM=(--limit-mm-per-prompt '{"image": 0, "video": 0}')   # text only: no vision encoder memory

# Serving configuration per model. MAX_LEN covers the longest prompt (~3k tokens) plus the largest
# output budget plus the 16k reasoning budget of the thinking configs.
case "$server" in
  qwen3-30b-a3b)   MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507; VLLM=$REL; MAX_LEN=16384; EXTRA=() ;;
  qwen3.8-27b)     MODEL=Qwen/Qwen3.8-27B; VLLM=$REL; MAX_LEN=24576; EXTRA=(--reasoning-parser qwen3 "${NO_MM[@]}") ;;
  qwen4-35b-a3b)   MODEL=Qwen/Qwen4-35B-A3B; VLLM=$NIGHTLY; MAX_LEN=24576; EXTRA=(--reasoning-parser qwen4 "${NO_MM[@]}") ;;
  gemma-4-26b-a4b) MODEL=google/gemma-4-26B-A4B-it; VLLM=$REL; MAX_LEN=24576; EXTRA=(--reasoning-parser gemma4 "${NO_MM[@]}") ;;
  gemma-4-31b)     MODEL=google/gemma-4-31B-it; VLLM=$REL; MAX_LEN=24576; EXTRA=(--reasoning-parser gemma4 "${NO_MM[@]}") ;;
  gemma-4-31b-fp8) MODEL=RedHatAI/gemma-4-31B-it-FP8-block; VLLM=$REL; MAX_LEN=24576; EXTRA=(--reasoning-parser gemma4 "${NO_MM[@]}") ;;   # #8 quantization check
  gpt-oss-120b)    MODEL=openai/gpt-oss-120b; VLLM=$REL; MAX_LEN=24576; EXTRA=(--reasoning-parser openai_gptoss)
                   # FlashInfer JIT-compiles the MXFP4 MoE kernels; SM120 needs nvcc >= 12.8 (the venv's CUDA 13)
                   export CUDA_HOME=$VENVS/vllm-venv/lib/python3.12/site-packages/nvidia/cu13 PATH=$VENVS/vllm-venv/lib/python3.12/site-packages/nvidia/cu13/bin:$VENVS/vllm-venv/bin:$PATH ;;   # + ninja
  qwen3.5-122b-a10b-fp8) MODEL=Qwen/Qwen3.5-122B-A10B-FP8; VLLM=$REL; MAX_LEN=24576; EXTRA=(--reasoning-parser qwen3 "${NO_MM[@]}") ;;   # 114 GB: TP 2 (#142)
  eurollm-22b)     MODEL=utter-project/EuroLLM-22B-Instruct-2512; VLLM=$REL; MAX_LEN=16384; EXTRA=() ;;
  command-a-plus)  MODEL=CohereLabs/command-a-plus-05-2026-w4a4; VLLM=$REL; MAX_LEN=24576   # needs cohere_melody in vllm-venv
                   EXTRA=(--reasoning-parser cohere_command4 "${NO_MM[@]}") ;;                  # 122 GB: TP 2
                   # reasoning only: given an empty thinking block (template `reasoning: false`, honoured
                   # only with --tokenizer-mode hf) the model still reasons before the answer
  *) echo "unknown server $server" >&2; exit 1 ;;
esac

configs=("$@")
if [[ ${#configs[@]} -eq 0 ]]; then
  for f in "$ROOT"/configs/teachers/"$server".*.yaml; do configs+=("$(basename "$f" .yaml)"); done
fi
mkdir -p "$RUN_DIR"/{logs,runs,predictions,results,judge/requests,servers}
REQ=$RUN_DIR/requests.jsonl
[[ -f $REQ ]] || { echo "missing $REQ" >&2; exit 1; }

cfg_files=(); for cfg in "${configs[@]}"; do cfg_files+=("$ROOT/configs/teachers/$cfg.yaml"); done
# the snapshot every configuration records; passed to vLLM so that it is the one served (also offline)
REVISION=$(cd "$ROOT" && uv run python -m czech_bench.serving revision "$MODEL" "${cfg_files[@]}")

tp=$(awk -F, '{print NF}' <<<"$GPUS")
log=$RUN_DIR/logs/$server.gpu${GPUS//,/-}.$(date +%Y%m%d-%H%M%S).log
# this invocation's serving record (per invocation: parallel servers never share it)
record=$RUN_DIR/servers/.$server.$$.json
printf '{"server": "%s", "model": "%s", "revision": "%s", "vllm": "%s", "vllm_version": "%s", "gpus": "%s", "tp": %s, "max_len": %s, "gpu_util": 0.92, "max_seqs": 256, "extra": "%s", "gpu": "%s", "log": "%s"}\n' \
  "$server" "$MODEL" "$REVISION" "$VLLM" "$("${VLLM%/vllm}/python" -c 'import vllm; print(vllm.__version__)')" "$GPUS" "$tp" "$MAX_LEN" \
  "${EXTRA[*]//\"/\\\"}" "$(nvidia-smi -i "${GPUS%%,*}" --query-gpu=name --format=csv,noheader)" "$(basename "$log")" \
  > "$record"

# which configurations still have requests to run; a finished run keeps its serving record
todo=()
for cfg in "${configs[@]}"; do
  status=0
  (cd "$ROOT" && uv run python -m czech_bench.serving record "$record" "$cfg" "$RUN_DIR" "$REQ") || status=$?
  case $status in
    0) todo+=("$cfg") ;;
    10) ;;
    *) rm -f "$record"; exit 1 ;;
  esac
done
rm -f "$record"
[[ ${#todo[@]} -gt 0 ]] || { echo "nothing to run"; exit 0; }

# MAX_SEQS 256 (the runner sends at most 128 at once): vLLM's default of 1024 does not fit the
# Mamba-style state cache of the hybrid Qwen3.8 / Qwen4 models. Offline: every model is local.
HF_HUB_OFFLINE=1 GPUS=$GPUS TP=$tp PORT=$PORT MODEL=$MODEL REVISION=$REVISION MAX_LEN=$MAX_LEN GPU_UTIL=0.92 MAX_SEQS=256 VLLM=$VLLM \
  "$ROOT/scripts/serve_vllm.sh" "${EXTRA[@]}" > "$log" 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null || true' EXIT
echo "server $server (pid $pid, GPUs $GPUS, port $PORT), log $log"
for _ in $(seq 1 360); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
  kill -0 $pid 2>/dev/null || { echo "server died; see $log" >&2; tail -20 "$log" >&2; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null || { echo "server not ready after 30 min" >&2; exit 1; }

cd "$ROOT"
for cfg in "${todo[@]}"; do
  echo "=== $cfg"
  status=0
  uv run czech-infer run --config "configs/teachers/$cfg.yaml" --base-url "http://127.0.0.1:$PORT/v1" \
      --requests "$REQ" --out "$RUN_DIR/runs/$cfg" --progress-s 60 || status=$?
  [[ $status -eq 0 || $status -eq 3 ]] || { echo "run failed ($status)" >&2; continue; }   # 3: some requests failed
  uv run czech-infer export "$RUN_DIR/runs/$cfg" --requests "$REQ" --with-reasoning --with-meta \
      --out "$RUN_DIR/predictions/$cfg.jsonl"
  uv run czech-bench score "$RUN_DIR/predictions/$cfg.jsonl" --version bench-0.2 --all --model "$cfg" \
      --out "$RUN_DIR/results/$cfg.json" --per-case "$RUN_DIR/results/$cfg.cases.jsonl" > /dev/null
  uv run czech-bench judge-requests "$RUN_DIR/predictions/$cfg.jsonl" --version bench-0.2 --model "$cfg" \
      --out "$RUN_DIR/judge/requests/$cfg.jsonl"
done
