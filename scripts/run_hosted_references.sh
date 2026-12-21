#!/usr/bin/env bash
# Teacher selection (#6, docs/teachers.md): closed reference models through OpenRouter. Runs the
# benchmark requests with the runner (#5), exports, scores and writes the judge requests, like
# scripts/run_teachers.sh but without a server (no servers/<config>.json: the report treats the
# configuration as hosted and reports $ per 1,000 requests instead of GPU time).
#
#   OPENROUTER_API_KEY=... scripts/run_hosted_references.sh gpt-6-luna.none gemini-3.5-flash-lite.minimal
#
# RUN_DIR as in scripts/run_teachers.sh. Only texts that may be sent to a hosted service: bench-0.2's
# sources are the ones its silver references were made from through the same API (docs/benchmark.md).
set -euo pipefail
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY}"
: "${CZECH_CORPUS_DATA:?set CZECH_CORPUS_DATA}"
[[ $# -gt 0 ]] || { echo "usage: scripts/run_hosted_references.sh <config> ..." >&2; exit 1; }
RUN_DIR=${RUN_DIR:-$CZECH_CORPUS_DATA/runs/teachers}
REQ=$RUN_DIR/requests.jsonl
cd "$(dirname "$0")/.."
mkdir -p "$RUN_DIR"/{runs,predictions,results,judge/requests}
for cfg in "$@"; do
  echo "=== $cfg"
  rm -f "$RUN_DIR/servers/$cfg.json"        # hosted: no serving record
  status=0
  uv run czech-infer run --config "configs/teachers/$cfg.yaml" --requests "$REQ" --out "$RUN_DIR/runs/$cfg" \
      --progress-s 60 || status=$?
  [[ $status -eq 0 || $status -eq 3 ]] || { echo "run failed ($status)" >&2; continue; }
  uv run czech-infer export "$RUN_DIR/runs/$cfg" --requests "$REQ" --with-reasoning --with-meta \
      --out "$RUN_DIR/predictions/$cfg.jsonl"
  uv run czech-bench score "$RUN_DIR/predictions/$cfg.jsonl" --version bench-0.2 --all --model "$cfg" \
      --out "$RUN_DIR/results/$cfg.json" --per-case "$RUN_DIR/results/$cfg.cases.jsonl" > /dev/null
  uv run czech-bench judge-requests "$RUN_DIR/predictions/$cfg.jsonl" --version bench-0.2 --model "$cfg" \
      --out "$RUN_DIR/judge/requests/$cfg.jsonl"
done
