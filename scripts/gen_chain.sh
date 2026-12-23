#!/usr/bin/env bash
# Run a generation config to completion (#9): sample, generate local targets and projections,
# run the teacher, and repeat, so that derived tasks (from_task) are sampled once their upstream
# records exist; then generate and validate. Everything is resumable: rerunning continues.
#
#   scripts/gen_chain.sh CONFIG RUN_DIR [N_SCALE] [ROUNDS]
#   scripts/gen_chain.sh configs/generation/prod_rag.yaml $CZECH_CORPUS_DATA/generation/prod-rag "" 4
#
# N_SCALE (optional, 0-1) samples a batch of every task's n (czech-gen sample --n-scale); ROUNDS
# is the depth of the from_task chain plus one (default 3). A config without teacher tasks makes
# teacher-run a no-op.
#
# Success (CHAIN DONE) requires every step to succeed and the final `validate --complete`: every
# sampled instance has a terminal record. Cells the sampler left short (pool or parent records
# exhausted) are not failures. CZECH_GEN overrides the czech-gen command (tests).
set -euo pipefail   # a failed step stops the chain (no CHAIN DONE)
cfg=$1; out=$2; scale=${3:-}; rounds=${4:-3}
cd "$(dirname "$0")/.."
gen=(uv run czech-gen)
[[ -x .venv/bin/czech-gen ]] && gen=(.venv/bin/czech-gen)
[[ -n "${CZECH_GEN:-}" ]] && read -r -a gen <<< "$CZECH_GEN"
for i in $(seq 1 "$rounds"); do
    echo "== round $i" >&2
    if [[ -n "$scale" ]]; then "${gen[@]}" sample --config "$cfg" --out "$out" --n-scale "$scale"
    else "${gen[@]}" sample --config "$cfg" --out "$out"; fi
    "${gen[@]}" generate --config "$cfg" --out "$out"
    "${gen[@]}" teacher-run --config "$cfg" --out "$out"
done
"${gen[@]}" generate --config "$cfg" --out "$out"
"${gen[@]}" validate --config "$cfg" --out "$out" --complete
echo "CHAIN DONE" >&2
