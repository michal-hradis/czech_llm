#!/usr/bin/env bash
# Teacher selection (#6, docs/teachers.md): judge the open-ended outputs of evaluated configurations.
#
#   OPENROUTER_API_KEY=... scripts/judge_teachers.sh [config ...]     # default: every judge/requests/*.jsonl
#
# For each configuration:
#   1. the primary judge (configs/teachers/judge_sonnet.yaml) judges every valid output of
#      sum.abstractive and hist.modernize; invalid or truncated judgements are re-run (RETRIES
#      rounds, default 3, each into a new run directory, merged with --later-wins);
#   2. after the first run and after every retry round the judgements are exported and the judge
#      metrics merged into results/<config>.json (judge-score --results);
#   3. the second judge (configs/inference/openrouter_primary.yaml, another family) judges the
#      fixed subset judge/second_judge_cases.txt (czech-bench judge-subset) for the favouritism check.
# Settings (environment): RUN_DIR (default $CZECH_CORPUS_DATA/runs/teachers), RETRIES, SECOND=0 to skip step 3.
set -euo pipefail
: "${CZECH_CORPUS_DATA:?set CZECH_CORPUS_DATA}"
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY}"
RUN_DIR=${RUN_DIR:-$CZECH_CORPUS_DATA/runs/teachers}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
J=$RUN_DIR/judge
PRIMARY=configs/teachers/judge_sonnet.yaml
RETRIES=${RETRIES:-3}                     # retry rounds for invalid / truncated judgements
SECONDARY_CFG=configs/inference/openrouter_primary.yaml
mkdir -p "$J"/{runs,sonnet,gpt,retry}

configs=("$@")
if [[ ${#configs[@]} -eq 0 ]]; then
  for f in "$J"/requests/*.jsonl; do configs+=("$(basename "$f" .jsonl)"); done
fi

for cfg in "${configs[@]}"; do
  req=$J/requests/$cfg.jsonl
  echo "=== $cfg ($(wc -l < "$req") judge requests)"
  dirs=("$J/runs/$cfg.sonnet")
  uv run czech-infer run --config $PRIMARY --requests "$req" --out "${dirs[0]}" --progress-s 120 || true
  # export and score after the first run and after every retry round (the last one included)
  for ((round = 1; ; round++)); do
    uv run czech-infer export "${dirs[@]}" --later-wins --requests "$req" --kind judgements --out "$J/sonnet/$cfg.jsonl"
    uv run czech-bench judge-score "$RUN_DIR/predictions/$cfg.jsonl" "$J/sonnet/$cfg.jsonl" --version bench-0.2 \
        --results "$RUN_DIR/results/$cfg.json" --retry-out "$J/retry/$cfg.jsonl" \
        --inspect "$J/sonnet/$cfg.sample.md" --inspect-n 6 > /dev/null
    [[ -s $J/retry/$cfg.jsonl ]] || break
    if (( round > RETRIES )); then
      echo "$(wc -l < "$J/retry/$cfg.jsonl") judgements still invalid after $RETRIES retry rounds" >&2
      break
    fi
    echo "retry round $round: $(wc -l < "$J/retry/$cfg.jsonl") judgements"
    dirs+=("$J/runs/$cfg.sonnet.retry$round")
    # re-run the original requests of those ids (identical contents, so the runs merge)
    python3 -c 'import json, sys; print("".join(json.loads(l)["id"] + "\n" for l in open(sys.argv[1])), end="")' \
        "$J/retry/$cfg.jsonl" > "$J/retry/$cfg.ids"
    uv run czech-infer run --config $PRIMARY --requests "$req" --ids "$J/retry/$cfg.ids" --out "${dirs[-1]}" || true
  done
  if [[ ${SECOND:-1} != 0 && -s $J/second_judge_cases.txt ]]; then
    ids=$J/second_judge_ids.txt
    sed -e '/^sum\./s/$/#summary_faithfulness/' -e '/^hist\./s/$/#modernization/' "$J/second_judge_cases.txt" > "$ids"
    uv run czech-infer run --config $SECONDARY_CFG --requests "$req" --ids "$ids" --out "$J/runs/$cfg.gpt" || true
    uv run czech-infer export "$J/runs/$cfg.gpt" --requests "$req" --ids "$ids" --kind judgements --out "$J/gpt/$cfg.jsonl"
  fi
done
