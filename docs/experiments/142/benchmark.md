# Extended teacher benchmark `teacher-routes-0.2` (#142): tooling

This page covers the tooling for the full teacher comparison. The pilot
([report.md](report.md), `teacher-routes-0.1`) stays as it was. Everything here extends
`scripts/teacher_routes_bench.py`. Production specs run unchanged through czech_gen runs (sampler,
production prompt, parameters, output budget, validators, retries) via the #5 runner. Each teacher
gets one config copy.

Files:
* `configs/teacher_bench/teacher-routes-0.2.yaml`: the route selection, quotas, strata, and the
  teacher and judge matrix;
* `configs/teacher_bench/teacher-routes-smoke.yaml`: the 2-route smoke;
* [`inventory-0.2.md`](inventory-0.2.md): every task spec of every generation config, written by `inventory2`;
* `benchmark/teacher-routes-0.2/`: written by `freeze` once the coordinator has built the cases. It is not committed yet;
* `tests/test_teacher_bench.py`: stub teachers and judges, no network.

## 1. Route inventory (`inventory2`)

`inventory2` reads every `configs/generation/*.yaml`. "Production" means `mode: production`,
newest first, ordered by last commit time. Uncommitted files use their file time, so a new wave-2
config counts as the latest. Registered teacher generators with no config are listed too. Each
`(task, generator)` row shows:
* its kind;
* the newest production config and its *n*, plus the sum over all production configs;
* trial-only configs, upstream tasks, generator and prompt versions;
* earlier evidence (bench-0.2, the #8 pilot, UD gold, teacher-routes-0.1) and the issue;
* a priority score.

Routes whose targets are deterministic, gold or tool annotations, projected, or hybrid (built
deterministically on upstream teacher records) are listed separately as needing no teacher call.

Current state (main at 0639355):
* 85 teacher routes: 62 with a production config, 21 trial-only, 2 with no config;
* 96 routes that need no teacher.

Re-run it after the wave-2 production configs land:

```bash
uv run python scripts/teacher_routes_bench.py inventory2 --out docs/experiments/142/inventory-0.2.md
```

**Selection (40 routes).** All 40 are in the selection config, each with a one-line reason:
* the 14 pilot routes. `ext.ner`, `ext.events`, `hist.modernize` and `ret.query_generate` get 80
  cases each: undecided or high volume;
* the 12 high-volume routes without comparative evidence (report section 9): register transfer,
  shorten, titles, keywords, keyphrases, custom entities, constrained translation, sentiment,
  structured summaries, custom categories, query classification, span highlighting;
* routes of the expansion issues:
  * #141: briefs;
  * #14: coreference, teacher-checked entity linking;
  * #36: claim verification, NLI;
  * #35: multi-passage QA, evidence sufficiency at depth 2, focused summaries, search bundles;
  * #34: Wiktionary-grounded archaism glosses, word sense;
* one schema-records route;
* two gold-reference routes: morphology with UD gold, plus extractive summaries.

Three routes have only trial configs today: `ext.entity_link`, `hist.archaism_explain` (gloss)
and `lex.word_sense`. `plan` flags them, and picks up their production configs automatically once
those exist.

## 2. Case set (`plan`, case building, `freeze`)

`plan` resolves each route to the spec of its newest production config. A route can instead name
`source:` or give an inline `spec:`. `plan` removes per-task teacher profiles and keeps the other
teacher settings: output budget, budget cap, retry temperature. It also adds any upstream task a
derived route needs and that is not selected (quota × `upstream_factor`). It then assigns:
* **depth:** 0 for root routes, 1 + the upstream's depth otherwise;
* **group:** a second generator of the same task id goes to group `b`, because a run config holds
  one spec per task id. Derived routes only read group `a`.

**Strata.**

| stratum | documents (`redistribution`) | teachers and judges |
|---|---|---|
| `open` | `[allowed]`: Wikipedia, Wikisource, psp.cz, UD CAC/CLTT/PUD | all teachers, including closed references and hosted judges |
| `local_only` | `[restricted, noncommercial, unknown]`: BUT-LCC news and web, semANT real OCR, PDT-C and non-redistributable UD | all teachers and judges since 2026-12-28 (local endpoints only before) |

**Policy change (2026-12-28).** `czech_gen.policy.HOSTED_CLASSES` now admits every class, so the
strata are licence strata reported separately, and the `local_only` name is kept only because it
is part of the unit names. `plan` writes hosted-teacher configs for both strata, every case is
labelled `open` access, and `judge2-requests` sends every case to a hosted judge. With a narrower
`HOSTED_CLASSES` the former behaviour returns: no hosted-teacher config for `local_only`,
`check_hosted` refusing one anyway, and hosted judges getting only open cases (tested with that
policy in tests/test_teacher_bench.py).

Each route's quota (default 50) is split by `local_share` (default 0.3). A route with no eligible
local document gets its whole quota in `open`. Mixture cells with no eligible document in a
stratum are dropped and the remaining weights are kept. `plan` warns when a stratum has fewer
eligible documents than cases. All cases come from the v0.3 **validation** split under the bench-0.2
exclusions and every registered extra manifest. The teacher-routes-0.1 pilot documents are
therefore excluded, so 0.2 is disjoint from the pilot cases that wave-2 prompt work could have seen.

**Units and pairing.**
* `plan` writes one config per (stratum, depth, group) unit and enabled teacher:
  `<prefix>-<stratum>-d<depth>[group].<teacher>.yaml`.
* Only `name` and `teacher.profile` differ between them, and neither is in the run fingerprint.
* Every config has:
  * `purpose: heldout_evaluation` and `mode: smoke`;
  * `splits: [validation]`;
  * the stratum's `redistribution`;
  * `evaluates_benchmarks: [teacher-routes-0.2]`, explained below.

**Case building** uses the baseline: the local FP8 Gemma, which must be a local endpoint.
1. `run` without `--cases` samples a unit, generates its local targets and runs the teacher.
2. Depth-1 units then sample from the baseline's accepted depth-0 records (`upstream_runs`),
   depth-2 units from depths 0 and 1.

So derived routes are built on **fixed upstream records**, and every teacher grades the same
candidates and answers the same questions. In production the upstream comes from the same teacher.

**`freeze`** reads the baseline's case runs and writes `benchmark/teacher-routes-0.2/`:
* `cases.jsonl`: per case:
  * case id, unit, stratum, depth, **access** (`open` / `local_only`), task, generator;
  * parameters: strings longer than 80 characters are replaced by a hash, so no source text is stored;
  * strata, input sha256, every source span with `text_sha1`;
  * the attempt-1 `request_sha256` and the teacher-independent `base_sha256` of each part.
* `exclusions.json`: all case documents and split components.
* `manifest.json`: units with fingerprints, config and instance hashes; routes with source config
  hashes and spec hashes; generator and prompt versions with prompt-template hashes; counts.

`--register` appends the exclusions to `benchmark/extra_exclusions.yaml`. The registered 0.1
entry is never changed, and a changed 0.2 file is refused. From then on, every generation run
and every export excludes these documents.

**`evaluates_benchmarks`** (new, `czech_gen/run.py`, `czech_gen/exclusions.py`). A run with
`evaluates_benchmarks: [teacher-routes-0.2]` is exempt from that one registered manifest. This
lets the benchmark's own teacher runs read its cases after registration. All other manifests
still apply. The key is only allowed with `purpose: heldout_evaluation`, and it is part of the run
fingerprint. Exports always apply every manifest, and they refuse held-out evaluation records anyway.

## 3. Multi-teacher runs (`run`)

`run --cases <case run>` requires the case run's fingerprint and copies its frozen instances.
With `--manifest cases.jsonl` it also checks every input hash against the frozen manifest. It then
runs only the teacher: retries, collection and validation are the production ones.

Each run appends a session to `<run>/bench_run.json`:
* teacher wall time, rounds;
* answers and prompt/completion tokens from the ledger, which includes failed and retried
  attempts; API cost;
* model, endpoint, endpoint fingerprint;
* the **server record**, which gives `gpu_hours = teacher_s × gpus / 3600`.

`scripts/serve_vllm.sh` writes a server record when `SERVER_RECORD=path` is set: host, GPU count
and ids, GPU type, TP/DP, model, revision, quantization, port. In the selection, a teacher's
`server:` points to that file.

Teacher endpoints:
* **Local:** `base_url` per server and port in the selection. A run can also override it with
  `--base-url` or `--concurrency`; neither is part of the teacher fingerprint.
* **Hosted:** closed references are marked `evaluation_only` and get configs only for the open
  stratum. Their records, like every record of these runs, have purpose `heldout_evaluation`, so
  `czech_gen.heldout.training_problem` keeps them out of export, presentation and czech_train.
  Judge outputs are czech_infer results, never records.

Measure throughput with one run at a time per server. On the shared teacher server, the numbers
are a lower bound, and the server record says `shared: true`.

## 4. Evaluation

* **`check`:** completeness and pairing. For every planned (unit, teacher) it reports one of:
  `missing`; `empty` (no cases); `mismatch` (another fingerprint, or other instances than the case
  run); `incomplete` (unfinished instances); `complete`. It also counts attempt-1 prompt hashes
  (`base_sha256`) that differ from the baseline's, and parts the run never sent. `--strict` exits 1
  on any problem.
* **`evaluate2`:** mechanical results per run and task, built on the pilot's `mechanical()`:
  * statuses, including skipped;
  * first-attempt validity, requests and retries;
  * rejection reasons, final and at the first attempt;
  * tokens and cost;
  * the `bench_run.json` data;
  * missing runs.
* **`judge2-requests`:** one request per case, with the baseline's exact attempt-1 instructions
  and all teachers' candidates, blind and shuffled per case.
  * `--show raw` (default) shows the final accepted answer, in the format the instructions
    asked for.
  * `--show canonical` shows the **accepted canonical target rendered in the task's requested
    representation** (`render_target`, the representation named per candidate): the content that
    becomes training data. If no rendering can show the target, the canonical JSON without offsets
    is shown. **Do not use it for teacher selection.** The judge compares a candidate with the
    teacher's instructions, and the student representations differ from the teacher format: item
    ids instead of numbers (`seg.intruder`, `lex.word_sense`), Czech labels where the instructions
    ask for English enums (`sem.nli`), one dimension of eight (`ret.query_classify`), bullets without
    the requested support quotes (`sum.focused`), no `duvod` field (`ret.evidence_sufficiency`), no
    sentence numbers (`ext.custom_entities`, `ext.coreference`). In the 0.2 run the judge rejected
    correct answers for their format: such routes scored 0–0.2 for every teacher, and agreement with
    the second judge was Pearson 0.52 instead of 0.75 with raw answers (results-0.2.md). Rendering is
    tested mechanically (`tests/test_render.py`), not by the judge.
  * `--show first` shows the first answer: the first-attempt diagnostic. Only candidates that were
    not accepted at attempt 1 are judged again; for the others the first answer equals the final
    one, so its judgement is reused.
  * The endpoint decides access: a hosted judge gets only cases whose instance and candidate
    sources are all `allowed`, and the rest are counted.
  * `--access local_only` with a local endpoint builds the local judge's file.
  * `<out>.meta.json` records all this. `judge-run` refuses to send a file that may hold
    local_only cases to a hosted endpoint.
  * `--fraction 0.2` selects a stable subset of cases (by hash) for the second judge.
* **Strict judge validation** (`judgement_problem`):
  * every key present;
  * scores are integers 1–5 (`czech` may be null) and never booleans;
  * `usable` is a JSON boolean;
  * `errors` is a list of at most 3 strings.

  An invalid or absent judgement, a failed judge request, or a missing or unfinished run is
  **missing**, never a rejection. Yields count only rejected or skipped outcomes and validly judged
  accepted targets.
* **Gold and deterministic references:**
  * `gold-morph`: the morphology routes against UD gold (`czech_gen.pilot.morph_agreement`).
  * `gold-translate`: the production `translate` prompt on the 75 bench-0.2 WMT cases with human
    references, scored with chrF (`czech_bench.metrics`). It runs on local endpoints only, because
    WMT is not redistributable.
* **`report2`:** per route and teacher:
  * accepted / rejected / skipped, first-attempt validity, retries;
  * judged and missing judgements;
  * mean overall and usable share with 95 % bootstrap intervals;
  * usable yield, first-answer usable share;
  * tokens per case;
  * **cost per 1,000 usable accepted examples**: API $, or GPU-hours. A unit's GPU time is
    shared among its routes by completion tokens, an approximation.

  It also reports:
  * paired per-route differences against the baseline (Δ overall, Δ yield, paired bootstrap), and pooled;
  * throughput per run (teacher wall s, requests, tokens, output tok/s, GPUs, GPU-h, $);
  * invalid and missing judgements per teacher;
  * second-judge agreement: Pearson r of overall, identical and within-1 rates, usable agreement
    and Cohen's κ, pairwise-preference agreement;
  * gold tables.

  `--judge` takes several `DIRS:KEY` sets, for example the hosted judge on open cases plus the
  local judge on local_only cases. Within a case, every candidate has the same judge.

## 5. Judge configuration and cost

| role | endpoint | cases | why |
|---|---|---|---|
| primary | Claude Sonnet 5.5, `configs/teachers/judge_sonnet.yaml` | open | the validated primary judge of #6, from a family independent of every candidate |
| second | GPT-6.2 sol (reasoning medium), `configs/inference/openrouter_primary.yaml` | stable 20 % of open cases | calibration; κ and pairwise agreement |
| local | a local model that is not itself a candidate in the comparison (gpt-oss-120b only if it is not a candidate, otherwise the larger local model) | local_only | restricted text cannot go to a hosted judge |

Measured on the pilot ledgers (3 candidates per request, `--show` raw or target):

| judge | $ per request | tokens in / out per request |
|---|---:|---:|
| Sonnet 5.5 | 0.0133 | 3,237 / 686 |
| GPT-6.2 sol | 0.0099 | 1,996 / 496 |

This implies about $2/M input and $10/M output for Sonnet. The instructions dominate the input
and are sent once per case, while the output grows by about 230 tokens per candidate.

**Estimated cost per 1,000 judged cases:**

| candidates per case | Sonnet 5.5 | per 1,000 candidate judgements | GPT-6.2 sol |
|---|---:|---:|---:|
| 3 | ~$13 | ~$4.4 | ~$10 |
| 6 | ~$22 | ~$3.7 | ~$16 |

**For the full matrix:** about 1,400 open cases and 6 candidates.
* Primary: ~$31.
* Second judge (20 %): ~$5.
* First-answer re-judging: only the roughly 10 % of candidates that were retried, ~$3.
* Local judge on about 600 local_only cases: GPU time only, about 0.3 GPU-h at the pilot's local rates.

The estimates printed by `judge2-requests` (`est_prompt_tokens`, `est_completion_tokens`) refine
this for the frozen case set before spending.

## 6. Smoke (2 routes × 5 cases per stratum)

`configs/teacher_bench/teacher-routes-smoke.yaml`: `ext.ner` and `sum.abstractive`, with outputs in
`$CZECH_CORPUS_DATA/generation/tb142x-smoke-*`.

Teachers and runs:
* the local FP8 Gemma (127.0.0.1:8016, the shared server on sophie4 GPU 1) built the cases for
  both strata: open 9 cases (NER 4 after mixture rounding, summary 5), local_only 10;
* the hosted `gemma-31b-or` answered the 9 open cases;
* `check`: all 3 runs complete, 0 different prompts, 0 unsent parts.

Judges:
* local judge (the FP8 Gemma, for the smoke only, because it judges its own outputs): 19 cases;
* first-answer judgements: 19 cases;
* hosted Gemma 31B as a stand-in second judge: on the 9 open cases only. The 10 local_only cases
  were withheld from it by policy.

Results:
* All judgements were valid.
* Second-judge agreement: usable κ 0.87, Pearson r 0.87.
* Throughput, local: 36–61 output tok/s at concurrency 16 on the shared server, which is a lower
  bound; 0.011 GPU-h in total.
* Spend: $0.0011 for teacher calls and $0.0021 for judging, **$0.003** in all.

The numbers only show that the machinery works; with 5 cases per route they say nothing about the models.

## Full benchmark: how to run

```bash
export CZECH_CORPUS_DATA=$HOME/llm/czech_llm_data G=$CZECH_CORPUS_DATA/generation   # sophie4
export OPENROUTER_API_KEY=$(cat ~/.config/czech_llm/openrouter.key)                # hosted refs/judges only
B="uv run python scripts/teacher_routes_bench.py"; S=configs/teacher_bench/teacher-routes-0.2.yaml
C=$G/tb142x-configs E=$G/tb142x-eval

# 0. inventory and selection (after the wave-2 production configs are merged); enable the teachers
#    in $S whose servers are up, each with base_url and a server record:
#    GPUS=7 MODEL=... PORT=8017 SERVER_RECORD=$G/tb142x-servers/gemma-26b-a4b.json scripts/serve_vllm.sh
$B inventory2 --out docs/experiments/142/inventory-0.2.md
$B plan --selection $S --out $C                         # warnings: short strata, trial-only routes

# 1. build the cases with the baseline, depth by depth (d0 and d0b, then d1, then d2), both strata
for u in $(jq -r '.units[] | select(.depth==0) | .unit' $C/plan.json); do
  $B run --config $C/$u.gemma-31b-fp8.yaml --out $G/$u.gemma-31b-fp8 --plan $C/plan.json; done
for d in 1 2; do for u in $(jq -r ".units[] | select(.depth==$d) | .unit" $C/plan.json); do
  $B run --config $C/$u.gemma-31b-fp8.yaml --out $G/$u.gemma-31b-fp8 --plan $C/plan.json; done; done

# 2. freeze and register the case set (commit benchmark/teacher-routes-0.2 and the registry)
$B freeze --plan $C/plan.json --root $G --out benchmark/teacher-routes-0.2 --register

# 3. every other teacher on the frozen cases (one run per server at a time for throughput)
for t in gemma-26b-a4b qwen38-27b qwen4-35b-a3b gpt-oss-120b gpt-6-luna gemini-35-fl; do
  for u in $(jq -r --arg t $t '.units[] | select(.configs[$t]) | .unit' $C/plan.json); do
    $B run --config $C/$u.$t.yaml --out $G/$u.$t --cases $G/$u.gemma-31b-fp8 \
       --manifest benchmark/teacher-routes-0.2/cases.jsonl --plan $C/plan.json; done; done
$B check --plan $C/plan.json --root $G --strict

# 4. evaluation (hosted judges get every case under the policy of #166; no local judge)
$B evaluate2 --plan $C/plan.json --root $G --out $E/mechanical.json
$B judge2-requests --plan $C/plan.json --root $G --out $E/primary.jsonl --endpoint configs/teachers/judge_haiku.yaml
$B judge2-requests --plan $C/plan.json --root $G --out $E/second.jsonl --fraction 0.3 \
   --endpoint configs/teachers/judge_sonnet.yaml
$B judge2-requests --plan $C/plan.json --root $G --out $E/first.jsonl --show first \
   --endpoint configs/teachers/judge_haiku.yaml
$B judge-run --requests $E/primary.jsonl --config configs/teachers/judge_haiku.yaml --out $E/judge-primary
$B judge-run --requests $E/second.jsonl --config configs/teachers/judge_sonnet.yaml --out $E/judge-second
$B judge-run --requests $E/first.jsonl --config configs/teachers/judge_haiku.yaml --out $E/judge-first
$B gold-morph --plan $C/plan.json --root $G --out $E/gold_morph.json
for t in <every local teacher>; do      # local teachers (gold-translate refuses hosted endpoints)
  $B gold-translate --cases $CZECH_CORPUS_DATA/benchmark/bench-0.2/cases.jsonl.gz \
     --endpoint configs/teachers/<endpoint of $t>.yaml --base-url <its URL> --out $E/gold-translate.$t; done
$B report2 --plan $C/plan.json --mechanical $E/mechanical.json \
   --judge $E/judge-primary:$E/primary.key.json \
   --first $E/judge-first:$E/first.key.json --second $E/judge-second:$E/second.key.json \
   --gold $E/gold_morph.json $E/gold-translate.*/scores.json --out docs/experiments/142/results-0.2.md
```

Resuming: `run` and `judge-run` resume where they stopped (run directories and runner stores are
append-only). If a prompt changes after the comparison, re-plan and build a new case version for
the affected routes rather than editing a frozen one.

Paid inference (closed references, hosted judges) needs budget approval under #33.
