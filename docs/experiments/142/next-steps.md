# teacher-routes-0.2: where we are and what comes next (#142, #33)

## Done

| roadmap phase | status | where |
|---|---|---|
| 1. Finish task implementation and generation preparation | done | #155–#167; hosted models may get every source class (#166) |
| 2. Extend the teacher benchmark to the prepared routes | done | 52 routes configured, 46 with enough validation cases; 1,892 frozen cases on 891 documents (#167) |
| 3. Benchmark and select teachers | done | [results-0.2.md](results-0.2.md), [recommendations-0.2.md](recommendations-0.2.md) (#169) |
| 4. Generate, validate and export | waiting | this document |

The outcome of phase 3 in one line: **Gemma 4 31B FP8 is the teacher of every phase 4 route**. It has
the best local mean yield (0.71). It is not the best on every route: in paired comparisons other
local models are ahead on multi-hop pairs (+0.47, 15 cases), criterion grades (+0.19, 26 cases) and
questions for an answer (+0.18, 45 cases), all judged by Haiku. Those routes are usable with Gemma
as described below, so one teacher is enough. The hosted models (GPT-6 Luna 0.84, Gemini 3.5
Flash-Lite 0.76) are references: their outputs are not training data.

## Before phase 4

### 1. Every teacher route: ready or excluded

Each teacher route with a phase 4 config is either **ready** for generation or **excluded** from it.
`morph.lemmatize` and `search_bundle`, weak in the benchmark, have no phase 4 config and need no
decision.

How it was decided:

* **Evidence:** the benchmark's Haiku yield (usable accepted targets per case), the share of Gemma's
  accepted targets that the stricter Sonnet accepts, the local-judge trial below, and a reading of
  Gemma's outputs by Claude (Opus 5.6). The reading was done on samples of about 3 to 60 outputs per
  route and is not a human check.
* **Rule:** ready when most (about 60 %) of the accepted targets are correct, or when a local filter
  makes them so at an affordable loss. Otherwise excluded. The training data does not have to be
  perfect (Michal, 2026-12-28): where the typical fault is mild (an incomplete answer, not wrong
  Czech or a changed meaning), a route is kept with a lower bar.
* The Sonnet samples are small (counts are given), so they separate good from bad routes, not
  neighbouring ones.

| route (config) | planned | Haiku yield | Sonnet accepts | decision |
|---|---:|---:|---:|---|
| `gen.brief_for_text` (prod4_briefs) | 24,000 | 0.59 | 8/13 | **ready** |
| `ret.query_generate / query_bundle` (prod4_teacher_66) | 20,000 | 0.80 | 11/17 | **ready**; rejections concern secondary variants (`broad`, `context`) |
| `sum.abstractive` (prod4_teacher_66) | 16,000 | 0.73 | 7/11 | **ready** |
| `sum.abstractive`, audiences (prod5_summary_audience) | 6,000 | – | – | **ready**; same teacher and task, audience variant not benchmarked: spot check |
| `ext.events` (prod4_teacher_66) | 12,000 | 0.56 | 14/23 | **ready**; typical fault is a missed event |
| `rw.simplify` (prod4_teacher_66) | 10,000 | 0.74 | 9/19 | **ready with the local filter at score ≥ 4**: estimated 4,000 to 5,000 kept at roughly 55 to 70 % right; the added faults are mostly too little simplification (score 5 kept about 1,600, nearly all right, but only mild edits) |
| `rw.paraphrase` (prod4_teacher_66) | 40,000 (was 12,000) | 0.56 | 4/17 | **ready with the strict local filter** (score 5): expect about 5,000 kept; unfiltered, about half have wrong Czech or a shifted meaning, so the quota is raised instead of the threshold lowered |
| `gen.question_for_answer` (prod4_teacher_66) | 10,000 | 0.49 | 6/11 | **ready with the local filter**: expect about 4,300 kept |
| `ext.ner / ner_scope` (prod5_ner_scope) | 8,000 | 0.39 | 4/7 | **ready**; the low yield is mostly skipped instances, 72 % of the accepted are usable |
| `ret.relevance_classify / criterion_grades` and its `ret.rerank` (prod5_rag35) | 4,000 + 2,000 | 0.77 | 5/7 | **ready** |
| multi-hop pairs → `sem.multi_passage_qa` (prod5_multihop) | 9,000 → 5,000 | 0.20 → 0.88 | 1/2 → 2/2 | **ready, final QA records only** (below) |
| `seg.intruder` (prod5_intruder_hard) | 6,000 | 0.96 | 3/3 | **ready** |
| `rw.shorten` follow-up (followup_shorter) | 3,000 | 0.86 | 7/8 | **ready** |
| `lex.word_sense` (prod5_lexical_teacher) | 3,000 | 0.79 | 2/2 | **ready** |
| `lex.expression_explain` (prod5_lexical_teacher) | 900 | 0.67 | 1/1 | **ready**; 6 cases: spot check |
| `hist.archaism_explain` (prod5_lexical_teacher) | 1,200 | – | – | **ready**; about 14 of 16 glosses read were right: spot check |
| `eval.claim_alignment` (prod_claim_alignment) | 3,000 | – | – | **ready**; 12 of 12 read looked right |
| `ext.entity_link` (entity_link_checked) | 700 | – | – | **ready**; samples read looked right: spot check |
| consolidation (consolidate_retrieved) | 800 | – | – | **ready**; watch `povolání` marked "shoda" when the sources give different parts, and namesakes |
| `ext.atomic_claims` (prod4_teacher_66) | 8,000 | 0.66 | 10/22 | **ready, unfiltered**: about 45 % fully right; the typical fault is a claim that is not fully standalone or merges two facts, and the list stays mostly useful (the only filter that helps needs about 6,500 thinking tokens per target) |
| `hist.orthography_normalize` (prod5_lexical_teacher) | 5,000 (~1,000 expected) | 0.36 | 1/1 | **ready**: 27 of 40 trial records were right, 11 kept one old spelling, 2 wrong; small because of few and repetitive sources |
| `ret.query_expansion`, Wiktionary (prod5_rag35) | 3,000 | 0.50 (2 cases) | 1/1 | **ready**: about 85 % precise; the deterministic prod5_expansion_inflect stays too |
| `hist.modernize` (prod4_teacher_66) | 8,000 | 0.45 | 6/21 | **excluded**: about 29 % right; archaic forms left in place and some invented words teach the opposite of the task; even Haiku at score ≥ 4 is right on only 11 of 18 it keeps |
| `eval.response_errors`, student assessment (eval_student_teacher) | smoke only | – | – | **excluded**: its generator refuses production until it is calibrated |

The routes without a teacher are ready: prod4_writing (section 2), prod4_expand_notes, prod5_det28 and
its temporal part, prod5_expansion_inflect, prod5_spelling_scope.

No ready route reads records of an excluded one. `hist.modernize` has `n: 0` in its production
config: nothing is generated, and the route definition the benchmark resolves stays in place.

One condition: `seg.split` in prod5_det28 waits for the paragraph filter of #171, because in about 45 %
of the existing paragraph records a target is very short or does not end like a sentence (often a
heading or a list line).

**Multi-hop.** The 0.20 is the yield of the intermediate question, judged alone: Gemma misspells names
and sometimes pairs unrelated subjects. The chain then answers each question again and keeps it only
if the answers agree. Of 56 final records of the trial (`w2r35-prod5-multihop-trial`) read, most were
correct; the remaining faults are a misspelled name or a vague question. The pairs themselves must
not be exported as `ret.query_generate` examples.

**Existing records of the weak routes.** prod-export-v4 holds 30,073 paraphrase, 13,455
modernization and 12,656 claims examples from earlier prompt versions of the same teacher. They stay
in v4, which is frozen. For prod-export-v5, pass the paraphrases through the same
strict filter, keep the claims (down-weighted if the new ones suffice) and down-weight or drop
modernization: the evidence above applies to them too.

### Local judge trial

Question: can a local model replace the hosted judge as a filter, so that no hosted model touches the
training data? The candidates got the benchmark's rubric, one target at a time, on the cases that
Sonnet also judged (all local teachers' outputs). *Precision* is the share of kept targets that Sonnet
accepts; *recall* the share of Sonnet-accepted targets that are kept.

Five weak routes together (claims, summary, modernization, paraphrase, question for answer; 30 % of
the targets are accepted by Sonnet):

| judge | threshold | targets | keeps | precision | recall |
|---|---|---:|---:|---:|---:|
| Haiku 5.5 (hosted, reference) | usable | 490 | 0.50 | 0.54 | 0.89 |
| Haiku 5.5 (hosted, reference) | usable, ≥ 4 | 490 | 0.34 | 0.70 | 0.78 |
| Qwen3.5-122B, thinking | ≥ 4 | 464 | 0.54 | 0.52 | 0.92 |
| Qwen3.5-122B, thinking | 5 | 464 | 0.22 | 0.70 | 0.49 |
| Qwen3.5-122B, no thinking | ≥ 4 | 482 | 0.34 | 0.54 | 0.59 |
| Qwen3.5-122B, no thinking | 5 | 481 | 0.11 | 0.89 | 0.32 |
| gpt-oss-120b, low effort | ≥ 4 | 490 | 0.59 | 0.44 | 0.85 |
| Qwen3.8-27B, thinking (claims only, stopped) | ≥ 4 | 67 | 0.13 | 0.89 | 0.40 |

* **No local judge replaces Haiku on every weak route**, and none, Haiku included, rescues modernization
  (Haiku at ≥ 4 is right on 11 of 18; the strict local filter on 2 of 4).
* **Qwen3.5-122B without thinking is a usable strict filter.** It rejects many good targets, but what it
  scores 5 is nearly always right, and a verdict is only about 60 tokens:

  | route | threshold | right / kept, all local teachers (Sonnet) | kept of Gemma's targets |
  |---|---|---:|---:|
  | `gen.question_for_answer` | ≥ 4 | 31/33 | 19 of 44 |
  | `rw.simplify` | 5 | 11/11 | 8 of 49 |
  | `rw.paraphrase` | 5 | 11/13 | 6 of 47 |

  None of the six kept Gemma paraphrases has a Sonnet verdict; Claude read them and found all six
  correct, and all eight kept simplifications too. The kept simplifications are mild edits, so the
  filter costs some variety. Being local, it needs no change to the rule on hosted models.
* The filter does not suit claims (13/29 at ≥ 4; it scores almost none 5).
* Thinking verdicts cost about 6,500 tokens each. Qwen3.8-27B managed about 4 verdicts a minute on
  one GPU and was stopped after 82 of 491.
* gpt-oss-120b was run at low effort only; medium effort was too slow to finish.
* A hosted filter (option (c) of the earlier version of this document) is no longer proposed.

Data: `generation/tb142x-localjudge`; scripts: `tb142x-tools/local_judge.py`, `local_judge_report.py`.

**Sample of the weak routes:** [samples/weak-routes-0.2.csv](samples/weak-routes-0.2.csv): 72 cases,
12 per route, with the task input, the accepted answer of each of the 8 models and the Haiku
judgement. Only cases whose every source is openly licensed, because the repository is public; that
leaves out `hist.orthography_normalize`.

### 2. prod4-writing: regenerate it on sophie4

`prod4-writing` is the existing set of open-ended writing examples whose answers are real
human-written texts, not model output:
* `gen.continue`: continue this text;
* `gen.text_from_brief`: write a text from this brief.

They are cut from Wikipedia and other v0.3 documents (`configs/generation/prod4_writing.yaml`).

* **The problem:** it was sampled before a bug in the quality filter was fixed. Wikipedia articles
  with an appendix section (References, Literature …) were silently treated as ineligible, so the
  set lacks them. The examples it contains are correct; only the selection of documents is skewed.
* **Why it matters now:** the new teacher-written briefs (`configs/generation/prod4_briefs.yaml`)
  must not reuse the texts of prod4-writing (`avoid_targets`), and that check reads the
  prod4-writing run directory. The old run has been copied to sophie4 (see Data locations).
* **Proposal:** regenerate it on sophie4 with the fixed code before the briefs, and keep the old run
  under another name. It needs no teacher (the targets are copied from the source) and runs on the CPU.

### 3. 378 NER / entity / coreference examples with missing entities: no decision needed, proposal: re-parse them

The teacher answers for entity tasks list entities by their text. A parser then finds each mention's
position in the source. Before #150 the parser sometimes failed to find a mention, for example a
repeated occurrence or a word split by an OCR line-break hyphen, and silently dropped it.

The re-check in [retrial_66.md](retrial_66.md) re-parsed all 75,582 accepted records of the earlier
production runs. 378 of them (0.5 %: 268 NER, 68 custom entities, 42 coreference) miss entities that
the fixed parser finds. Such an example tells the student "there is no entity here" where there is
one, so it teaches the student to miss entities.

* **Proposal:** re-parse these 378 records from the stored teacher answers with the fixed parser.
  This needs no new generation and costs nothing. Dropping them instead would also be harmless
  (0.5 %).
* The ids are in `$CZECH_CORPUS_DATA/generation/w2q66-anchor-recheck2.json` on sophie4. The frozen
  exports (prod-export-v4, bench-0.2) stay unchanged; the fix goes into the next export.

## Data locations (sophie4)

Phase 4 runs on sophie4 (`ssh -4 sophie4`; GPUs 1 and 7). Everything it needs is there, under
`$CZECH_CORPUS_DATA` = `/homes/ihradis/llm/czech_llm_data`. On 2026-12-28, everything that existed
only on pchradis2 (`/mnt/maia/czech_llm_data`) was copied to the same relative paths: 2,413 files,
2.18 GB. The copy used `rsync --ignore-existing`, so nothing on sophie4 was overwritten. Checksums
of `prod4-writing`, `sources/v0.3` and `rag-35-multihop-v2` are identical on both machines.

| what | path under `$CZECH_CORPUS_DATA` on sophie4 |
|---|---|
| dataset v0.3 (identical on both machines: same `build.json`, `stats.json`) | `dataset/v0.3` |
| prepared v0.3 sources (needed only to rebuild the dataset) | `sources/v0.3` (copied) |
| corpus quality scores of the briefs and writing routes | `resources/quality/v0.3-train.qwen3-0.6b.jsonl.gz` |
| prod4-writing (section 2; `avoid_targets` of the briefs) | `generation/prod4-writing` (copied) |
| ids of the 378 records with missing entities (section 3) | `generation/w2q66-anchor-recheck2.json` |
| earlier production runs (teacher, local, RAG) and prod-export-v4 | `generation/prod-*`, `prod2-*`, `prod3-*`, `generation/prod-export-v4` |
| the #33 work runs made on pchradis2: deterministic (`det-*`), evaluation (`eval-36-*`), feedback (`fb36-*`), briefs trials (`briefs-141-*`), RAG (`rag-35-*`), prompt-structure exports (`s138-*`), the prod4-writing export | `generation/…` (copied; 219 directories) |
| teacher-routes-0.2: plan and per-unit configs | `generation/tb142x-configs` |
| teacher-routes-0.2: the 112 teacher runs | `generation/tb142x-{open,localonly}-d*.<teacher>` |
| teacher-routes-0.2: judge requests and results, mechanical results, gold-morph, gold-translate, the weak-route CSV | `generation/tb142x-eval` |
| local judge trial: requests and verdicts (section 1) | `generation/tb142x-localjudge` |
| teacher-routes-0.2: logs | `generation/tb142x-logs` |
| bench-0.2 judge validation (made on pchradis2) | `benchmark/bench-0.2/judge-validation` (copied) |
| export presentation pools | `presentation/pools-1`, `pools-2` (copied) |
| #137 training subsets and fluency evaluation | `training/splits/w137-mix`, `training/eval/fluency-0.1` (copied) |

Scripts that are not in the repository, in `/homes/ihradis/llm`:
* `serve_candidate.sh <teacher>`: starts the vLLM server of a teacher.
  * `MAX_SEQS=256` for the Qwen hybrids.
  * gpt-oss needs the CUDA 13 paths of the venv.
  * Qwen3.5-122B runs with TP 2 on GPUs 1 and 7.
* `tb142x_*.sh`: the benchmark's build, teacher and judge lanes.
* `tb142x-tools/`: the ranking, recommendation and CSV scripts of this document.

Code: the worktree `/homes/ihradis/llm/czech_llm-int` (on `main`). Environments:
* `/homes/ihradis/llm/vllm-venv`: vLLM 0.35;
* `/homes/ihradis/llm/vllm-nightly-venv`: Qwen4;
* the worktree's `uv` environment, with the `morph` extra.

Left on pchradis2 only, not needed for phase 4: `training/runs` (32 GB of checkpoints: the #137 A/B
models, `qwen3-0.6b-prod-v3-…`, `r4090-e2e`) and caches.

## Phase 4 plan (when you give the go-ahead)

1. Regenerate prod4-writing (section 2) and re-parse the 378 records (section 3).
2. Generate the ready routes with Gemma 31B FP8 on sophie4, one replica per GPU, with the production
   configs and the benchmark's prompt versions.
3. Filter with Qwen3.5-122B without thinking: `gen.question_for_answer` and `rw.simplify` (score ≥ 4),
   `rw.paraphrase` (score 5; its quota is raised to 40,000 for about 5,000 kept). Count the score-4
   simplifications early to check the 4,000 to 5,000 estimate.
   The rejected ids go into the export's `drop_records`. The judge script reads benchmark requests, so
   a small adapter that builds the requests from a run's records is still to be written.
4. Spot check the routes marked so in section 1 before export.
5. Validate, deduplicate (`target_overlap`), export a new versioned export (prod-export-v5) without the
   multi-hop pairs, with statistics and a dataset card; prod-export-v4 and bench-0.2 stay frozen.
6. Student training on the new export (#60).
