# teacher-routes-0.2: where we are and what comes next (#142, #33)

## Done

| roadmap phase | status | where |
|---|---|---|
| 1. Finish task implementation and generation preparation | done | #155–#167; hosted models may get every source class (#166) |
| 2. Extend the teacher benchmark to the prepared routes | done | 52 routes configured, 46 with enough validation cases; 1,892 frozen cases on 891 documents (#167) |
| 3. Benchmark and select teachers | done | [results-0.2.md](results-0.2.md), [recommendations-0.2.md](recommendations-0.2.md) (#169) |
| 4. Generate, validate and export | waiting | this document |

The outcome of phase 3 in one line: **Gemma 4 31B FP8 stays the only local teacher for every route**.
It has the best local mean yield (0.71); no other local model beats it on any route with separated
95 % intervals. The hosted models (GPT-6 Luna 0.84, Gemini 3.5 Flash-Lite 0.76) are references:
their outputs are not training data.

## Before phase 4

### 1. Seven weak routes: needs your decision

On these routes a hosted reference produces 0.2 to 0.4 more usable targets per case than the local
teacher. The judge's errors are model errors (wrong Czech inflection and agreement, invented
details, archaic or OCR forms left unchanged, wrong lemmas), not prompt problems, so prompt edits will
not close the gap.

| route | Gemma 31B yield | best local | best hosted |
|---|---:|---|---|
| `hist.modernize / modernize` | 0.45 | Qwen3.5-122B 0.48 | GPT-6 Luna 0.86 |
| `hist.orthography_normalize / orthography_teacher_strict` | 0.36 | Gemma 31B 0.36 | Gemini 3.5 FL 0.79 |
| `morph.lemmatize / morph_teacher` | 0.44 | gpt-oss-120b 0.50 | GPT-6 Luna 0.84 |
| `rw.paraphrase / paraphrase_teacher` | 0.56 | Qwen3.5-122B 0.66 | GPT-6 Luna 0.98 |
| `ext.atomic_claims / claims_teacher` | 0.66 | Gemma 31B 0.66 | GPT-6 Luna 0.94 |
| `ret.query_generate / search_bundle` | 0.78 | Gemma 31B 0.78 | GPT-6 Luna 1.00 |
| `sum.abstractive / summary` | 0.73 | Gemma 31B 0.73 | GPT-6 Luna 0.96 |

**Sample to read:** [samples/weak-routes-0.2.csv](samples/weak-routes-0.2.csv)

* **Contents:** 72 cases, 12 per route, a stable hash sample.
* **Columns:**
  * `route` and `case_id`;
  * `sources`: document id, corpus and licence;
  * `task_input`: the instructions every teacher got, without the system message;
  * for each of the 8 models: its accepted answer, the Haiku judge's `overall` score (1–5), `usable` and `errors`.

  "(no accepted answer …)" means the model's answer failed validation, or the instance was skipped.
* **Licence:** only cases whose every source is openly licensed (`redistribution: allowed`), because the repository is public. That leaves out `hist.orthography_normalize`: all 14 of its cases come from restricted sources. Its errors in the judgements: old spellings left unconverted (`au` for `ou`) and words changed beyond their spelling.

**Options per route (any mix):**

* (a) Generate with Gemma 31B as planned and accept the lower quality.
* (b) Lower the route's quota in the mixture.
* (c) Generate with Gemma 31B and keep only the targets a hosted judge accepts. Haiku costs about
  $0.5 per 1,000 targets. The training text is still Gemma's; the hosted model only decides which
  targets to drop. This needs your confirmation that a judge's verdict used as a filter is allowed
  under "hosted outputs are not training data".
* (d) Allow hosted teacher outputs as training data for these routes. This changes the policy; the cost is
  about $0.5 (Luna) to $4 (Gemini) per 1,000 cases at the benchmark's prompt sizes.

Proposal: (c) for the six routes in the sample; the filter costs a few dollars for the whole
phase and removes the targets a strong judge rejects. (b) for `hist.orthography_normalize`: its
quality is the lowest (0.36), and it has only 14 benchmark cases.

### 2. prod4-writing: no decision needed, proposal: regenerate it on sophie4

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
  prod4-writing run directory. Phase 4 generates on sophie4, but the run exists only on pchradis2
  (`/mnt/maia/czech_llm_data/generation/prod4-writing`, 255 MB).
* **Proposal:** regenerate it on sophie4 with the fixed code. It needs no teacher (the targets are
  copied from the source), runs on the CPU, and fixes both problems. The alternative is to copy the
  old run to sophie4 and accept the skew.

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

## Phase 4 plan (when you give the go-ahead)

1. Settle the weak routes (section 1) and the hosted-filter question.
2. Regenerate prod4-writing on sophie4 (section 2) and re-parse the 378 records (section 3).
3. Generate the new routes and top-ups with Gemma 31B FP8 on sophie4 GPUs 1 and 7, one replica per
   GPU, with the production configs and the benchmark's prompt versions.
4. Judged spot checks (Haiku, a few dollars) of:
   * the thin routes: `lex.expression_explain` 6 cases, `ret.query_expansion` 2,
     `sem.multi_passage_qa` 8, `hist.orthography_normalize` 14;
   * the routes the benchmark could not cover: `ext.entity_link`, `consolidate_teacher`,
     `claim_alignment`, archaism glosses.
5. Validate, deduplicate (`target_overlap`), export a new versioned export (prod-export-v5), with
   statistics and a dataset card; prod-export-v4 and bench-0.2 stay frozen.
6. Student training on the new export (#60).
