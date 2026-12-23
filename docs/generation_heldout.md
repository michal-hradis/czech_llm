# Held-out compositions (evaluation routes, #107)

`variation.yaml#heldout.compositions` reserves two composite tasks for measuring generalization:
`comp.ocr_extract_normalize` and `comp.translate_extracted`. Their components (ext.ner,
corr.ocr_correct, tr.translate, ext.keyphrases) are trained separately, but the compositions are
never training data. The catalogue rule is "Training generation must import this list and refuse
to emit held-out combinations". Generators for these compositions exist only as an evaluation route:
they make canonical records for a later benchmark version's `heldout_composition` slice (bench-0.2
has no composite cases).

Decided in review of #112 / #113:
* **No training variant.** Both compositions stay out of training entirely, with no near-copy
  training variant.
* **Development data.** Development and smoke runs use validation documents (this route).
* **Benchmark data.** The frozen final benchmark is built later from explicitly reserved,
  train-disjoint test documents by the benchmark builder (czech_bench), not from these runs.

## Guards (fail closed)

`czech_gen/heldout.py` enforces the rule at four points:

| point | rule |
| --- | --- |
| run (`Run`) | A config that lists a held-out composition must state `purpose: heldout_evaluation`. Such a run reads only the `validation` split: no train document reaches its composite records or the upstream records it annotates on the way (ext.ner). The purpose is in the run fingerprint and in every record's provenance. Training runs have no `purpose` key, so their fingerprints are unchanged. |
| export (`czech-gen export`, `accepted`, `epoch_examples`) | A record of a held-out composition, or any record of a held-out evaluation run, is never exported, also with `--allow-smoke`. The manifest counts these records under `not_exported`. |
| presentation (`Presenter.supported`, demonstrations) | A held-out composition record, or any record of a held-out evaluation run, is never presented and never used as a demonstration (`training_problem` is checked for the primary record and for every demonstration). |
| training (`czech_train.data`) | An export row whose `meta.task_id` is a held-out composition stops the data preparation with an error. |

`tests/test_heldout_compositions.py` checks every guard.

## `comp.ocr_extract_normalize`

| route | sampler → generator | target | config | status |
| --- | --- | --- | --- | --- |
| synthetic, `ocr_only`, `label_set: all` | `ocr_entities_from_ner` → `ocr_entities_projection` | records (text, opraveno, typ) with spans in the OCR input | `heldout_ocr_extract.yaml` | held-out evaluation |

* **Entities.** Each item starts from an accepted `ext.ner` record of the same run (teacher silver;
  `label_set: all`, outermost spans) over a clean passage: an edited text or a transcription,
  checked with the same test as the synthetic route of corr.ocr_correct.
* **Noise.** The passage is corrupted with the corr.ocr_correct OCR noise model (transform
  `ocr_noise`, recomputed by validation) at a level drawn from `noise_levels` (default light 1 :
  medium 2). As in corr.ocr_correct, at most 30 % of the words may change, so `heavy` noise rarely
  passes on short passages.
* **Projection.** Each entity span is mapped to the noisy text through a character alignment of
  the clean and noisy passage (rapidfuzz Levenshtein opcodes):
  * inserted characters at a span boundary (spurious punctuation) are left out;
  * a boundary on a changed character is widened to the whole noisy word (letters and digits);
  * the projection is accepted only if the noisy span maps back to exactly the clean span. A name
    merged with a neighbouring word, for example, is ambiguous. Then the next noise seed (up to 8)
    is tried, else the record gives no item.
* **Target.** One record per entity in text order: `text` is the noisy span, verbatim and anchored
  in the input; `opraveno` is the clean span, with its inflection and any period spelling kept;
  `typ` is the ext.ner type. A repeated (text, opraveno, typ) triple is listed once. The labels
  are silver (`generation.label_quality`), and `generation.upstream` names the ext.ner record and
  its model.
* **Constructions** (`strata.construction`), each checked by the generator's `validate`:
  * `corrupted`: at least one entity changed;
  * `clean_names`: entities present, none changed, with the noise elsewhere (`clean_name_share`,
    default 0.3);
  * `no_entity`: an ext.ner record without entities, so the target is `[]`.
* **Deferred:**
  * input kind `aligned_real`: real OCR aligned to a transcription. NER would be annotated on the
    transcription and projected through `aligned_target`.
  * `normalization: base_form`: the nominative or lemma of the name. The catalogue's lemma
    agreement check can reuse the #52 tool lemmas when that route exists.
  * `label_set: subset`.

Smoke (`heldout_ocr_extract.yaml`, OpenRouter Gemma 4 31B, 24 validation passages):
* 24/24 ext.ner records were accepted, and 21 items were made (3 records had no unambiguous
  projection): 12 `corrupted`, 6 `clean_names` and 3 `no_entity`.
* The items hold 86 entities, 22 of them changed by the noise.
* `czech-gen export --allow-smoke` exported nothing and reported 21 held-out composition records
  and 24 held-out evaluation run records as not exported.
* Samples (corpus text): `/mnt/maia/czech_llm_data/generation/heldout-ocr-smoke/samples.md`.

## `comp.translate_extracted`

| route | sampler → generator | target | config | status |
| --- | --- | --- | --- | --- |
| `teacher_items`, `cs_to_foreign`, en / de | `translate_items_from_extraction` → `translate_items_teacher` | records (puvodni, [typ], preklad) with spans in the input | `heldout_translate_extract.yaml` | held-out evaluation |

* **Items.** Each item list comes from an accepted record of the same run (`from_task: [ext.ner,
  ext.keyphrases]`), over its unchanged passage:
  * `item_type: entities`: one or two of the ext.ner record's entity types (dates excluded; `label_set:
    all`, outermost spans), named in Czech in the `item_type` input ("osoby a místa"). With
    `empty_share` (default 0.08) the type is one the record has no entity of, and the target is `[]`
    without a teacher call (the catalogue's "no item of the requested type").
  * `item_type: keyphrases`: the ext.keyphrases record's keyphrases.

  The items are the distinct verbatim strings, each at its first occurrence, in text order, at most
  `max_items` (default 8).
* **Translation.** One teacher request per item list: the passage is the context, and the items are
  numbered. Each translation is the item alone in its base form. An established exonym is used
  where one exists. Czech personal names keep their Czech spelling in the nominative.
* **Checks:**
  * every id is translated exactly once;
  * a non-empty single-line translation of at most 3× the item's words + 3;
  * no letters of another script.

  A translation identical to the Czech item is a diagnostic note: it is often a correct untranslated
  name.
* **Target.** `puvodni` is the verbatim span anchored in the input. `typ` appears only when two
  types are requested. `preklad` is silver, and `generation.upstream` names the extraction record
  and its model.
* **Licence and data.**
  * Open (Apache-licensed) teacher only.
  * No WMT: it is benchmark-only and excluded in every split by bench-0.2.
  * No alignment resources, interlanguage links, back-translation or judge.
* **Deferred:**
  * `foreign_to_cs`: there are no foreign-language source passages to extract from, and WMT is
    benchmark-only.
  * Reference names from Wikipedia interlanguage links.
  * A translation judge.

Smoke (`heldout_translate_extract.yaml`, OpenRouter Gemma 4 31B, validation split, two rounds):
* Upstream: 15/16 ext.ner and 7/8 ext.keyphrases records were accepted.
* 21/21 `comp.translate_extracted` items were accepted:
  * 18 were translated on the first attempt; 3 are empty (no request);
  * 11 entity lists into English, 5 into German, 5 keyphrase lists into English, 2 into German.
* 67 items in all; 14 translations equal the Czech item, mostly personal names and abbreviations.
* `czech-gen validate --complete`: 45 records, no problems.
* Samples (corpus text): `/mnt/maia/czech_llm_data/generation/heldout-translate-smoke/samples.md`.
