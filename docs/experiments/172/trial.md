# Trial of the 18 text characterization prompts (#172)

Can the local teacher label the dimensions of the library annotation app consistently enough for
training data? Gemma 4 31B IT FP8 without thinking, 2026-12-28.

**Method.** 60 passages of 50–250 words with up to 120 words of preceding context: 30 OCR library and
historical web-corpus texts, 10 Wikisource, 4 parliamentary, 16 modern web, news and Wikipedia. The app's
prompts are used verbatim, twice per passage: classes in the app's order and reversed.
`scripts/characterize_trial.py`; outputs in `$CZECH_CORPUS_DATA/generation/issue172-characterize-trial*`
(internal, some sources are restricted).

**Result.** 2,158 of 2,160 answers are valid. Agreement of the two runs:

| dimension | n | unusable | same set | same primary | kappa | labels used / offered | most frequent |
|---|---|---|---|---|---|---|---|
| chunk_self_containedness | 60 | 0 | 0.72 | 0.72 | 0.40 | 4 / 5 | context_dependent 38, mostly_self_contained 13, fragmentary_or_corrupt 8 |
| communicative_mode | 60 | 1 | 0.76 | 0.85 | 0.82 | 9 / 11 | exposition 15, description 9, narration 9 |
| complexity | 60 | 0 | 0.88 | 0.88 | 0.82 | 5 / 6 | easy 31, moderate 18, advanced 7 |
| documentary_role | 60 | 0 | 0.78 | 0.82 | 0.79 | 11 / 13 | literary 11, reference 10, scholarly 8 |
| emotional_tone | 60 | 0 | 0.92 | 0.93 | 0.88 | 8 / 12 | neutral_or_detached 41, ironic_or_sardonic 4, affectionate_or_tender 4 |
| geographic_scope | 60 | 1 | 0.86 | 0.86 | 0.80 | 7 / 8 | non_geographic 30, local_or_municipal 8, multi_national_or_continental 7 |
| information_granularity | 60 | 0 | 0.95 | 0.95 | 0.92 | 5 / 6 | highly_specific 28, detailed_account 19, enumerative 8 |
| intertextual_density | 60 | 0 | 0.97 | 0.97 | 0.92 | 3 / 5 | no_references 44, sparse 11, moderate 5 |
| named_entity_focus | 60 | 0 | 0.90 | 0.93 | 0.91 | 6 / 8 | concept_or_topic_centric 20, person_centric 19, organization_centric 9 |
| narrative_perspective | 60 | 0 | 0.98 | 0.95 | 0.93 | 6 / 7 | third_person_impersonal 26, third_person_personal 14, first_person_singular 11 |
| quantitative_content_density | 60 | 0 | 0.93 | 0.93 | 0.90 | 4 / 5 | no_quantitative 23, incidental_numbers 22, moderate_quantitative 14 |
| reliability_signals | 60 | 0 | 0.83 | 0.88 | 0.86 | 9 / 11 | procedurally_documented 13, analytical_inference 12, fictional_or_imaginative_frame 10 |
| structural_form | 60 | 0 | 0.92 | 0.95 | 0.89 | 7 / 13 | continuous_prose 44, entry_like_units 5, list_or_enumeration 3 |
| style | 60 | 0 | 0.83 | 0.93 | 0.92 | 11 / 13 | literary 12, bureaucratic 11, scholarly 9 |
| subject_domain | 60 | 0 | 0.88 | 0.97 | 0.96 | 10 / 15 | ddc_300_social_sciences 10, ddc_600_applied_sciences 10, ddc_800_literature 10 |
| temporal_reference_frame | 60 | 0 | 0.93 | 0.95 | 0.91 | 4 / 7 | contemporary_to_authorship 40, historical_past 11, timeless_or_general 8 |
| text_quality | 60 | 0 | 0.95 | 0.95 | 0.80 | 3 / 5 | clean 51, minor_errors 8, noisy 1 |
| textual_stance | 60 | 0 | 0.78 | 0.93 | 0.91 | 8 / 11 | neutral_descriptive 28, interpretive 12, normative 5 |

These passages start and end at arbitrary words, so most depend on their context by construction. With
passages cut at sentence ends (60 others), `chunk_self_containedness` reaches 0.82 agreement and kappa
0.68, and `text_quality` 0.98 and 0.90.

**Smoke run of the generator** (`cls.text_traits`, 720 passages, 2026-12-28): 628 records (87 %) kept,
all valid; the other 92 had disagreeing runs. All 47 `text_quality` records say "clean", 0 any
damage, so this dimension is **not generated** in `prod5_traits.yaml`. It would need passages with
known OCR damage. The other 17 are.

**Recommendation of the trial**
- All 18 dimensions are consistent enough for a generator that keeps a record only when both runs give the same set of
  labels. That loses about 2 to 28 % of the records, depending on the dimension.
- Cut passages at sentence ends.
- Oversample rare classes: several never occur in the 60 passages (for example 2 of 5 for
  `intertextual_density` and `text_quality`), so a natural sample would teach mostly the majority class.

**Limits**
- Agreement is consistency, not correctness. Claude read all labels of 14 passages and about 10
  self-containedness answers; most were plausible. No person has checked them.
- `text_quality` calls 51 of 60 passages clean, which may be too lenient for OCR.
- The app repository holds no human annotations. Without them there is no independent reference.

**Czech inventories.** `tasks/classification/text_traits.yaml` has Czech questions, class names and
definitions for the 161 classes, written by Claude. A machine translation by the teacher was tried first and
dropped (non-Czech words, wrong terms). The user decided that they need no
separate check; a second set of names (`alt_names`) and the app's identifiers vary them in the data.
