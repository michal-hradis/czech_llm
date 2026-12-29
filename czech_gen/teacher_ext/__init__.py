"""Teacher generators for more catalogue tasks (#34), on the #23 teacher infrastructure.

* ocr.py          corr.ocr_correct / corr.ocr_flag, teacher route on real uncorrected OCR
* orthography.py  hist.orthography_normalize (historical -> current spelling, orthographic edits only)
* shorten.py      rw.shorten (word limit, kept items, no new information)
* keywords.py     ext.keyphrases (verbatim, ranked), sum.keywords_generate (generated keywords, topic labels)
* classify.py     cls.topic (label set with a keyword hint), cls.custom_categories (per-paragraph labels)
* rename.py       rw.entity_replace, teacher route (mentions located by the teacher, names inflected by code)
* summaries.py    sum.extractive (oracle against a teacher reference), sum.title, sum.structured
* topics.py       seg.topic_segment headings for known sections (titles=generated)
* translation.py  tr.constrained_translate, and the Czech-original pivot (tr.translate sentence lines ->
                  tr.align, tr.crosslingual_summary)
* agreement.py    cls.genre_register (register, document type), cls.sentiment_stance, cls.text_type:
                  two teacher runs that must agree
* generate.py     gen.data_to_text (catalogue records), gen.question_for_answer (answer span chosen in code)
* extract.py      ext.custom_entities (given categories), ext.relations (triples), ext.events (records)
* mentions.py     ext.coreference (mentions of an entity, clusters), ext.quotations (direct and indirect)
* schema.py       ext.schema_records (records following a schema given in the input)
* rewrite.py      rw.paraphrase, rw.simplify, rw.register_transfer (teacher registers), rw.speech_perspective
* notes.py        rw.expand_notes from the atomic claims of a passage (the passage is the target)
* briefs.py       gen.brief_for_text (a teacher brief of a human text) -> gen.text_from_brief_teacher (the
                  brief as the input, the human text verbatim as the target; #141)
* instructed.py   gen.instruction_for_text (a teacher instruction for a human text: ideas, extent, tone, language,
                  reader, structure ...) -> gen.text_from_instruction (the human text verbatim; #185)
* archaism.py     hist.archaism_explain (find and explain; given expressions as a projection)
* agreement_transform.py morph.agreement_transform (gender, number, tense rewrites checked by
                  re-parsing with UDPipe)
* taxonomy.py     cls.taxonomy_generate (categories named and assigned for a collection of passages)
* entity_link.py  ext.entity_link, route teacher_checked (gold identity kept when the teacher agrees)
* consolidate.py  sem.consolidate, route retrieved (a person's lead, windows of other documents naming them,
                  a same-surname distractor; teacher consolidation with located quotes)
* lexical.py      lex.word_sense, lex.lexical_relations, lex.expression_explain on dataset sentences
                  with Czech Wiktionary candidates and definitions (trial routes), and
                  hist.archaism_explain for words attested in Wiktionary with archaic labels
* ner_scope.py    ext.ner roles=included (persons with the role next to the name) and
                  organizations=no_parties (organizations other than political parties) (#136)
* intruder_check.py seg.intruder route judge_checked (hard intruders a teacher confirms as identifiable, #136)
* select_extract.py comp.classify_then_extract (passages of a category, entities from ext.ner records),
                  comp.filter_sort_extract (ext.events records filtered by topic and year, sorted)

See docs/teacher_generation_ext.md for what each generator checks and its limits.
"""

from __future__ import annotations

from . import (agreement, agreement_transform, archaism, briefs, classify, consolidate, entity_link, extract, generate, instructed,
               keywords, lexical,
               intruder_check, mentions, ner_scope, notes, ocr, orthography, rename, rewrite, schema, select_extract, shorten, summaries, taxonomy,
               topics, traits, translation)

MODULES = (ocr, orthography, shorten, keywords, classify, summaries, topics, translation, agreement, generate,
           extract, mentions, schema, rename, rewrite, notes, archaism, select_extract, agreement_transform, taxonomy,
           briefs, instructed, entity_link, consolidate, lexical, ner_scope, intruder_check, traits)

SAMPLERS = {s.name: s for m in MODULES for s in m.SAMPLERS}
GENERATORS = {g.name: g for m in MODULES for g in m.GENERATORS}
