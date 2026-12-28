"""Deterministic and annotation-based canonical targets (#22).

Task-specific samplers and local generators, by family:

* correction.py      diacritics, layout (whitespace/hyphenation), spelling, capitalization (#57),
                     punctuation, OCR
                     (synthetic noise and real OCR aligned to a manual transcription), OCR flags
* segmentation.py    sentence/paragraph/line reordering, sentence and paragraph splitting,
                     intruder detection, insertion point
* infill.py          masked word / sentence / paragraph gaps
* classification.py  period of the language from metadata
* morphology.py      lemmas, UPOS and features from the UD Czech treebanks
* tool_annotation.py one stored UDPipe annotation of general-corpus documents (#52)
* morph_tool.py      the tool_silver routes of the morphology tasks, morph.text_restore,
                     morph.word_extract and ext.lexical_match over that annotation (#52)
* lemma_restore.py   inverse lemmatization from the forward records' annotation (#59)
* documents.py       page furniture, duplicated units and line discontinuities of a printed
                     column (#28)
* hypotheses.py      OCR hypothesis selection and consolidation (#28)
* structure.py       document structure restoration from Wikisource markup and paragraphs (#28)
* versions.py        exact text-version comparison with known changes (#28)
* selective.py       selective edits of an exactly named string (#28) and edit commands (#55,
                     commands.py)
* inline.py          inline edit instructions (#56)
* numeric.py         dates, times and numbers of known value in template sentences (#28)
* records.py         lossless format conversion of catalogue metadata records (#28)
* anonymize.py       anonymization of requested identifier types inserted at known positions (#28)
* alignment.py       monolingual unit alignment and original-continuation selection (#28)
* record_synth.py    synthetic holdings for gen.record_operations (#75)
* rename.py          renaming a specified person with Czech inflection (#58)
* sections.py        topic segmentation, block types and synthetic newspaper pages (#34)
* syntax.py          school sentence constituents and clauses from UD dependencies (#28)
* ud_extract.py      words by UD part of speech, feature or relation (#28) and search for every
                     form of a lemma (#35), from the UD Czech treebanks
* metadata.py        document metadata visible in the text, from the catalogue record (#34)
* grammar.py         grammatical errors (agreement, case, verb form) injected into UD sentences (#34)
* abbreviations.py   abbreviations of full forms in contemporary text, expanded back (#34)
* colloquial.py      colloquial forms injected into UD sentences, standard Czech as the target (#34)
* minimal_pairs.py   negation, date and quantity minimal pairs of UD sentences (gen.minimal_pairs)
* agreement.py       agreement chains (gender, number, tense) of UD-annotated passages; gender of a
                     first-person narrator re-inflected from the UD lexicon (morph.agreement_transform)
* asr.py             synthetic ASR-like noise (recognition confusions checked against MorfFlex,
                     digits, disfluencies, no punctuation) on clean spoken transcriptions (#28)
* discourse.py       discourse, temporal and causal relations from explicit connectives that agree
                     with the PDT-C tectogrammatical functors (#28)
* entity_normalize.py named-entity mentions with their nominative (UD gold, synthetic) (#14)
* entity_link.py     a mention linked to one of several Wikipedia candidate records (#14)
* consolidate.py     records merged across synthetic sources with attribution and conflicts (#14)
* wiktionary_lex.py  word senses, synonyms / antonyms and phrase glosses of Czech Wiktionary usage
                     examples (gold from the resource, route wiktionary) (#34)
* chunks.py          paragraph and section boundaries over numbered units, for chunking (#171)
* writing.py         open-ended writing with human-written targets: continuation of a passage and a
                     text from its brief (headline, entry title, section heading) (#137)

`REGISTRY` lists the samplers and generators under their registry names (czech_gen/registry.py
merges them with the fixtures); `TASKS` says which sampler and generator make each task.
See docs/generation.md (#22) for what each one does and its limits.
"""

from __future__ import annotations

from . import (abbreviations, agreement, alignment, anonymize, asr, chunks, classification, colloquial, consolidate, correction,
               derivation, discourse, documents, entity_link, entity_normalize, grammar, hypotheses, infill, inflect,
               inline, lemma_restore, lexical, metadata, minimal_pairs, mixed_language, morph_tool, morphology, numeric,
               record_ops, record_synth, records, rename, rename_ud, sections, segmentation, selective, structure,
               syntax, ud_extract, versions, wiktionary_lex, writing)
from .common import rechecked

MODULES = (correction, segmentation, infill, classification, morphology, lemma_restore, documents, hypotheses,
           structure, versions, selective, inline, numeric, records, record_ops, anonymize, rename, alignment,
           lexical, mixed_language, sections, ud_extract, metadata, record_synth, rename_ud, colloquial,
           grammar, abbreviations, morph_tool, agreement, syntax, minimal_pairs, inflect, derivation, writing, asr,
           discourse, entity_normalize, entity_link, consolidate, wiktionary_lex, chunks)

SAMPLERS = {s.name: s for m in MODULES for s in m.SAMPLERS}
# every target here is a function of the sources: validation recomputes and compares it
GENERATORS = {g.name: rechecked(g) for m in MODULES for g in m.GENERATORS}
TASKS = {tid: pair for m in MODULES for tid, pair in m.TASKS.items()}
