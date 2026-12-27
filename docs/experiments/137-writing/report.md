# #137: open-ended writing data without a teacher, and a first local test

Date: 2026-12-27. Machine: pchradis2 (RTX 4090, runs kept under 17 GB).

## Summary

- Two new tasks (`gen.continue`, `gen.text_from_brief`) give writing examples whose targets are
  real human text from dataset v0.3. The local run produced 61,059 accepted records, with no
  validation problems: 36,060 continuations and 24,999 texts written from a brief.
- Corpus quality file: every non-OCR, non-WMT train document (94,641) has Qwen3-0.6B-Base perplexity
  on up to 8 windows of 512 tokens. Targets are kept only between the 10th and 98th percentile of
  their source group.
- Local test, A vs B: two 0.6B models, each trained for 1 epoch on 70.7M tokens of a random 120k
  subset of prod-export-v4.
  - Run B differs from A only in data: about 9.4 % of B's response tokens are the new writing
    examples, and total tokens are equal.
  - On the 185 fluency prompts, B produces new text instead of echoing the prompt more often:
    `ok` is 75 vs 68 greedy and 103 vs 82 sampled; echo is 55 vs 62 greedy and 40 vs 59 sampled.
  - Most of the gain is on continuation prompts (7/15 vs 0/15 greedy).
  - B loops more under greedy decoding: 23 vs 15.
- **The content is poor in every model, D included.** Most outputs that pass the automatic measures
  are fluent on the surface but wrong or meaningless. Example: "Podzimní ráno ve městě se vyskytuje
  v průběhu července".
  - At 0.6B with 70M tokens, the base model's capacity limits answer quality, so the automatic
    measures can only detect "writes something new".
  - The A/B difference is a weak positive signal for including the data, not evidence of better
    writing.
  - A real judgement needs an LLM judge, a larger student (1.7B / 2B), or both.

## Data

| task | parameter | records |
|---|---|---:|
| gen.continue | sentence / paragraph / long | 8,692 / 16,586 / 10,782 |
| gen.continue | cut: sentence_end / mid_sentence | 30,987 / 5,073 |
| gen.text_from_brief | encyclopedia_lead / encyclopedia_section | 5,185 / 9,815 |
| gen.text_from_brief | news_article (title / title_lead) | 4,318 / 1,704 |
| gen.text_from_brief | web_article | 3,977 |

- Median target length: 46 words for continuation, 109 words for brief → text.
- Wikisource supplied only 4,062 of the 8,000 continuations asked for. Its non-OCR prose that passes
  the cut rules is scarce, so the rest of its quota stayed unfilled.
- Sampling took 55 min on the CPU.
- Config: `configs/generation/prod4_writing.yaml`. Export config:
  `configs/presentation/export_prod4_writing.yaml` (presentation version `ba25b421`).

### Corpus quality (window perplexity, windows of 64 or more tokens)

| group | windows | p10 | p50 | p85 | p98 |
|---|---:|---:|---:|---:|---:|
| butlcc/CulturaX | 16016 | 9.3 | 15.0 | 22.8 | 36.1 |
| butlcc/TenTen-cs-2017 | 15012 | 9.7 | 16.4 | 24.5 | 38.5 |
| butlcc/bubing-crawl-cz-20200901 | 7360 | 8.6 | 14.1 | 21.6 | 33.6 |
| butlcc/bubing-crawl-cz-20230224 | 7243 | 8.6 | 14.2 | 21.6 | 32.9 |
| butlcc/cs_media | 29680 | 10.0 | 15.1 | 21.9 | 34.1 |
| butlcc/hplt | 15611 | 8.9 | 14.7 | 22.3 | 36.0 |
| butlcc/idnes_comments | 25927 | 19.8 | 31.5 | 48.1 | 79.6 |
| psp/born_digital | 11072 | 8.3 | 11.5 | 14.9 | 20.3 |
| ud/born_digital | 16139 | 8.7 | 13.5 | 20.4 | 33.0 |
| ud/transcription | 3448 | 12.2 | 15.6 | 19.7 | 28.0 |
| wikipedia/born_digital | 105240 | 7.9 | 12.9 | 18.7 | 29.2 |
| wikisource/transcription | 66823 | 16.0 | 27.3 | 41.2 | 69.3 |

What the tails contain:
- **Lowest tail:** template text, such as Wikipedia village stubs with a missing population figure,
  season tables and formulaic notices.
- **85th–95th percentile:** mostly lively, colloquial journalism and blogs. This is why the upper
  cut is set at p98 rather than p85.
- **Very top:** almost entirely short windows at the end of a document, which start inside a word.
  Windows under 64 tokens are therefore ignored.

Scoring speed: about 58k tokens/s with vLLM; 140M tokens in total.

## Training runs (local, not production)

| run | data | examples | tokens | train loss | time |
|---|---|---:|---:|---:|---:|
| A `w137-A-v4sub120k` | prod-export-v4 subset (sha1 of record_id) | 120,211 | 70.3M | 0.281 | 63 min |
| B `w137-B-v4sub120k-writing` | A − 4,567 random + 5,136 writing | 120,800 | 70.3M | 0.481 | 62 min |

- Both runs start from Qwen3-0.6B-Base, with lr 5e-5, effective batch 128, 940 steps and packing.
- B's higher train loss comes from its writing targets: free text is far less predictable than the
  structured targets of the other tasks. The two losses cannot be compared directly.
- Configs: `$CZECH_CORPUS_DATA/training/configs/w137-{A,B}.yaml`.
- Mix: `scripts/make_mix.py` in this directory, seed 137.

## Fluency prompts (benchmark/fluency-0.1, 185 prompts)

| model | decoding | ok | echo | loop | short | foreign | not stopped | median tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | greedy | 68 | 62 | 15 | 78 | 0 | 16 | 47 |
| B | greedy | 75 | 55 | 23 | 61 | 0 | 30 | 66 |
| D | greedy | 58 | 67 | 3 | 104 | 0 | 7 | 34 |
| A | sample | 82 | 59 | 5 | 76 | 0 | 11 | 46 |
| B | sample | 103 | 40 | 8 | 53 | 2 | 8 | 69 |
| D | sample | 54 | 69 | 1 | 104 | 3 | 7 | 34 |

`ok` per group (greedy):

| group | n | A | B | D |
|---|---:|---:|---:|---:|
| continuation | 15 | 0 | 7 | 2 |
| writing | 40 | 12 | 14 | 10 |
| explanation | 36 | 18 | 18 | 14 |
| advice | 25 | 5 | 5 | 0 |
| creative | 8 | 5 | 5 | 0 |
| short answer | 10 | 8 | 10 | 6 |
| English instruction | 10 | 4 | 5 | 2 |
| constraints | 10 | 4 | 4 | 6 |
| text processing | 31 | 12 | 7 | 18 |

How to read the measures:
- `ok` means no echo, no loop, not too short and stopped. It does not judge content.
- **Echo dominates for short instructions in every model.** Example: "Za týden mám pracovní pohovor.
  Jak se na něj mám připravit?" is answered by repeating the question.
- **B's text-processing drop** (12 → 7) is mostly borderline echo flags on answers that copy the
  passage heavily in both models, plus two greedy loops in B.
- **B's continuations** start new text but are often incoherent ("Vlak se však přestavěl na
  nástupišti…"). Under greedy decoding they also tend to repeat.

## Conclusions and next steps

1. **Keep both tasks in the next production export.** The data is cheap and validated, and it
   reduces echoing. Its share should stay around 5–10 % of response tokens until a stronger
   evaluation exists.
2. **The real test is a 1.7B / 2B student on sophie4, scored with an LLM judge** (content, fluency,
   instruction following) on fluency-0.1. The heuristic measures are saturated by model capacity at
   0.6B.
3. **The echo problem is not about writing data alone.** Short open questions (advice, explanation)
   have no human-written targets in the data. This is the teacher-written part of #137: answers to
   explanation and advice prompts generated on sophie4.
4. The corpus quality file is reusable for any future selection of target text
   (`quality:` in a run config).

Model outputs are kept in `$CZECH_CORPUS_DATA/training/eval/fluency-0.1/`, not in the repository:
the passage prompts are filled from v0.3 validation documents at run time, some of them restricted.
