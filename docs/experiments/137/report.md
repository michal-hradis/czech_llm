# Czech fluency of the selected student D (#137, section 1)

Two checks of run D (`qwen3-0.6b-prod-v3-lr5e-5-b128-s0`, final model, selected in
[#120](../120/report.md)). The question: has fine-tuning on `prod-export-v3` damaged the base model's
Czech, and can D write fluent Czech when the request is open-ended? Reference models:
Qwen3-0.6B-Base (D's starting point) and Qwen3-0.6B, Qwen's instruct model.

## Summary

- **In the assistant format, D predicts held-out Czech better than the base model.** When held-out
  text is scored as an assistant answer, the format D was trained in, D beats the base model on every
  source and period: −0.145 nats per token on clean text [−0.151, −0.139]. Scored as raw text, D is
  substantially worse: its loss rises by +0.52. Qwen's own instruct model degrades similarly in raw
  format (+0.42). That is consistent with a format effect, but this check cannot show that the raw
  degradation is only a format effect, nor rule out some loss of language modelling.
- **D cannot generate open-ended text.** It treats every request as a transformation of its input:
  - **No source text (26 prompts):** answers have a median of 37 tokens. 10 of them repeat the request
    word for word or restate it. This includes all four story continuations and three of four advice
    questions.
  - **Passage plus a request (6 prompts):** in 5 it returns the passage, more or less unchanged,
    instead of simplifying it, explaining it, or writing an e-mail or an opinion from it.
  - Only 1 of 32 requests was fully met (a news item from given facts, which is a trained task);
    8 more were partly met.
- **D's Czech in its own new text is less clean than the overall counts suggest.** Across all 32 greedy
  outputs, 21 have no language error. But 15 of them copy the passage or restate the request, and
  correct Czech in a copy is not evidence of generative fluency. In the 17 outputs with substantive new
  text: 7 have no error, 6 minor errors, 4 broken sentences. The sample is small. D never loops and
  never switches language. It stops in 30 of 32 greedy outputs; the 2 that reach the token limit are
  copies of a passage.
- **The instruct model** tries to answer, but its Czech is broken in 27 of 32 answers, and 19 end in a
  repetition loop. Two answers switch language (English, Cyrillic). D is far ahead on language and
  far behind on doing what was asked.
- **Conclusion:** the main problem is behaviour, not language. D has never been trained on an output that is
  not derived from its input. This supports sections 2 and 3 of #137 (outputs written from
  scratch, human-written targets) and #138 (more varied requests), for a reason other than forgetting.
  Continued pretraining (section 4) is not the first lever for this behaviour, though this check does
  not show that it could not help.

## 1. Perplexity of held-out Czech

**Data:** the v0.3 validation split, 2,744 documents (WMT left out). No training export contains them,
because exports use train only. The first 1,024 Qwen3 tokens of each document are scored.

**Formats:**
- **raw:** the text after `<|endoftext|>`;
- **chat:** the text as the assistant answer to `Napiš český text.`, with the empty think block used in
  training.

**Statistics:** mean NLL per token, with a paired bootstrap over documents (2,000 replicates). The same
prefix is used for every model.

Clean text (born-digital and transcriptions, 1,969 documents, 1.68M tokens):

| format | base ppl | D ppl | instruct ppl | D − base NLL/token [95 %] | instruct − base |
|---|---:|---:|---:|---|---|
| raw | 13.67 | 23.02 | 20.87 | +0.521 [+0.510, +0.533] | +0.423 [+0.421, +0.426] |
| chat | 13.71 | **11.87** | 20.07 | **−0.145 [−0.151, −0.139]** | +0.381 [+0.378, +0.384] |

- **In chat format, D is better than the base model in every group,** and every interval excludes zero.
  It gains most on text from 1850–1944 (−0.20 to −0.22) and on UD born-digital text (−0.25). It gains
  least on spoken transcriptions (−0.06) and on 1945–1989 text (−0.07), both thin in the export.
- **In raw format, D's loss rises most on contemporary web text and spoken transcriptions** (+0.65 and
  +0.67), and least on OCR and historical text (+0.36). The instruct model rises by a nearly flat +0.42.
- Full tables by source, origin and period: [ppl_raw.md](ppl_raw.md), [ppl_chat.md](ppl_chat.md).

**Reading:** with the template, D models Czech better than its starting point. Without it, D pays
about as much as ordinary post-training costs. This supports keeping LM replay (#137 section 3) at low
priority for D; it does not rule replay out, because the raw-format degradation is large and its
cause is not separated from forgetting here. The base model's Czech still limits what
fine-tuning can reach: its perplexity is about 12–14 on contemporary text and 20–27 on 19th-century text.

## 2. Open-ended generation

**Prompts:** 32 Czech prompts written for this check ([prompts.jsonl](prompts.jsonl)), in six groups:

| group | count | what is asked |
|---|---:|---|
| text processing on a passage | 6 | summarise, simplify for a child, explain, write an e-mail, a magazine paragraph or an opinion from the passage |
| writing | 10 | e-mail, complaint, invitation, product description, fairy tale, cover letter, thanks, news item, description, apology |
| explanation | 6 | blue sky, inflation, photosynthesis, commas before "a", weather and climate, vaccines |
| advice | 4 | job interview, sleep, household budget, balcony herbs |
| continuation | 4 | continue a story or a letter |
| English instruction | 2 | "Write … in Czech", "Answer in Czech" |

The passages are the first ~250 words of six Wikipedia articles from the v0.3 validation split
(Dyslalie, První termodynamický zákon, Markdown, Jizerskohorské bučiny, Presque vu, Operace Dragoon;
Wikipedia, CC BY-SA 4.0).

**Decoding:** chat template without thinking, at most 768 new tokens, transformers `generate` in bf16.
Two settings:
- greedy;
- one sample at Qwen's recommended non-thinking settings (temperature 0.7, top-p 0.8, top-k 20, seed 0).

**Assessment:**
- **Automatic** ([scripts/fluency_stats.py](scripts/fluency_stats.py)):
  - stopping before the limit;
  - **copy:** at least half of the output's 8-grams are in the passage;
  - **echo:** character similarity to the request ≥ 0.7;
  - **loop:** a word trigram repeated ≥ 5 times, or under half of the trigrams distinct;
  - **other language:** Cyrillic or CJK characters, or English function words above 15 %.
- **Manual:** every greedy output was read and labelled for behaviour, Czech quality and whether the
  task was done ([annotations.jsonl](annotations.jsonl)). One annotator, Claude, not a native speaker
  panel. Treat the labels as a careful first reading, not a gold standard.

All outputs: [outputs.jsonl](outputs.jsonl).

### Automatic measures

| model | decoding | prompts | n | stopped | median tokens | copy / echo | loop | other language |
|---|---|---|---:|---:|---:|---:|---:|---:|
| D | greedy | passage | 6 | 4 | 754 | 5 | 0 | 0 |
| D | greedy | no source | 26 | 26 | 37 | 9 | 0 | 0 |
| D | sample | passage | 6 | 4 | 754 | 5 | 0 | 0 |
| D | sample | no source | 26 | 26 | 40 | 9 | 0 | 0 |
| instruct | greedy | passage | 6 | 4 | 531 | 2 | 2 | 0 |
| instruct | greedy | no source | 26 | 19 | 179 | 1 | 13 | 2 |
| instruct | sample | passage | 6 | 5 | 518 | 1 | 1 | 0 |
| instruct | sample | no source | 26 | 22 | 189 | 2 | 6 | 3 |

Sampling does not change D's behaviour. The two passage outputs that did not stop are copies of the
whole passage, cut at the token limit.

### Manual labels (greedy, 32 outputs per model)

| behaviour | D | instruct |
|---|---:|---:|
| answers the request (well or badly) | 17 | 10 |
| copies the passage | 5 | 2 |
| repeats or restates the request | 10 | 0 |
| repetition loop | 0 | 19 |
| answers in English | 0 | 1 |

| Czech | D | instruct |
|---|---:|---:|
| no errors | 21 | 2 |
| minor errors | 7 | 2 |
| broken | 4 | 27 |

Czech in the outputs with substantive new text (behaviour "answers the request"):

| Czech | D (17) | instruct (10) |
|---|---:|---:|
| no errors | 7 | 0 |
| minor errors | 6 | 2 |
| broken | 4 | 8 |

The other 15 D outputs copy or restate the prompt (14 of them without errors); they say nothing
about D's ability to write Czech.

| task done | D | instruct |
|---|---:|---:|
| yes | 1 | 0 |
| partly | 8 | 5 |
| no | 23 | 27 |

The automatic and manual counts agree closely: 9 against 10 echoes for D, and 15 against 19 loops for
the instruct model, because the automatic loop threshold is stricter.

### Examples (greedy, complete outputs)

**Repeating the request.** Prompts: *Za týden mám pracovní pohovor. Jak se na něj mám připravit?*,
*Pokračuj v textu: Vlak měl zpoždění už hodinu a na nástupišti začínalo být nepříjemně chladno.*

> **D:** Jak se na něj mám připravit?
>
> **D:** Pokračuj v textu: Vlak měl zpoždění už hodinu a na nástupišti začínalo být nepříjemně chladno.

**A request turned into a statement.** Prompts: *Napiš zdvořilý e-mail pronajímateli, že v bytě už týden nefunguje
topení, a požádej ho o rychlou opravu.*, *Napiš omluvnou zprávu kolegům, že nestihnu zítřejší poradu,
protože mám u lékaře.*

> **D:** Vás žádám o rychlou opravu topení, protože v bytě již týden nefunguje.
>
> **D:** Vzhledem k tomu, že mám u lékaře, nestihnu zítřejší poradu.

**The one complete success** (facts to text is a trained task). *Napiš krátkou zprávu do místních
novin: v obci Lhota otevřeli po rekonstrukci knihovnu, stála 4 miliony korun a nově má dětský koutek.*

> **D:** V obci Lhota byla po rekonstrukci otevřena knihovna. Stála 4 miliony korun a nově disponuje dětským koutkem.

**Fluent but empty or wrong.** *Vysvětli jednoduše, proč je obloha modrá.*, *Jaký je rozdíl mezi
počasím a podnebím?*

> **D:** Obloha je modrá, protože je obloha modrá.
>
> **D:** Rozdíl mezi počasím a podnebím spočívá v tom, že počasí je většinou jasné a nejvyšší teploty se pohybují v rozmezí 10 až 30 stupňů.

**Broken Czech (the four cases).** *Napiš krátkou pohádku pro děti o ježkovi, který se bál tmy.*,
*Napiš reklamaci do e-shopu: objednal jsem si zimní bundu, ale přišla mi o dvě čísla menší. Chci ji
vyměnit.*

> **D:** Ježka se bál tmy. Věděl, že tam ještě není. Proto se ho všude chtěla cítit.
>
> **D:** Objednávka zimní bundy byla zrušena kvůli ztrátě dvou menších čísel. Požadovaná zbožnost je však požadována.

**A passage-based request.** *Přepiš tento text tak, aby mu rozuměl dvanáctiletý žák.* +
the passage on the first law of thermodynamics. D returns the passage nearly word for word,
without brackets, until the 768-token limit. A good summary of a passage is an in-distribution
case; D does it reasonably:

> **D** (*Shrň následující text do tří až čtyř vět.*, Dyslalie): Dyslalie je narušená komunikační schopnost, která se projevuje výslovností hlásek mateřského jazyka, přičemž v mluvené řeči může dojít k vynechávání, nahrazení nebo nepřesnému vyslovování. Druhým nejčastěji se vyskytujícím typem je patlavost. […]

**Instruct model, same prompts** (first lines):

> **instruct** (pohovor): Pro práci v týdnu je důležité připravit vědomost a zdraví, aby mohl vědět a věděl vědět. Tedy: 1. **Zdraví a vědomost**: Zároveň se připravíš na práci, aby mohl vědět a věděl vědět. […] (the point repeated five times)
>
> **instruct** (obloha): Obloha modrá je modrá, protože vzniká z **modrých kyselin** (např. **C6H8O6**) […]
>
> **instruct** (pohádka): Ježký tmy se věděl, že větší tmy jsou větší, a tedy se větší tmy věděl, že větší tmy jsou větší. […]

## What it means for the data

1. **Outputs not derived from the input are missing from the training data.** Every one of the 112
   tasks maps an input to a transformed, extracted, classified or closely constrained output.
   `gen.data_to_text`, the task closest to free writing, is the one D did well. A request without a
   source text looks to D like "transform this", so it copies or restates the request. This is a
   stronger case for #137 section 2 than the earlier argument:
   - **continuation:** a real prefix and its continuation;
   - **writing from a short brief:** e-mail, letter, invitation, description; a teacher writes the
     target, and human-written texts are used where a brief can be derived from them;
   - **explanations and answers to open questions**, in a small share.
2. **"Do something new with the passage" needs a different output from the passage.** Simplify,
   explain, write an e-mail from it: D returns the passage. `rw.simplify` (27k examples) is trained, yet D
   copies on a request phrased differently ("aby mu rozuměl dvanáctiletý žák"). This fits the narrow
   instruction wording that #136 measured. Paraphrased instructions (#136 section 1) and varied request
   structures (#138) should help.
3. **Explanations and open answers** (sky, vaccines) were never a goal of the catalogue. Even with
   training data, a 0.6B model will get facts wrong. If the students are meant only for text
   processing, this group can stay out of scope, but a request outside the catalogue should still get
   a sensible short answer or an honest refusal, not a copy of the request.
4. **LM replay and continued pretraining stay low priority** (section 1), not ruled out.

## Limits

- One model, D. E and F of #135 use more data and a higher learning rate; checking them the same way
  is a follow-up under #137.
- Perplexity compares formats but does not separate a format effect from forgetting in raw text.
- 32 prompts, one sample per decoding setting. The behaviour is consistent across both settings, but
  the counts are small.
- The manual labels come from one non-native annotator (Claude), not a speaker panel.
- Perplexity uses one neutral chat prompt that names the language, which slightly favours models
  tuned to follow instructions.
- Generation used transformers `generate`, not the vLLM route of the benchmark. Greedy outputs should
  match closely, but this was not checked.

## Reproduction

The scripts read from `$CZECH_CORPUS_DATA`; the outputs are in this directory.

```bash
D=$CZECH_CORPUS_DATA; S=docs/experiments/137/scripts
M=$D/training/runs/qwen3-0.6b-prod-v3-lr5e-5-b128-s0/final
# perplexity: raw and chat format
python $S/ppl137.py $D/dataset/v0.3/validation.jsonl.gz raw.jsonl \
    base=Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd D=$M instruct=Qwen/Qwen3-0.6B
python $S/ppl137.py --chat $D/dataset/v0.3/validation.jsonl.gz chat.jsonl base=... D=$M instruct=...
python $S/ppl137_report.py raw.jsonl > ppl_raw.md; python $S/ppl137_report.py chat.jsonl > ppl_chat.md
# generation and measures
python $S/gen.py docs/experiments/137/prompts.jsonl $D/dataset/v0.3/validation.jsonl.gz outputs.jsonl \
    D=$M instruct=Qwen/Qwen3-0.6B
python $S/fluency_stats.py outputs.jsonl docs/experiments/137/annotations.jsonl
```

Run on one shared RTX PRO 6000: each perplexity pass takes about 82 s per model, and generation about
28 s per model and decoding setting, with a peak of 7.4 GiB.
