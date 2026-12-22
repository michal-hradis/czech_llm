"""Document structure restoration (#28): Wikisource markup -> lines, flattening and Markdown targets."""

from __future__ import annotations

import pytest

import gen_corpus
from czech_gen.det import structure as S
from czech_gen.exclusions import Exclusions
from czech_gen.layout import flatten_structure_t, restore_structure
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.validate import check_record
from test_gen_det import CAT, _with_sha, accepted, run_tasks, task

WIKITEXT = """{{Textinfo | AUTOR = X}}
== Podmínky přijetí ==
Uchazeč musí předložit tyto doklady, a to nejpozději v den zápisu:
* ''přihlášku'' se všemi údaji,
* vysvědčení z posledního ročníku,
* [[Lékařské potvrzení|lékařské potvrzení]].

== Termíny ==
Přihlášky se podávají do konce března. Pozdější přihlášky se nepřijímají.
# První kolo se koná v dubnu.
# Druhé kolo se koná v květnu.
"""

TEXT = ("Podmínky přijetí\nUchazeč musí předložit tyto doklady, a to nejpozději v den zápisu:\n"
        " přihlášku se všemi údaji,\n vysvědčení z posledního ročníku,\n lékařské potvrzení.\n\n"
        "Termíny\nPřihlášky se podávají do konce března. Pozdější přihlášky se nepřijímají.\n"
        " První kolo se koná v dubnu.\n Druhé kolo se koná v květnu.")


def test_markup_is_matched_to_document_lines():
    els = S.markup_elements(WIKITEXT)
    assert [k for k, _ in els] == ["heading", "item_bullet", "item_bullet", "item_bullet", "heading",
                                   "item_number", "item_number"]
    assert els[3] == ("item_bullet", "lékařské potvrzení.")
    lines = S.match_lines(TEXT, els)
    assert [TEXT[a:b] for a, b, _ in lines][:2] == ["Podmínky přijetí", "přihlášku se všemi údaji,"]
    assert len(lines) == 7
    assert len(S.match_lines(TEXT, [("heading", "Jinde")] + els)) == 7      # missing from the text: ignored


def test_ambiguous_and_unmatched_markup_is_unreliable():
    text = ("Termíny\nÚvodní věta o termínech.\n\nTermíny\nPřihlášky do března.\n\n"
            "Poznámky k vydání najdete na konci svazku.\n\nZávěr\nKonec.")
    # one heading "Termíny", but two lines with its text: neither is labelled, both are unreliable
    m = S.match_lines(text, [("heading", "Termíny"), ("heading", "Poznámky k vydání"), ("heading", "Závěr")])
    kinds = {text[a:b]: k for a, b, k in m}
    assert kinds == {"Termíny": "unreliable", "Poznámky k vydání najdete na konci svazku.": "unreliable",
                     "Závěr": "heading"}
    assert [k for *_x, k in m].count("unreliable") == 3
    # an unreliable line breaks every window: no passage includes it
    blocks = S._blocks(text, m)
    assert blocks.count(None) == 3
    # as many lines as elements with the text: mapped in order
    m2 = S.match_lines(text, [("heading", "Termíny"), ("heading", "Termíny")])
    assert [k for *_x, k in m2] == ["heading", "heading"]
    # out of order: unreliable
    m3 = S.match_lines(text, [("heading", "Závěr"), ("heading", "Poznámky k vydání najdete na konci svazku.")])
    assert sorted(k for *_x, k in m3) == ["heading", "unreliable"]


def test_markdown_separates_lists_from_prose_and_keeps_all_content():
    text = ("Stav k 1. 3. 1921\nObec měla 1 204 obyvatel (z toho 52 % žen).\n"
            "trh v úterý,\njarmark 15. 8.\nOstatní dny jsou volné.")
    spans, pos = [], 0
    for line in text.split("\n"):
        spans.append([pos, pos + len(line)])
        pos += len(line) + 1
    blocks = [[*x, k] for x, k in zip(spans, ["heading", "paragraph", "item_bullet", "item_bullet", "paragraph"])]
    out = restore_structure(text, blocks, "all", True)
    assert out == ("## Stav k 1. 3. 1921\nObec měla 1 204 obyvatel (z toho 52 % žen).\n\n"
                   "- trh v úterý,\n- jarmark 15. 8.\n\nOstatní dny jsou volné.")
    flat = flatten_structure_t(text, blocks, True)
    assert S.content(out, markup=True) == S.content(flat)
    # a changed number or punctuation mark is caught (letters alone would not be)
    assert S.content(out.replace("1 204", "1 205"), markup=True) != S.content(flat)
    assert S.content(out.replace("(z toho", "z toho"), markup=True) != S.content(flat)
    # only lists restored: the prose after the last item is still a separate block
    lists = restore_structure(text, blocks, "lists", True)
    assert lists.endswith("- jarmark 15. 8.\n\nOstatní dny jsou volné.")


def test_heading_length_is_an_option():
    run = [[0, 60, "heading"]]
    long = "Slovo " * 10
    assert S._recoverable(long, run, "headings", False)
    assert not S._recoverable(long, run, "headings", False, max_heading_words=8)


def test_flatten_and_restore():
    blocks = S._blocks(TEXT, S.match_lines(TEXT, S.markup_elements(WIKITEXT)))
    assert None not in blocks and [b[2] for b in blocks].count("paragraph") == 2
    flat = flatten_structure_t(TEXT, blocks, True)
    assert "\n" not in flat and "• vysvědčení" in flat and "2. Druhé kolo" in flat
    full = restore_structure(TEXT, blocks, "all", True)
    assert full.startswith("## Podmínky přijetí\nUchazeč musí")
    assert "\n- vysvědčení z posledního ročníku,\n" in full and "\n\n## Termíny\n" in full
    assert full.endswith("\n1. První kolo se koná v dubnu.\n2. Druhé kolo se koná v květnu.")
    heads = restore_structure(TEXT, blocks, "headings", False)
    assert "## Termíny" in heads and "- " not in heads and "• " not in heads
    # without bullets numbered items are not recoverable, nor items without final punctuation
    assert not S._recoverable(TEXT, blocks, "lists", False)
    assert S._recoverable(TEXT, blocks, "headings", False)


@pytest.fixture
def struct_pool():
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] != "wmt"
            and d["component"] != "comp:benchmark-linked"]
    index = {}
    for i in range(12):
        d = gen_corpus._doc(400 + i, "train", source="wikisource", period="1900-1944", year=1925,
                            genre="nonfiction", text_origin="transcription")
        d["text"] = TEXT + "\n\n" + gen_corpus._text(i, n_pars=2, per_par=3)
        d = _with_sha(d)
        docs.append(d)
        index[d["id"]] = S.match_lines(d["text"], S.markup_elements(WIKITEXT))
    pool = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    pool._structure_memo = index
    return pool


def test_structure_task_gives_valid_records(struct_pool, tmp_path):
    tid = "seg.structure_restore"
    tasks = task(tid, 12, length_words=[30, 200], parameters={"bullets_kept": {"choice": {True: 1, False: 1}}})
    run, sample, gen, recs = run_tasks(struct_pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    elements = set()
    for r in acc:
        assert check_record(r, struct_pool, CAT, run.generators[tid], run.expected_provenance()) == []
        assert "\n" not in r["input"]["text"]
        elements.add(r["parameters"]["elements"])
        if r["parameters"]["elements"] != "paragraphs" and len(r["derived"][0]["params"]["blocks"]) > 1:
            assert r["sources"][0]["source"] == "wikisource"
        assert pres.example(r, seed=0, epoch=0) is not None
    assert len(elements) >= 2
    # a target with changed words is rejected
    r = next(r for r in acc if r["target"]["text"] != r["input"]["text"])
    bad = dict(r["target"], text=r["target"]["text"].replace("a", "o", 1))
    assert run.generators[tid].validate(r, bad)
