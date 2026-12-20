import json

import pytest

from czech_tasks import catalogue
from czech_tasks.checks import check_example_output, check_output, strip_tags, tags_balanced
from czech_tasks.render import NotDetermined, matches, render, render_example

CAT = catalogue.load()
EXAMPLES = [(t, i, ex) for t in CAT.tasks for i, ex in enumerate(t["examples"])]


@pytest.mark.parametrize("task,i,example", EXAMPLES, ids=[f"{t['id']}#{i}" for t, i, _ in EXAMPLES])
def test_example_output_is_rendered_from_its_target(task, i, example):
    produced = render_example(task, example)
    assert matches(task["canonical_target"]["type"], example["representation"], produced, example["output"]), \
        f"\nexpected: {example['output']!r}\nrendered: {produced!r}"


@pytest.mark.parametrize("task,i,example", EXAMPLES, ids=[f"{t['id']}#{i}" for t, i, _ in EXAMPLES])
def test_example_output_passes_format_checks(task, i, example):
    assert check_example_output(task, example) == []


SRC = "Jan Neruda se narodil v Praze. Neruda psal fejetony."
SPANS = {"spans": [{"text": "Jan Neruda", "label": "osoba"}, {"text": "Praze", "label": "místo"},
                   {"text": "Neruda", "label": "osoba", "occurrence": 1}],
         "label_set": ["osoba", "místo"]}


def test_span_renderings_from_one_target():
    assert render("spans", "span_list", SPANS, SRC) == "osoba: Jan Neruda\nmísto: Praze\nosoba: Neruda"
    assert render("spans", "grouped", SPANS, SRC) == "osoba: Jan Neruda; Neruda\nmísto: Praze"
    tagged = render("spans", "inline_tags", SPANS, SRC)
    assert tagged == "<osoba>Jan Neruda</osoba> se narodil v <místo>Praze</místo>. <osoba>Neruda</osoba> psal fejetony."
    assert strip_tags(tagged) == SRC and tags_balanced(tagged)
    offs = json.loads(render("spans", "json_offsets", SPANS, SRC))
    assert all(SRC[r["start"]:r["end"]] == r["text"] for r in offs)
    assert offs[2]["start"] == SRC.rindex("Neruda")            # second occurrence, anchored in code
    assert render("spans", "marked_source", SPANS, SRC).startswith("[[Jan Neruda]]")
    assert render("spans", "span_list", {"spans": []}, SRC) == "Žádné"


def test_text_edit_renderings_and_empty():
    src = "Škola bnde otevřena."
    tgt = {"text": "Škola bude otevřena.", "edits": [{"original": "bnde", "replacement": "bude"}]}
    assert render("text_edit", "edit_list", tgt, src) == "bnde → bude"
    assert json.loads(render("text_edit", "edit_json", tgt, src)) == [{"puvodni": "bnde", "oprava": "bude", "start": 6}]
    assert render("text_edit", "flagged_spans", tgt, src) == "Škola <chyba>bnde</chyba> otevřena."
    inline = render("text_edit", "inline_corrections", tgt, src)
    assert strip_tags(inline) == src
    same = {"text": src, "edits": []}
    assert render("text_edit", "unchanged_marker", same, src) == "BEZ ZMĚN"
    assert render("text_edit", "edit_list", same, src) == "Žádné"
    with pytest.raises(NotDetermined):      # no alignment -> edit renderings unavailable
        render("text_edit", "edit_list", {"text": "x", "edits": None}, src)


def test_ordering_renderings_keep_original_ids():
    items = {"A": "Druhá věta.", "B": "První věta.", "C": "Třetí věta."}
    tgt = {"order": ["B", "A", "C"]}
    assert render("ordering", "id_sequence", tgt, items=items) == "B, A, C"
    assert render("ordering", "tagged_items", tgt, items=items) == "[B] První věta.\n[A] Druhá věta.\n[C] Třetí věta."
    assert render("ordering", "renumbered_items", tgt, items=items).startswith("1. První věta.")
    assert render("ordering", "reordered_text", tgt, items=items) == "První věta. Druhá věta. Třetí věta."


def test_segmentation_separator_and_json():
    src = "První věta. Druhá věta. Třetí věta."
    tgt = {"segments": ["První věta. Druhá věta.", "Třetí věta."], "titles": ["Úvod", "Závěr"]}
    assert render("segmentation", "separator_tag", tgt, src) == "První věta. Druhá věta. <předěl/>Třetí věta."
    assert json.loads(render("segmentation", "json_segments", tgt, src))[1] == {"nadpis": "Závěr", "text": "Třetí věta."}
    assert render("segmentation", "first_words", tgt, src, n=2) == "První věta.\nTřetí věta."


def test_token_annotation_czech_names():
    src = "Psal jsem sestře."
    tgt = {"tokens": [{"form": "Psal", "lemma": "psát", "upos": "VERB"},
                      {"form": "jsem", "lemma": "být", "upos": "AUX"},
                      {"form": "sestře", "lemma": "sestra", "upos": "NOUN",
                       "feats": {"Case": "Dat", "Number": "Sing"}},
                      {"form": ".", "lemma": ".", "upos": "PUNCT"}]}
    assert render("token_annotation", "lemmatized_text", tgt, src) == "psát být sestra."
    one = dict(tgt, selected=[2])
    assert render("token_annotation", "selected_answer", one, src) == "pád: 3. pád (dativ); číslo: jednotné"
    assert render("token_annotation", "word_slash", tgt, src, field="upos", values="ud") == "Psal/VERB jsem/AUX sestře/NOUN"
    assert render("token_annotation", "tsv", tgt, src, field="lemma") == "Psal\tpsát\njsem\tbýt\nsestře\tsestra"


def test_check_output_catches_format_errors():
    assert check_output("spans", "span_list", "osoba: Jan Nerudа", source=SRC, label_set=["osoba"])  # Cyrillic а
    assert check_output("spans", "inline_tags", "<osoba>Jan Neruda</osoba> se narodil v Brně.", source=SRC)
    assert check_output("spans", "inline_tags", "<osoba>Jan Neruda se narodil", source=SRC)
    assert check_output("ordering", "id_sequence", "A, B", items={"A": "x", "B": "y", "C": "z"})
    assert check_output("ranking", "id_list", "A, D", items={"A": "x", "B": "y"})
    assert check_output("labels", "label_only", "kultura", label_set=["sport", "jiné"])
    assert check_output("grounded_answer", "answer_with_quote", "1874\n„narodil se roku 1874“", source=SRC)
    assert check_output("records", "json", "[{'a': 1}]")
    assert check_output("text", "plain", "Zde je shrnutí: ...")
    assert check_output("segmentation", "line_per_segment", "První věta.\nTřetí věta.", source="První věta. Druhá věta. Třetí věta.")
    # well-formed outputs pass
    assert check_output("spans", "span_list", "Žádné", source=SRC) == []
    assert check_output("ranking", "id_list", "Žádná", items={"A": "x"}) == []
