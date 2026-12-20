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


# ---------------------------------------------------------------------------- cross-representation

CROSS = [(t, i, ex, r) for t, i, ex in EXAMPLES for r in t["representations"]["supported"]]


@pytest.mark.parametrize("task,i,example,rendering", CROSS,
                         ids=[f"{t['id']}#{i}:{r}" for t, i, _, r in CROSS])
def test_every_supported_rendering_is_lossless_or_explicitly_not_applicable(task, i, example, rendering):
    """Each advertised rendering of each example either renders to an output that passes its own
    format check, or raises NotDetermined (explicitly not applicable). The default rendering for
    the example's parameters must always be applicable."""
    default = catalogue.default_representation(task, example.get("parameters"))
    try:
        out = render_example(task, example, rendering)
    except NotDetermined as e:
        assert rendering != default, f"default rendering not applicable: {e}"
        return
    assert check_example_output(task, example, output=out, rendering=rendering) == []


def test_every_rendering_has_a_format_check():
    for ttype, spec in CAT.target_types().items():
        for r in spec["renderings"]:
            errs = check_output(ttype, r, "")
            assert not any("no format check implemented" in e for e in errs), f"{ttype}.{r}"
    assert check_output("spans", "no_such_rendering", "x") == ["no format check implemented for spans.no_such_rendering"]


APPLICABILITY = [
    # (target type, rendering, target, source, opts, expected substring of the NotDetermined reason)
    ("labels", "label_only", {"per_item": {"A": ["x"], "B": ["y"]}}, None, {}, "several items"),
    ("labels", "label_only", {"labels": ["x", "y"]}, None, {}, "several labels"),
    ("labels", "label_only", {"labels": []}, None, {}, "no label"),
    ("records", "json_object", {"fields": {"a": {}}, "records": [{"a": 1}, {"a": 2}]}, None, {}, "several records"),
    ("records", "lines", {"fields": {"a": {}, "b": {}}, "records": [{"a": 1, "b": 2}]}, None,
     {"line_template": "{a}"}, "drops fields"),
    ("spans", "inline_tags", {"spans": [{"text": "Jan"}]}, "Jan", {}, "label"),
    ("spans", "inline_tags", {"spans": [{"text": "Jan", "label": "vedlejší věta"}]}, "Jan", {}, "tag name"),
    ("spans", "marked_source", {"ranked": True, "spans": [{"text": "b"}, {"text": "a"}]}, "a b", {}, "ranking"),
    ("spans", "inline_tags", {"spans": [{"text": "a b", "label": "x"}, {"text": "b c", "label": "x"}]}, "a b c", {},
     "overlapping"),
    ("spans", "json_offsets", {"spans": [{"text": "a", "source_id": "1"}, {"text": "b", "source_id": "2"}]}, None,
     {"sources": {"1": "a", "2": "b"}}, "single source"),
    ("text_edit", "edit_list", {"text": "x", "edits": None}, "y", {}, "aligned edits"),
    ("text_edit", "edit_list", {"text": "a", "edits": [{"original": "a\nb", "replacement": "a"}]}, "a\nb", {},
     "line breaks"),
    ("segmentation", "line_per_segment", {"segments": ["a\nb", "c"]}, "a\nb c", {}, "line breaks"),
    ("grounded_answer", "answer_with_quote", {"answerable": True, "answer": "x", "evidence": []}, "x", {}, "evidence"),
]


@pytest.mark.parametrize("ttype,rendering,target,source,opts,reason", APPLICABILITY,
                         ids=[f"{a[0]}.{a[1]}:{a[5]}" for a in APPLICABILITY])
def test_lossy_renderings_are_not_applicable(ttype, rendering, target, source, opts, reason):
    with pytest.raises(NotDetermined, match=reason):
        render(ttype, rendering, target, source, **opts)


def test_ranked_spans_keep_importance_order():
    tgt = {"ranked": True, "spans": [{"text": "školství"}, {"text": "obec"}]}
    src = "obec a školství"
    assert render("spans", "span_list", tgt, src) == "školství\nobec"
    assert [r["text"] for r in json.loads(render("spans", "json_records", tgt, src))] == ["školství", "obec"]


def test_grounded_answer_keeps_all_evidence():
    tgt = {"answerable": True, "answer": "v Přešticích",
           "evidence": [{"text": "narodil se v Přešticích"}, {"text": "Hlávka"}]}
    out = render("grounded_answer", "answer_with_quote", tgt, "Hlávka narodil se v Přešticích")
    assert out == "v Přešticích\n„narodil se v Přešticích“\n„Hlávka“"
    assert render("grounded_answer", "evidence_only", tgt, "") == "narodil se v Přešticích\nHlávka"


def test_verdict_renderings():
    tgt = {"verdict": "vyvráceno", "label_set": ["podporováno", "vyvráceno", "nedostatek informací"],
           "evidence": [{"text": "otevřen 14. června 1902", "source_id": "1"}]}
    assert render("verdict", "verdict_with_evidence", tgt) == "vyvráceno\n[1] „otevřen 14. června 1902“"
    assert render("verdict", "evidence_sources", tgt) == "1"
    assert json.loads(render("verdict", "json", tgt)) == {
        "vyrok": "vyvráceno", "dukazy": [{"zdroj": "1", "text": "otevřen 14. června 1902"}]}
    nei = {"verdict": "nedostatek informací", "evidence": []}
    assert render("verdict", "verdict_with_evidence", nei) == "nedostatek informací"


# ---------------------------------------------------------------------------- malformed outputs

MALFORMED = [
    # from the review of PR #12: these passed silently or crashed
    ("spans", "json_records", "null", dict(source="Jan")),
    ("ranking", "json_ids", "{}", dict(items={"A": "x", "B": "y"})),
    ("labels", "json", '{"kategorie":"nonsense"}', dict(label_set=["ano", "ne"])),
    ("records", "json", "42", {}),
    ("spans", "json_offsets", '[{"text":"Jan","start":"0","end":3}]', dict(source="Jan")),
    ("text_edit", "edit_json", "[1]", dict(source="Jan")),
    ("ordering", "reordered_text", "x y x extra", dict(items={"A": "x", "B": "y"})),
    ("ranking", "reordered_passages", "invented passage", dict(items={"A": "x", "B": "y"})),
    ("segmentation", "line_per_segment", "J an jde", dict(source="Jan jde")),
    ("segmentation", "line_per_segment", "J\nan jde", dict(source="Jan jde")),
    ("spans", "marked_source", "[[Jan", dict(source="Jan")),
    ("spans", "marked_source", "[[Jan]]  jde", dict(source="Jan jde")),
    # further malformed outputs
    ("spans", "inline_tags", "<osoba>Jan</osoba> jde", dict(source="Jan jde", label_set=["místo", "čas"])),
    ("spans", "inline_tags", "<osoba>Jan jde", dict(source="Jan jde")),
    ("spans", "span_list", "Jan  Neruda", dict(source="Jan Neruda")),
    ("spans", "json_offsets", '[{"text":"Jan","start":5,"end":8}]', dict(source="Jan")),
    ("text_edit", "flagged_spans", "<chyba>Jan</chyba>  jde", dict(source="Jan jde")),
    ("text_edit", "inline_corrections", '<opr puv="Jen">Jan</opr> jde', dict(source="Jan jde")),
    ("text_edit", "edit_json", '[{"puvodni": "Jan", "oprava": "Jen", "start": 1}]', dict(source="Jan")),
    ("ordering", "id_sequence", "A, A", dict(items={"A": "x", "B": "y"})),
    ("ordering", "json_ids", '["A", true]', dict(items={"A": "x", "B": "y"})),
    ("ordering", "tagged_items", "[A] x\n[B] z", dict(items={"A": "x", "B": "y"})),
    ("ranking", "graded_lines", "A: 2\nA: 0", dict(items={"A": "x", "B": "y"})),
    ("labels", "per_item_lines", "A: ano", dict(items={"A": "x", "B": "y"}, label_set=["ano", "ne"])),
    ("labels", "json", '{"A": "ano"}', dict(items={"A": "x", "B": "y"}, label_set=["ano", "ne"])),
    ("labels", "label_only", "ano\nne", dict(label_set=["ano", "ne"])),
    ("item_selection", "quoted_items", "x y", dict(items={"A": "x", "B": "y"})),
    ("records", "json", '[{"a": 1, "b": 2}]', dict(fields={"a": {}})),
    ("records", "json", '[{"jmeno": "Petr"}]', dict(source="Jan", fields={"jmeno": {"verbatim": True}})),
    ("records", "json_object", "[]", {}),
    ("grounded_answer", "json", '{"odpoved": "x", "dukaz": []}', dict(source="x")),
    ("grounded_answer", "answer_with_quote", "x\n„nic takového“", dict(source="x y")),
    ("verdict", "json", '{"vyrok": "ano", "dukazy": [{"zdroj": "9", "text": "x"}]}',
     dict(sources={"1": "x"}, label_set=["ano", "ne"])),
    ("verdict", "verdict_with_evidence", "ano\n[1] „y“", dict(sources={"1": "x"}, label_set=["ano", "ne"])),
    ("text_list", "json_array", '["a", 1]', {}),
    ("text_list", "numbered", "1. a\n3. b", {}),
    ("text", "json_wrapper", '{"text": 1}', {}),
    ("token_annotation", "word_slash", "Psal/VERB nikdo/PRON", dict(source="Psal jsem")),
    ("alignment", "pair_lines", "1 = Z", dict(left={"1": "a"}, right={"A": "b"})),
]


@pytest.mark.parametrize("ttype,rendering,output,ctx", MALFORMED,
                         ids=[f"{m[0]}.{m[1]}:{m[2][:20]}" for m in MALFORMED])
def test_malformed_outputs_are_rejected_without_exceptions(ttype, rendering, output, ctx):
    errs = check_output(ttype, rendering, output, **ctx)
    assert errs, "malformed output passed"
    assert not any(e.startswith("malformed output (") for e in errs), f"checker crashed: {errs}"


@pytest.mark.parametrize("ttype,rendering,output,ctx", [
    ("ordering", "reordered_text", "y x", dict(items={"A": "x", "B": "y"})),
    ("ordering", "reordered_text", "x x y", dict(items={"A": "x", "B": "x", "C": "y"})),
    ("segmentation", "line_per_segment", "Jan jde.\nPetr stojí.", dict(source="Jan jde. Petr stojí.")),
    ("segmentation", "separator_tag", "Jan jde. <předěl/>Petr stojí.", dict(source="Jan jde. Petr stojí.")),
    ("spans", "marked_source", "[[Jan]] jde", dict(source="Jan jde")),
    ("spans", "span_list", "Žádné", dict(source="Jan")),
    ("ranking", "id_list", "Žádná", dict(items={"A": "x"})),
    ("labels", "json", '{"A": ["ano"], "B": "ne"}', dict(items={"A": "x", "B": "y"}, label_set=["ano", "ne"])),
])
def test_well_formed_outputs_pass(ttype, rendering, output, ctx):
    assert check_output(ttype, rendering, output, **ctx) == []
