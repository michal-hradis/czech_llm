"""The opt-in sampling rules of the v6 configs: fewer empty answers, no facts without a subject."""
from czech_gen.evaluation.verbalized import UNRESOLVED, resolved
from czech_gen.present.export import balance_key
from czech_gen.teacher_ext.extract import near_name
from czech_gen.teacher_ext.rewrite import _SPEAKER
from czech_gen.teacher_ext.schema import EVIDENCE, KINDS


def test_schema_evidence():
    assert set(EVIDENCE) <= set(KINDS)
    price, match, work = EVIDENCE["ceny zboží"], EVIDENCE["utkání"], EVIDENCE["díla"]
    assert price.search("metrák pšenice za 12 zl. 50 kr.") and price.search("vstupné 150 Kč")
    assert not price.search("Ceny na trhu včera klesaly, eurodolar je na 1,2115.")
    assert match.search("Sparta porazila Slavii 3:1.") and not match.search("Po zápase byl trenér spokojen.")
    assert work.search("vydal román „Babička“") and work.search("spis vyšel r. 1855")
    assert not work.search("napsal mnoho knih a spisů")


def test_relation_cue_near_a_name():
    text = "Spolek založil Jan Novák roku 1868. " + "Potom dlouho pršelo a nic se nedělo. " * 4 + "Otec mlčel."
    assert near_name(text, ("založ",))
    assert not near_name(text, ("otec",))


def test_unresolved_subjects():
    for t in ["Osoba se nenarodila 9. září 1945.", "Text uvádí dvě ceny.", "Tato osoba vládla rumunštině.",
              "Autor textu má titul."]:
        assert UNRESOLVED.search(t), t
    for t in ["Autor Karel Čapek zemřel v Praze.", "Osobám nad 65 let přísluší sleva.", "Textilka byla zavřena.",
              "Karel Čapek je autor hry R.U.R."]:
        assert not UNRESOLVED.search(t), t
    ann = {"claims": [{"claim": "Praha je město."}], "unstated": [], "contradictions": []}
    assert resolved(ann) and not resolved({**ann, "unstated": [{"text": "Osoba je muž."}]})


def test_transcripts():
    assert _SPEAKER.search("Místopředsedkyně PSP Miroslava Němcová: Děkuji.")
    assert _SPEAKER.search("Poslankyně Jitka Chalánková: Děkuji za slovo.")
    assert _SPEAKER.search("(16.40 hodin)\n(pokračuje Heger)")
    assert not _SPEAKER.search("Předseda strany včera odstoupil. Důvod: zdraví.")
    assert not _SPEAKER.search("Kupujte tenisky, jsou lehké.")


def test_empty_item_lists_count_as_empty():
    assert balance_key({"target": {"items": []}}) == "empty"
    assert balance_key({"target": {"items": ["1868 – založení"]}}) != "empty"


def test_timeline_fallback(monkeypatch):
    from types import SimpleNamespace

    from czech_gen.interfaces import GenericSampler
    from czech_gen.teacher_ext import summaries
    monkeypatch.setattr(GenericSampler, "make", lambda self, ctx, task, spec, doc, stratum: {
        "parameters": {"mode": "thesis", "max_items": 4}, "input": {"text": doc["text"]}, "sources": []})
    monkeypatch.setattr(summaries, "make_instance", lambda **kw: kw)
    ctx = SimpleNamespace(u=lambda *a: 0.99, seed=0)
    dated = {"id": "a", "genre": "news", "text": "Spolek vznikl roku 1868 a zanikl roku 1921."}
    plain = {**dated, "text": "Spolek vznikl a zanikl."}
    make = lambda spec, doc: summaries.StructuredPassage().make(ctx, {"id": "sum.structured"}, spec, doc, {})
    assert make({}, dated) is None
    got = make({"timeline_fallback": True}, dated)
    assert got["parameters"] == {"mode": "timeline", "max_items": 4} and got["strata"]["cue"] == "dated"
    assert make({"timeline_fallback": True}, plain) is None
