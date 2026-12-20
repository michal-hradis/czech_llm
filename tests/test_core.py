import gzip
import json

import pytest

from czech_corpus import build as build_mod
from czech_corpus.schema import Document, License, period_of
from czech_corpus.sources import psp, ud, wikisource
from czech_corpus.utils import czech_paragraphs, guess_language, stable_unit

LIC = License(id="CC-BY-SA-4.0", redistribution="allowed")


def make_doc(i, text, source="wikipedia", group=None, origin="born_digital", year=2020):
    return Document(source=source, source_id=str(i), text=text, genre="encyclopedic",
                    text_origin=origin, license=LIC, year=year, group_id=group)


def random_text(seed, n=300):
    import random
    vocab = ("město hrad řeka les pole kostel škola sněm noviny kniha zákon lid král obec "
             "starosta poslanec válka mír práce rok den noc cesta voda").split()
    rnd = random.Random(seed)
    return "Dokument a jeho příběh je to, že " + " ".join(rnd.choice(vocab) for _ in range(n)) + "."


def test_period_boundaries():
    assert period_of(None) == "unknown"
    assert period_of(1799) == "pre1800"
    assert period_of(1849) == "1800-1849"
    assert period_of(1850) == "1850-1899"
    assert period_of(1944) == "1900-1944"
    assert period_of(1989) == "1945-1989"
    assert period_of(2009) == "1990-2009"
    assert period_of(2010) == "2010+"


def test_document_json_and_validation():
    d = make_doc(1, "Ahoj světe, tohle je test.").to_json()
    assert d["id"] == "wikipedia:1" and d["period"] == "2010+" and d["n_words"] == 5
    with pytest.raises(AssertionError):
        Document(source="x", source_id="1", text="t", genre="nope", text_origin="ocr",
                 license=LIC).to_json()


def test_stable_unit_is_deterministic():
    assert stable_unit(1, "a") == stable_unit(1, "a")
    assert stable_unit(1, "a") != stable_unit(2, "a")
    assert 0 <= stable_unit("x") < 1


def test_language_heuristics():
    cs = "Předseda sněmu zahájil schůzi a vyzval poslance, aby se ujali slova, neboť je to jejich právo."
    sk = "Predseda snemu otvoril schôdzu a vyzval poslancov, aby sa ujali slova, lebo je to ich právo a nie je to ľahké."
    de = "Der Präsident eröffnete die Sitzung und forderte die Abgeordneten auf, das Wort zu ergreifen, und es ist nicht leicht."
    assert guess_language(cs) == "cs"
    assert guess_language(sk) == "sk"
    assert guess_language(de) == "de"
    text, frac = czech_paragraphs(cs + "\n\n" + de + "\n\n" + cs)
    assert de not in text and cs in text and 0.5 < frac < 1


def test_wikisource_cleaning_keeps_formatting_templates():
    wt = ("{{Textinfo|TITULEK=X|ZDROJ=Praha, 1883}}\n{{Prostrkaně|Kapitola}}\n"
          "Byl to '''krásný''' [[Praha|den]].<ref>pozn.</ref>\n[[Kategorie:Povídky]]")
    text = wikisource._clean_wikitext(wt)
    assert "Kapitola" in text and "krásný den" in text
    assert "pozn." not in text and "Kategorie" not in text and "TITULEK" not in text
    info = wikisource._textinfo(wt)
    assert wikisource._year(info) == (1883, "ZDROJ")
    assert wikisource._genre(wt, info, "X") == "fiction"


def test_psp_extract_and_date():
    page = ('<div id="main-content"><div class="document-nav"><p class="date">Středa&nbsp;26.'
            '&nbsp;května&nbsp;1920</p></div><p>Předseda: Zahajuji schůzi.</p><p>Druhý odstavec.</p>'
            '<div class="document-nav no-print"></div>')
    text, date = psp._extract(page)
    assert text == "Předseda: Zahajuji schůzi.\n\nDruhý odstavec."
    assert psp._iso_date(date, 1918) == (1920, "1920-05-26")


def test_ud_doc_reconstruction(tmp_path):
    f = tmp_path / "cs_x-ud-test.conllu"
    f.write_text("# newdoc id = ln94200_1\n# newpar\n# sent_id = a1\n# text = První věta.\n1\tx\n\n"
                 "# sent_id = a2\n# text = Druhá věta.\n1\tx\n\n# newpar\n# sent_id = a3\n"
                 "# text = Nový odstavec.\n1\tx\n\n", encoding="utf-8")
    docs = list(ud._iter_conllu_docs(f))
    assert docs == [("ln94200_1", [["První věta.", "Druhá věta."], ["Nový odstavec."]], ["a1", "a2", "a3"])]
    assert ud._classify("UD_Czech-PDT", "ln94200_1")[:3] == ("news", "Lidové noviny", 1994)
    assert ud._classify("UD_Czech-PDT", "vesm9211_001")[0] == "scientific"
    assert ud._detokenize("Byl tam , kdy ( asi ) přišel - a „ ano “ .") == "Byl tam, kdy (asi) přišel - a „ano“."
    assert ud._detokenize("Normální text, bez změny.") == "Normální text, bez změny."


def _write_source(dirpath, name, docs):
    with gzip.open(dirpath / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d.to_json(), ensure_ascii=False) + "\n")


def test_build_dedup_and_group_splits(tmp_path, monkeypatch):
    src, out = tmp_path / "sources", tmp_path / "dataset"
    src.mkdir()
    monkeypatch.setattr(build_mod, "SOURCES_DIR", src)
    monkeypatch.setattr(build_mod, "DATASET_DIR", out)
    docs = [make_doc(i, random_text(i), group=f"g{i // 4}") for i in range(200)]
    docs.append(make_doc(1000, docs[5].text))                                 # exact duplicate
    docs.append(make_doc(1001, docs[6].text + " Malá změna.", group="other"))  # near duplicate
    docs.append(make_doc(1002, docs[7].text + " Jiný původ.", origin="ocr", group="ocr"))  # cross-origin
    _write_source(src, "wikipedia", docs)
    cfg = {"build": {"test_fraction": 0.2, "validation_fraction": 0.2}}
    d = build_mod.build("t", None, cfg)
    rows = {s: [json.loads(x) for x in gzip.open(d / f"{s}.jsonl.gz", "rt")] for s in build_mod.SPLITS}
    all_ids = {r["id"]: r for s in rows for r in rows[s]}
    assert ("wikipedia:1000" in all_ids) != ("wikipedia:5" in all_ids)  # one copy survives
    assert ("wikipedia:1001" in all_ids) != ("wikipedia:6" in all_ids)
    assert "wikipedia:1002" in all_ids
    assert all_ids["wikipedia:1002"]["split"] == all_ids["wikipedia:7"]["split"]
    assert "wikipedia:7" in all_ids["wikipedia:1002"]["dedup"]["near_duplicates"]
    assert all_ids["wikipedia:1002"]["component"] == all_ids["wikipedia:7"]["component"]
    by_group = {}
    for r in all_ids.values():
        by_group.setdefault(r["group_id"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_group.values())
    assert all(rows[s] for s in build_mod.SPLITS)


def test_butlcc_prose_fraction():
    from czech_corpus.sources.butlcc import prose_fraction
    prose = "Toto je normální věta, která má dost slov a končí tečkou.\nA tady je další taková věta s koncem."
    menu = "Kávovary 354\nMikrovlnné trouby 81\nOdšťavňovače 65\nKontakt"
    assert prose_fraction(prose) == 1.0
    assert prose_fraction(menu) == 0.0


def _build_rows(tmp_path, monkeypatch, sources: dict, cfg=None):
    src, out = tmp_path / "sources", tmp_path / "dataset"
    src.mkdir(exist_ok=True)
    monkeypatch.setattr(build_mod, "SOURCES_DIR", src)
    monkeypatch.setattr(build_mod, "DATASET_DIR", out)
    for name, docs in sources.items():
        _write_source(src, name, docs)
    d = build_mod.build("t", None, cfg or {"build": {"test_fraction": 0.3, "validation_fraction": 0.3}})
    return {r["id"]: r for s in build_mod.SPLITS
            for r in (json.loads(x) for x in gzip.open(d / f"{s}.jsonl.gz", "rt"))}


@pytest.mark.parametrize("kind", ["exact", "near"])
def test_dropped_duplicate_still_links_groups(tmp_path, monkeypatch, kind):
    """A and B share a work; A duplicates C (another source, higher priority, another group).
    A is dropped, but B and C must still land in the same split."""
    ud, wiki = [], []
    for k in range(60):
        c_text = random_text(1000 + k)
        a_text = c_text if kind == "exact" else c_text + " Drobná odlišnost na konci."
        ud.append(make_doc(f"C{k}", c_text, source="ud", group=f"udgroup{k}"))
        wiki.append(make_doc(f"A{k}", a_text, group=f"work{k}"))
        wiki.append(make_doc(f"B{k}", random_text(5000 + k), group=f"work{k}"))
    rows = _build_rows(tmp_path, monkeypatch, {"ud": ud, "wikipedia": wiki})
    splits = set()
    for k in range(60):
        assert f"wikipedia:A{k}" not in rows  # dropped as duplicate of the higher-priority copy
        b, c = rows[f"wikipedia:B{k}"], rows[f"ud:C{k}"]
        assert b["split"] == c["split"] and b["component"] == c["component"]
        splits.add(b["split"])
    assert len(splits) > 1  # the check is not vacuous


def test_lsh_candidates_are_verified(monkeypatch, tmp_path):
    """Documents below the Jaccard threshold are never merged or dropped."""
    base = random_text(7, n=400)
    words = base.split()
    half = " ".join(words[: len(words) // 2]) + " " + random_text(8, n=200)  # ~1/3 overlap
    rows = _build_rows(tmp_path, monkeypatch, {"wikipedia": [make_doc(1, base, group="x"),
                                                              make_doc(2, half, group="y")]})
    assert {"wikipedia:1", "wikipedia:2"} <= set(rows)
    assert rows["wikipedia:1"]["component"] != rows["wikipedia:2"]["component"]
