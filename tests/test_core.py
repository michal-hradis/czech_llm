import gzip
import json

import pytest

from czech_corpus import build as build_mod
from czech_corpus.schema import Document, License, period_of
from czech_corpus.sources import psp, semant, ud, wikisource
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
    """Documents below the Jaccard threshold are never dropped or marked near-duplicates (sharing
    half of the smaller text, they are linked as a partial overlap instead)."""
    base = random_text(7, n=400)
    words = base.split()
    half = " ".join(words[: len(words) // 2]) + " " + random_text(8, n=200)  # ~1/3 overlap
    rows = _build_rows(tmp_path, monkeypatch, {"wikipedia": [make_doc(1, base, group="x"),
                                                              make_doc(2, half, group="y")]})
    assert {"wikipedia:1", "wikipedia:2"} <= set(rows)
    assert not rows["wikipedia:1"]["dedup"]["near_duplicates"]
    assert rows["wikipedia:2"]["dedup"]["overlaps"] == ["wikipedia:1"]
    assert rows["wikipedia:1"]["component"] == rows["wikipedia:2"]["component"]


def test_kramerius_uuid_links_sources_into_one_split(tmp_path, monkeypatch):
    """A semANT excerpt and a Wikisource page citing the same Kramerius object share a split."""
    sem, ws = [], []
    for k in range(60):
        u = f"{k:08x}-0000-4000-8000-000000000000"
        sem.append(make_doc(f"S{k}", random_text(100 + k), source="semant", group=f"semant:{u}",
                            origin="ocr"))
        sem[-1].provenance = {"kramerius_uuid": f"uuid:{u}"}
        ws.append(make_doc(f"W{k}", random_text(900 + k), source="wikisource", group=f"work{k}",
                           origin="transcription"))
        ws[-1].meta = {"kramerius_uuids": [f"uuid:{u.upper()}"]}
    rows = _build_rows(tmp_path, monkeypatch, {"semant": sem, "wikisource": ws})
    splits = set()
    for k in range(60):
        s, w = rows[f"semant:S{k}"], rows[f"wikisource:W{k}"]
        assert s["component"] == w["component"]
        splits.add(s["split"])
    assert len(splits) > 1


def _semant_fixture(root, docs):
    (root / "s").mkdir(parents=True)
    with open(root / "s.metadata.jsonl", "w", encoding="utf-8") as f:
        for did, meta, chunks in docs:
            f.write(json.dumps({"document": did, **meta}, ensure_ascii=False) + "\n")
            with open(root / "s" / f"{did}.jsonl", "w", encoding="utf-8") as g:
                for i, (text, lang) in enumerate(chunks):
                    g.write(json.dumps({"text": text, "order": i, "language": lang, "from_page": i,
                                        "to_page": i, "end_paragraph": i % 3 == 2}) + "\n")


def test_semant_select_window_prefers_czech():
    chunks = [{"text": "x" * 100, "language": "deu"}] * 5 + [{"text": "y" * 100, "language": "ces"}] * 4
    s, e, share = semant.select_window(chunks, 3, 0.9, 0, "d")
    assert 5 <= s and e <= 9 and share == 1.0
    # no window is Czech enough -> the most Czech one, earliest on ties
    s, e, share = semant.select_window(chunks[:6], 3, 0.9, 0, "d")
    assert (s, e) == (3, 6) and abs(share - 1 / 3) < 1e-9
    # untagged (very short) chunks are neutral
    s, e, share = semant.select_window([{"text": "12", "language": None}, chunks[-1]], 2, 0.9, 0, "d")
    assert share == 1.0


def test_semant_year_genre_licence_and_excerpt(tmp_path):
    cz = [(f"Řádek {i} české stránky, který je dost dlouhý na to, aby se počítal. " * 3, "ces")
          for i in range(30)]
    _semant_fixture(tmp_path, [
        ("a1", {"stratum_class": "periodical", "title": "Národní listy", "title_group": "národní listy",
                "record_type": "periodicalitem", "start_date": "1888-05-01 00:00:00",
                "parent_id": "vol1", "library": "mzk", "public_libraries": "mzk;nkp"}, cz),
        ("b2", {"stratum_class": "book", "title": "Kniha. 2", "record_type": "monographunit",
                "date_issued": "[1912?]", "parent_id": "root2"}, cz),
        ("c3", {"stratum_class": "book", "title": "Krátká"}, cz[:1]),             # too short
        ("d4", {"stratum_class": "book", "title": "Německá"}, [(t, "deu") for t, _ in cz]),
    ])
    cfg = {"input_dir": str(tmp_path), "sample": "s", "excerpt_chunks": 12}
    docs = {d.source_id.split(":")[0]: d for d in semant.iter_documents(cfg)}
    assert set(docs) == {"a1", "b2"}
    a, b = docs["a1"], docs["b2"]
    assert (a.year, a.date, a.genre, a.license.redistribution) == (1888, "1888-05-01", "news", "unknown")
    assert (b.year, b.genre, b.license.redistribution) == (1912, "nonfiction", "restricted")
    assert a.group_id == "semant:a1" and b.group_id == "semant:root2"  # volumes of one book together
    assert a.provenance["kramerius_uuid"] == "uuid:a1" and a.provenance["public_libraries"] == ["mzk", "nkp"]
    o0, o1 = a.provenance["chunk_orders"]
    assert o1 - o0 == 11 and a.source_id == f"a1:{o0}"
    assert a.text.count("Řádek") == 36 and "\n\n" in a.text and a.text_origin == "ocr"
    assert list(semant.iter_documents(cfg))[0].source_id == a.source_id  # deterministic


def test_semant_relative_input_dir_is_in_the_data_area(tmp_path, monkeypatch):
    """A relative input_dir resolves against CZECH_CORPUS_DATA (utils.DATA_ROOT), not the repo."""
    from czech_corpus import utils
    cz = [(f"Řádek {i} české stránky, který je dost dlouhý na to, aby se počítal. " * 3, "ces")
          for i in range(30)]
    _semant_fixture(tmp_path / "raw" / "semant", [("a1", {"stratum_class": "book", "title": "Kniha"}, cz)])
    monkeypatch.setattr(utils, "DATA_ROOT", tmp_path)
    assert semant.resolve("raw/semant") == tmp_path / "raw" / "semant"
    assert semant.resolve(tmp_path) == tmp_path                         # absolute paths stay
    cfg = {"input_dir": "raw/semant", "sample": "s", "excerpt_chunks": 12}
    assert [d.source_id.split(":")[0] for d in semant.iter_documents(cfg)] == ["a1"]


def test_partial_overlap_links_excerpt_and_chapters(tmp_path, monkeypatch):
    """An OCR excerpt spanning the end of one chapter and the start of the next (two documents of
    another source and group) joins both chapters' component; unrelated texts stay apart."""
    sem, ws = [], []
    for k in range(40):
        ch1, ch2 = random_text(2000 + k, n=600), random_text(3000 + k, n=600)
        w1, w2 = ch1.split(), ch2.split()
        excerpt = " ".join(w1[-250:] + w2[:250])
        sem.append(make_doc(f"S{k}", excerpt, source="semant", group=f"s{k}", origin="ocr"))
        ws.append(make_doc(f"A{k}", ch1, source="wikisource", group=f"a{k}", origin="transcription"))
        ws.append(make_doc(f"B{k}", ch2, source="wikisource", group=f"b{k}", origin="transcription"))
    rows = _build_rows(tmp_path, monkeypatch, {"semant": sem, "wikisource": ws})
    comps = set()
    for k in range(40):
        s, a, b = rows[f"semant:S{k}"], rows[f"wikisource:A{k}"], rows[f"wikisource:B{k}"]
        assert s["component"] == a["component"] == b["component"]
        assert set(s["dedup"]["overlaps"]) == {a["id"], b["id"]}
        comps.add(s["component"])
    assert len(comps) == 40  # unrelated works are not merged


def test_kramerius_uuids_sources():
    u = "0955671c-0cc3-11eb-8eb6-001b63bd97ba"
    hist = {"source_id": f"uuid:{u}-r000", "text_origin": "ocr"}
    web = {"source_id": f"uuid:{u}", "text_origin": "born_digital"}
    sem = {"provenance": {"kramerius_uuid": f"uuid:{u.upper()}", "parent_uuid": None}}
    assert build_mod.kramerius_uuids(hist) == {u} == build_mod.kramerius_uuids(sem)
    assert build_mod.kramerius_uuids(web) == set()
