"""ext.metadata from catalogue values located in the text (#34, czech_gen/det/metadata.py)."""

from __future__ import annotations

import pytest

import gen_corpus
from czech_gen.det import metadata
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks, task  # noqa: F401

TID = "ext.metadata"
BODY = " ".join(["Obsah tohoto čísla přináší zprávy z domova i ze světa a mnoho dalšího čtení."] * 8)


def _semant(i):
    text = (f"NÁRODNÍ LISTY.\nRočník XXV. V Praze, v neděli 11. ledna {1880 + i}. Číslo 11.\n"
            f"Vydavatel a nakladatel Julius Grégr.\nPraha {1880 + i}\n\n{BODY}")
    return gen_corpus._doc(200 + i, "train", source="semant", genre="periodical", text_origin="ocr",
                           title="Národní listy", year=1880 + i, group_id=f"semant:item-{i}", text=text,
                           meta={"record_type": "periodicalitem", "place": "Praha", "publisher": "Julius Grégr; J. Otto"})


def _ws(i):
    text = f"Babička\n\nObrazy venkovského života\n\nBožena Němcová\n\n{BODY}"
    return gen_corpus._doc(100 + i, "train", source="wikisource", genre="fiction", title="Babička (Němcová)",
                           year=1855, group_id=f"wikisource:work-{i}", text=text,
                           meta={"author": "Božena Němcová", "translator": None})


@pytest.fixture
def meta_pool():
    docs = [_semant(i) for i in range(8)] + [_ws(i) for i in range(6)]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_locate_and_references():
    text = "Vydavatel a nakladatel JULIUS\nGRÉGR, Praha.\nNáklad-\nem spolku"
    a, b = metadata.locate(text, "Julius Grégr")
    assert text[a:b] == "JULIUS\nGRÉGR"
    assert metadata.locate(text, "Grég") is None                                   # whole words only
    assert metadata._author({"author": ["Čermák, Jaromír"]})[0] == "Jaromír Čermák"
    assert metadata._author({"author": ["A, B", "C, D"]}) == []                    # several authors: skipped
    refs = metadata.references(_ws(0))
    assert refs["nazev"] == ["Babička"] and refs["autor"] == ["Božena Němcová"] and refs["datum"] == ["1855"]
    found = metadata.located(_semant(1)["text"], _semant(1))
    assert found["nazev"][0] == "NÁRODNÍ LISTY" and found["vydavatel"][0] == "Julius Grégr"
    assert found["misto"][0] == "Praha" and found["datum"][0] == "1881"
    running = _semant(1)
    running["text"] = "V Praze se roku 1881 sešli zástupci mnoha spolků, aby jednali o budoucnosti listu a jeho redakce."
    assert metadata.located(running["text"], running) == {}                        # a year in running text
    lower = dict(_ws(0), text="Šla k babička a pak domů.")
    assert "nazev" not in metadata.located(lower["text"], lower)                   # a lower-case word, not a title


def test_metadata_records(meta_pool, tmp_path):
    run, _, _, recs = run_tasks(meta_pool, tmp_path, task(TID, 8, length_words=[20, 300], min_fields=2))
    acc = accepted(recs, TID)
    assert len(acc) >= 4
    pres = Presenter(CAT)
    for r in acc:
        f = r["parameters"]["fields"]
        rec = r["target"]["records"][0]
        assert list(rec) == f and len(f) >= 2 and set(f) & {"nazev", "autor", "vydavatel"}
        assert all(rec[k] in r["input"]["text"] for k in f if k in ("nazev", "autor", "vydavatel"))
        assert r["parameters"]["noise"] == ("ocr" if r["sources"][0]["doc_id"].startswith("semant") else "transcription")
        assert check_record(r, meta_pool, CAT, run.generators[TID], run.expected_provenance()) == []
        assert pres.supported(r) and pres.example(r, seed=0, epoch=0) is not None


def test_metadata_prefix_never_exceeds_the_length_cap(meta_pool, tmp_path):
    """Values near the cap: the prefix stops at length_words[1], not at n_last + 5 (#92 review)."""
    _, _, _, recs = run_tasks(meta_pool, tmp_path, task(TID, 8, length_words=[20, 22], min_fields=2))
    acc = accepted(recs, TID)
    assert acc
    assert all(len(r["input"]["text"].split()) <= 22 for r in acc)
