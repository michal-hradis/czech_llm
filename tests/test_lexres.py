"""Lexical resources (#127): manifests, checksum verification, the DeriNet index (synthetic data:
MorfFlex and DeriNet are CC BY-NC-SA) and, if installed, the real MorfFlex dictionary."""

from __future__ import annotations

import json

import pytest

from czech_gen import lexres

DERINET = [
    ("1.0", "dům", "NOUN", "Gender=Masc&Animacy=Inan", "", "", 900000),
    ("1.1", "domek", "NOUN", "Gender=Masc&Animacy=Inan", "1.0", "Type=Derivation", 200000),
    ("1.2", "domeček", "NOUN", "Gender=Masc&Animacy=Inan", "1.1", "Type=Derivation", 50000),
    ("1.3", "domův", "ADJ", "Poss=Yes", "1.0", "SemanticLabel=Possessive&Type=Derivation", 500),
    ("2.0", "učitel", "NOUN", "Gender=Masc&Animacy=Anim", "", "", 500000),
    ("2.1", "učitelka", "NOUN", "Gender=Fem", "2.0", "SemanticLabel=Female&Type=Derivation", 200000),
    ("2.2", "Učitel", "NOUN", "Gender=Masc&Animacy=Anim", "2.0", "Type=Variant", 10),
]


def _derinet_tsv() -> str:
    rows, last = [], None
    for i, lem, pos, feats, parent, rel, n in DERINET:
        tree = i.split(".")[0]
        if last is not None and tree != last:
            rows.append("")
        last = tree
        misc = json.dumps({"corpus_stats": {"absolute_count": n}, "techlemma": lem})
        rows.append("\t".join([i, f"{lem}#X", lem, pos, feats, "[]", parent, rel, "", misc]))
    return "\n".join(rows) + "\n"


def test_derinet_index(tmp_path):
    tsv = tmp_path / "d.tsv"
    tsv.write_text(_derinet_tsv(), encoding="utf-8")
    idx = lexres.build_derinet_index(tsv)
    by = {lem: ids[0] for lem, ids in idx["by_lemma"].items()}
    dom, uk = idx["nodes"][by["domek"]], idx["nodes"][by["učitelka"]]
    assert dom[:6] == ("domek", "NOUN", "Masc", "Inan", 200000, by["dům"]) and dom[6] == "Derivation"
    assert uk[7] == "Female" and idx["children"][by["dům"]] == [by["domek"], by["domův"]]
    assert idx["nodes"][by["Učitel"]][5] == -1          # a variant link is not a derivation


# ----------------------------------------------------------------------------- resources

@pytest.fixture
def res(tmp_path, monkeypatch):
    """An installed synthetic DeriNet under a temporary data root (no download)."""
    monkeypatch.setattr(lexres, "RES_DIR", tmp_path / "resources")
    monkeypatch.setattr(lexres, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(lexres, "_last_modified", lambda url: None)
    monkeypatch.setattr(lexres, "_download", lambda url, dest: pytest.fail(f"unexpected download of {url}"))
    monkeypatch.setattr(lexres, "_CHECKED", {})
    lexres.derinet_index.cache_clear()
    d = tmp_path / "resources" / "derinet"
    d.mkdir(parents=True)
    (d / lexres.RESOURCES["derinet"]["file"]).write_text(_derinet_tsv(), encoding="utf-8")
    yield d
    lexres.derinet_index.cache_clear()


def test_first_install_writes_the_manifest(res):
    man = lexres.fetch(["derinet"], log=lambda m: None)["derinet"]      # the file exists: no download
    assert man["licence"].startswith("CC BY-NC-SA") and man["files"]["derinet-2-3.tsv"]["sha256"]
    assert lexres.verify(["derinet"]) == {"derinet": []}
    assert lexres.verify(["wiktionary"])["wiktionary"] == ["no manifest (run `czech-gen resources fetch`)"]


def test_a_mutated_resource_is_never_rebaselined(res):
    lexres.fetch(["derinet"], log=lambda m: None)
    before = (res / "manifest.json").read_text()
    assert lexres.fetch(["derinet"], log=lambda m: None)["derinet"]["files"]      # repeated fetch: checked, kept
    (res / "derinet-2-3.tsv").write_text(_derinet_tsv().replace("domek", "domik"), encoding="utf-8")
    assert "sha256 mismatch" in lexres.verify(["derinet"])["derinet"][0]
    with pytest.raises(lexres.ResourceError, match="--rebaseline derinet"):
        lexres.fetch(["derinet"], log=lambda m: None)
    assert (res / "manifest.json").read_text() == before                         # not rewritten
    with pytest.raises(lexres.ResourceError, match="sha256 mismatch"):
        lexres.derinet_index()                                                    # nor used
    # an intentional replacement is explicit, and keeps the old manifest
    man = lexres.fetch(["derinet"], log=lambda m: None, rebaseline=True)["derinet"]
    assert man["files"]["derinet-2-3.tsv"]["sha256"] != json.loads(before)["files"]["derinet-2-3.tsv"]["sha256"]
    assert len(list(res.glob("manifest.*.json"))) == 1 and lexres.verify(["derinet"]) == {"derinet": []}


def test_resource_checked_once_per_process(res, monkeypatch):
    lexres.fetch(["derinet"], log=lambda m: None)
    path = res / "derinet-2-3.tsv"
    sha = lexres.checked("derinet", path)
    calls = []
    monkeypatch.setattr(lexres, "sha256", lambda p: calls.append(p) or sha)
    assert lexres.checked("derinet", path) == sha and calls == []
    assert lexres.provenance("derinet").endswith(sha[:12])
    with pytest.raises(lexres.ResourceError, match="no manifest"):
        lexres.checked("morfflex", lexres.res_dir("morfflex") / lexres.MORFFLEX_DICT)


def test_morfflex_dictionary_checked_before_loading(res):
    d = lexres.res_dir("morfflex")
    (d / lexres.MORFFLEX_DICT).parent.mkdir(parents=True)
    (d / lexres.MORFFLEX_DICT).write_bytes(b"not a dictionary")
    man = {"files": {lexres.MORFFLEX_DICT: {"bytes": 3, "sha256": "0" * 64}}, "title": "x"}
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    pytest.importorskip("ufal.morphodita")
    with pytest.raises(lexres.ResourceError, match="sha256 mismatch"):
        lexres.MorfFlex()


def test_stale_or_corrupt_cache_is_rebuilt(res):
    import gzip
    import pickle

    lexres.fetch(["derinet"], log=lambda m: None)
    idx = lexres.derinet_index()
    cache = next(lexres.CACHE_DIR.glob("derinet-index-*.pkl.gz"))
    # a cache whose recorded source is another file (same name): not used
    fake = {"nodes": [("x", "NOUN", "", "", 1, -1, "", "")], "children": [[]], "by_lemma": {"x": [0]}}
    with gzip.open(cache, "wb") as f:
        pickle.dump({"source_sha256": "f" * 64, "format": lexres.INDEX_FORMAT, "index": fake}, f)
    lexres.derinet_index.cache_clear()
    assert lexres.derinet_index() == idx
    cache.write_bytes(b"truncated")                       # a corrupt cache: rebuilt
    lexres.derinet_index.cache_clear()
    assert lexres.derinet_index() == idx
    with gzip.open(cache, "rb") as f:
        assert pickle.load(f)["source_sha256"] == lexres.checked("derinet", res / "derinet-2-3.tsv")


@pytest.mark.skipif(not lexres.morfflex_available(), reason="MorfFlex is not installed")
def test_real_morfflex():
    m = lexres.morfflex()
    assert ("písněmi", "NNFP7-----A----") in m.generate("píseň", "NNFP7-----A----?")
    assert any(m.raw(lem) == "pes" for lem, _ in m.analyze("psa"))
