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

def test_manifest_and_verify(tmp_path, monkeypatch):
    monkeypatch.setattr(lexres, "RES_DIR", tmp_path)
    d = tmp_path / "derinet"
    d.mkdir()
    (d / lexres.RESOURCES["derinet"]["file"]).write_text(_derinet_tsv(), encoding="utf-8")
    monkeypatch.setattr(lexres, "_last_modified", lambda url: None)
    man = lexres.fetch(["derinet"], log=lambda m: None)["derinet"]      # the file exists: no download
    assert man["licence"].startswith("CC BY-NC-SA") and man["files"]["derinet-2-3.tsv"]["sha256"]
    assert lexres.verify(["derinet"]) == {"derinet": []}
    (d / "derinet-2-3.tsv").write_text("changed", encoding="utf-8")
    assert "sha256 mismatch" in lexres.verify(["derinet"])["derinet"][0]
    assert lexres.verify(["wiktionary"])["wiktionary"] == ["no manifest (run `czech-gen resources fetch`)"]


@pytest.mark.skipif(not lexres.morfflex_available(), reason="MorfFlex is not installed")
def test_real_morfflex():
    m = lexres.morfflex()
    assert ("písněmi", "NNFP7-----A----") in m.generate("píseň", "NNFP7-----A----?")
    assert any(m.raw(lem) == "pes" for lem, _ in m.analyze("psa"))
