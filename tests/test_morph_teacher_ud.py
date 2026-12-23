"""The opt-in teacher prompt with the UD Czech conventions (#52, morph_teacher_ud)."""

from __future__ import annotations

from czech_gen.morph_teacher import UPOS_GUIDE, MorphTeacher, MorphTeacherUd


def test_ud_convention_prompt_is_opt_in():
    inst = {"task_id": "morph.lemmatize", "parameters": {"mode": "all_words", "lemma_convention": "ud"},
            "input": {"text": "Lidé to nejlepší vědí také."},
            "sources": [{"role": "main", "start": 0, "end": 27}]}
    old = MorphTeacher().request(inst)["messages"][-1]["content"]
    new = MorphTeacherUd().request(inst)["messages"][-1]["content"]
    assert UPOS_GUIDE in old and "DET, not PRON" not in old and '"nejlepší" -> "dobrý"' in old
    assert "DET, not PRON" in new and '"lepší", "nejlepší" -> "lepší"' in new and '"nejlepší" -> "dobrý"' not in new
    fi = {**inst, "task_id": "morph.feature_identify", "parameters": {"features": ["all"], "n_words": 1},
          "input": {"text": "Lidé to vědí.", "word": "vědí", "features": "x"},
          "sources": [{"role": "main", "start": 0, "end": 13}, {"role": "main", "start": 8, "end": 12}]}
    text = MorphTeacherUd().request(fi)["messages"][-1]["content"]
    assert "every verb form" in text and 'both keys, "tokens" and "features"' in text
    fi["parameters"]["features"] = ["Case"]
    assert "every verb form" not in MorphTeacherUd().request(fi)["messages"][-1]["content"]
    assert MorphTeacherUd().generation()["generator"] == "morph_teacher_ud"
    assert MorphTeacherUd.prompt_version != MorphTeacher.prompt_version
