"""The opt-in sampling rules of the v7 configs (#190): passages without OCR debris."""
from czech_gen.sample import SampleCtx, nonword_share

CLEAN = ("Dr. A. Němec napsal 21. IV. 1949 v Praze, že úroda řepy byla o 15 % vyšší; "
         "cena činila 11 Kč za metrický cent a obec k tomu vydala výnos č. 8520/49.")
DEBRIS = "Výnos z dílce . / — / ☞ / g / 2— / k / ☞ / .e / ř / » / 55 / po / t / í / s / V / es"


def test_nonword_share():
    assert nonword_share(CLEAN) < 0.05
    assert nonword_share(DEBRIS) > 0.5
    assert nonword_share("") == 1.0
    assert nonword_share("a v k s z o u i") == 0.0          # Czech one-letter words


def test_text_ok_honours_max_nonword_share():
    ctx = SampleCtx(pool=None, cat=None)
    spec = {"language": "cs"}
    assert ctx.text_ok(CLEAN, {**spec, "max_nonword_share": 0.1})
    mixed = CLEAN + " " + DEBRIS
    assert ctx.text_ok(mixed, {**spec, "min_letter_ratio": 0.0})       # off unless configured
    assert not ctx.text_ok(mixed, {**spec, "min_letter_ratio": 0.0, "max_nonword_share": 0.1})
