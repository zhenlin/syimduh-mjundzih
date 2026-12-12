"""Pinyin parsing, open-vocabulary features and canonical rendering."""

from __future__ import annotations

import unicodedata

from .syllable import (
    MandarinCoda, MandarinInitial, MandarinMedial, MandarinNucleus,
    MandarinSyllable, MandarinTone,
)

# Decomposition separates tone marks from the circumflex and diaeresis in
# ê and ü. It also covers nasal tones with no precomposed Unicode character.
_TONE_MARKS = ("", "\u0304", "\u0301", "\u030c", "\u0300")
_APICALS = {"zh", "ch", "sh", "r", "z", "c", "s"}
_INITIALS = {item.value: item for item in sorted(MandarinInitial, key=lambda x: -len(x.value))}
_MEDIALS = {item.value: item for item in sorted(MandarinMedial, key=lambda x: -len(x.value))}
_NUCLEI = {item.value: item for item in sorted(MandarinNucleus, key=lambda x: -len(x.value))}
_CODAS = {item.value: item for item in sorted(MandarinCoda, key=lambda x: -len(x.value))}


def _remove_tone(value: str) -> tuple[str, MandarinTone]:
    plain = []
    tone = MandarinTone._0
    for char in unicodedata.normalize("NFD", value):
        if char in _TONE_MARKS:
            if tone is not MandarinTone._0:
                raise ValueError(f"multiple tone marks in {value!r}")
            tone = MandarinTone(_TONE_MARKS.index(char))
        else:
            plain.append(char)
    return unicodedata.normalize("NFC", "".join(plain)), tone


def _consume(value: str, table: dict[str, object]):
    for token, item in table.items():
        if value.startswith(token):
            return item, value[len(token):]
    raise ValueError(f"invalid Pinyin segment: {value!r}")


def parse_pinyin_syllable(pinyin_syllable: str, skip_normalization: bool = False) -> MandarinSyllable:
    """Parse a Unihan Pinyin spelling into underlying initial/final/tone.

    Unmarked entries retain tone ``0``. Syllabic nasals are represented with
    an empty nucleus and an explicit nasal coda.
    """
    if not isinstance(pinyin_syllable, str) or not pinyin_syllable:
        raise ValueError("Pinyin syllable must be a non-empty string")
    value = pinyin_syllable if skip_normalization else unicodedata.normalize("NFKC", pinyin_syllable).lower()
    value, tone = _remove_tone(value)
    if value in {"m", "hm", "n", "ng", "hng"}:
        initial = MandarinInitial.H if value.startswith("h") else MandarinInitial._
        coda = MandarinCoda.NG if value.endswith("ng") else MandarinCoda.N if value == "n" else MandarinCoda.M
        return MandarinSyllable(initial, MandarinMedial._, MandarinNucleus._, coda, tone)
    if not value or value in _INITIALS or value in {"y", "w"}:
        raise ValueError(f"missing Pinyin final in {pinyin_syllable!r}")
    # Standard orthographic spellings map to underlying glide/onset forms.
    for prefix, replacement in (("zhi", "zh"), ("chi", "ch"), ("shi", "sh"), ("ri", "r"),
                                ("zi", "z"), ("ci", "c"), ("si", "s"),
                                ("ju", "jü"), ("qu", "qü"), ("xu", "xü"),
                                ("yi", "i"), ("wu", "u"), ("yu", "ü"),
                                ("y", "i"), ("w", "u")):
        if value.startswith(prefix):
            value = replacement + value[len(prefix):]
            break
    for suffix, replacement in (("iong", "üong"), ("uong", "uong"), ("ing", "ieng"), ("ong", "ueng"),
                                ("ao", "au"), ("ie", "iê"), ("üe", "üê"),
                                ("in", "ien"), ("iu", "iou"), ("ui", "uei"),
                                ("un", "uen"), ("ün", "üen")):
        if value.endswith(suffix) and not (suffix == "ong" and value.endswith("üong")):
            value = value[:-len(suffix)] + replacement
            break
    initial, value = _consume(value, _INITIALS)
    medial, value = _consume(value, _MEDIALS)
    nucleus, value = _consume(value, _NUCLEI)
    coda, value = _consume(value, _CODAS)
    if value:
        raise ValueError(f"invalid Pinyin syllable: {pinyin_syllable!r}")
    return MandarinSyllable(initial, medial, nucleus, coda, tone)


def parse_gap_pinyin(pinyin_syllable: str) -> MandarinSyllable:
    """Parse a well-formed compositional spelling, whether attested or not."""
    if pinyin_syllable and pinyin_syllable[-1] in "01234":
        syllable = parse_pinyin_syllable(pinyin_syllable[:-1])
        if syllable.tone != MandarinTone._0:
            raise ValueError("use a tone mark or a tone number, not both")
        return MandarinSyllable(
            syllable.initial, syllable.medial, syllable.nucleus, syllable.coda,
            MandarinTone(int(pinyin_syllable[-1])),
        )
    return parse_pinyin_syllable(pinyin_syllable)


# Spelling changes differ between bare finals and those following an onset.
_CONTRACTED = {
    "au": "ao", "iau": "iao", "ien": "in", "ieng": "ing", "iou": "iu",
    "iê": "ie", "uei": "ui", "uen": "un", "ueng": "ong", "üê": "üe",
    "üen": "ün", "üong": "iong",
}
_ZERO_ONSET = {
    "i": "yi", "ien": "yin", "ieng": "ying", "iou": "you", "iê": "ye",
    "iau": "yao", "u": "wu", "üê": "yue", "üen": "yun", "üong": "yong",
}


def render_pinyin(syllable: MandarinSyllable, *, tone_mark: bool = True) -> str:
    """Derive the spelling from the underlying initial, rime and tone."""
    initial = syllable.initial.value
    final = "".join(syllable.rime)
    if not initial and final in _ZERO_ONSET:
        body = _ZERO_ONSET[final]
    elif not initial and syllable.medial.value:
        body = {"i": "y", "u": "w", "ü": "yu"}[syllable.medial.value] + final[1:]
    elif not final and initial in _APICALS:
        body = initial + "i"
    else:
        final = _CONTRACTED.get(final, final)
        if initial in {"j", "q", "x"}:
            final = final.replace("ü", "u")
        body = initial + final
    if not tone_mark or not syllable.tone.value:
        return body
    # Mark a or e in preference to other vowels. In iu and ui the second
    # vowel takes the mark, whereas ou takes it on o.
    target = next((v for v in "aeêo" if v in body), None)
    if target is None:
        target = next((v for v in reversed(body) if v in "iuü"), None)
    if target is None and body in {"n", "ng", "m", "hm", "hng"}:
        target = body.removeprefix("h")[0]
    if not target:
        raise ValueError(f"no tone-bearing segment in {body!r}")
    marked = target + _TONE_MARKS[syllable.tone.value]
    return unicodedata.normalize("NFC", body.replace(target, marked, 1))
