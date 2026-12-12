"""Strict Jyutping parser for the locally observed Unihan vocabulary."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum


class CantoneseInitial(Enum):
    GW = "gw"
    KW = "kw"
    NG = "ng"
    B = "b"
    P = "p"
    M = "m"
    F = "f"
    D = "d"
    T = "t"
    N = "n"
    L = "l"
    G = "g"
    K = "k"
    H = "h"
    W = "w"
    Z = "z"
    C = "c"
    S = "s"
    J = "j"
    _ = ""


class CantoneseNucleus(Enum):
    AA = "aa"
    EO = "eo"
    OE = "oe"
    YU = "yu"
    A = "a"
    E = "e"
    O = "o"
    I = "i"
    U = "u"
    _ = ""


class CantoneseCoda(Enum):
    NG = "ng"
    I = "i"
    U = "u"
    M = "m"
    N = "n"
    P = "p"
    T = "t"
    K = "k"
    _ = ""


class CantoneseTone(Enum):
    T1 = 1
    T2 = 2
    T3 = 3
    T4 = 4
    T5 = 5
    T6 = 6


@dataclass(frozen=True)
class CantoneseSyllable:
    initial: CantoneseInitial
    nucleus: CantoneseNucleus
    coda: CantoneseCoda
    tone: CantoneseTone

    @property
    def checked(self) -> bool:
        return self.coda in {CantoneseCoda.P, CantoneseCoda.T, CantoneseCoda.K}

    @property
    def rime(self) -> tuple[str, str]:
        return self.nucleus.value, self.coda.value

    def __str__(self) -> str:
        return f"{self.initial.value}{self.nucleus.value}{self.coda.value}{self.tone.value}"


# The 59 attested standard vocalic rimes; syllabic m/ng are handled separately.
STANDARD_RIMES = frozenset(
    (nucleus, coda)
    for nucleus, codas in {
        "a": ("i", "k", "m", "n", "ng", "p", "t", "u"),
        "aa": ("", "i", "k", "m", "n", "ng", "p", "t", "u"),
        "e": ("", "i", "k", "m", "n", "ng", "p", "t", "u"),
        "eo": ("i", "n", "t"),
        "i": ("", "k", "m", "n", "ng", "p", "t", "u"),
        "o": ("", "i", "k", "m", "n", "ng", "p", "t", "u"),
        "oe": ("", "k", "ng", "t"),
        "u": ("", "i", "k", "n", "ng", "t"),
        "yu": ("", "n", "t"),
    }.items()
    for coda in codas
)
SYLLABIC_RIMES = frozenset({("", "m"), ("", "ng")})
CORRECTIONS = {"yung2": "jung2"}
_INITIALS = tuple(sorted((item.value for item in CantoneseInitial if item.value), key=lambda value: (-len(value), value)))
_NUCLEI = tuple(sorted((item.value for item in CantoneseNucleus if item.value), key=lambda value: (-len(value), value)))


def normalise_jyutping(value: str, *, log_corrections: bool = True) -> str:
    corrected = CORRECTIONS.get(value, value)
    if corrected != value and log_corrections:
        logging.getLogger(__name__).warning(
            "normalised non-standard Jyutping %s → %s", value, corrected,
        )
    return corrected


def parse_jyutping_syllable(value: str, *, correct: bool = True) -> CantoneseSyllable:
    """Parse a single Jyutping syllable and reject non-standard rimes."""
    if not isinstance(value, str) or not re.fullmatch(r"[a-z]+[1-6]", value):
        raise ValueError(f"invalid Jyutping syllable: {value!r}")
    original = value
    if correct:
        value = normalise_jyutping(value)
    body, tone_digit = value[:-1], int(value[-1])
    if body in {"m", "ng"}:
        initial, nucleus, coda = CantoneseInitial._, CantoneseNucleus._, CantoneseCoda(body)
    else:
        initial_text = next((token for token in _INITIALS if body.startswith(token)), "")
        rest = body[len(initial_text):]
        nucleus_text = next((token for token in _NUCLEI if rest.startswith(token)), "")
        coda_text = rest[len(nucleus_text):]
        if not nucleus_text:
            # h+m/ng are the only consonant-only forms with an onset.
            if initial_text != "h" or coda_text not in {"m", "ng"}:
                raise ValueError(f"missing Jyutping nucleus in {original!r}")
            rime = ("", coda_text)
        else:
            rime = (nucleus_text, coda_text)
        if rime not in STANDARD_RIMES and rime not in SYLLABIC_RIMES:
            raise ValueError(f"non-standard Jyutping rime {rime!r} in {original!r}")
        initial, nucleus, coda = (
            CantoneseInitial(initial_text), CantoneseNucleus(nucleus_text), CantoneseCoda(coda_text)
        )
    return CantoneseSyllable(initial, nucleus, coda, CantoneseTone(tone_digit))
