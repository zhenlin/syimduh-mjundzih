"""Underlying Mandarin syllable feature values."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MandarinInitial(Enum):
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
    J = "j"
    Q = "q"
    X = "x"
    ZH = "zh"
    CH = "ch"
    SH = "sh"
    R = "r"
    Z = "z"
    C = "c"
    S = "s"
    _ = ""


class MandarinMedial(Enum):
    I = "i"
    U = "u"
    V = "ü"
    _ = ""


class MandarinNucleus(Enum):
    A = "a"
    E = "e"
    EH = "ê"
    O = "o"
    _ = ""


class MandarinCoda(Enum):
    I = "i"
    U = "u"
    N = "n"
    NG = "ng"
    R = "r"
    M = "m"
    _ = ""


class MandarinTone(Enum):
    _0 = 0
    _1 = 1
    _2 = 2
    _3 = 3
    _4 = 4


PLACE_MAP = {
    MandarinInitial.B: "labial", MandarinInitial.P: "labial",
    MandarinInitial.M: "labial", MandarinInitial.F: "labial",
    MandarinInitial.D: "alveolar", MandarinInitial.T: "alveolar",
    MandarinInitial.N: "alveolar", MandarinInitial.L: "alveolar",
    MandarinInitial.Z: "alveolar", MandarinInitial.C: "alveolar",
    MandarinInitial.S: "alveolar", MandarinInitial.ZH: "retroflex",
    MandarinInitial.CH: "retroflex", MandarinInitial.SH: "retroflex",
    MandarinInitial.R: "retroflex", MandarinInitial.J: "alveolo_palatal",
    MandarinInitial.Q: "alveolo_palatal", MandarinInitial.X: "alveolo_palatal",
    MandarinInitial.G: "velar", MandarinInitial.K: "velar",
    MandarinInitial.H: "velar", MandarinInitial._: "zero",
}
MANNER_MAP = {
    MandarinInitial.B: "unaspirated_stop", MandarinInitial.D: "unaspirated_stop",
    MandarinInitial.G: "unaspirated_stop", MandarinInitial.P: "aspirated_stop",
    MandarinInitial.T: "aspirated_stop", MandarinInitial.K: "aspirated_stop",
    MandarinInitial.Z: "unaspirated_affricate", MandarinInitial.J: "unaspirated_affricate",
    MandarinInitial.C: "aspirated_affricate", MandarinInitial.Q: "aspirated_affricate",
    MandarinInitial.M: "nasal", MandarinInitial.N: "nasal",
    MandarinInitial.F: "fricative", MandarinInitial.H: "fricative",
    MandarinInitial.S: "fricative", MandarinInitial.SH: "fricative",
    MandarinInitial.X: "fricative", MandarinInitial.ZH: "unaspirated_affricate",
    MandarinInitial.CH: "aspirated_affricate", MandarinInitial.L: "approximant",
    MandarinInitial.R: "approximant", MandarinInitial._: "zero",
}


@dataclass(frozen=True)
class MandarinSyllable:
    """A Pinyin syllable separated into underlying phonological features."""

    initial: MandarinInitial
    medial: MandarinMedial
    nucleus: MandarinNucleus
    coda: MandarinCoda
    tone: MandarinTone

    @property
    def place(self) -> str:
        return PLACE_MAP[self.initial]

    @property
    def manner(self) -> str:
        return MANNER_MAP[self.initial]

    @property
    def rime(self) -> tuple[str, str, str]:
        return self.medial.value, self.nucleus.value, self.coda.value

    def __repr__(self) -> str:
        return (f"MandarinSyllable({self.initial!r}, {self.medial!r}, "
                f"{self.nucleus!r}, {self.coda!r}, {self.tone!r})")

    def __str__(self) -> str:
        return f"({self.initial.value}, {self.medial.value}, {self.nucleus.value}, {self.coda.value}, {self.tone.value})"
