"""Strict parsing and canonicalisation for Unicode IDS expressions."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

logger = logging.getLogger(__name__)

BINARY_OPERATORS = frozenset("⿰ ⿱ ⿸ ⿹ ⿺ ⿷ ⿵ ⿶ ⿴ ⿻ ⿼ ⿽".split())
TERNARY_OPERATORS = frozenset("⿲ ⿳".split())
OPERATOR_ARITY = {**dict.fromkeys(BINARY_OPERATORS, 2), **dict.fromkeys(TERNARY_OPERATORS, 3)}
REGION_TAG_RE = re.compile(r"\[[A-Za-z]+\]")
ENTITY_RE = re.compile(r"&[^;\s]+;")
ENTITY_OPERATOR_RE = re.compile(r"&U-i[0-9]+\+(2FF[0-9A-F]);")

# Positional glyph forms remain distinct IDS terminals but link to their base.
POSITIONAL_ALLOGRAPHS = {
    "氵": "水", "扌": "手", "忄": "心", "亻": "人", "艹": "艸",
    "灬": "火", "礻": "示", "衤": "衣", "饣": "食", "钅": "金",
    "纟": "糸", "讠": "言", "刂": "刀", "犭": "犬", "爫": "爪",
    "⺾": "艸", "⺡": "水", "⺖": "心", "⺘": "手", "⺨": "犬",
}


class IDSParseError(ValueError):
    """An IDS string is malformed, incomplete or uses an unsupported operator."""


@dataclass(frozen=True)
class IDSNode:
    """An operator node or one atomic IDS component."""

    token: str
    children: tuple[IDSNode, ...] = ()
    base_component: str | None = None

    @property
    def is_operator(self) -> bool:
        return bool(self.children)


def _strip_region_tags(expression: str) -> str:
    return REGION_TAG_RE.sub("", expression)


def _tokens(expression: str) -> list[str]:
    expression = _strip_region_tags(expression).strip()
    out: list[str] = []
    index = 0
    while index < len(expression):
        char = expression[index]
        if char.isspace():
            index += 1
            continue
        entity = ENTITY_RE.match(expression, index)
        if entity:
            out.append(entity.group())
            index = entity.end()
            continue
        if 0xD800 <= ord(char) <= 0xDBFF and index + 1 < len(expression):
            # Python normally exposes decoded Unicode scalar values, but tolerate
            # an explicit surrogate pair in hand-written inputs as one atom.
            following = expression[index + 1]
            if 0xDC00 <= ord(following) <= 0xDFFF:
                point = 0x10000 + ((ord(char) - 0xD800) << 10) + ord(following) - 0xDC00
                char = chr(point)
                index += 1
        index += 1
        while index < len(expression) and (
            0xFE00 <= ord(expression[index]) <= 0xFE0F
            or 0xE0100 <= ord(expression[index]) <= 0xE01EF
        ):
            char += expression[index]
            index += 1
        out.append(char)
    return out


def parse_ids(expression: str) -> IDSNode:
    """Parse one complete IDS prefix expression, enforcing operator arity."""
    tokens = _tokens(expression)
    tokens = [
        chr(int(match.group(1), 16)) if (match := ENTITY_OPERATOR_RE.fullmatch(token)) else token
        for token in tokens
    ]
    if not tokens:
        raise IDSParseError("IDS expression is empty")
    cursor = 0

    def parse_node() -> IDSNode:
        nonlocal cursor
        if cursor >= len(tokens):
            raise IDSParseError("operator has too few operands")
        token = tokens[cursor]
        cursor += 1
        arity = OPERATOR_ARITY.get(token)
        if arity is not None:
            return IDSNode(token, tuple(parse_node() for _ in range(arity)))
        if len(token) == 1 and 0x2FF0 <= ord(token) <= 0x2FFF:
            raise IDSParseError(f"unsupported IDS operator U+{ord(token):04X}")
        return IDSNode(token)

    root = parse_node()
    if cursor != len(tokens):
        raise IDSParseError(f"unexpected trailing IDS tokens: {''.join(tokens[cursor:])!r}")
    return root


def serialise_ids(node: IDSNode) -> str:
    """Serialise an IDS tree in prefix order."""
    if node.token in OPERATOR_ARITY:
        if len(node.children) != OPERATOR_ARITY[node.token]:
            raise IDSParseError(f"{node.token} requires {OPERATOR_ARITY[node.token]} operands")
        return node.token + "".join(serialise_ids(child) for child in node.children)
    if node.children:
        raise IDSParseError("component nodes cannot have children")
    return node.token


def _component_codepoint(token: str) -> int | None:
    if len(token) == 1:
        return ord(token)
    # A base character with variation selectors still denotes the base component.
    base = token[0] if token else ""
    if base and all(0xFE00 <= ord(c) <= 0xFE0F or 0xE0100 <= ord(c) <= 0xE01EF for c in token[1:]):
        return ord(base)
    return None


def _canonical_component(token: str, representatives: Mapping[int, int]) -> tuple[str, str | None]:
    codepoint = _component_codepoint(token)
    if codepoint is None:
        return token, None
    base = POSITIONAL_ALLOGRAPHS.get(token)
    if base is not None:
        base_cp = ord(base)
        return token, chr(representatives.get(base_cp, base_cp))
    representative = representatives.get(codepoint, codepoint)
    return chr(representative) + token[1:], None


def canonical_codepoints(char: str, representatives: Mapping[int, int]) -> set[int]:
    """Return the canonical codepoints for one component character.

    The result matches ``_canonical_component``: the character's own (possibly
    representative) codepoint, plus the representative of its base for a
    positional allograph such as 氵, which also stands for 水.
    """
    token, base = _canonical_component(char, representatives)
    codepoints = {ord(token)}
    if base is not None:
        codepoints.add(ord(base))
    return codepoints


def canonicalise(node: IDSNode, representatives: Mapping[int, int]) -> IDSNode:
    """Map variant components to representatives and link positional allographs."""
    if node.token in OPERATOR_ARITY:
        return IDSNode(node.token, tuple(canonicalise(child, representatives) for child in node.children))
    token, base = _canonical_component(node.token, representatives)
    return IDSNode(token, (), base)


def decomposition_levels(node: IDSNode, max_depth: int = 3) -> tuple[tuple[IDSNode, ...], ...]:
    """Return direct component subtrees at each decomposition depth, 1–N."""
    if max_depth < 1:
        return ()
    levels: list[tuple[IDSNode, ...]] = []
    current = (node,)
    for _ in range(max_depth):
        children = tuple(child for parent in current for child in parent.children)
        if not children:
            break
        levels.append(children)
        current = children
    return tuple(levels)


def _leaf_components(node: IDSNode) -> Iterable[str]:
    if node.token not in OPERATOR_ARITY:
        yield node.token
    else:
        for child in node.children:
            yield from _leaf_components(child)


def component_sets(
    ids: Mapping[int, Iterable[IDSNode]], representatives: Mapping[int, int]
) -> dict[int, set[int]]:
    """Expand the actual glyphs, then canonicalise for overlap and novelty.

    A variant is equivalent for comparison but may contain entirely different
    strokes. Following every spelling of an intermediate component invents
    paths between unrelated shapes. Alternatives of the same glyph are kept.
    """
    graph = {
        cp: {
            child for tree in alternatives for token in _leaf_components(tree)
            if (child := _component_codepoint(token)) is not None and child != cp
        }
        for cp, alternatives in ids.items()
    }
    result = {}
    for cp, children in graph.items():
        components = set()
        visited = {cp}
        stack = list(children)
        while stack:
            child = stack.pop()
            if child in visited:
                continue
            visited.add(child)
            stack.extend(graph.get(child, ()))
            token, base = _canonical_component(chr(child), representatives)
            components.add(ord(token))
            if base is not None:
                components.add(ord(base))
        result[cp] = components
    return result


def direct_component_sets(
    ids: Mapping[int, Iterable[IDSNode]], representatives: Mapping[int, int]
) -> dict[int, set[int]]:
    """Return the components each codepoint's own IDS alternatives write down.

    Unlike ``component_sets``, the components' own decompositions are not
    followed. Leaves under nested operators count, and an entity token or a
    self-reference is skipped. Each token is canonicalised as in
    ``component_sets``, so a positional allograph also contributes its base.
    """
    result: dict[int, set[int]] = {}
    for cp, alternatives in ids.items():
        components: set[int] = set()
        for tree in alternatives:
            for token in _leaf_components(tree):
                child = _component_codepoint(token)
                if child is None or child == cp:
                    continue
                components |= canonical_codepoints(chr(child), representatives)
        result[cp] = components
    return result


def load_ids(path: str | Path) -> dict[int, list[IDSNode]]:
    """Load TSV alternatives, skipping malformed or unsupported rows safely."""
    path = Path(path)
    results: dict[int, list[IDSNode]] = defaultdict(list)
    skipped = 0
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig") as stream:
        for row_number, line in enumerate(stream, start=1):
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            columns = line.split("\t", 2)
            if len(columns) != 3:
                skipped += 1
                continue
            codepoint_token, _character, expression = columns
            if codepoint_token.lower() in {"codepoint", "unicode", "u+codepoint"}:
                continue
            try:
                if not codepoint_token.startswith("U+"):
                    raise ValueError("expected U+ codepoint")
                codepoint = int(codepoint_token[2:], 16)
                tree = parse_ids(expression)
            except (ValueError, IDSParseError):
                skipped += 1
                logger.debug("Skipping unusable IDS row %d in %s", row_number, path)
                continue
            results[codepoint].append(tree)
    if skipped:
        logger.warning("Skipped %d malformed or unsupported IDS rows in %s", skipped, path)
    return dict(results)


@dataclass(frozen=True)
class RoleAnnotation:
    semantic_component: int
    phonetic_component: int
    semantic_side: int
    phonetic_side: int


def annotate_roles(
    ids: Mapping[int, Iterable[IDSNode]],
    etymologies: Mapping[int, Mapping[str, str | None]],
) -> dict[int, RoleAnnotation]:
    """Annotate only when both Make Me a Hanzi roles match an `⿰` IDS."""
    annotations: dict[int, RoleAnnotation] = {}
    for codepoint, alternatives in ids.items():
        etymology = etymologies.get(codepoint, {})
        semantic = etymology.get("semantic")
        phonetic = etymology.get("phonetic")
        if etymology.get("type") != "pictophonetic":
            continue
        if not isinstance(semantic, str) or len(semantic) != 1:
            continue
        if not isinstance(phonetic, str) or len(phonetic) != 1 or semantic == phonetic:
            continue
        semantic_cp, phonetic_cp = ord(semantic), ord(phonetic)
        for tree in alternatives:
            if tree.token != "⿰" or len(tree.children) != 2:
                continue
            left, right = tree.children
            left_cp, right_cp = _component_codepoint(left.token), _component_codepoint(right.token)
            if left_cp == semantic_cp and right_cp == phonetic_cp:
                annotations[codepoint] = RoleAnnotation(semantic_cp, phonetic_cp, 0, 1)
                break
            if left_cp == phonetic_cp and right_cp == semantic_cp:
                annotations[codepoint] = RoleAnnotation(semantic_cp, phonetic_cp, 1, 0)
                break
    return annotations


def load_mmah_etymologies(path: str | Path) -> dict[int, dict[str, str | None]]:
    """Load etymology fields from optional Make Me a Hanzi JSONL data."""
    import json

    result: dict[int, dict[str, str | None]] = {}
    path = Path(path)
    if not path.is_file():
        return result
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            character = record.get("character")
            if not isinstance(character, str) or len(character) != 1:
                continue
            etymology = record.get("etymology") or {}
            result[ord(character)] = {
                "type": etymology.get("type"),
                "semantic": etymology.get("semantic"),
                "phonetic": etymology.get("phonetic"),
            }
    return result


__all__ = [
    "IDSNode", "IDSParseError", "RoleAnnotation", "annotate_roles", "canonical_codepoints",
    "canonicalise", "component_sets", "decomposition_levels", "direct_component_sets",
    "load_ids", "load_mmah_etymologies", "parse_ids", "serialise_ids",
]
