"""
Parse variable-font filenames into semantic slots for NameID policy builders.

Supports static-aligned ({Family}{Optical?}-{Width?}Variable{Slope?}) and legacy
width-in-family ({Family}{Width?}{Optical?}-Variable{Slope?}) dialects.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import List, Optional

from FontCore.core_filename_parts_parser import ParsedName, format_pascal_words, parse_filename
from FontCore.core_font_style_dictionaries import (
    ALL_OPTICAL_TERMS,
    ALL_WIDTH_TERMS,
    KNOWN_VF_SLOPES,
    ELIDABLE_VF_FILENAME_SLOPES,
    STYLE_WORDS,
)

_RE_VF_IN_STRING = re.compile(r"(?i)variable")
_RE_VF_ALIAS = re.compile(r"(?<![a-z])vf(?![a-z])|\b(?:gx|flex|var)\b", re.I)
_RE_INVERTED_FAMILY = re.compile(r"(?i)variable")

# Weight terms in subfamily before Variable indicate static-style misuse
_WEIGHT_TERMS = frozenset(
    w
    for w in STYLE_WORDS
    if w
    in {
        "Hairline",
        "Thin",
        "Extralight",
        "Ultralight",
        "Light",
        "Semilight",
        "Book",
        "Regular",
        "Normal",
        "Roman",
        "Medium",
        "Demibold",
        "Semibold",
        "Bold",
        "Extrabold",
        "Ultrabold",
        "Black",
        "Heavy",
        "Extrablack",
        "Ultrablack",
        "Fat",
        "100",
        "200",
        "300",
        "400",
        "500",
        "600",
        "700",
        "800",
        "900",
        "1000",
    }
)

_SLOPE_CANONICAL = {
    "italic": "Italic",
    "oblique": "Oblique",
    "slanted": "Slanted",
    "slant": "Slanted",
    "inclined": "Inclined",
    "upright": "Upright",
}

_ELIDABLE_AFTER_VARIABLE = frozenset({"regular", "roman", "normal", "upright"})


class VariableFilenameDialect(str, Enum):
    STATIC_ALIGNED = "static_aligned"
    LEGACY_WIDTH_FAMILY = "legacy_width_family"
    INVERTED = "inverted"


@dataclass
class VariableFilenameSlots:
    """Semantic slots extracted from a variable-font filename."""

    root_family: str
    optical: Optional[str] = None
    width: Optional[str] = None
    slope: Optional[str] = None
    bespoke: Optional[str] = None
    # Area 5: ``axes`` is the extras on top of weight and a free slope: "Width", "OpticalSize", "Custom" or a run of them
    # ("WidthOpticalSizeCustom"); None when there are none. ``weight`` is a locked weight word. A bare Variable is a free
    # slope (``slope_free``); ``slope`` is a locked slope word; ``upright`` is a locked upright. ``collection`` puts
    # Collection in the family name (all four registered axes free).
    axes: Optional[str] = None
    weight: Optional[str] = None
    upright: Optional[bool] = None
    slope_free: Optional[bool] = None
    collection: bool = False
    weight_in_family: bool = False
    # The family part of the filename as written (underscores and all), so a rename changes only what the
    # convention needs; ``width_in_family`` says whether it already carries the locked width.
    family_text: Optional[str] = None
    width_in_family: bool = False
    dialect: VariableFilenameDialect = VariableFilenameDialect.STATIC_ALIGNED
    warnings: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not any("invalid" in w.lower() for w in self.warnings)


_RE_COPY_SUFFIX = re.compile(r"(?i)(?:[\s_-]*\(\d+\)|[\s_-]+copy(?:[\s_-]*\d+)?|~\d+|\s+\d{1,2})\s*$")


def _without_copy_suffix(name: str, *, strip_extension: bool) -> str:
    """Drop a trailing copy marker (" copy", " copy 2", " (2)", " 2", "~001") from a filename: it names a duplicate, not a design."""
    if strip_extension:
        stem, ext = os.path.splitext(name)
        if ext.lower() in {".ttf", ".otf", ".woff", ".woff2", ".ttc", ".otc", ".ttx"}:
            return _RE_COPY_SUFFIX.sub("", stem) + ext
    return _RE_COPY_SUFFIX.sub("", name)


def _sorted_terms_by_length(terms: set[str]) -> list[str]:
    return sorted(terms, key=lambda t: (-len(t), t.lower()))


def _starts_a_word(raw: str, start: int) -> bool:
    """True when ``raw[start:]`` begins a new word: a capital after a lowercase letter or digit,
    anything after a non-letter, or any position in an all-caps name. "Mix" must not lose its
    "x", nor "Subtext" its "text"."""
    if start <= 0:
        return True
    prev, here = raw[start - 1], raw[start]
    if not prev.isalpha():
        return True
    if raw.isupper():
        return True
    return here.isupper() and prev.islower()


def _peel_trailing_term(raw: str, terms: set[str]) -> tuple[str, Optional[str]]:
    """Remove the longest matching trailing term from PascalCase raw string.

    A term is only peeled at a word boundary, so "Subtext" keeps its "text" and "Mix" its "x".
    """
    for term in _sorted_terms_by_length(terms):
        if len(raw) <= len(term):
            continue
        start = len(raw) - len(term)
        if raw.lower().endswith(term.lower()) and _starts_a_word(raw, start):
            return raw[:start], raw[start:]
    return raw, None


def _canonical_slope(token: str) -> Optional[str]:
    key = token.strip().lower()
    if key in _SLOPE_CANONICAL:
        return _SLOPE_CANONICAL[key]
    if key in {s.lower() for s in KNOWN_VF_SLOPES}:
        return token.strip().title()
    for slope in ELIDABLE_VF_FILENAME_SLOPES:
        if slope.lower() == key:
            return slope
    return None


def _is_bespoke_suffix(token: str) -> bool:
    t = token.strip()
    if not t:
        return False
    if _canonical_slope(t):
        return False
    if t.lower() in _ELIDABLE_AFTER_VARIABLE:
        return False
    if t in _WEIGHT_TERMS or t.lower() in {w.lower() for w in _WEIGHT_TERMS}:
        return False
    if t in ALL_WIDTH_TERMS or t.lower() in {w.lower() for w in ALL_WIDTH_TERMS}:
        return False
    return True


def _contains_vf_token(text: str) -> bool:
    """True when text contains a variable-font marker (including glued forms)."""
    if not text:
        return False
    return bool(_RE_VF_IN_STRING.search(text) or _RE_VF_ALIAS.search(text))


_RE_AXIS_COUNT = re.compile(r"(\d+)ax(?:is|es)", re.I)  # old count words (3Axis, 4Axes): read and dropped
_AXES_WORDS = {"opticalsize": "OpticalSize", "width": "Width", "custom": "Custom"}
_AXES_ORDER = ("Width", "OpticalSize", "Custom")
_LEGACY_DROPPED = {"slope"}  # the old word for a free slope: read and dropped
_UPRIGHT_WORDS = {"upright", "roman"}


def _weight_words() -> dict[str, str]:
    return {w.lower(): w for w in _WEIGHT_TERMS if w.lower() not in _UPRIGHT_WORDS}


def _slope_words() -> dict[str, str]:
    words = {k: v for k, v in _SLOPE_CANONICAL.items() if k not in _UPRIGHT_WORDS}
    for slope in KNOWN_VF_SLOPES:
        words.setdefault(slope.lower(), slope)
    for word in ("slant", "backslant", "reclined", "reverse", "cursive", "kursiv", "rotalic", "tiltalic", "corsiva"):  # as the designer spells them
        words[word] = word.capitalize()
    return words


def _pull_axes_words(text: str):
    """Remove Width / OpticalSize / Custom from ``text``; return (axes string in canonical order or None, the rest)."""
    found = set()

    def take(m):
        found.add(_AXES_WORDS[m.group(0).lower()])
        return ""

    rest = re.sub(r"(?i)opticalsize|width|custom", take, text or "")
    return ("".join(a for a in _AXES_ORDER if a in found) or None), rest


def _merge_axes(*parts):
    found = set()
    for part in parts:
        for word in _AXES_ORDER:
            if part and word in part:
                found.add(word)
    return "".join(a for a in _AXES_ORDER if a in found) or None


def _classify_after_variable(after_raw: str):
    """Split the text after ``Variable`` into (axes, weight, slope, upright, slope_free, bespoke)."""
    text = re.sub(r"[\s_-]+", "", after_raw or "")
    axes_found: set = set()
    weight = slope = bespoke = None
    upright = False
    weights, slopes = _weight_words(), _slope_words()
    words = sorted({*weights, *slopes, *_UPRIGHT_WORDS, *_AXES_WORDS, *_LEGACY_DROPPED}, key=lambda w: (-len(w), w))
    leftovers: list[str] = []
    i = 0
    while i < len(text):
        rest = text[i:]
        m = _RE_AXIS_COUNT.match(rest)
        if m:
            i += m.end()
            continue
        low = rest.lower()
        hit = next((w for w in words if low.startswith(w)), None)
        if hit is None:
            leftovers.append(rest[0])
            i += 1
            continue
        if hit in _AXES_WORDS:
            axes_found.add(_AXES_WORDS[hit])
        elif hit in _LEGACY_DROPPED:
            pass
        elif hit in _UPRIGHT_WORDS:
            upright = True
        elif hit in slopes:
            slope = slopes[hit]
        else:
            weight = weights[hit]
        i += len(hit)
    if leftovers:
        bespoke = "".join(leftovers)
    axes = "".join(a for a in _AXES_ORDER if a in axes_found) or None
    if weight and weight.lower() == "normal":
        weight = None  # Normal is a width or slope default as often as a weight: not written
    if slope:
        upright = False
    return axes, weight, slope, (True if upright else None), not (slope or upright), bespoke

def _split_subfamily_on_variable(subfamily_raw: str) -> tuple[str, str]:
    """Split subfamily raw string into (before Variable, after Variable)."""
    if not subfamily_raw:
        return "", ""

    s = subfamily_raw.strip()
    # Normalize aliases to Variable for splitting
    s = re.sub(r"(?i)\b(VF|GX|Flex|Var)\b", "Variable", s)

    # Probe-Upright-Variable → subfamily_raw may be "Upright-Variable"
    s = re.sub(r"(?i)-", "", s)

    match = re.search(r"(?i)Variable", s)
    if not match:
        return s, ""

    before = s[: match.start()]
    after = re.sub(r"(?i)variable", "", s[match.end() :])  # Variable-VF says it twice
    return before, after


def _format_peeled_term(term: Optional[str]) -> Optional[str]:
    if not term:
        return None
    return format_pascal_words(term) or None


def _parse_inverted(parsed: ParsedName) -> Optional[VariableFilenameSlots]:
    """Vendor pattern: FamilyVariable-StaticSubfamily (e.g. SpecimenVariable-Regular)."""
    family_raw = parsed.family_raw or ""
    if not _RE_INVERTED_FAMILY.search(family_raw):
        return None
    if _contains_vf_token(parsed.subfamily_raw or ""):
        return None

    # Peel Variable from family stem
    root_raw = re.sub(r"(?i)variable", "", family_raw).strip("_-")
    root_family = format_pascal_words(root_raw) or family_raw
    warnings = [
        "inverted dialect: Variable token in family stem; manual review recommended"
    ]
    return VariableFilenameSlots(
        root_family=root_family,
        dialect=VariableFilenameDialect.INVERTED,
        warnings=warnings,
    )


def parse_variable_filename(
    input_name: str, *, strip_extension: bool = True
) -> Optional[VariableFilenameSlots]:
    """
    Parse a variable-font filename into VariableFilenameSlots.

    Returns None if the filename does not appear to be a variable font.
    """
    input_name = _without_copy_suffix(input_name, strip_extension=strip_extension)
    parsed = parse_filename(input_name, strip_extension=strip_extension)
    subfamily_raw = parsed.subfamily_raw or ""
    family_raw = parsed.family_raw or ""

    has_vf_in_subfamily = _contains_vf_token(subfamily_raw)
    has_inverted = bool(
        _RE_INVERTED_FAMILY.search(family_raw) and not has_vf_in_subfamily
    )

    if not has_vf_in_subfamily and not has_inverted:
        return None

    if has_inverted:
        return _parse_inverted(parsed)

    warnings: list[str] = []
    dialect = VariableFilenameDialect.STATIC_ALIGNED

    # Split subfamily on Variable anchor
    before_raw, after_raw = _split_subfamily_on_variable(subfamily_raw)
    before_axes, before_raw = _pull_axes_words(before_raw)  # Width / OpticalSize / Custom left of Variable
    subfamily_width = _format_peeled_term(before_raw) if before_raw.strip() else None

    if subfamily_width:
        # Check for weight misuse (ProbeStereo-BoldVariable)
        width_words = subfamily_width.split()
        for w in width_words:
            if w in _WEIGHT_TERMS or w.lower() in {x.lower() for x in _WEIGHT_TERMS}:
                warnings.append(
                    f"invalid: weight term '{w}' before Variable in subfamily"
                )
                subfamily_width = None
                break

    # Peel width then optical from family stem (end-first: width closer to hyphen)
    family_raw, style = _family_without_marker(family_raw)
    stem = family_raw
    peeled_width: Optional[str] = None
    peeled_optical: Optional[str] = None

    if not subfamily_width:
        stem, peeled_width = _peel_trailing_term(stem, ALL_WIDTH_TERMS)
        if peeled_width:
            dialect = VariableFilenameDialect.LEGACY_WIDTH_FAMILY

    stem, peeled_optical = _peel_trailing_term(stem, ALL_OPTICAL_TERMS)

    root_family = format_pascal_words(stem) or parsed.family
    optical = _format_peeled_term(peeled_optical)
    width = subfamily_width or _format_peeled_term(peeled_width)

    # Classify after-Variable tokens: {Axes}{Weight}{Slope}, anything else is bespoke
    axes, weight, slope, upright, slope_free, bespoke = _classify_after_variable(style + after_raw)
    axes = _merge_axes(before_axes, axes)

    return VariableFilenameSlots(
        root_family=root_family,
        optical=optical,
        width=width,
        slope=slope,
        bespoke=bespoke,
        axes=axes,
        weight=weight,
        upright=upright,
        slope_free=slope_free,
        family_text=family_raw or None,
        width_in_family=peeled_width is not None,
        dialect=dialect,
        warnings=warnings,
    )


def parse_variable_filename_from_parsed(
    parsed: ParsedName,
) -> Optional[VariableFilenameSlots]:
    """Parse from an existing ParsedName (basename should already be normalized)."""
    subfamily_raw = parsed.subfamily_raw or ""
    family_raw = parsed.family_raw or ""

    has_vf_in_subfamily = _contains_vf_token(subfamily_raw)
    has_inverted = bool(
        _RE_INVERTED_FAMILY.search(family_raw) and not has_vf_in_subfamily
    )

    if not has_vf_in_subfamily and not has_inverted:
        return None

    # Reuse main logic by reconstructing a synthetic basename
    base = parsed.base or f"{family_raw}-{subfamily_raw}" if subfamily_raw else family_raw
    return parse_variable_filename(base, strip_extension=False)


def filename_has_variable_marker(stem: str) -> bool:
    """True when a filename stem already contains a variable-font marker."""
    if not stem or not str(stem).strip():
        return False
    s = str(stem).strip()
    if _contains_vf_token(s):
        return True
    # Hyphenated stems: check each segment (e.g. Probe-Upright-Variable)
    if "-" in s:
        left, right = s.split("-", 1)
        return _contains_vf_token(left) or _contains_vf_token(right)
    return False


def variable_slots_from_path(filepath: str) -> Optional[VariableFilenameSlots]:
    """Parse variable-font slots from a file path basename."""
    basename = os.path.basename(filepath)
    return parse_variable_filename(basename, strip_extension=True)


def _display_tokens_to_pascal(tokens: List[str]) -> str:
    return "".join(t.replace(" ", "") for t in tokens if t and t.strip())


def format_variable_filename(slots: VariableFilenameSlots) -> str:
    """
    Build a variable-font filename stem from slots: ``{Family}{Optical}{Width}{Variant}{Weight}-{FreeExtras}Variable{Slope}`` (no weight in the family = free weight; no slope word = free slope).

    Examples:
        Probe-Variable
        ProbeDisplayCondensed-Variable3AxisItalic
        WidgetFlex-Variable13Axis
    """
    if slots.family_text:
        left = slots.family_text.replace(" ", "")
        if slots.width and not slots.width_in_family:
            left += slots.width.replace(" ", "")
    else:
        left_tokens: list[str] = []
        if slots.root_family:
            left_tokens.extend(slots.root_family.split())
        if slots.optical:
            left_tokens.append(slots.optical)
        if slots.width:
            left_tokens.append(slots.width)
        left = _display_tokens_to_pascal(left_tokens)
    if slots.bespoke and not left.endswith(slots.bespoke.replace(" ", "")):
        left += slots.bespoke.replace(" ", "")  # a design variant (Alt, Cut, Swash) belongs to the family
    if slots.weight and not slots.weight_in_family:
        left += slots.weight.replace(" ", "")  # a locked weight is a family word too
    if slots.collection and not left.endswith("Collection"):
        left += "Collection"

    right = (slots.axes or "") + "Variable"
    if slots.slope:
        right += slots.slope.replace(" ", "")
    elif slots.upright:
        right += "Upright"
    return f"{left}-{right}"


# VF counts at the end of the family or before a slope word, never at the start (VFProbe)
_RE_MARKER_IN_FAMILY = re.compile(
    r"[\s_-]*(?:(?:Variable|VARIABLE|(?<![A-Za-z])variable)(?:Font)?|(?<!^)VF(?=$|[\s_-]|Upright|Roman|Italic|Oblique|Slant))[\s_-]*"
)


def _family_without_marker(family_raw: str) -> tuple[str, str]:
    """(family, style words) of a family part that holds the marker: ``ProbeObliqueVariable`` and ``ProbeVariableOblique``
    -> ("Probe", "Oblique"). Text after the marker that isn't all style words belongs to the family (``ProbeVariableSerif``)."""
    before, *rest = _RE_MARKER_IN_FAMILY.split(family_raw)
    after = "".join(rest)
    if not rest:
        return family_raw, ""
    if not before or _classify_after_variable(after)[-1]:
        return before + after, ""
    family, slope = _peel_trailing_term(before, {"Upright", "Italic", "Oblique", "Slanted", "Slant"})
    return family, (slope or "") + after


def slots_from_plain_filename(input_name: str, *, strip_extension: bool = True) -> VariableFilenameSlots:
    """Slots for a variable font with a static style in its filename (``Probe-Regular.ttf``, ``ProbeVariable-Regular.ttf``).

    Only the family, locked optical size and locked width are read; what varies comes from the font's tables.
    """
    input_name = _without_copy_suffix(input_name, strip_extension=strip_extension)
    parsed = parse_filename(input_name, strip_extension=strip_extension)
    family_raw, style = _family_without_marker(parsed.family_raw or "")
    stem, peeled_width = _peel_trailing_term(family_raw, ALL_WIDTH_TERMS)
    stem, peeled_optical = _peel_trailing_term(stem, ALL_OPTICAL_TERMS)
    weight = _classify_after_variable(style + (parsed.subfamily_raw or ""))[1]
    _axes, _weight, slope, upright, _free, _bespoke = _classify_after_variable(style)
    if weight and weight.lower() in ("regular", "normal"):
        weight = None  # the default style word of a plain filename (Widget-Regular), not a locked weight: it is read, never written
    return VariableFilenameSlots(
        root_family=format_pascal_words(stem) or (parsed.family if family_raw else ""),
        optical=_format_peeled_term(peeled_optical),
        width=_format_peeled_term(peeled_width),
        weight=weight,  # a weight the plain filename states (Dummy-Regular); the tables decide whether it applies
        slope=slope,
        upright=upright,
        family_text=family_raw or None,
        width_in_family=peeled_width is not None,
    )


_FAMILY_WEIGHT_WORDS = ("extralight", "ultralight", "semilight", "hairline", "thin", "light", "book", "medium", "semibold",
                        "demibold", "extrabold", "ultrabold", "extrablack", "ultrablack", "bold", "black", "heavy", "fat",
                        "regular", "normal")


def _trailing_weight_word(family_text: Optional[str]) -> Optional[str]:
    """A weight word already ending the family part as written (Regular and Normal count: they are read, never written)."""
    squashed = re.sub(r"[\s_-]+", "", family_text or "")
    for word in sorted(_FAMILY_WEIGHT_WORDS, key=len, reverse=True):
        if squashed.lower().endswith(word) and len(squashed) > len(word):
            return squashed[-len(word):]
    return None


def _upright_by_name(slots: VariableFilenameSlots, traits) -> bool:
    if slots.upright:
        return True
    family = re.sub(r"[\s_-]+", "", slots.family_text or "").lower()
    word = re.sub(r"[\s_-]+", "", traits.slope_word or "").lower()
    return bool(word) and word != "italic" and word in family


def apply_variable_traits(slots: VariableFilenameSlots, traits) -> VariableFilenameSlots:
    """Let the font's tables decide the extra axes, the slope and whether the weight is locked (DECISIONS.md, Area 5)."""
    warnings = list(slots.warnings) + list(traits.warnings)
    weight, in_family = None, False
    if traits.weight_free:
        if slots.weight:
            warnings.append(f"weight word {slots.weight!r} ignored: the font has a free weight axis")
    else:
        existing = _trailing_weight_word(slots.family_text)
        if existing:
            weight, in_family = existing, True
        else:
            weight = slots.weight  # only a weight the filename states; none otherwise (names and usWeightClass are not evidence)
    if traits.slope == "italic" and abs(traits.italic_angle) < 0.5 and _upright_by_name(slots, traits):
        # italic flags on a font that does not lean, in a file named Upright or whose slope word is already in the family
        # name (TinkerCursive): the lean is the evidence, so the file is upright
        slope, upright, slope_free = None, True, False
        warnings.append(f"italic flags but no lean (italicAngle 0): kept upright instead of {traits.slope_word!r}")
    elif traits.slope == "italic":
        slope, upright, slope_free = traits.slope_word, None, False
        if slots.slope and slots.slope.lower() != "italic":
            slope = slots.slope  # the designer's own word in the filename (Oblique, Slanted) beats the Italic that ID2 and a tied instance list carry
    elif traits.slope == "free":
        slope, upright, slope_free = None, None, True
    else:
        slope, upright, slope_free = None, True, False
    return replace(
        slots, axes=traits.axes_word, weight=weight, weight_in_family=in_family, slope=slope, upright=upright,
        slope_free=slope_free, collection=traits.collection, bespoke=slots.bespoke, warnings=warnings,
    )


def slots_usable_for_policy(slots: Optional[VariableFilenameSlots]) -> bool:
    """True when slots are safe to drive NameID policy builders."""
    if slots is None:
        return False
    if slots.dialect == VariableFilenameDialect.INVERTED:
        return False
    return slots.is_valid


# A filename family that names no family: a bare number or a generic word with a number (File 8, File101, 2, Untitled 3)
_PLACEHOLDER_FAMILY_WORDS = frozenset({"", "file", "font", "fonts", "untitled", "webfont", "unnamed", "noname"})
# Words a foundry adds to say what the file is, not which family it is ("GT Sample J VF subset")
_RE_NOT_FAMILY_WORDS = re.compile(r"(?i)\b(?:vf|var|variable|subset)\b")


def _placeholder_family(slots: Optional[VariableFilenameSlots]) -> bool:
    if slots is None:
        return True
    letters = re.sub(r"[^a-z]", "", (slots.family_text or slots.root_family or "").lower())
    letters = letters.removesuffix("collection")  # File108Collection: Collection says how many axes are free, not the family
    return letters in _PLACEHOLDER_FAMILY_WORDS


def _family_from_name_table(font) -> Optional[str]:
    """The typographic family (ID16), else the family (ID1), without the words VF, Var, Variable and subset."""
    if "name" not in font:
        return None
    from FontCore.core_variable_traits import name_text

    for name_id in (16, 1):
        family = " ".join(_RE_NOT_FAMILY_WORDS.sub(" ", name_text(font, name_id)).split())
        if re.search(r"[A-Za-z]", family):
            return family
    return None


def resolve_variable_slots(filepath: str, *, name: Optional[str] = None, slope_decision: Optional[str] = None) -> Optional[VariableFilenameSlots]:
    """Variable-font slots for a font file, or None for a static font.

    The font's tables decide whether it is variable, which axes are free and the slope (DECISIONS.md, Area 5); the
    filename supplies the family and the locked optical size, width and weight. A file that cannot be opened falls
    back to its filename alone. ``name`` is the filename to read the family from when the file currently sits under
    another name (fontrenamer moves files to temporary names first). ``slope_decision`` ("italic" or "upright") is the
    family-wide answer from ``core_slope_resolver``: when given, it settles the slope word instead of the font's own
    flags and names, which go stale. A font with a free slope axis keeps the bare Variable either way.
    A filename whose family is only a placeholder (File 8, File101, 2) gives no family: the font's own family name is used.
    """
    from FontCore.core_variable_traits import analyze_variable_traits

    basename = name or os.path.basename(filepath)
    traits = None
    table_family = None
    try:
        from fontTools.ttLib import TTFont

        font = TTFont(filepath, lazy=True, fontNumber=0, recalcTimestamp=False)
        try:
            traits = analyze_variable_traits(font, filename=basename)
            table_family = _family_from_name_table(font)
        finally:
            font.close()
    except Exception:
        traits = None

    slots = parse_variable_filename(basename, strip_extension=True)
    if traits is None:
        return slots if slots_usable_for_policy(slots) else None
    if not traits.is_variable or traits.no_free_axes:
        return None  # a font whose every axis is locked is static in effect
    # A static style beside the marker (ProbeVariable-Regular, Probe-Medium-Variable): only the family is read. A glued one
    # (Probe-100Variable) stays unread: it can be the only thing that tells two fonts apart.
    if slots is None or slots.dialect == VariableFilenameDialect.INVERTED or (
        not slots.is_valid and re.search(r"(?i)-[^-]+-variable(?![a-z])", basename)
    ):
        slots = slots_from_plain_filename(basename)
    if table_family and _placeholder_family(slots):
        slots = replace(slots, root_family=table_family, family_text=table_family.replace(" ", ""))
    if not slots_usable_for_policy(slots):
        return None
    resolved = apply_variable_traits(slots, traits)
    if slope_decision in ("italic", "upright") and traits.slope != "free":
        if slope_decision == "upright":
            if slots.slope and re.fullmatch(r"(?i)cursive|corsiva|kursiv", slots.slope):
                return resolved  # an upright alternate keeps its own word: Upright would clash with the family's real Upright
            return replace(resolved, slope=None, upright=True, slope_free=False)
        word = traits.slope_word or slots.slope or "Italic"
        return replace(resolved, slope=word, upright=None, slope_free=False)
    return resolved


__all__ = [
    "resolve_variable_slots",
    "apply_variable_traits",
    "slots_from_plain_filename",
    "VariableFilenameDialect",
    "VariableFilenameSlots",
    "filename_has_variable_marker",
    "format_variable_filename",
    "parse_variable_filename",
    "parse_variable_filename_from_parsed",
    "slots_usable_for_policy",
    "variable_slots_from_path",
]
