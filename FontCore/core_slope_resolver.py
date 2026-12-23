"""One decision, shared by every tool, on whether a font is Upright or Italic.

Each tool used to decide this on its own (FontFixer from the names, FileRenamer from the filename and tables, fontnameid from
the flags), so they disagreed and stale values fed each other. This module decides once and says why.

Regular is the safe assumption, and an italic is the alternative to an upright of its family. Two sets of rules, read-only:

**Static fonts** (``_static``) are compared by their measured lean. The partner of a font is one of the same family whose name
is the same less a word or two, so no list of slope words is needed: Turbo, Back or Left find their upright like Italic does.
The folder does not matter. A font that leans away from its partner on clean stems is Italic, whatever it is called. One named
Italic is Italic when its family has an upright for it, even with upright letters (upright italics exist). With no upright in the run,
the name and the lean must agree: named Italic and leaning is Italic. Everything else is Regular: a script, and a family with
one shared lean. An Italic that stands upright beside a partner that leans is probably a swapped pair of files, and both are
left for a person. The whole policy, Bold included, is in DECISIONS.md, "Policy: Regular, Italic and Bold".

**Variable fonts** are paired by name and axes:

1. Upright is the safe assumption. Every font is grouped with the others that share its name once the slope words
   (Italic, Oblique, Slanted, Upright, Roman, Regular) are taken out, plus the same axes. A font that has no partner stays
   Upright, unless STAT says Italic (an ``ital`` value of 1) or its filename has a slope word that STAT does not
   contradict. The lean is not asked: upright italics exist.
2. A group of exactly two is a pair, and one of them is the Italic. STAT decides first, then the measured lean of the
   outlines (the one that leans more, in either direction, by at least ``LEAN_MARGIN`` degrees), then the filename, names
   and flags. When the evidence conflicts, or nothing separates the two, both stay Upright and the pair is flagged for a
   person to look at.

A variable font looks for its pair in its own folder first, then in the others. A font with a free ``ital`` or ``slnt`` axis
holds both slopes and is not decided here.

**An italic still without a partner** is compared with the most upright font of its family that isn't an italic itself, static
or variable, whatever its weight (``_against_family``). The lean is measured from the outlines
(``core_slant_measure``), never read from ``post.italicAngle``, which is often wrong. Nothing here changes a font.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Optional

LEAN_MARGIN = 2.5  # degrees: one font of a pair must lean this much more than the other for the lean to decide
LONE_ITALIC_LEAN = 3.0  # a lone font keeps Italic from agreeing evidence only when it leans at least this much
STORED_ITALIC_ANGLE = 4.9  # a stored angle leaning right by this much is a design value: outlines that read flat do not overrule it
GLYPH_COUNT_TOLERANCE = 0.25  # past this gap in glyph counts a pair is only 'medium' at best: italics are often subsets

_ITALIC_WORD = re.compile(r"italic|oblique|slanted|slant|inclined|reclined|rotalic|tiltalic|retalic", re.I)
_UPRIGHT_WORD = re.compile(r"upright|roman", re.I)
_ALT_WORD = re.compile(r"cursive|corsiva|kursiv", re.I)  # a design word in the slope slot: an alternate, italic or upright
_SLOPE_WORDS = re.compile(rf"{_ITALIC_WORD.pattern}|{_UPRIGHT_WORD.pattern}|{_ALT_WORD.pattern}|regular", re.I)

CLEAN_SPREAD = 1.5  # degrees: stems that agree this closely show a real slant; a swash or an ornament does not
_STATIC_WORD = re.compile(r"(?i:italic|italique|oblique|slant|incline|recline|cursive|corsiva|kursiv|rotalic|tiltalic|retalic)[a-z]*"
                          r"|(?:Ital?|It|Obl)(?![a-z])")  # the short forms count only with their capital, so "Digital" is safe
_NEUTRAL = {"regular", "roman", "upright", "plain", "normal"}


@dataclass(frozen=True)
class FontEvidence:
    """What one font and its filename say about slope. ``stat`` is 'italic', 'upright' or None; ``filename`` also 'alt'."""

    path: str
    key: str
    stat: Optional[str] = None
    filename: Optional[str] = None
    names_italic: bool = False
    bits_italic: bool = False
    lean: Optional[float] = None  # degrees from vertical, absolute; None when the outlines cannot be measured
    declared: float = 0.0  # post.italicAngle as stored (information only)
    glyphs: int = 0
    free_slope: bool = False  # a free ital or slnt axis: both slopes in one file
    error: Optional[str] = None
    name: Optional[str] = None  # the filename the font is judged by (its real name when the file sits under a temporary one)
    # Static fonts only:
    static: bool = False
    signed: Optional[float] = None  # the lean with its direction, negative to the right
    clean: bool = False  # the stems agree on the lean; otherwise it comes from whole letter shapes
    named: bool = False  # the style name has a slope word
    weight: tuple = ()  # usWeightClass, and the usWidthClass it should have
    # (family, style words) from the filename, then from the name records; a variable font has no style words here
    names: tuple = ()


@dataclass(frozen=True)
class SlopeDecision:
    path: str
    slope: str  # upright | italic | free | unknown
    confidence: str  # high | medium | low
    role: str  # lone | pair | group | swap | free | unreadable
    reasons: tuple = ()
    review: bool = False
    partner: Optional[str] = None
    differs: tuple = ()  # which of filename / bits / names disagree with the decision


def _slot(stem: str) -> tuple[str, str]:
    """Split a filename stem into (family part, style slot): the text after Variable, else after the last hyphen."""
    m = list(re.finditer("variable", stem, re.I))
    if m:
        i = m[-1].end()
        return stem[:i], stem[i:]
    if "-" in stem:
        head, _, tail = stem.rpartition("-")
        return head + "-", tail
    return stem, ""


def filename_slope(path: str, name: Optional[str] = None) -> Optional[str]:
    _, slot = _slot(Path(name or path).stem)
    if _ITALIC_WORD.search(slot):
        return "italic"
    if _UPRIGHT_WORD.search(slot):
        return "upright"
    if _ALT_WORD.search(slot):
        return "alt"  # neutral: the outlines say whether this alternate is an italic or an upright one
    return None


def family_key(path: str, axes: tuple = (), name: Optional[str] = None) -> str:
    """The folder, the filename with its slope words removed, and the non-slope axes. ``name`` is the filename to read when
    the file currently sits under another (a temporary name during a rename)."""
    stem = re.sub(r"~\d+$", "", Path(name or path).stem)  # a ~001 suffix from a rename clash is not part of the name
    head, slot = _slot(stem)
    squashed = re.sub(r"[^a-z0-9]", "", (head + _SLOPE_WORDS.sub("", slot)).lower())
    return f"{Path(path).parent}|{squashed}|{axes}"


def _lean_of(font: Any) -> Optional[float]:
    from FontCore.core_slant_measure import check_slant, shape_slant

    check = check_slant(font)
    if check.measured is not None and check.verdict != "unmeasurable":
        return abs(check.measured)
    shape = shape_slant(font)
    return abs(shape) if shape is not None else None


def _split_name(family: str, style: str) -> tuple:
    """(family, style words), lower case, without the words that mean upright. A slope word is always a word of its own."""
    style = _STATIC_WORD.sub(lambda m: f" {m.group(0).capitalize()} ", style)
    words = re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z]+|[a-z]+|\d+", style)
    return re.sub(r"[^a-z0-9]", "", family.lower()), tuple(w.lower() for w in words if w.lower() not in _NEUTRAL)


def _static_evidence(font: Any, stem: str) -> dict:
    from FontCore.core_slant_measure import STAIR_GAP, UPRIGHT_LIMIT, measure_slant, shape_slant
    from FontCore.core_variable_traits import name_text

    def get(name_id: int) -> str:
        return name_text(font, name_id)

    stem = re.sub(r"~\d+$", "", stem)
    head, hyphen, style = stem.partition("-")  # the first hyphen: Probe-Stencil-Italic-Bold
    if not hyphen:  # no style slot: every word but the first may be one
        head, _, style = stem.partition(" ")
        if not style:
            m = re.match(r"[A-Z]*[a-z0-9]+(?=[A-Z])", stem)
            head, style = (m.group(0), stem[m.end():]) if m else (stem, "")
    # ID17 is the style name when there is one. ID2 is then only Regular, Italic, Bold or Bold Italic, and may be stale.
    family, own = (get(16) or get(1) or "", get(17)) if get(17) else (get(1) or "", get(2) or "")
    m, shape = measure_slant(font), shape_slant(font)
    clean = m.measured is not None and m.spread <= CLEAN_SPREAD
    if clean and abs(m.measured) < UPRIGHT_LIMIT and shape is not None and abs(shape) >= STAIR_GAP:
        clean = False  # a stair-stepped slant has upright edges
    lean = m.measured if clean else shape
    os2 = font["OS/2"] if "OS/2" in font else None
    return {"static": True, "signed": None if lean is None else round(lean, 2), "clean": clean,
            "named": bool(_STATIC_WORD.search(style) or _STATIC_WORD.search(own)),
            "names": (_split_name(head, style), _split_name(family, own)),
            "weight": (os2.usWeightClass, width_number(stem, os2.usWidthClass)) if os2 else ()}


def gather_evidence(path: str, name: Optional[str] = None) -> FontEvidence:
    """Read one font. A font that cannot be read comes back with ``error`` set. ``name`` is the filename it should be judged
    by when the file sits under another name for now (a rename's temporary name)."""
    from fontTools.ttLib import TTFont

    from FontCore.core_variable_traits import _stat_vote, analyze_variable_traits, name_text

    try:
        font = TTFont(path, lazy=True, fontNumber=0, recalcTimestamp=False)
        stem = Path(name or path).stem
        stat = None
        free = False
        axes: tuple = ()
        if "fvar" in font:
            traits = analyze_variable_traits(font, stem)
            free = traits.slope == "free"
            stat = traits.slope_votes.get("stat")
            axes = tuple(sorted((a.axisTag, round(a.minValue), round(a.maxValue)) for a in font["fvar"].axes
                                if a.axisTag not in ("ital", "slnt")))
        else:
            stat = _stat_vote(font)
        names = " ".join(filter(None, (name_text(font, i) for i in (2, 4, 6, 17))))
        if "fvar" in font:
            family = re.split("-|variable", stem, flags=re.I)[0], re.split("variable", name_text(font, 16) or name_text(font, 1), flags=re.I)[0]
            static = {"names": tuple(_split_name(f, "") for f in family)}
        else:
            static = _static_evidence(font, stem)
        os2 = font["OS/2"].fsSelection if "OS/2" in font else 0
        mac = font["head"].macStyle if "head" in font else 0
        return FontEvidence(
            path=path,
            key=family_key(path, axes, name),
            stat=stat,
            filename=filename_slope(path, name),
            names_italic=bool(_ITALIC_WORD.search(names)),
            bits_italic=bool(os2 & 1 or os2 & (1 << 9) or mac & 2),
            lean=None if free or "static" in static else _lean_of(font),
            declared=round(float(font["post"].italicAngle), 2) if "post" in font else 0.0,
            glyphs=font["maxp"].numGlyphs if "maxp" in font else 0,
            free_slope=free,
            name=Path(name or path).name,
            **static,
        )
    except Exception as exc:  # unreadable or damaged: say so, go on
        return FontEvidence(path=path, key=family_key(path, (), name), error=f"{type(exc).__name__}: {exc}", name=Path(name or path).name)


def _score(e: FontEvidence) -> int:
    """Italic-ward evidence from the tables and names, without the lean. Names and flags are weak: they go stale."""
    s = 0
    s += {"italic": 3, "upright": -3}.get(e.stat or "", 0)
    s += {"italic": 2, "upright": -2}.get(e.filename or "", 0)
    s += 1 if e.names_italic else 0
    s += 1 if e.bits_italic else 0
    return s


def _claims(e: FontEvidence) -> dict:
    return {"filename": e.filename == "italic", "bits": e.bits_italic, "names": e.names_italic}


def _differs(e: FontEvidence, slope: str) -> tuple:
    want = slope == "italic"
    out = []
    for field_name, says_italic in _claims(e).items():
        if field_name == "filename" and e.filename is None:
            continue  # the filename states nothing; it has nothing to contradict
        if says_italic != want:
            out.append(field_name)
    return tuple(out)


def _decision(e: FontEvidence, slope: str, confidence: str, role: str, reasons, review=False, partner=None) -> SlopeDecision:
    return SlopeDecision(e.path, slope, confidence, role, tuple(reasons), review, partner, _differs(e, slope))


def _lone(e: FontEvidence) -> SlopeDecision:
    claims = [k for k, v in _claims(e).items() if v]
    flat = e.lean is not None and e.lean < 1.0
    if e.stat == "italic" and e.filename == "upright" and flat:
        return _decision(e, "upright", "medium", "lone",
                         ["the filename says Upright and the outlines do not lean; STAT says italic, which nothing else supports"])
    if e.stat == "italic":
        return _decision(e, "italic", "high", "lone", ["no partner, but STAT says italic"])
    leans = (e.lean or 0) >= LONE_ITALIC_LEAN
    if e.filename in ("italic", "alt") and e.stat != "upright":  # an italic may have no lean: upright italics exist
        return _decision(e, "italic", "medium", "lone", ["no partner, but its filename says italic"])
    if e.filename in ("italic", "alt") and leans and e.bits_italic and e.names_italic:  # together they outvote STAT
        return _decision(e, "italic", "medium", "lone",
                         [f"no partner; the filename, flags and names say italic and the outlines lean {e.lean:g} degrees"])
    reasons = ["no partner: Upright is the safe default"]
    review = False
    if claims:
        reasons.append("its " + ", ".join(claims) + " say italic, which nothing else supports")
        # Acted on when the outlines lean less than an italic would (under LONE_ITALIC_LEAN degrees) and STAT does not say
        # italic. Outlines that lean more, or that cannot be measured, leave the tool's own rules in charge, flagged.
        stored_lean = e.declared <= -STORED_ITALIC_ANGLE  # italicAngle is negative for a right-leaning italic
        settled = e.lean is not None and e.lean < LONE_ITALIC_LEAN and e.stat != "italic" and not stored_lean
        review = not settled
        if stored_lean and e.lean is not None and e.lean < LONE_ITALIC_LEAN:
            reasons.append(f"but the font stores an angle of {e.declared:g} degrees and its outlines measure only {e.lean:g}: "
                           "the designer may have meant a lean the straight capitals do not show")
        elif settled and not flat:
            reasons.append(f"the outlines lean only {e.lean:g} degrees: a script or a pattern, not an italic")
        elif review:
            reasons.append(f"the outlines lean {e.lean:g} degrees: Upright with a slant, or an Italic without its Upright?"
                           if e.lean is not None else "the outlines cannot be measured, so the italic claims are not overruled")
    return _decision(e, "upright", "high" if (not claims or not review) else "medium", "lone", reasons, review)


def _word(e: FontEvidence) -> str:
    """The slope word as written in the filename (Italic, Oblique, Slanted, Cursive), lower case."""
    _, slot = _slot(Path(e.path).stem)
    m = _ITALIC_WORD.search(slot) or _ALT_WORD.search(slot)
    return m.group(0).lower() if m else ""


def _pair(a: FontEvidence, b: FontEvidence) -> tuple[SlopeDecision, SlopeDecision]:
    if (not (a.stat and b.stat and a.stat != b.stat) and a.lean is not None and b.lean is not None
            and min(a.lean, b.lean) >= LONE_ITALIC_LEAN and abs(a.lean - b.lean) < LEAN_MARGIN):
        both = f"both lean ({a.lean:g} and {b.lean:g} degrees)"
        if _word(a) and _word(b) and _word(a) != _word(b):
            why = [f"{both} and carry different slope words: two slanted cuts of one family"]
            return (_decision(a, "italic", "medium", "pair", why, False, b.path), _decision(b, "italic", "medium", "pair", why, False, a.path))
        why = [f"{both}: two slanted files share one name, not an Upright and an Italic"]
        return (_decision(a, "italic", "low", "pair", why, True, b.path), _decision(b, "italic", "low", "pair", why, True, a.path))

    explicit = _score(a) - _score(b)
    lean = (a.lean - b.lean) if (a.lean is not None and b.lean is not None) else None
    italic: Optional[FontEvidence] = None
    confidence, review, reasons = "low", False, []

    stat_split = a.stat and b.stat and a.stat != b.stat
    lean_says = None
    if lean is not None and abs(lean) >= LEAN_MARGIN:
        lean_says = a if lean > 0 else b
    explicit_says = a if explicit >= 2 else b if explicit <= -2 else None

    if stat_split:
        italic = a if a.stat == "italic" else b
        confidence = "high"
        reasons.append("STAT marks it italic and its partner upright")
        if lean_says is not None and lean_says is not italic:
            review = True
            reasons.append("but the other file leans more: check the pair")
    elif lean_says is not None:
        italic = lean_says
        other = b if italic is a else a
        reasons.append(f"leans {italic.lean:g} degrees against {other.lean:g} for its partner")
        if explicit_says is italic:
            confidence = "high"
            reasons.append("the filename, names and flags agree")
        elif explicit_says is not None:
            confidence = "low"
            review = True
            reasons.append("but the filename, names and flags say the other one: check the pair")
        else:
            confidence = "medium"
    elif explicit_says is not None:
        italic = explicit_says
        confidence = "medium"
        reasons.append("the filename, names and flags mark it italic; the lean does not separate the pair")
    else:
        review = True
        reasons.append("nothing separates the two: both stay Upright")
        reasons.append(f"leans {a.lean} and {b.lean} degrees" if lean is not None else "the outlines could not be compared")

    if italic is None:
        return (_decision(a, "upright", "low", "pair", reasons, True, b.path), _decision(b, "upright", "low", "pair", reasons, True, a.path))
    if a.glyphs and b.glyphs and abs(a.glyphs - b.glyphs) / max(a.glyphs, b.glyphs) > GLYPH_COUNT_TOLERANCE:
        reasons.append(f"the glyph counts differ ({a.glyphs} and {b.glyphs}); an italic is often a subset")
        if confidence == "high":
            confidence = "medium"
    other = b if italic is a else a
    return (_decision(italic, "italic", confidence, "pair", reasons, review, other.path),
            _decision(other, "upright", confidence, "pair", [f"partner {Path(italic.path).name} is the italic"], review, italic.path))


def _group(members: list) -> list:
    """Three or more files with one name: the Upright is the baseline, and each other file is Italic when it leans clearly
    more than that baseline (Control's Upright, Italic and Cursive; ProbeTrio's Upright, Italic and Slanted)."""
    names = ", ".join(Path(m.path).name for m in members[:4]) + (" ..." if len(members) > 4 else "")

    def flagged(why):
        return [_decision(m, "upright", "low", "group", [why], True) for m in members]

    if any(m.lean is None for m in members):
        return flagged(f"{len(members)} files share this name ({names}) and one cannot be measured")
    baseline = [m for m in members if m.filename == "upright"]
    if len(baseline) != 1:
        return flagged(f"{len(members)} files share this name ({names}) and none or several are marked Upright")
    base = baseline[0]
    out = [_decision(base, "upright", "medium", "group", [f"the Upright of {len(members)} files with one name"], False)]
    for m in members:
        if m is base:
            continue
        gap = m.lean - base.lean
        if gap >= LEAN_MARGIN:
            out.append(_decision(m, "italic", "medium", "group",
                                 [f"leans {m.lean:g} degrees against {base.lean:g} for the Upright of {len(members)} files"], False,
                                 base.path))
        elif m.filename == "italic" or m.stat == "italic":
            out.append(_decision(m, "upright", "low", "group",
                                 [f"named or marked italic but leans only {gap:g} degrees more than the Upright"], True, base.path))
        else:
            out.append(_decision(m, "upright", "medium", "group",
                                 [f"leans {m.lean:g} degrees, like the Upright: an upright alternate"], False, base.path))
    return out


def _name_key(family: str, words: Iterable[str]) -> str:
    return family + "".join(words)


def _static(fonts: list) -> list:
    """Static fonts: compare each with the upright of its family (see the module docstring)."""
    by_name: dict = {}
    for e in fonts:
        for family, words in e.names:
            by_name.setdefault(_name_key(family, words), []).append(e)

    def nearest(e, found):
        """The most upright of these, from the font's own folder when there is one."""
        found = [q for q in found if q.path != e.path and not q.named]
        here = [q for q in found if Path(q.path).parent == Path(e.path).parent]
        return min(here or found, key=lambda q: 90 if q.signed is None else abs(q.signed), default=None)

    def partner(e):
        """The same name without its slope words, else less one or two other words at the same weight and width."""
        for family, words in e.names:
            plain = [w for w in words if not _STATIC_WORD.fullmatch(w.capitalize())]
            if len(plain) < len(words):
                hit = nearest(e, by_name.get(_name_key(family, plain), ()))
                if hit:
                    return hit
        found = [q for family, words in e.names for n in (1, 2) for drop in combinations(range(len(words)), n)
                 for q in by_name.get(_name_key(family, (w for i, w in enumerate(words) if i not in drop)), ())
                 if q.weight == e.weight]
        return nearest(e, found)

    def away(e, q):
        return (e.signed is not None and q.signed is not None and abs(e.signed) >= LONE_ITALIC_LEAN
                and abs(e.signed - q.signed) >= LEAN_MARGIN and abs(e.signed) > abs(q.signed))

    out: dict = {}

    def decide(e, slope, confidence, role, reason, review=False, q=None):
        out[e.path] = SlopeDecision(e.path, slope, confidence, role, (reason,), review, q.path if q else None,
                                    tuple(k for k, says in (("filename", e.named), ("bits", e.bits_italic)) if says != (slope == "italic")))

    pairs: dict = {}
    for e in fonts:
        q = partner(e)
        other = Path(q.name or q.path).name if q else ""
        if not e.named:
            if q and away(e, q) and e.clean and q.clean:
                decide(e, "italic", "high", "pair", f"leans {abs(e.signed):g} degrees, and {other} leans {abs(q.signed):g}", q=q)
                pairs[q.path] = e
            elif q and away(e, q):
                decide(e, "upright", "low", "lone", f"leans {abs(e.signed):g} degrees beside {other}, but its stems don't show a clear slant", q=q)
            else:
                decide(e, "upright", "high", "lone", "no upright that it leans away from")
            continue
        if q:
            flat = e.clean and abs(e.signed) < 1.0
            if flat and q.clean and abs(q.signed) >= LONE_ITALIC_LEAN:
                why = "one is named Italic and stands upright, the other leans: the files may be swapped"
                decide(e, "upright", "low", "swap", why, True, q)
                pairs[q.path] = e
                continue
            decide(e, "italic", "high" if away(e, q) else "medium", "pair",
                   f"its upright is {other}" + ("" if away(e, q) else ", and the lean does not separate them"), q=q)
            pairs[q.path] = e
            continue
        decide(e, "upright", "low", "lone", "no upright of its own weight and width")
    for path, italic in pairs.items():
        d = out[path]
        if d.slope == "upright":
            swap = out[italic.path].role == "swap"
            out[path] = replace(d, role="swap" if swap else "pair", partner=italic.path, review=swap,
                                reasons=out[italic.path].reasons if swap else (f"its italic is {Path(italic.name or italic.path).name}",))
    return list(out.values())


def _against_family(out: dict, evidence: dict) -> None:
    """An italic without a partner of its own: the most upright font of its family, static or variable, can still show that it
    leans. The last reason of each says what a person needs to know."""
    def lean(e):
        return e.signed if e.static else 0.0 if e.free_slope else e.lean  # a free slope axis holds an upright

    families: dict = {}
    for path, d in out.items():
        e = evidence[path]
        if d.slope in ("upright", "free") and not e.named and e.filename not in ("italic", "alt") and lean(e) is not None:
            for family in {f for f, _ in e.names if f}:
                families.setdefault(family, []).append(e)
    for path, d in list(out.items()):
        e = evidence[path]
        if d.role != "lone" or not (e.named or not e.static and (d.slope == "italic" or e.filename == "italic")):
            continue
        q = min((m for f, _ in e.names for m in families.get(f, ())), key=lambda m: abs(lean(m)), default=None)
        called = "named Italic" if e.named or e.filename in ("italic", "alt") else "marked Italic"
        mine = lean(e)
        if q is None:
            alone = "this run has no upright of its family"
            if e.static and mine is not None and abs(mine) >= LONE_ITALIC_LEAN:
                out[path] = SlopeDecision(path, "italic", "medium", "lone", (f"{called} and leans {abs(mine):g} degrees, and {alone}",),
                                          differs=() if e.bits_italic else ("bits",))
                continue
            shown = "" if not e.static else ", and its lean can't be measured" if mine is None else ", and its letters hardly lean"
            out[path] = replace(d, reasons=(*d.reasons, f"{called}, but {alone} to compare it with{shown}"))
            continue
        other, its = Path(q.name or q.path).name, abs(lean(q))
        # A variable font's lean has no direction, so only two static fonts can lean opposite ways.
        gap = 0.0 if mine is None else abs(mine - lean(q)) if e.static and q.static else abs(mine) - its
        if mine is None:
            why = f"{called}, but its lean can't be measured"
        elif abs(mine) < LONE_ITALIC_LEAN:
            why = f"{called}, but its letters hardly lean, so nothing shows that it's an Italic"
        elif gap < LEAN_MARGIN:
            why = f"{called}, but it leans {abs(mine):g} degrees and {other} leans {its:g}, so its name may be wrong"
        elif its >= LONE_ITALIC_LEAN:
            why = f"{called}, but the most upright font of its family leans too ({other}, {its:g} degrees)"
        else:
            why = f"leans {abs(mine):g} degrees, and {other} leans {its:g}"
            out[path] = SlopeDecision(path, "italic", "medium", "pair", (why,), False, q.path,
                                      (() if e.bits_italic else ("bits",)) if e.static else _differs(e, "italic"))
            continue
        out[path] = replace(d, reasons=(*d.reasons, why), partner=q.path)


def is_bold(font: Any, filename: str) -> bool:
    """Bold is the word Bold in the style, on its own: Semibold and Extrabold are not. The filename's style decides, or the
    font's own style name when the filename names no weight. The flags and usWeightClass are never asked."""
    from FontCore.core_filename_parts_parser import format_pascal_words, parse_filename
    from FontCore.core_font_style_dictionaries import has_weight_word, join_style_compounds

    names = font["name"] if "name" in font else None
    own = names and (names.getName(17, 3, 1, 0x409) or names.getName(2, 3, 1, 0x409) or names.getDebugName(17) or names.getDebugName(2))
    for style in (parse_filename(Path(filename).name).subfamily, format_pascal_words(str(own or ""))):
        style = _STATIC_WORD.sub(" ", style).replace("-", " ")  # BOLDITALIC and Semi-Bold
        style = join_style_compounds(re.sub(r"\bX+ ?(?=Bold)", "Extra ", style)) or ""  # XXBold is heavier than Bold
        if has_weight_word(style):
            return "bold" in style.lower().split()
    return False


# Only names with one clear place in the order. Thin and Extralight share one, because families disagree about them.
_WEIGHT_RANK = {"thin": 1, "extralight": 1, "ultralight": 1, "light": 2, "": 3, "medium": 4, "semibold": 5, "demibold": 5, "bold": 6,
                "extrabold": 7, "ultrabold": 7, "black": 8, "extrablack": 9, "ultrablack": 9}
_WEIGHT_NAME = re.compile(r"\b(?:(extra|ultra|semi|demi) ?)?(thin|light|medium|bold|black)\b")


# OpenType's own numbers for the width words it names. Extended is the usual other word for Expanded.
_WIDTH_NUMBER = {"ultracondensed": 1, "extracondensed": 2, "condensed": 3, "semicondensed": 4,
                 "semiexpanded": 6, "expanded": 7, "extraexpanded": 8, "ultraexpanded": 9,
                 "semiextended": 6, "extended": 7, "extraextended": 8, "ultraextended": 9}
_WIDTH_NAME = re.compile(r"\b(?:(x+|extra|ultra|semi|demi) ?)?(condensed|compressed|compact|narrow|tight|expanded|extended|wide)\b")


def width_number(filename: str, stored: int) -> int:
    """The usWidthClass a static font should have. One that still says 5 (normal) gets OpenType's number for a standard width word
    in its filename's style. Any other number, or another word such as Narrow, is left for a person."""
    if stored != 5:
        return stored
    m = _WIDTH_NAME.search(" ".join(_split_name("", Path(filename).stem.partition("-")[2])[1]))
    return _WIDTH_NUMBER.get("".join(filter(None, m.groups())), stored) if m else stored


def _width_rank(word: str) -> int:
    """Narrower than normal, normal or wider. Families disagree about the order of Compressed, Condensed and Narrow."""
    return 0 if not word else 1 if word.endswith(("expanded", "extended", "wide")) else -1


def _out_of_order(evidence: Iterable[FontEvidence], word: re.Pattern, rank, number: int, top: int) -> list[tuple]:
    """One ((lower name, its number), (higher name, its number)) for each family where the higher one's number isn't higher."""
    groups: dict = {}
    for e in evidence:
        if e.static and not e.error and e.names and e.weight:
            family, words = e.names[0]
            text = " ".join(words)
            m = word.search(text)
            place = rank("".join(filter(None, m.groups())) if m else "")
            if place is not None:
                rest = " ".join(word.sub(" ", text, count=1).split())  # only the word being ranked may differ
                groups.setdefault(family, {}).setdefault(rest, []).append((place, e.weight[number], Path(e.name or e.path).name))
    out = []
    for family in sorted(groups):
        for fonts in groups[family].values():
            hit = next(((a[1:], b[1:]) for a, b in combinations(sorted(fonts), 2) if a[0] < b[0] and a[1] >= b[1] and b[1] < top), None)
            if hit:
                out.append(hit)
                break
    return out


def weight_order_notes(evidence: Iterable[FontEvidence]) -> list[str]:
    """One line for each family where a heavier weight name has a usWeightClass that isn't higher than a lighter one's. 900 is the
    usual top, so Black and Extrablack may share it."""
    return [f"{heavier} has weight number {heavy}, and the lighter {lighter} has {light}"
            for (light, lighter), (heavy, heavier) in _out_of_order(evidence, _WEIGHT_NAME, _WEIGHT_RANK.get, 0, 900)]


def width_order_notes(evidence: Iterable[FontEvidence]) -> list[str]:
    """One line for each family where a wider style has a usWidthClass that isn't higher than a narrower one's."""
    return [f"{wider} has width number {wide}, and the narrower {narrower} has {narrow}"
            for (narrow, narrower), (wide, wider) in _out_of_order(evidence, _WIDTH_NAME, _width_rank, 1, 10)]


def load_overrides(path: Optional[str] = None) -> list:
    """(pattern, slope) pairs from the overrides file: one ``PATTERN upright|italic`` per line, ``#`` for comments, the
    pattern matched against the filename, case-insensitively. For fonts that only a person can know (a bitmap font whose
    outlines look like nothing). The file is ``$FONTCORE_SLOPE_OVERRIDES`` or ``~/.config/fontcore/slope_overrides.txt``."""
    import os

    path = path or os.environ.get("FONTCORE_SLOPE_OVERRIDES") or os.path.expanduser("~/.config/fontcore/slope_overrides.txt")
    out: list = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.split("#", 1)[0].strip()
                parts = line.rsplit(None, 1)
                if len(parts) == 2 and parts[1].lower() in ("upright", "italic"):
                    out.append((parts[0], parts[1].lower()))
    except OSError:
        pass
    return out


def _apply_overrides(decisions: list, evidence: dict, overrides: list) -> list:
    import fnmatch

    if not overrides:
        return decisions
    done = []
    for d in decisions:
        e = evidence.get(d.path)
        name = ((e.name if e and e.name else None) or Path(d.path).name).lower()  # the real filename, not a temporary one
        hit = next((slope for pattern, slope in overrides if fnmatch.fnmatch(name, pattern.lower())), None)
        if hit is None or d.slope in ("free", "unknown"):
            done.append(d)
            continue
        done.append(SlopeDecision(d.path, hit, "high", d.role, ("set in your slope_overrides.txt",), False, d.partner,
                                  _differs(e, hit) if e else ()))
    return done


def resolve_slopes(evidence: Iterable[FontEvidence], overrides: Optional[list] = None) -> list[SlopeDecision]:
    """Decide every font. Pure: it reads only the evidence records, so it can be tested without fonts."""
    evidence = list(evidence)
    by_path = {e.path: e for e in evidence}
    out: dict[str, SlopeDecision] = {}
    groups: dict[str, list[FontEvidence]] = {}
    for e in evidence:
        if e.error:
            out[e.path] = SlopeDecision(e.path, "unknown", "low", "unreadable", (e.error,), True)
        elif e.free_slope:
            out[e.path] = SlopeDecision(e.path, "free", "high", "free", ("a free slope axis holds both slopes",))
        elif not e.static:
            groups.setdefault(e.key, []).append(e)
    # A font alone in its folder looks for its pair in the others: a library may give every font a folder of its own.
    alone = [groups.pop(k)[0] for k in [k for k, v in groups.items() if len(v) == 1]]
    for e in alone:
        groups.setdefault(e.key.partition("|")[2], []).append(e)
    for d in _static([e for e in evidence if e.static and not e.error]):
        out[d.path] = d
    for members in groups.values():
        if len(members) == 1:
            d = _lone(members[0])
            out[d.path] = d
        elif len(members) == 2:
            for d in _pair(*members):
                out[d.path] = d
        else:
            for d in _group(members):
                out[d.path] = d
    _against_family(out, by_path)
    return _apply_overrides(list(out.values()), by_path, load_overrides() if overrides is None else overrides)


# Words that say how far or which way a slant leans. Directly before a slope word they belong to it: Light SuperSlant.
_SLANT_KIND = {"super", "ultra", "extra", "reverse", "back", "negative"}


def italic_links(evidence: Iterable[FontEvidence], decisions: Iterable[SlopeDecision]) -> dict[str, str]:
    """italic path -> path of its upright, for the one static italic of each upright that takes the Italic place beside it.

    The only one takes it, whatever its slope word. Of several: the one named Italic, else the one with a plain slope word
    (Slant, not SuperSlant), else the one that leans forward the least. With no forward lean, none does."""
    slopes = {d.path: d.slope for d in decisions if not d.review}
    fonts = [e for e in evidence if e.static and e.names and e.path in slopes]

    def normal(e):  # Normal and Regular can be two styles of one family
        return tuple(sorted(w for w in _NEUTRAL - {"regular"} if w in Path(e.name or e.path).stem.partition("-")[2].lower()))

    uprights: dict = {}
    for e in fonts:
        if not e.named and slopes[e.path] == "upright":
            uprights.setdefault(e.names[0], {}).setdefault(normal(e), e.path)
    rivals: dict = {}  # upright -> style words -> its fonts; copies in other formats have the same words
    for e in fonts:
        family, words = e.names[0]
        at = next((i for i, w in enumerate(words) if _STATIC_WORD.fullmatch(w.capitalize())), None)
        if slopes[e.path] != "italic" or at is None or "upright" in Path(e.name or e.path).stem.lower():
            continue
        start = at
        while (family, words[:start] + words[at + 1:]) not in uprights and start and (words[start - 1] in _SLANT_KIND or words[start - 1].isdigit()):
            start -= 1
        found = uprights.get((family, words[:start] + words[at + 1:]))
        if found:
            upright = found.get(normal(e)) or next(iter(found.values()))
            rivals.setdefault(upright, {}).setdefault((words, normal(e)), []).append((e, start == at, words[at]))
    out = {}
    for upright, styles in rivals.items():
        plain = {w: f for w, f in styles.items() if f[0][1]}
        pool = {w: f for w, f in plain.items() if f[0][2].startswith("it")} or plain or styles
        if len(pool) > 1:
            forward = [(-f[0][0].signed, w) for w, f in pool.items() if (f[0][0].signed or 0) < 0]
            pool = {w: pool[w] for _, w in sorted(forward)[:1]}
        out.update({e.path: upright for f in pool.values() for e, _, _ in f})
    return out


def clear_decisions(decisions: Iterable[SlopeDecision]) -> dict:
    """path -> "italic" | "upright" for the decisions a tool may act on: not flagged, and not a free slope axis."""
    import os

    return {os.path.abspath(d.path): d.slope for d in decisions if not d.review and d.slope in ("upright", "italic")}


def decide_slopes(paths: Iterable[str]) -> list[SlopeDecision]:
    """Gather the evidence for these fonts and decide them together (one folder at a time keeps pairs together)."""
    return resolve_slopes([gather_evidence(str(p)) for p in paths])


__all__ = ["is_bold", "weight_order_notes", "width_number", "width_order_notes", "load_overrides", "italic_links", "clear_decisions", "decide_slopes", "FontEvidence", "SlopeDecision", "gather_evidence", "resolve_slopes", "family_key", "filename_slope"]
