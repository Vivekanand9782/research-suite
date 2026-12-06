#!/usr/bin/env python3
"""Layout-aware title and identifier extraction from a PDF's first pages.

The naive rules all fail on real publisher layouts, and this corpus contains the
counter-example for each:

* "take the largest font span" returns a single decorative glyph. On a Nature
  Biotechnology page the largest span on page 1 is the drop capital ``P`` at
  41.6 pt; the title is set at 24 pt.
* "take the first heading line" returns the previous article's reference list.
  A Nature *letters to nature* page opens with the preceding paper's back matter;
  the article's title is at 16.9 pt near the foot of the page.
* "take the first block" returns a running head. ``letters to nature`` sits above
  the title at 14.9 pt, and ``A rt i c l e s`` above that.
* "the biggest font is the title" is false again on a review whose title, authors
  and affiliations are all set at the same 12 pt, and on preprint cover pages
  where the title competes with a licence banner.

So this module does not pick. It builds *candidate runs* from a sweep over every
size band present on the page, in reading order, and returns all of them. The
caller scores each candidate against a registry title and keeps the best. A wrong
guess costs nothing when a right one is in the same list.

Two formatting facts are handled because they change the token set and therefore
the score: ligatures (``Speciﬁc``, U+FB01) are decomposed, and a title broken
across lines at a hyphen or dash (``legume–`` / ``rhizobium``) is offered joined
without the break as well as with it.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .titles import TitleCandidate, _plausibility, clean_title_text

# Pages inspected for the title. The title is on page 1 in every layout seen, but
# covers sometimes push it to page 2.
TITLE_PAGES = 2
# Pages inspected for the article's own DOI. Reference lists start later, and a
# DOI below them belongs to a cited work, not this one.
DOI_PAGES = 2

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>\]\)]+", re.IGNORECASE)

# A line that is only a page number, an equation marker, or a line number
# injected by a preprint template. Preprint PDFs number every line, so these
# interleave with the title in reading order.
_NUMERIC_LINE = re.compile(r"^[\s\d.)(ivxlcIVXLC-]{1,6}$")
_SINGLE_CHAR = re.compile(r"^\s*\S\s*$")

# A line ending in a break that a typesetter introduced mid-word.
_BREAK_END = ("-", "\u2010", "\u2011", "\u2013", "\u2014", "\u00ad")

_LIGATURES = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
    "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
}


@dataclass(frozen=True)
class Line:
    """One rendered text line with the geometry needed to reason about layout."""

    page: int
    block: int
    y: float
    x0: float
    x1: float
    size: float
    text: str

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)


@dataclass
class PageGeometry:
    """Layout facts for one page."""

    number: int
    lines: list[Line] = field(default_factory=list)
    body_size: float = 0.0


def normalise_text(text: str) -> str:
    """Fold ligatures and non-breaking spaces so the text matches registry titles."""
    if not text:
        return ""
    out = []
    for char in text:
        out.append(_LIGATURES.get(char, char))
    text = "".join(out)
    text = text.replace("\u00a0", " ").replace("\u200a", " ").replace("\u2009", " ")
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return unicodedata.normalize("NFC", text)


def _is_junk(text: str) -> bool:
    """Whether a line carries no words: line numbers, page numbers, artifacts."""
    stripped = text.strip()
    if not stripped:
        return True
    if _NUMERIC_LINE.match(stripped):
        return True
    # A single glyph is a drop capital or a list marker, never a whole title.
    if _SINGLE_CHAR.match(stripped) and not stripped.isalnum():
        return True
    if _SINGLE_CHAR.match(stripped) and stripped.isalpha() and len(stripped) == 1:
        return True
    # No word characters at all (rules, dot leaders, ornament).
    if not re.search(r"[^\W\d_]", stripped):
        return True
    return False


def read_page(page, number: int) -> PageGeometry:
    """Extract letter-bearing lines with geometry, in reading order."""
    geometry = PageGeometry(number=number)
    try:
        blocks = page.get_text("dict")["blocks"]
    except Exception:
        return geometry

    sizes: list[float] = []
    for block_index, block in enumerate(blocks):
        for line in block.get("lines", []):
            spans = line.get("spans") or []
            raw = "".join(span.get("text", "") for span in spans)
            text = normalise_text(raw).strip()
            if _is_junk(text):
                continue
            size = max((float(s.get("size") or 0.0) for s in spans), default=0.0)
            if size <= 0:
                continue
            bbox = line.get("bbox") or (0, 0, 0, 0)
            geometry.lines.append(
                Line(
                    page=number,
                    block=block_index,
                    y=float(bbox[1]),
                    x0=float(bbox[0]),
                    x1=float(bbox[2]),
                    size=size,
                    text=text,
                )
            )
            sizes.append(size)

    if sizes:
        # Modal size is the body text: it appears on the most lines.
        counts: dict[float, int] = {}
        for size in sizes:
            key = round(size, 1)
            counts[key] = counts.get(key, 0) + 1
        geometry.body_size = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
    geometry.lines.sort(key=lambda line: (round(line.y, 1), line.x0))
    return geometry


def _join_run(lines: list[Line]) -> list[str]:
    """Join consecutive lines into title strings, handling typesetter breaks.

    A run that ends a line in a hyphen or dash is offered both ways: joined
    across the break (``legume`` + ``rhizobium``) and separated by a space. Which
    one is right depends on whether the break was mid-word, and both are cheap to
    score.
    """
    if not lines:
        return []
    spaced = " ".join(line.text for line in lines)
    variants = [spaced]

    joined_parts = []
    bridged = False
    for index, line in enumerate(lines):
        text = line.text
        last = index == len(lines) - 1
        if not last and text.endswith(_BREAK_END):
            joined_parts.append(text[:-1].rstrip())
            bridged = True
        else:
            joined_parts.append(text)
    if bridged:
        variants.append(" ".join(joined_parts))
        variants.append("".join(joined_parts))
    return variants


def _runs_at_size(lines: list[Line], threshold: float) -> list[list[Line]]:
    """Contiguous groups of lines at or above ``threshold`` in reading order.

    Contiguity is vertical proximity scaled to the type size (2.4 em is roughly
    a line plus its leading) and horizontal overlap, so a two-column body cannot
    be stitched onto a full-width title.
    """
    selected = [line for line in lines if line.size >= threshold]
    if not selected:
        return []

    runs: list[list[Line]] = []
    current: list[Line] = []
    for line in selected:
        if not current:
            current = [line]
            continue
        previous = current[-1]
        gap_ok = (line.y - previous.y) <= max(previous.size, line.size) * 2.4
        overlap = min(previous.x1, line.x1) - max(previous.x0, line.x0)
        column_ok = overlap > 0 or previous.page != line.page
        if gap_ok and column_ok and line.page == previous.page:
            current.append(line)
        else:
            runs.append(current)
            current = [line]
    if current:
        runs.append(current)
    return runs


def extract_title_candidates(
    page_geometries: list[PageGeometry],
    limit: int = 60,
) -> list[TitleCandidate]:
    """All plausible title strings from a size-band sweep, top-of-page first.

    Each distinct type size materially larger than the body size defines a band;
    the modal (body) band is included as well, because preprint cover pages set
    the title in the same size as the body. Within a band, contiguous runs are
    taken in reading order and each run yields its leading prefixes, since a band
    often mixes the title with authors and affiliations set in one size.

    Ordering is by band size descending, then position on the page: a title is
    large type near the top, and this order puts it early enough that the cap
    never truncates it away. Ordering only breaks ties here; callers score every
    returned candidate against the registry title.
    """
    seen: set[str] = set()
    candidates: list[TitleCandidate] = []

    def push(text: str, method: str, y: int) -> None:
        cleaned = clean_title_text(text)
        if not cleaned or len(cleaned) < 8:
            return
        key = cleaned.lower()
        if key in seen:
            return
        seen.add(key)
        candidates.append(TitleCandidate(cleaned, method, y, _plausibility(cleaned)))

    for geometry in page_geometries:
        if not geometry.lines:
            continue
        distinct = sorted({round(line.size, 1) for line in geometry.lines}, reverse=True)
        big = [size for size in distinct if size >= geometry.body_size * 1.15]
        body = geometry.body_size
        bands = big + ([body] if body not in big else [])

        page_height = max((line.y for line in geometry.lines), default=0.0) or 1.0
        for band in bands:
            threshold = band * 0.995
            runs = _runs_at_size(geometry.lines, threshold)
            # Prefer runs that begin in the upper part of the page: a large band can
            # also appear as a heading deep in the body.
            runs.sort(key=lambda run: run[0].y)
            for run in runs[:3]:
                if run[0].y > page_height * 0.85 and band != body:
                    continue
                for prefix_length in range(1, min(len(run), 4) + 1):
                    for variant in _join_run(run[:prefix_length]):
                        push(variant, f"pdf_size_{band:g}", int(run[0].y))

    return candidates[:limit]


def read_identity_pages(doc, pages: int = TITLE_PAGES) -> list[PageGeometry]:
    """Read the first ``pages`` pages of an open PyMuPDF document."""
    geometries: list[PageGeometry] = []
    for index in range(min(pages, len(doc))):
        geometries.append(read_page(doc[index], index + 1))
    return geometries


def _clean_doi(raw: str) -> str:
    """Trim trailing prose punctuation and unbalanced brackets from a DOI."""
    doi = raw.strip().rstrip(".,;:!?]}>\"'")
    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1]
    if doi.count("(") != doi.count(")") or doi.count("[") != doi.count("]"):
        return ""
    # Publisher artefact: Oxford Academic appends an internal article id.
    match = re.match(r"^(10\.1093/[^/]+/[^/]+)/\d{6,8}$", doi)
    if match:
        doi = match.group(1)
    return doi


# DOI prefixes belonging to preprint servers. A printed preprint DOI is a real
# identifier for the manuscript, but the version of record may carry a different
# DOI, so these are treated as candidates for an upgrade rather than as answers.
PREPRINT_PREFIXES = (
    "10.1101/",   # bioRxiv, medRxiv
    "10.21203/",  # Research Square
    "10.48550/",  # arXiv
    "10.64898/",  # bioRxiv (2026 series)
    "10.31234/",  # PsyArXiv
    "10.26434/",  # ChemRxiv
    "10.2139/",   # SSRN
    "10.36227/",  # TechRxiv
)


def is_preprint_doi(doi: str) -> bool:
    """Whether a DOI belongs to a preprint server."""
    lowered = (doi or "").strip().lower()
    return any(lowered.startswith(prefix) for prefix in PREPRINT_PREFIXES)


def extract_dois(geometries: list[PageGeometry], doc=None, pages: int = DOI_PAGES) -> list[str]:
    """DOI candidates in the pages that carry the article's own identity.

    Sources are tried in order of trust: the PDF's embedded metadata, then the
    printed title page. Embedded metadata is a claim like any other - on this
    corpus it is sometimes a typesetter string - so callers must verify it, but a
    well-formed DOI there is more reliable than an OCR-adjacent text hit.
    """
    found: list[str] = []

    def add(raw: str) -> None:
        cleaned = _clean_doi(raw or "")
        if cleaned and len(cleaned) >= 12 and cleaned.lower() not in {d.lower() for d in found}:
            found.append(cleaned)

    if doc is not None:
        meta = doc.metadata or {}
        for key in ("doi", "subject", "keywords"):
            value = meta.get(key) or ""
            match = DOI_RE.search(str(value))
            if match:
                add(match.group(0))

    for geometry in geometries[:pages]:
        for line in geometry.lines:
            for match in DOI_RE.finditer(line.text):
                add(match.group(0))
    return found


def choose_doi(dois: list[str]) -> tuple[str, bool]:
    """Pick the DOI to verify, preferring a version of record over a preprint.

    Returns ``(doi, is_preprint)``. A published identifier printed anywhere in the
    identity pages outranks a preprint banner that precedes it, which is the same
    precedence the corpus pipeline applies to extracted markdown.
    """
    if not dois:
        return "", False
    published = [doi for doi in dois if not is_preprint_doi(doi)]
    pool = published or dois
    # Prefer the most complete identifier: truncated first matches happen when a
    # DOI is split across a line break.
    best = max(pool, key=len)
    return best, is_preprint_doi(best)
