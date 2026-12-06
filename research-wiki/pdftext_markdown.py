"""pdftext_markdown.py — fast PDF→Markdown via pdftext with recovered headings.

Hybrid extractor: pdftext supplies the body text (10-15x faster than
pymupdf4llm on this corpus, cleaner hyphen/symbol/table-value fidelity)
while this module recovers ``#`` Markdown headings so the section-aware
chunkers (``research_retrieval._split_passages``, ``prompts.chunk_by_sections``)
keep working.

Heading signals (pdftext's font size/weight fields report 1.0/0 on this
corpus, so rendered line height from bboxes is used instead):

1. Numbered sections (``1. Introduction``, ``2.1. Plant materials``) → ``##``/``###``
2. Known section names (Abstract, References, …) → ``##``
3. Tall lines (>= 1.3x body line height; title/authors) → ``#``/``##``
4. ALL-CAPS short standalone lines → ``###``
5. Title runs: consecutive tall single-line blocks on page 0 (before any
   heading) merge into one ``#`` when the run holds the tallest line —
   wrapped titles stay a single section instead of splintering.

Table rows are intentionally left as plain-text lines: pdftext preserves
cell *values* exactly, while markdown-table reconstruction corrupts some
cells (truncated names, detached decimals).

``convert_one`` mirrors the ``datalab_extractor.convert_one`` signature.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from statistics import quantiles

try:
    from pdftext.extraction import dictionary_output
except ImportError:  # pragma: no cover - caller falls back to pymupdf4llm
    dictionary_output = None

# pdfium is not thread-safe: concurrent extractions corrupt its heap and
# abort the process (SIGABRT in font enumeration). The ingest pre-pass and
# AI pool both run in thread pools, so all pdftext calls serialize here.
_PDFIUM_LOCK = threading.Lock()

# Native-crash quarantine: PDF stems (one per line) whose embedded fonts
# crash pdfium/CoreGraphics during extraction. Quarantined files raise here
# so callers fall through to pymupdf4llm, which tolerates them.
_QUARANTINE_PATH = Path(__file__).resolve().parent / "pdftext_quarantine.txt"


def _quarantined_stems() -> set[str]:
    try:
        return {ln.strip() for ln in _QUARANTINE_PATH.read_text().splitlines()
                if ln.strip() and not ln.strip().startswith("#")}
    except OSError:
        return set()


class QuarantinedPDFError(RuntimeError):
    """Raised when a PDF is quarantined from the pdfium extraction path."""

# Numbered section: "1. Introduction", "2.1. Plant materials". The mandatory
# space after the dots excludes decimal-led table rows ("0.033 mg/g ...").
_NUMBERED_RE = re.compile(r"^(\d{1,2}\.)+\s+\S")
_BARE_NUMBERED_RE = re.compile(r"^\d{1,2}\s+[A-Z]")
# Preprint (bioRxiv) line numbers prefixing a heading: "32 Abstract" (but not
# "2.1 X" or table rows like "2006 2007 ...").
_LINE_NUMBER_RE = re.compile(r"^\d{1,4}\s+(?=[A-Z#])")
_ALLCAPS_RE = re.compile(r"^[A-Z0-9][A-Z0-9\s,;:'`.\-–—()&/]{3,79}$")

_KNOWN_SECTIONS = frozenset({
    "abstract", "keywords", "introduction", "background", "relatedwork",
    "materialsandmethods", "methods", "experimental", "experimentaldesign",
    "results", "discussion", "conclusions", "conclusion", "references",
    "acknowledgements", "acknowledgments", "authorcontributions",
    "dataavailability", "supplementarymaterial", "supplementaryinformation",
    "supportinginformation", "abbreviations", "funding",
    "conflictofinterest", "conflictsofinterest", "ethicsapproval",
    "literaturecited", "bibliography",
})

_REFERENCES_SECTIONS = ("references", "literaturecited", "bibliography")

_MAX_HEADING_CHARS = 150
_TALL_RATIO = 1.3


def strip_line_number(text: str) -> str:
    """Remove a preprint line number prefixing a heading line."""
    return _LINE_NUMBER_RE.sub("", text.strip(), count=1).strip()


def _is_known_section(text: str) -> bool:
    spaceless = re.sub(r"\s+", "", text).lower().rstrip(":.")
    if spaceless in _KNOWN_SECTIONS:
        return True
    # Qualified variants: "References and recommended reading".
    return spaceless.startswith("references")


def classify_heading(text: str, height: float, body_height: float,
                     is_first_page_max: bool,
                     allow_numbered: bool = True) -> int | None:
    """Return a Markdown heading level (1-3) for a candidate line, else None.

    ``allow_numbered`` is False past the References section, where numbered
    lines are citations rather than sections.
    """
    text = strip_line_number(text)
    if not text or len(text) > _MAX_HEADING_CHARS:
        return None
    if allow_numbered and (_NUMBERED_RE.match(text)
                           or (_BARE_NUMBERED_RE.match(text) and len(text) <= 60)):
        depth = text.split()[0].count(".")
        return 2 if depth <= 1 else 3
    if len(text) <= 80 and _is_known_section(text):
        return 2
    if (body_height > 0 and 4 <= len(text) <= 80
            and height >= _TALL_RATIO * body_height
            and any(len(tok) >= 3 for tok in text.split())):
        return 1 if is_first_page_max else 2
    if (len(text) <= 80 and _ALLCAPS_RE.match(text)
            and not re.search(r"\d", text)
            and any(len(tok) >= 3 for tok in text.split())):
        return 3
    return None


def _is_references_heading(text: str) -> bool:
    spaceless = re.sub(r"\s+", "", strip_line_number(text)).lower().rstrip(":.")
    return spaceless.startswith(_REFERENCES_SECTIONS)


def _line_text(line: dict) -> str:
    return "".join(s.get("text", "") for s in line.get("spans", []))


def _line_height(line: dict) -> float:
    x1, y1, x2, y2 = line.get("bbox", (0, 0, 0, 0))
    return max(0.0, y2 - y1)


def extract(pdf_path: str | Path, sort: bool = False) -> tuple[str, int]:
    """Extract ``(markdown, heading_count)`` from a PDF via pdftext.

    Raises the underlying exception on corrupt/unsupported PDFs so the
    caller can fall through to the next extractor in the chain.
    """
    if dictionary_output is None:
        raise ImportError("pdftext is not installed")
    if Path(pdf_path).stem in _quarantined_stems():
        raise QuarantinedPDFError(f"quarantined from pdfium path: {pdf_path}")
    with _PDFIUM_LOCK:
        pages = dictionary_output(str(pdf_path), sort=sort)

    heights = []
    for page in pages:
        for block in page.get("blocks", []):
            for line in block.get("lines", []):
                if _line_text(line).strip():
                    heights.append(_line_height(line))
    # Body-text height: upper quartile, robust when small-type references,
    # captions, or table cells outnumber body lines (median would sink).
    body_height = quantiles(heights, n=4)[2] if len(heights) >= 4 else 0.0

    # Running heads/footers repeat across pages (modulo page numbers):
    # never headings.
    seen_on_pages: dict[str, set] = {}

    def _repeat_key(text: str) -> str:
        key = re.sub(r"^\d{1,4}\s*", "", text.strip())
        key = re.sub(r"\s*\d{1,4}$", "", key)
        return key.strip()

    for page in pages:
        for block in page.get("blocks", []):
            for line in block.get("lines", []):
                t = _line_text(line).strip()
                if t:
                    seen_on_pages.setdefault(_repeat_key(t), set()).add(
                        page.get("page", 0))
    repeated_keys = {k for k, ps in seen_on_pages.items()
                     if k and len(ps) >= 3}
    repeated = repeated_keys  # compared via _repeat_key() below
    _key_of = _repeat_key

    first_max = 0.0
    if pages:
        for block in pages[0].get("blocks", []):
            for line in block.get("lines", []):
                if _line_text(line).strip():
                    first_max = max(first_max, _line_height(line))

    md_lines: list[str] = []
    n_headings = 0
    past_references = False
    saw_structural = False  # any H1/H2 emitted (caps-only labels don't count)
    pending: list[tuple[str, float]] = []  # title-run candidate lines

    def emit_heading(level: int, text: str) -> None:
        nonlocal n_headings, past_references, saw_structural
        md_lines.append("#" * level + " " + text)
        n_headings += 1
        if level <= 2:
            saw_structural = True
        if _is_references_heading(text):
            past_references = True

    def _is_title_like(text: str, h: float) -> bool:
        stripped = strip_line_number(text)
        return (body_height > 0 and 4 <= len(stripped) <= 80
                and h >= _TALL_RATIO * body_height
                and any(len(tok) >= 3 for tok in stripped.split())
                and _key_of(stripped) not in repeated
                and _NUMBERED_RE.match(stripped) is None
                and _BARE_NUMBERED_RE.match(stripped) is None
                and not _is_known_section(stripped))

    def flush_pending() -> None:
        if not pending:
            return
        if first_max > 0 and any(h >= first_max * 0.95 for _, h in pending):
            emit_heading(1, " ".join(t for t, _ in pending))
        else:
            for t, h in pending:
                level = classify_heading(
                    t, h, body_height, False,
                    allow_numbered=not past_references)
                if level is not None:
                    emit_heading(level, strip_line_number(t))
                else:
                    md_lines.append(t)
        pending.clear()

    for page in pages:
        page_idx = page.get("page", 0)
        for block in page.get("blocks", []):
            lines = [ln for ln in block.get("lines", [])
                     if _line_text(ln).strip()]
            if not lines:
                continue
            texts = [_line_text(ln).strip() for ln in lines]
            hs = [_line_height(ln) for ln in lines]

            if len(texts) == 1:
                h = hs[0]
                if _key_of(texts[0]) in repeated:  # running head/footer
                    flush_pending()
                    md_lines.append(texts[0])
                    continue
                joined_len = sum(len(t) for t, _ in pending) + len(texts[0])
                if (page_idx == 0 and not saw_structural and len(pending) < 4
                        and joined_len <= 220
                        and _is_title_like(texts[0], h)):
                    pending.append((texts[0], h))
                    continue
                flush_pending()
                level = classify_heading(texts[0], h, body_height, False,
                                         allow_numbered=not past_references)
                if level is not None:
                    emit_heading(level, strip_line_number(texts[0]))
                else:
                    md_lines.append(texts[0])
                continue

            # Multi-line block, all tall and short: single heading (title).
            if (len(texts) <= 3 and body_height > 0
                    and all(h >= _TALL_RATIO * body_height for h in hs)
                    and sum(map(len, texts)) <= _MAX_HEADING_CHARS):
                flush_pending()
                level = 1 if page_idx == 0 else 2
                emit_heading(level, " ".join(texts))
                continue

            flush_pending()
            # Heading fused with body text: numbered/known lines only.
            def _fused_candidate(text: str) -> bool:
                text = strip_line_number(text)
                if _key_of(text) in repeated:
                    return False
                if not past_references and _NUMBERED_RE.match(text) is not None:
                    numbered = True
                elif (not past_references and len(text) <= 60
                        and _BARE_NUMBERED_RE.match(text) is not None):
                    numbered = True
                else:
                    numbered = False
                return (len(text) <= 120
                        and (numbered
                             or (len(text) <= 80 and _is_known_section(text))))

            # Scan every line: a fused block may hide several sections.
            # Only numbered/known signals apply mid-block (tall/caps lines
            # inside a paragraph are usually superscripts or math).
            buf: list[str] = []

            def flush_buf() -> None:
                text = "\n".join(buf).strip()
                if text:
                    md_lines.append(text)
                buf.clear()

            for idx, (text, h) in enumerate(zip(texts, hs)):
                if idx == 0:
                    level = classify_heading(
                        text, h, body_height, False,
                        allow_numbered=not past_references)
                    if level is not None:
                        emit_heading(level, strip_line_number(text))
                        continue
                if _fused_candidate(text):
                    flush_buf()
                    head = strip_line_number(text)
                    level = classify_heading(head, h, body_height, False,
                                             allow_numbered=not past_references) or 2
                    emit_heading(level, head)
                else:
                    buf.append(text)
            flush_buf()
        flush_pending()

    markdown = re.sub(r"\n{3,}", "\n\n", "\n\n".join(md_lines)).strip()
    return markdown, n_headings


def convert_one(pdf_path: str | Path, text_path: str | Path | None = None,
                sort: bool = False) -> str:
    """Convert a single PDF to markdown. Writes to text_path if provided."""
    markdown, _ = extract(pdf_path, sort=sort)
    if text_path is not None and markdown:
        text_path = Path(text_path)
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(markdown, encoding="utf-8")
    return markdown
