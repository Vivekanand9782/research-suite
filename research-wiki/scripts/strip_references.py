#!/usr/bin/env python3
"""Remove bibliography sections from extracted paper markdown.

Two formats handled:
  1. Heading sections — "## References" / "## REFERENCES ***" etc.,
     followed by numbered or author-year entries.
  2. Inline book style — "...text. References Amao S. ... (1978) ..."
     running as prose, cut at the References marker.

Both paths consume only citation-looking lines and stop at the first
clear non-reference content: markdown headings, section markers
(roman numerals like "V."), journal/back-matter headings, or prose
sentences. Later chapters/articles in multi-part PDFs are preserved.

Usage:
    python3 scripts/strip_references.py [--dry-run] file.md [...]
"""
from collections import Counter
import re
import sys
from pathlib import Path

REF_WORDS = (r"references|literature cited|cited literature|bibliography|"
             r"works cited|reference list|references and recommended reading|"
             r"references\s+(?:and|&)\s+notes")
REF_HEADING = re.compile(
    rf"^\s*#{{0,4}}\s*\**\s*(?:(?:[IVX]{{1,4}}[.)]|\d{{1,2}}[.)]?)\s+)?({REF_WORDS})\b[\s#*_~⁎†‡:.\-–—]*[IVXLC]{{0,3}}\s*$",
    re.I)
# heading with entries on same line: "## REFERENCES [1] Author...",
# "REFERENCES Ahmer BM. Title..." — any content after the keyword.
HEADING_ENTRY = re.compile(
    rf"^\s*#{{0,4}}\s*\**\s*(?:{REF_WORDS})\b[ \t]*\S", re.I)
# books run references inline: "References Akao S. ... 1991 ..."
INLINE_REF = re.compile(
    r"(?:^|\s)References\s+(?=[A-Z\[][^\n]{0,60}?\b(?:19|20)\d\d\b)")

PAGE_MARKER_RE = re.compile(r"^\s*<!--\s*pdf_page:.*?-->\s*$")
HTML_COMMENT_RE = re.compile(r"^\s*<!--.*?-->\s*$")
ANY_HEADING = re.compile(r"^\s*#{1,4}\s")
SECTION_MARK = re.compile(r"^\s*(?:[IVX]{2,}\.|[IVX]\s*\.\s+[A-Z])")
STOP_HEADING = re.compile(
    r"^\s*#{1,4}\s+.*\b(acknowledg|supporting information|conflict of "
    r"interest|author contribution|data availability|funding|competing|"
    r"journal|publisher|elsevier|springer|wiley|cellpress|copyright|"
    r"published online|article info|abstract|keywords|summary|"
    r"supplementary|appendix|table of contents|index)\b", re.I)
BARE_STOP_HEADING = re.compile(
    r"^\s*(?:acknowledg(?:e)?ments?|supporting information|supplementary(?:\s+\w+)?|"
    r"appendix(?:\s+\w+)?|data availability|funding|author contributions?|"
    r"competing interests?|conflicts? of interest|figure\s+legends?)\s*:?\s*$",
    re.I,
)
CAPTION_LINE = re.compile(
    r"^\s*(?:Fig\.?|Figure|Extended Data|Table|Scheme|Box|SIT-\d+)\b", re.I
)
TEXT_BOX_RE = re.compile(r"^\s*#{0,4}\s*text\s+box\b", re.I)
PAGE_OF_RE = re.compile(r"^\d{1,4}\s+of\s+\d{1,4}$", re.I)
PROSE_LINE = re.compile(r"^\s*[A-Z][a-z]+(\s+[a-z]+){5,}\.")
NUM_ENTRY = re.compile(r"^\s*(?:\[\d{1,3}\]|\d{1,3}[.)])\s+\S")
_UPPER = r"A-ZÀ-ÖØ-Þ\u0100-\u024f"
_SURNAME_PART = (
    rf"[{_UPPER}](?:[^\W\d_]{{1,40}}|[’'\-‐‑][^\W\d_]{{1,40}})"
    rf"(?:[’'\-‐‑][^\W\d_]+)*"
)
_SURNAME_COMMA = (
    rf"(?:(?:van\s+der|van\s+den|de\s+la|de\s+los|van|von|de|del|della|der|di|du|la|le|ten|ter|den)\s+)?"
    rf"{_SURNAME_PART}"
    rf"(?:\s+(?:Jr\.?|Sr\.?|II|III|{_SURNAME_PART}))?"
)
_INITIALS_DOT = (
    rf"[{_UPPER}](?:\.?-[A-Za-zÀ-ÖØ-Þ\u0100-\u024f])?\."
    rf"(?:\s*[{_UPPER}](?:\.?-[A-Za-zÀ-ÖØ-Þ\u0100-\u024f])?\.)*"
)
_DELIM_AFTER_DOT = r"(?=\s*(?:[,;&(\n\[]|$|\band\b|\b(?:19|20)\d{2}[a-z]?\b))"
_DELIM_AFTER_COMMA = (
    rf"(?=\s*(?:[,;&(\n\[]|$|\band\b|\b(?:19|20)\d{{2}}[a-z]?\b|[{_UPPER}\"“‘(]))"
)
AUTHOR_ENTRY = re.compile(
    rf"(?:^{_SURNAME_COMMA},\s+{_INITIALS_DOT}{_DELIM_AFTER_COMMA}|"
    rf"^{_SURNAME_PART}\s+{_INITIALS_DOT}{_DELIM_AFTER_DOT}|"
    rf"^{_SURNAME_PART}\s+(?:[A-Z]{{2}}(?=\s*(?:,\s*(?:{_SURNAME_PART}\s+[A-Z]{{1,2}}[.,]|&|\band\b|\(?(?:19|20)\d{{2}})|\((?:19|20)\d{{2}}))|"
    rf"[A-Z](?=\s*,\s*{_SURNAME_PART}\s+[A-Z]{{1,2}}[.,])))"
)
BULLET_ENTRY = re.compile(r"^\s*[•▪◦‣·]\s+\S|^\s*[-*]\s+\S")
CITE_MARK = re.compile(
    r"\b(?:19|20)\d{2}[a-z]?\b|doi:\s*10\.\d{4,9}/|doi\.org|https?://|"
    r"\bet al\.\b|pp?\.\s*\d|"
    r"\b\d{1,4}\s*\(\s*\d+(?:\s*[–-]\s*\d+)?\s*\)\s*[:.,]?\s*\d|"
    r"\b\d{1,4}\s*:\s*\d{1,5}\s*[–-]\s*\d{1,5}\b",
    re.I,
)
_MULTI_CITE_RE = re.compile(r"\((?:19|20)\d{2}[a-z]?\)|doi:\s*10\.\d{4,9}/", re.I)
BLANKISH = {"", "-----", "---"}


def _is_entry(s: str) -> bool:
    return bool(NUM_ENTRY.match(s) or AUTHOR_ENTRY.match(s)
                or BULLET_ENTRY.match(s) or CITE_MARK.search(s))


def _is_stop(s: str) -> bool:
    return bool(
        HTML_COMMENT_RE.match(s)
        or STOP_HEADING.match(s)
        or ANY_HEADING.match(s)
        or SECTION_MARK.match(s)
    )


def find_repeated_banners(lines: list[str]) -> set[str]:
    """Identify short non-table, non-list, non-stop alphabetic lines repeated >= 3 times."""
    counts: Counter[str] = Counter()
    for line in lines:
        s = line.strip()
        if (
            s not in BLANKISH
            and len(s) <= 105
            and not s.startswith("|")
            and not NUM_ENTRY.match(s)
            and not BULLET_ENTRY.match(s)
            and not re.fullmatch(r"\d+", s)
            and sum(c.isalpha() for c in s) >= 2
            and not HTML_COMMENT_RE.match(s)
            and not STOP_HEADING.match(s)
            and not BARE_STOP_HEADING.match(s)
            and not CAPTION_LINE.match(s)
            and not REF_HEADING.match(s)
            and not HEADING_ENTRY.match(s)
            and not SECTION_MARK.match(s)
            and not TEXT_BOX_RE.match(s)
        ):
            counts[s] += 1
    return {s for s, count in counts.items() if count >= 3}


def _is_banner(s: str, banners: set[str] | None) -> bool:
    if not s:
        return False
    if banners and s in banners:
        return True
    return bool(PAGE_OF_RE.match(s))


def _skip_banners(lines: list[str], idx: int, banners: set[str] | None) -> int:
    """Advance past blankish lines and repeated running banners."""
    k = idx
    while k < len(lines):
        s = lines[k].strip()
        if s in BLANKISH or _is_banner(s, banners):
            k += 1
            continue
        break
    return k


def _consume_segment(lines, start, entries=0, last=None, banners=None):
    """Scan one reference segment until blank/stop/non-ref; return (last, entries, stop_idx)."""
    j = start
    while j < len(lines):
        s = lines[j].strip()
        if s in BLANKISH:
            j += 1
            continue
        if _is_banner(s, banners):
            nxt = _skip_banners(lines, j + 1, banners)
            if nxt < len(lines):
                nxt_s = lines[nxt].strip()
                if (
                    not _is_stop(nxt_s)
                    and not BARE_STOP_HEADING.match(nxt_s)
                    and not CAPTION_LINE.match(nxt_s)
                    and _is_entry(nxt_s)
                ):
                    j = nxt
                    continue
            return last, entries, j
        if _is_stop(s):
            return last, entries, j
        if _is_entry(s):
            entries += 1
            last = j
            j += 1
            continue
        # wrapped continuation of an entry (never consume HTML comments/page markers)
        if (entries >= 1 and last is not None and len(s) < 160
                and not PROSE_LINE.match(s)
                and not BARE_STOP_HEADING.match(s)
                and not CAPTION_LINE.match(s)):
            last = j
            j += 1
            continue
        return last, entries, j
    return last, entries, j


def _consume(lines, start, entries=0, last=None):
    """Scan reference-content lines from `start`; return last consumed
    index or None when fewer than 3 real entries were seen."""
    last_idx, total_entries, _ = _consume_segment(
        lines, start, entries=entries, last=last,
    )
    return last_idx if total_entries >= 3 else None


def _is_unresolved_marker(line: str) -> bool:
    return bool(PAGE_MARKER_RE.match(line)) and "status=unresolved" in line.lower()


def _continuation_page_is_references(lines, first_idx: int, entries_so_far: int,
                                     seg_entries: int, seg_last: int | None,
                                     banners: set[str] | None = None) -> bool:
    """Return True only when a non-unresolved post-marker page genuinely continues refs."""
    if seg_last is None or seg_entries <= 0:
        return False
    eff_idx = _skip_banners(lines, first_idx, banners)
    if eff_idx >= len(lines):
        return False
    first = lines[eff_idx].strip()
    if _is_stop(first) or BARE_STOP_HEADING.match(first) or CAPTION_LINE.match(first):
        return False
    if seg_entries >= 2:
        if _is_entry(first):
            return True
        # Allow a single wrapped tail line at top of next page followed by an entry
        if len(first) < 160 and not PROSE_LINE.match(first):
            nxt = _skip_banners(lines, eff_idx + 1, banners)
            if nxt < len(lines):
                nxt_s = lines[nxt].strip()
                if NUM_ENTRY.match(nxt_s) or AUTHOR_ENTRY.match(nxt_s) or BULLET_ENTRY.match(nxt_s):
                    return True
        return False
    # Single trailing reference entry (or fused multi-citation block) at end of bibliography
    return (
        entries_so_far >= 3
        and seg_entries == 1
        and (
            bool(NUM_ENTRY.match(first) or AUTHOR_ENTRY.match(first) or BULLET_ENTRY.match(first))
            or len(_MULTI_CITE_RE.findall(first)) >= 3
            or (len(_MULTI_CITE_RE.findall(first)) >= 2 and not PROSE_LINE.match(first))
        )
    )


def _collect_reference_spans(lines, first_start: int, *,
                             entries_init: int = 0, last_init: int | None = None,
                             banners: set[str] | None = None):
    """Collect [(span_start, span_end), ...] across clean/low_fidelity page markers.

    Always preserves ``<!-- pdf_page: ... -->`` lines as boundaries and stops
    before ``status=unresolved`` markers or non-reference pages.
    """
    if banners is None:
        banners = find_repeated_banners(lines)
    spans = []
    seg_last, entries, stop_idx = _consume_segment(
        lines, first_start, entries=entries_init, last=last_init, banners=banners,
    )
    if seg_last is not None:
        spans.append((first_start if last_init is None else last_init, seg_last))

    while stop_idx < len(lines):
        marker_line = lines[stop_idx].strip()
        if not PAGE_MARKER_RE.match(marker_line) or _is_unresolved_marker(marker_line):
            break
        # Advance past the preserved marker and any blank/separator lines.
        p_start = stop_idx + 1
        while p_start < len(lines) and lines[p_start].strip() in BLANKISH:
            p_start += 1
        if p_start >= len(lines):
            break
        next_last, next_entries, next_stop = _consume_segment(
            lines, p_start, banners=banners,
        )
        if next_last is None:
            eff_idx = _skip_banners(lines, p_start, banners)
            if eff_idx < len(lines):
                first_s = lines[eff_idx].strip()
                if (
                    len(first_s) < 160
                    and not _is_stop(first_s)
                    and not BARE_STOP_HEADING.match(first_s)
                    and not CAPTION_LINE.match(first_s)
                    and not PROSE_LINE.match(first_s)
                ):
                    nxt_idx = _skip_banners(lines, eff_idx + 1, banners)
                    if nxt_idx < len(lines):
                        nxt_s = lines[nxt_idx].strip()
                        if (
                            NUM_ENTRY.match(nxt_s)
                            or AUTHOR_ENTRY.match(nxt_s)
                            or BULLET_ENTRY.match(nxt_s)
                        ):
                            next_last, next_entries, next_stop = _consume_segment(
                                lines, nxt_idx, banners=banners,
                            )
        if not _continuation_page_is_references(
            lines, p_start, entries, next_entries, next_last, banners=banners,
        ):
            break
        spans.append((p_start, next_last))
        entries += next_entries
        stop_idx = next_stop

    if entries < 3 or not spans:
        return []
    return spans


def strip_references(text: str):
    lines = text.split("\n")
    removed = 0
    out = list(lines)

    # pass 1: heading-anchored sections, back to front
    banners = find_repeated_banners(out)
    for h in reversed([i for i, l in enumerate(out)
                       if REF_HEADING.match(l)]):
        spans = _collect_reference_spans(
            out, h + 1, entries_init=0, last_init=h, banners=banners,
        )
        if spans:
            for start_i, end_i in reversed(spans):
                removed += end_i - start_i + 1
                del out[start_i:end_i + 1]

    # pass 2: heading+entry same line, then inline "References <author>
    # <year>" — consume following lines with the same rules
    banners = find_repeated_banners(out)
    for i in range(len(out) - 1, -1, -1):
        line = out[i]
        he = HEADING_ENTRY.match(line)
        m = None if he else INLINE_REF.search(line)
        if not he and not m:
            continue
        if he:
            spans = _collect_reference_spans(
                out, i + 1, entries_init=1, last_init=i, banners=banners,
            )
        else:
            cites_here = len(CITE_MARK.findall(line[m.end():]))
            spans = _collect_reference_spans(
                out, i + 1, entries_init=max(1, cites_here), last_init=i,
                banners=banners,
            )
        if not spans:
            continue
        if he:
            for start_i, end_i in reversed(spans):
                removed += end_i - start_i + 1
                del out[start_i:end_i + 1]
            continue
        # Delete any continuation spans on later pages first, then handle inline line i.
        for start_i, end_i in reversed(spans[1:]):
            removed += end_i - start_i + 1
            del out[start_i:end_i + 1]
        first_start, first_end = spans[0]
        keep = line[:m.start()].rstrip()
        removed += first_end - i + (0 if keep else 1)
        del out[i + 1:first_end + 1]
        if keep:
            out[i] = keep
        else:
            del out[i]
    return "\n".join(out), removed


def main():
    dry = "--dry-run" in sys.argv
    files = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    total = 0
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        new, n = strip_references(text)
        if n:
            total += n
            print(f"{'WOULD ' if dry else ''}strip {f.name}: -{n} lines")
            if not dry:
                f.write_text(new, encoding="utf-8")
    print(f"\n{'[dry-run] ' if dry else ''}{total} reference lines removed")


if __name__ == "__main__":
    main()
