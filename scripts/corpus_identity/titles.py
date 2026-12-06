#!/usr/bin/env python3
"""Body-title extraction and title comparison.

The corpus of extracted markdown papers carries its title in several
conventions, and PDF-to-markdown conversion frequently promotes a running
header, journal name, affiliation, or publisher boilerplate line to a heading.
Picking "the first heading" therefore returns a lot of non-titles, and a naive
comparison against the canonical title then condemns correct files.

This module therefore yields *ranked candidates* rather than one answer, and the
matcher scores every candidate and keeps the best. Extraction noise then costs
nothing: a junk candidate simply scores low and is outranked by the real title
wherever the real title appears.

Design note on asymmetry. A title comparison serves two opposite purposes.
Confirming an identity tolerates sloppy text, so any strong match suffices.
Condemning an identity (``conflict``) must not fire on extraction failure, so a
condemnation additionally requires that at least one candidate actually looks
like an article title.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from . import paths as _paths  # noqa: F401  (puts research-wiki on sys.path)
from audit_corpus_labels import content_tokens, normalize

# Section headings and journal furniture that are never the article title.
_BOILERPLATE = re.compile(
    r"^\s*(?:"
    r"original\s+article|research\s+article|review\s+article|research\s+paper|"
    r"full\s+length\s+research\s+paper|full[\s-]length\s+article|short\s+communication|"
    r"brief\s+communication|rapid\s+communication|research\s+note|technical\s+note|"
    r"letter\s+to\s+the\s+editor|editorial|perspective|commentary|opinion|"
    r"review|research|article|communication|preface|foreword|"
    r"open\s+access|check\s+for\s+updates|journal\s+pre-?proof|"
    r"accepted\s+manuscript|author\s+manuscript|manuscript\s+draft|"
    r"citation\s+for\s+published\s+version(?:\s*\(apa\))?|"
    r"supplementary(?:\s+(?:data|information|material|materials|file))?|"
    r"supporting\s+information|graphical\s+abstract|highlights?|"
    r"contents\s+lists?|table\s+of\s+contents|cover\s+page|title\s+page|"
    r"downloaded\s+from|all\s+rights\s+reserved|terms\s+and\s+conditions|"
    r"abstract|summary|keywords?|introduction|background|methods?|"
    r"materials?\s+and\s+methods|results?(?:\s+and\s+discussion)?|discussion|"
    r"conclusions?|references?|bibliography|acknowledge?ments?|"
    r"author\s+contributions?|funding|conflicts?\s+of\s+interest|"
    r"data\s+availability(?:\s+statement)?|figures?|tables?|captions?"
    r")\s*:?\s*$",
    re.IGNORECASE,
)

# A stamped DOI line is provenance, not a title.
_DOI_STAMP = re.compile(r"^\s*\*\*\s*DOI\s*:?\s*\*\*", re.IGNORECASE)

# Institutional strings that head a PDF page but name no paper.
_INSTITUTION = re.compile(
    r"\b(?:universit(?:y|at|e|à|ad)|institut[eo]?|college|school\s+of|laborator(?:y|ies)|"
    r"department|faculty|academy|research\s+(?:station|centre|center|institute)|"
    r"ministry|agency|agricultural\s+(?:research|college)|usda|ars\b|csir|icar|"
    r"cnrs|inra|embrapa|csiro|riken|max\s+planck|centre\s+national|"
    r"national\s+(?:laboratory|lab|institute))\b",
    re.IGNORECASE,
)

# Contact/provenance furniture that also uses the "label: value" shape.
_LABELLED_TITLE = re.compile(
    r"^\s*(?:\*\*)?\s*(?:short\s+title|article\s+title|running\s+title|title)"
    r"\s*(?:\*\*)?\s*:?\s*(?:\*\*)?\s*(.+)$",
    re.IGNORECASE,
)

_HEADING = re.compile(r"^\s{0,3}(#{1,4})\s+(.+?)\s*#*\s*$")
_FRONTMATTER_TITLE = re.compile(r"^title\s*:\s*(.+)$", re.IGNORECASE)

# A person's name, used only to demote candidate plausibility, never to filter.
_PERSON_NAME = re.compile(r"^(?:[A-Z][a-zé]+(?:[-'][A-Z]?[a-zé]+)?\s+){1,3}[A-Z][a-zé]+(?:[-'][A-Z]?[a-zé]+)?$")

_LEADING_JUNK = re.compile(r"^[\s()\[\]{}*#>|·•\-–—:;,.'\"0-9]+")

# Where the body proper starts: nothing below this line is still a title.
_ABSTRACT_HEADING = re.compile(
    r"^\s*#{0,4}\s*(?:abstract|summary|graphical\s+abstract|keywords?|introduction)\s*:?\s*$",
    re.IGNORECASE,
)

# Repository cover pages (Hokkaido University, institutional repositories) put
# the title in an HTML table as a bare ``Title`` label followed by cell values.
_DANGLING_TABLE_TAGS = re.compile(r"</(?:td|th|tr|table|p|div|h[1-6])>", re.IGNORECASE)
_HTML_TAG = re.compile(r"<[^>]+>")
_ENTITY = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&nbsp;": " "}


_TAG_ONLY = re.compile(r"<[^>]{0,40}>")


def clean_registry_title(title: str) -> str:
    """Normalise a registry title before comparison.

    Crossref deposits carry JATS/HTML markup (``<scp>DNA</scp>``, ``<i>Populus</i>``,
    ``<sub>2</sub>``) and hard line breaks with indentation. Left as-is, that
    markup depresses character similarity enough to make a correct file look like
    a mismatch, so it is stripped here rather than in the scorer.
    """
    text = title or ""
    if not text:
        return ""
    text = re.sub(r"<!--.*?-->", " ", text)
    text = re.sub(r"</?[a-zA-Z][^>]{0,60}>", " ", text)
    for entity, char in list(_ENTITY.items()) + [("&ndash;", "-"), ("&mdash;", "-"), ("&#8211;", "-"), ("&#8212;", "-")]:
        text = text.replace(entity, char)
    text = re.sub(r"&[a-zA-Z#0-9]{2,8};", " ", text)
    # PDF/Crossref often hyphenate across a line break: rejoin the halves.
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .;,")


def strip_html(text: str) -> str:
    """Flatten HTML table markup into newline-separated cell text."""
    flat = _DANGLING_TABLE_TAGS.sub("\n", text or "")
    flat = _HTML_TAG.sub(" ", flat)
    for entity, char in _ENTITY.items():
        flat = flat.replace(entity, char)
    return flat


def is_nonlatin(text: str) -> bool:
    """True when most of the text's letters are outside the Latin alphabet.

    Accented Latin letters are decomposed first so that é/ü/ő do not register,
    and a title is only treated as script-incompatible when *most* of its
    letters are non-Latin. Greek letters embedded in Latin prose (``β-carotene``,
    ``ζ-carotene desaturase``) therefore stay comparable, because dropping a few
    symbols does not change which work the title names. Russian or CJK titles
    still classify as non-Latin, and comparing them token-wise to an English
    title is not a meaningful test.
    """
    if not text:
        return False
    decomposed = unicodedata.normalize("NFKD", text)
    letters = [ch for ch in decomposed if ch.isalpha() and not unicodedata.combining(ch)]
    if not letters:
        return False
    latin = sum(1 for ch in letters if "a" <= ch.lower() <= "z")
    return (latin / len(letters)) < 0.5


def clean_title_text(raw: str) -> str:
    """Strip markup, HTML, and dangling separators from a candidate title."""
    text = raw or ""
    text = re.sub(r"<!--.*?-->", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("**", " ").replace("__", " ")
    text = re.sub(r"\s*##\s*", " ", text)  # Frontiers repeats the heading token
    text = _LEADING_JUNK.sub("", text)
    text = re.sub(r"\s*[-–—|]\s*$", "", text)
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split()).strip(" .;,")


@dataclass(frozen=True)
class TitleCandidate:
    """One string from the title page that might be the article's own title."""

    text: str
    method: str  # frontmatter | labelled | heading | bold_line | plain_line
    line_no: int
    plausibility: str = "low"  # high | low


# Text that is page furniture rather than a title: repository cover sheets,
# publisher download banners, browser/accessibility notices, and back-matter
# section labels. These land in the candidate pool as convincingly
# title-shaped prose, so they must be excluded explicitly before a candidate is
# allowed to *condemn* an identity.
_FURNITURE = re.compile(
    r"(?:https?://|www\.|doi\.org/|orcid\.org|\bpmc\d|"
    r"available\s+at|downloaded\s+by|retrieved\s+from|downloaded\s+from|"
    r"all\s+rights\s+reserved|copyright|creative\s+commons|licen[cs]e|"
    r"official\s+websites?\s+use|here'?s\s+how\s+you\s+know|\.gov\b|"
    r"official\s+government\s+organi[sz]ation|"
    r"skip\s+to\s+(?:main\s+)?content|log\s+in|sign\s+in|"
    r"reviewed\s+by|\bthanks\b|anonymous,?\s+reviewer|reviewer\(s\)|peer\s+review|"
    r"author\s+contributions?|data\s+availability|conflicts?\s+of\s+interest|"
    r"funding|grant\s+(?:no|number)|acknowledge?ments?|"
    r"supplementary|supporting\s+information|associated\s+data|"
    r"editorial\s+board|table\s+of\s+contents|contents\s+lists?|"
    r"received\s*:|accepted\s*:|published\s*:|revised\s*:|"
    r"correspondence|e-?mail|tel(?:ephone)?\s*:|fax\s*:|"
    r"citation\s+for\s+published|journal\s+homepage|"
    r"open\s+science|research\s+online|institutional\s+repository|"
    r"this\s+(?:article|paper|chapter|work)\s+(?:was|is|has\s+been)|"
    r"raw\s+data|see\s+page|see\s+also|"
    r"subject\s+areas?|article\s+history|keywords?\s*:|abstract\s*:|"
    r"volume\s+\d|issue\s+\d|issn|isbn|"
    r"supplementary\s+material\s+available|contains\s+supplementary|"
    r"peer\s+review\s+information|click\s+here|quick\s+links|"
    r"top\s+(?:cited|downloaded)|is\s+online\s+at|first\s+published\s+online|"
    r"\b\d{4}\.\s*\d+\s*:|\b[A-Z][a-z]+\s+[A-Z]\.|"
    r"^\s*(?:authors?|journal|source|institution)\s*:|author\s+website)",
    re.IGNORECASE,
)

# A bare section or dataset label: a short noun phrase ending in a colon.
_LABEL_LIKE = re.compile(r"^[A-Z][\w\s/&-]{0,60}:\s*$")

# Journal/book titles rendered as a heading are short, title-cased, and carry no
# sentence structure. Only used to demote, never to filter.
_JOURNAL_SHAPE = re.compile(r"^(?:[A-Z][\w&'’-]*\s*){1,6}$")


def _plausibility(text: str) -> str:
    """Whether a candidate reads like an article title rather than page furniture.

    Deliberately strict: a ``low`` verdict only prevents the candidate from
    *condemning* an identity. Confirmation accepts any candidate that matches.
    """
    tokens = content_tokens(text)
    if len(tokens) < 3:
        return "low"
    if _INSTITUTION.search(text):
        return "low"
    if _PERSON_NAME.match(text.strip()):
        return "low"
    if _FURNITURE.search(text):
        return "low"
    if _LABEL_LIKE.match(text.strip()):
        return "low"
    words = text.split()
    if len(words) < 3 or len(words) > 45:
        return "low"
    # A title is not shouted boilerplate.
    letters = [c for c in text if c.isalpha()]
    if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.85:
        return "low"
    # A title is not a bare journal/book name in title case with no structure.
    if len(words) <= 6 and _JOURNAL_SHAPE.match(text.strip()) and not re.search(
        r"\b(?:of|in|on|for|with|from|by|to|and|the)\b", text
    ):
        return "low"
    return "high"


def _acceptable(candidate: str) -> bool:
    """Cheap rejection of strings that cannot be a title at all."""
    if not candidate or len(candidate) < 8:
        return False
    if _BOILERPLATE.match(candidate) or _DOI_STAMP.match(candidate):
        return False
    if re.match(r"^(?:10\.\d{4,9}/\S+|https?://\S+|www\.\S+)$", candidate):
        return False
    if re.search(r"@\S+\.\S+", candidate):  # correspondence e-mail block
        return False
    if len(re.findall(r"[\d.,+-]", candidate)) > max(12, len(candidate) // 2):
        return False  # numeric tables / figure captions
    if not content_tokens(candidate) and not is_nonlatin(candidate):
        return False
    return True


def extract_title_candidates(text: str, limit: int = 12) -> list[TitleCandidate]:
    """Ranked candidate titles from the head of an extracted markdown paper.

    Only the first 12 000 characters are considered. The title always appears on
    the title page; text further down belongs to the body or the reference list,
    and matching a reference title would identify the wrong paper.

    Candidates are collected permissively and ranked, not filtered to one guess.
    PDF-to-markdown conversion promotes running headers, journal names and
    repository furniture to headings, and in the worst layouts the real title
    is plain prose underneath them. Scoring every candidate and keeping the best
    makes those layouts harmless.
    """
    head = strip_html((text or "")[:12000])
    if not head.strip():
        return []

    candidates: list[TitleCandidate] = []
    seen: set[str] = set()

    def add(raw: str, method: str, line_no: int) -> None:
        cleaned = clean_title_text(raw)
        if not _acceptable(cleaned):
            return
        key = normalize(cleaned)
        if not key or key in seen:
            return
        seen.add(key)
        candidates.append(TitleCandidate(cleaned, method, line_no, _plausibility(cleaned)))

    lines = head.splitlines()

    # 1. YAML frontmatter written by paper_agent: an extraction contract.
    if head.startswith("---"):
        end = head.find("\n---", 3)
        if end != -1:
            for line in head[3:end].splitlines():
                m = _FRONTMATTER_TITLE.match(line.strip())
                if m:
                    add(m.group(1).strip("\"'"), "frontmatter", 0)

    # 2. Explicit labels, 3. headings, 4. bold lines, and bare repository
    #    ``Title`` labels whose value continues on following cells.
    for index, line in enumerate(lines[:60]):
        stripped = line.strip()
        if not stripped:
            continue
        if _DOI_STAMP.match(stripped):
            continue
        m = _LABELLED_TITLE.match(stripped)
        if m:
            add(m.group(1), "labelled", index)
        elif stripped.strip("*: ").lower() in ("title", "article title"):
            continuation = " ".join(
                nxt.strip() for nxt in lines[index + 1 : index + 3] if nxt.strip() and not nxt.strip().endswith(":")
            )
            add(continuation, "labelled", index)
        m = _HEADING.match(line)
        if m:
            add(m.group(2), "heading", index)
        if stripped.startswith("**") and stripped.endswith("**"):
            inner = stripped.strip("*").strip()
            if not re.match(r"^(?:authors?|journal|year|doi|date|keywords?|received|accepted)\b", inner, re.IGNORECASE):
                add(inner, "bold_line", index)

    # 5. Plain prose lines. For files converted straight from a text layer the
    #    title is one or more bare lines, sometimes wrapped. Collection stops at
    #    the abstract, because text below it belongs to the body.
    stop = len(lines)
    for index, line in enumerate(lines[:80]):
        if _ABSTRACT_HEADING.match(line):
            stop = index
            break
    limit_line = min(stop, 50)
    plain_added = 0
    for index, line in enumerate(lines[:limit_line]):
        if plain_added >= 8:
            break
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "**DOI", "|", "<!--", "<")):
            continue
        if _HEADING.match(line) or _LABELLED_TITLE.match(stripped):
            continue
        add(stripped, "plain_line", index)
        plain_added += 1
        # A wrapped title continues onto the next line without punctuation.
        if not stripped.endswith((".", "?", "!", ":")) and index + 1 < len(lines):
            nxt = lines[index + 1].strip()
            if nxt and not _HEADING.match(lines[index + 1]) and not nxt.startswith(("#", "|", "<", "**")):
                add(f"{stripped} {nxt}", "plain_line", index)

    # Titles are frequently broken across consecutive short headings or lines
    # ("Biosynthesis of the" / "Iron-Molybdenum" / "Cofactor of Nitrogenase").
    # Each fragment alone scores far below any whole title, so adjacent short
    # fragments are also offered joined. Runs are limited to the title zone so
    # body text cannot be stitched into a spurious title.
    ordered = sorted((c for c in candidates if c.line_no < 35), key=lambda c: c.line_no)
    run: list[TitleCandidate] = []
    for cand in ordered:
        if run and cand.line_no - run[-1].line_no > 2:
            run = [cand]
        elif not run:
            run = [cand]
        else:
            run = run + [cand]
        if len(run) >= 2:
            joined = " ".join(c.text for c in run)
            if len(joined.split()) <= 45:
                add(joined, "merged", run[0].line_no)

    # Prefer likely titles, then the earliest occurrence of each.
    rank = {"frontmatter": 0, "labelled": 1, "heading": 2, "bold_line": 3, "plain_line": 4, "merged": 5}
    pri = {"high": 0, "low": 1}
    candidates.sort(key=lambda c: (pri[c.plausibility], rank[c.method], c.line_no))
    return candidates[:limit]


def is_nonlatin_script(text: str) -> bool:
    """Public alias used by callers that must skip script-mismatched comparisons."""
    return is_nonlatin(text)


def _containment(a: set[str], b: set[str]) -> float:
    """Fraction of the smaller token set present in the larger one.

    Containment, not Jaccard, because PDF extraction routinely truncates a
    subtitle that Crossref carries in full. The claim being tested is "these
    describe the same work", which survives one side being a prefix.
    """
    if not a or not b:
        return 0.0
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    return len(small & large) / len(small)


def title_similarity(a: str, b: str) -> float | None:
    """Score two titles as describing the same work, in [0, 1].

    Returns ``None`` when either side is non-Latin: character and token matching
    across scripts is not a meaningful test, and a low score would be an
    artefact of the script rather than evidence of a mismatch.
    """
    if not a or not b:
        return None
    if is_nonlatin(a) or is_nonlatin(b):
        return None
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return None
    ratio = SequenceMatcher(None, na, nb).ratio()
    ta, tb = content_tokens(a), content_tokens(b)
    if len(ta) >= 3 and len(tb) >= 3:
        return max(ratio, _containment(ta, tb))
    return ratio


def title_match_metrics(a: str, b: str) -> tuple[float | None, float | None]:
    """The two components of :func:`title_similarity`, separately.

    ``ratio`` is character-level and punishes inserted journal furniture;
    ``containment`` is token-level and rewards a title that survives truncation
    or OCR damage. A confirmation resting on a high character ratio alone, without
    token containment, is the shape of two different papers that share a topic and
    a vocabulary - so both are reported for auditing rather than collapsed.
    """
    if not a or not b or is_nonlatin(a) or is_nonlatin(b):
        return None, None
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return None, None
    ratio = SequenceMatcher(None, na, nb).ratio()
    ta, tb = content_tokens(a), content_tokens(b)
    containment = _containment(ta, tb) if len(ta) >= 3 and len(tb) >= 3 else None
    return ratio, containment


def token_overlap(a: str, b: str) -> float:
    """Fraction of A's identity-bearing tokens that appear in B.

    Kept because the existing filename audit uses this metric; manifest
    diagnostics stay comparable with that tool's verdicts.
    """
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta:
        return 0.0
    return len(ta & tb) / len(ta)


@dataclass(frozen=True)
class TitleMatch:
    """Best available comparison between a file's title page and a canonical title."""

    score: float | None
    candidate: TitleCandidate | None
    considered: int
    journal_excluded: int
    condemned_by_high_plausibility: bool


def match_title(
    candidates: list[TitleCandidate],
    canonical_title: str,
    journal: str = "",
    journal_floor: float = 0.85,
) -> TitleMatch:
    """Score every candidate against ``canonical_title`` and keep the best.

    Candidates that merely repeat the journal name are dropped first: a PDF page
    header renders the journal title exactly like an article heading, and those
    would otherwise dominate the candidate list of short-paper layouts.
    """
    if not canonical_title:
        return TitleMatch(None, None, 0, 0, False)

    usable: list[TitleCandidate] = []
    excluded = 0
    for cand in candidates:
        if journal:
            js = title_similarity(cand.text, journal)
            if js is not None and js >= journal_floor:
                excluded += 1
                continue
        usable.append(cand)

    best: TitleCandidate | None = None
    best_score: float | None = None
    for cand in usable:
        score = title_similarity(cand.text, canonical_title)
        if score is None:
            continue
        if best_score is None or score > best_score:
            best, best_score = cand, score

    condemned = best_score is not None and any(c.plausibility == "high" for c in usable)
    return TitleMatch(best_score, best, len(usable), excluded, condemned)


def fingerprint(title: str) -> str:
    """Stable grouping key for titles that carry no DOI."""
    tokens = sorted(content_tokens(title))
    return " ".join(tokens[:8]) if tokens else normalize(title)[:60]


def filename_title_from_slug(slug: str) -> str:
    """Reconstruct the title a corpus filename asserts, if it asserts one.

    Corpus naming is ``Author_Year_Title_words[_hash]`` for curated files and
    ``jit_key_year`` for just-in-time records. The second form encodes a request
    key, not a title, so it yields an empty string and callers treat the
    filename as carrying no identity claim.
    """
    from audit_corpus_labels import has_encoded_title  # local import: same package dir

    if not slug or not has_encoded_title(slug):
        return ""
    stem = re.sub(r"_[0-9a-f]{8,10}$", "", slug)
    stem = re.sub(r"^jit_", "", stem)
    parts = stem.split("_")
    if len(parts) < 3:
        return ""
    for index, part in enumerate(parts[1:], start=1):
        if re.fullmatch(r"(?:19|20)\d{2}", part):
            title = " ".join(parts[index + 1 :])
            return title.strip()
    return ""
