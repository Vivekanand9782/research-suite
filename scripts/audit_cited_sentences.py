#!/usr/bin/env python3
"""
audit_cited_sentences.py — Deterministic Sentence-Level Citation Census & Triage Engine (v3.2.0).

Tier-1 triage + Tier-2 adjudication loop (Two-Tier Mandate): this script NEVER
asserts terminal soundness verdicts. It risk-stratifies every sentence, attaches
evidence, and queues NEEDS_TIER2_* verdicts for LLM adjudication; terminal
verdicts (FLAWED_SOUNDNESS / SOUND_*) enter only via --apply-tier2 resolutions
with detection-source attribution.

Cite-then-ground protocol (fail-closed):
  1. Extract all paragraphs and sentences from manuscript (.docx or .md) preceding References.
  2. Protect genus abbreviations, decimals, Latin abbreviations, and initials.
  3. Catalog every cited sentence into a numbered census (1..N) with paragraph coordinates.
  4. Resolve each atomic in-text citation (surname + year) to its companion-bib entry (DOI + title).
  5. DOI liveness gate: the bib DOI must resolve via Crossref and its canonical title must match
     the bib title. Unresolvable DOIs fail; infrastructure errors defer to NEEDS_REVIEW.
  6. Evidence is retrieved ONLY from the cited paper's own local record (DOI, then title, then
     surname+year match). Corpus-wide keyword retrieval is prohibited.
  7. Stub cards (auto-generated synthesis placeholders) and abstract-only JIT records can never
     support VERIFIED; they cap at NEEDS_REVIEW.
  8. A sentence is VERIFIED only if every literature citation grounds in its own paper above the
     overlap bar, with the supporting passage quoted. Structural failures
     (missing bib, dead/mismatched DOI, no local source) are terminal UNGROUNDED.
     Lexical near-misses queue NEEDS_TIER2_WEAK_GROUNDING for LLM entailment review.
  9. Multi-Channel Fallback (optional): missing papers are retrieved via Crossref / Europe PMC and
     ingested as explicitly-marked abstract-only records.
  10. With --all-sentences, uncited sentences are risk-stratified: invariant rule
      hits queue NEEDS_TIER2_RULE_HIT, claim-bearing prose queues
      NEEDS_TIER2_UNCITED_CLAIM, and claim-free connective tissue is marked
      STRUCTURAL_LOW_RISK (explicitly NOT verified sound).

Usage:
  python3 scripts/audit_cited_sentences.py --manuscript path/to/doc.docx [--bib path/to/ref.bib] [--concise]
  python3 scripts/audit_cited_sentences.py --manuscript path/to/doc.md --save-census census.md --save-report report.md
  python3 scripts/audit_cited_sentences.py --manuscript doc.md --bib ref.bib --all-sentences --no-download --save-json triage.json
  python3 scripts/audit_cited_sentences.py --manuscript doc.md --bib ref.bib --all-sentences --apply-tier2 resolutions.json --save-json final.json
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
import urllib.request
import urllib.parse
import urllib.error
from pathlib import Path

# Set up workspace paths (skill-portable discovery: works from the workspace
# scripts/ dir and from any skill install; the corpus lives at the workspace
# root's research-wiki/raw/).
SCRIPT_DIR = Path(__file__).resolve().parent


def _get_workspace_root():
    """Locate the workspace root holding research-wiki/."""
    env_root = os.environ.get("ANTIGRAVITY_ROOT")
    if env_root and os.path.isdir(env_root):
        return Path(env_root)
    cli_db = os.environ.get("SCI_INTEGRITY_DB")
    if cli_db and Path(cli_db).exists():
        return Path(cli_db).resolve().parent.parent
    cur = Path(__file__).resolve().parent
    for p in [cur] + list(cur.parents):
        if (p / "research-wiki" / "raw" / "raw_passage_index.sqlite3").exists():
            return p
        if (p / ".git").exists() and (p / "research-wiki").exists():
            return p
    return SCRIPT_DIR.parent


WORKSPACE_ROOT = _get_workspace_root()
RAW_DIR = WORKSPACE_ROOT / "research-wiki" / "raw"
DB_PATH = RAW_DIR / "raw_passage_index.sqlite3"
DOWNLOADS_DIR = RAW_DIR / "papers" / "downloaded_pdfs"
_RESEARCH_WIKI_DIR = WORKSPACE_ROOT / "research-wiki"
if _RESEARCH_WIKI_DIR.is_dir() and str(_RESEARCH_WIKI_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_WIKI_DIR))

from research_retrieval import (  # noqa: E402
    _extract_doc_fidelity_meta,
    _load_fidelity_manifest,
    _normalize_flagged_pages,
    _parse_frontmatter,
    _sqlite_table_columns,
    _strip_page_markers,
    allows_fidelity_flag,
    build_fidelity_annotations,
    get_extraction_fidelity_policy,
)

# Load environment keys from .env
ENV_KEYS = {}
env_file = WORKSPACE_ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            ENV_KEYS[k.strip()] = v.strip().strip("'\"")


# ---------------------------------------------------------------------------
# 1. Sentence Tokenization & Citation Extraction
# ---------------------------------------------------------------------------

def protect_text(text: str) -> str:
    """Protect abbreviations, decimals, and Latin names from false sentence splits."""
    if not text:
        return ""
    t = text
    # Decimals: 3.14 -> 3__DEC__14
    t = re.sub(r'(\d+)\.(\d+)', r'\1__DEC__\2', t)
    
    # Common abbreviations
    abbrevs = [
        r'\bet\s+al\.', r'\be\.g\.', r'\bi\.e\.', r'\bcf\.', r'\bvs\.',
        r'\bFig\.', r'\bFigs\.', r'\bsp\.', r'\bspp\.', r'\bvar\.',
        r'\bsubsp\.', r'\bNo\.', r'\bca\.', r'\bapprox\.', r'\bDr\.',
        r'\bProf\.', r'\bRef\.', r'\bRefs\.', r'\bEq\.', r'\bEqs\.',
        r'\bp\.m\.', r'\ba\.m\.', r'\bvol\.', r'\bno\.', r'\bpp\.',
        r'\bcv\.', r'\bcvs\.', r'\baff\.', r'\bgen\.'
    ]
    for abb in abbrevs:
        t = re.sub(abb, lambda m: m.group(0).replace('.', '__DOT__'), t, flags=re.IGNORECASE)
        
    # Genus abbreviations: T. aestivum, O. sativa, Z. mays, A. brasilense, etc.
    t = re.sub(r'\b([A-Z])\.\s+([a-z]{3,})', r'\1__DOT__ \2', t)
    
    # Initials: J. K. Ladha, R. Dixon
    t = re.sub(r'\b([A-Z])\.\s+([A-Z])\.', r'\1__DOT__ \2__DOT__', t)
    t = re.sub(r'\b([A-Z])\.\s+([A-Z][a-z])', r'\1__DOT__ \2', t)
    
    return t


def split_sentences(text: str) -> list[str]:
    """Robust sentence splitting preserving academic notation."""
    if not text:
        return []
    protected = protect_text(text)
    raw_sents = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\"\'“‘\(])', protected)
    clean_sents = []
    for s in raw_sents:
        cleaned = s.replace('__DOT__', '.').replace('__DEC__', '.').strip()
        if cleaned:
            clean_sents.append(cleaned)
    return clean_sents


def extract_citations(sentence: str) -> list[str]:
    """Extract both parenthetical and narrative citations from a sentence."""
    cites = []
    # Parenthetical: (Author et al., 2020) or (Author, 2020; Author2, 2021)
    parens = re.findall(r'\([^)]*?\b(?:18\d\d|19\d\d|20\d\d)[a-z]?\b[^)]*?\)', sentence)
    for p in parens:
        # filter out pure date ranges e.g. (2026-2036)
        if re.search(r'[A-Za-z]', p) and not re.match(r'^\(\s*\d{4}\s*[-–—]\s*\d{4}\s*\)$', p):
            cites.append(p)
            
    # Narrative: Author et al. (2020) or Author (2020)
    narratives = re.findall(r'\b[A-Z][A-Za-z\-]+(?:\s+et\s+al\.|\s+and\s+[A-Z][A-Za-z\-]+|\s*,\s*[A-Z][A-Za-z\-]+)?\s*\(\s*(?:18\d\d|19\d\d|20\d\d)[a-z]?\s*\)', sentence)
    for n in narratives:
        cites.append(n)
        
    return list(dict.fromkeys(cites))


# ---------------------------------------------------------------------------
# 2. Document Ingestion (.docx and .md)
# ---------------------------------------------------------------------------

def parse_manuscript(path_str: str) -> list[dict]:
    """Parse manuscript into structured paragraph records preceding References."""
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Manuscript not found: {path_str}")
        
    paragraphs = []
    if p.suffix.lower() == ".docx":
        import docx
        doc = docx.Document(str(p))
        current_section = "Introduction"
        for i, para in enumerate(doc.paragraphs):
            txt = para.text.strip()
            if not txt:
                continue
            if txt.lower() in ("references", "bibliography") or para.style.name.lower().startswith("heading 1") and "reference" in txt.lower():
                break
            if para.style.name.startswith("Heading"):
                current_section = txt
                continue
            paragraphs.append({
                "para_num": i + 1,
                "section": current_section,
                "text": txt
            })
    else:
        text = p.read_text(encoding="utf-8")
        # Split at references
        ref_split = re.split(r'\n#+\s*(?:References|Bibliography)\b', text, flags=re.IGNORECASE)
        body = ref_split[0]
        current_section = "Introduction"
        raw_paras = [p.strip() for p in re.split(r'\n\s*\n', body) if p.strip()]
        for i, para in enumerate(raw_paras):
            if para.startswith("#"):
                current_section = para.lstrip("#").strip()
                continue
            paragraphs.append({
                "para_num": i + 1,
                "section": current_section,
                "text": para
            })
            
    return paragraphs


# ---------------------------------------------------------------------------
# 3. BibTeX Resolution & Multi-Channel Ingestion
# ---------------------------------------------------------------------------

def parse_bibtex(bib_path_str: str) -> dict:
    """Parse companion BibTeX file into a lookup dictionary.

    Splits on entry boundaries so single-line publisher imports cannot swallow the
    following multiline entry (a silent-drop bug in naive `@...\\n}` matching).
    """
    if not bib_path_str or not os.path.exists(bib_path_str):
        return {}
    bib_text = Path(bib_path_str).read_text(encoding="utf-8")
    entries = {}
    for chunk in re.split(r'(?m)^(?=@\w+\{)', bib_text):
        m = re.match(r'@(\w+)\{([^,]+),\s*(.*)', chunk.strip(), re.DOTALL)
        if not m:
            continue
        key = m.group(2).strip()
        body = m.group(3).strip()
        if body.endswith('}'):
            body = body[:-1]
        author_m = re.search(r'author\s*=\s*\{([^}]+)\}', body, re.IGNORECASE)
        year_m = re.search(r'year\s*=\s*\{?(\d{4})\}?', body, re.IGNORECASE)
        title_m = (re.search(r'title\s*=\s*\{\{(.*?)\}\}', body, re.IGNORECASE | re.DOTALL)
                   or re.search(r'title\s*=\s*\{([^{}]+)\}', body, re.IGNORECASE))
        doi_m = re.search(r'doi\s*=\s*\{([^}]+)\}', body, re.IGNORECASE)

        entries[key] = {
            "first_author": (author_m.group(1).split(',')[0].strip()) if author_m else "",
            "authors": author_m.group(1).strip() if author_m else "",
            "year": int(year_m.group(1)) if year_m else None,
            "title": (title_m.group(1).strip().strip('{}')) if title_m else "",
            "doi": doi_m.group(1).strip() if doi_m else ""
        }
    return entries


def fetch_missing_paper_crossref(doi: str, title: str) -> dict:
    """Fetch metadata and abstract via Crossref API."""
    if not doi:
        return {}
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
    headers = {"User-Agent": "Mozilla/5.0 (mailto:antigravity@research.org)"}
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            msg = data.get("message", {})
            clean_abs = re.sub(r'<[^>]+>', ' ', msg.get("abstract", "")).strip()
            authors = ", ".join([f"{a.get('family', '')} {a.get('given', '')}".strip() for a in msg.get("author", [])])
            year = None
            if msg.get("published", {}).get("date-parts"):
                year = msg["published"]["date-parts"][0][0]
            return {
                "title": msg.get("title", [title])[0] if msg.get("title") else title,
                "authors": authors,
                "year": year,
                "abstract": clean_abs,
                "doi": doi,
                "source": "crossref"
            }
    except Exception:
        return {}


def fetch_missing_paper_europepmc(query: str) -> dict:
    """Fetch open-access text or abstract from Europe PMC."""
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={urllib.parse.quote(query)}&format=json&resultType=core"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "antigravity-auditor/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            results = data.get("resultList", {}).get("result", [])
            if results:
                r = results[0]
                return {
                    "title": r.get("title", ""),
                    "authors": r.get("authorString", ""),
                    "year": int(r.get("pubYear")) if r.get("pubYear") else None,
                    "abstract": r.get("abstractText", ""),
                    "doi": r.get("doi", ""),
                    "source": "europe_pmc"
                }
    except Exception:
        return {}


def fetch_missing_paper_tavily(query: str) -> dict:
    """Fetch relevant text snippet via Tavily search API."""
    api_key = ENV_KEYS.get("TAVILY_API_KEY")
    if not api_key:
        return {}
    url = "https://api.tavily.com/search"
    payload = json.dumps({"api_key": api_key, "query": query, "max_results": 2}).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            results = data.get("results", [])
            if results:
                r = results[0]
                return {
                    "title": r.get("title", ""),
                    "abstract": r.get("content", ""),
                    "source": "tavily"
                }
    except Exception:
        return {}


def fetched_matches_request(fetched_title: str, requested_title: str, fetched_doi: str, requested_doi: str) -> bool:
    """Verify that fetched evidence actually belongs to the requested citation.

    The multi-channel fetchers (Europe PMC, Tavily) return the *first search
    hit*, not necessarily the paper that was asked for. Writing that hit under
    the requested citation's slug files a paper under a label it does not own,
    so every downstream citation resolves to the wrong source.

    Acceptance rules, in order:
      * a DOI that matches the requested DOI is conclusive;
      * a DOI that is present but differs from the requested DOI is a
        contradiction unless the titles clearly describe the same work;
      * without DOIs, the titles must agree on their content words.
    """
    f_title = (fetched_title or "").strip()
    r_title = (requested_title or "").strip()
    if not f_title:
        return False

    f_doi = (fetched_doi or "").strip().lower()
    r_doi = (requested_doi or "").strip().lower()
    if f_doi and r_doi:
        if f_doi == r_doi:
            return True
        # Different DOIs: only accept when the titles describe the same work.
        return jaccard(set(content_words(f_title)), set(content_words(r_title))) >= TITLE_MATCH_JACCARD

    if f_doi and not r_doi:
        # A concrete DOI that the request did not carry: trust the DOI, but
        # still require the title to be recognisably the same work.
        return jaccard(set(content_words(f_title)), set(content_words(r_title))) >= TITLE_MATCH_JACCARD

    return jaccard(set(content_words(f_title)), set(content_words(r_title))) >= TITLE_MATCH_JACCARD


def ingest_paper_to_local_rag(slug: str, title: str, authors: str, year: int, doi: str, content: str, db_conn: sqlite3.Connection, source_method: str = "jit_abstract_only", requested_title: str = "", requested_doi: str = ""):
    """Write paper markdown to disk and index in SQLite FTS5.

    v2 guard: JIT records are abstract-only evidence. They are NEVER marked DOI-verified and
    can only support NEEDS_REVIEW, never VERIFIED, so a citation cannot bootstrap itself.

    v3 guard: the record is written under the slug of the citation that was
    requested, so the content must belong to that citation. When
    ``requested_title``/``requested_doi`` are supplied and the fetched evidence
    does not match them, the write is aborted instead of filing the wrong paper
    under the requested label.
    """
    if requested_title and not fetched_matches_request(title, requested_title, doi, requested_doi):
        print(f"  [!] [JIT Guard] Refusing to file '{slug}': fetched evidence "
              f"(doi={doi or '[none]'}) does not match requested citation "
              f"(doi={requested_doi or '[none]'})")
        return False

    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target_md = DOWNLOADS_DIR / f"{slug}.md"

    first_author = authors.split()[0].replace(',', '') if authors else slug
    md_text = f"""# {title}

**Authors:** {authors}  
**Year:** {year if year else '[NOT REPORTED]'}  
**DOI:** {doi if doi else '[NOT REPORTED]'}  
**Source:** Autonomous Multi-Channel Ingestion  

## Abstract & Findings
{content}

## Notes
Indexed primary reference record for {slug} ({title}).
"""
    target_md.write_text(md_text, encoding="utf-8")
    
    cur = db_conn.cursor()
    cur.execute('''
        INSERT OR REPLACE INTO paper_metadata (slug, path, title, first_author, authors, year, journal, doi, doi_verified, source_method)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (slug, str(target_md), title, first_author, authors, year, "Auto-Ingested", doi, 0, source_method))

    cur.execute('''
        INSERT INTO passages (path, section, line_start, line_end, text)
        VALUES (?, ?, ?, ?, ?)
    ''', (str(target_md), "Abstract & Findings", 1, len(md_text.splitlines()), md_text))

    db_conn.commit()
    print(f"  [JIT Ingestion] Successfully indexed {slug} -> {target_md}")
    return True


# ---------------------------------------------------------------------------
# 4. Cite-Then-Ground Verification Engine (v2, fail-closed)
# ---------------------------------------------------------------------------

STUB_MARKER = "Structured Synthesis & Abstract Card"
MIN_EVIDENCE_CHARS = 2000
MIN_FULLTEXT_CHARS = 500
MIN_OVERLAP_DEFAULT = 6
TITLE_MATCH_JACCARD = 0.4
DOI_CACHE_NAME = "doi_liveness_cache.json"

CONTENT_STOPWORDS = frozenset({
    'that', 'with', 'from', 'this', 'have', 'were', 'been', 'their', 'which',
    'under', 'these', 'could', 'would', 'should', 'there', 'about', 'into',
    'such', 'than', 'them', 'then', 'also', 'across', 'between', 'through',
    'during', 'while', 'where', 'when', 'more', 'most', 'some', 'many',
    'using', 'within', 'without', 'including', 'however', 'although',
    'et', 'al', 'and', 'the', 'for', 'are',
})

NON_LIT_LEAD = re.compile(
    r'^\s*(?:Table|Figure|Figs?\.|Box|Gate|Pillar|Eqs?\.|Supplementary|Section|Sections|'
    r'Chapter|Directive|Resolution|Regulation|Article|Annex|Rules?|Phase|Stage|Part|'
    r'Model|Outgroup|COM\s*\(|CFR|EC\b|EU\b|\u00a7)\b', re.IGNORECASE)


LEGAL_INSTRUMENT = re.compile(
    r'\b(Directive|Resolution|Memorandum|Regulation|Decision|Decree|Guidelines?|'
    r'SOPs?|Protocol|Statute|CFR|Code\b|Office\s|Division\s+\d|Business\s+days)\b',
    re.IGNORECASE)


def strip_accents(s: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')


def normalize_tokens(s: str) -> list[str]:
    s = re.sub(r'<[^>]+>', ' ', s or '')
    s = s.lower().replace('-', ' ').replace('\u2010', ' ').replace('\u2011', ' ')
    return re.findall(r'[a-z0-9]+', s)


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def content_words(s: str) -> list[str]:
    """Content-bearing tokens: length>=4, plus short UPPERCASE acronyms and tokens with digits."""
    out = []
    for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]{2,}", s or ''):
        tl = t.lower()
        if tl in CONTENT_STOPWORDS:
            continue
        if len(tl) < 4 and not t.isupper() and not any(c.isdigit() for c in tl):
            continue
        out.append(tl)
    return out


def split_atomic_citations(cite_str: str) -> list[str]:
    s = (cite_str or '').strip()
    if s.startswith('(') and s.endswith(')'):
        s = s[1:-1]
    return [p.strip() for p in s.split(';') if p.strip()]


def is_non_literature_fragment(frag: str) -> bool:
    if NON_LIT_LEAD.match(frag or ''):
        return True
    if LEGAL_INSTRUMENT.search(frag or ''):
        return True
    if re.search(r'cutoff', frag or '', re.IGNORECASE):
        return True
    return False


def parse_atomic_fragments(frag: str) -> list:
    """Parse one atomic citation into surname candidates + every cited year.

    Expands comma-separated multi-year cites ('Zhong et al., 2019, 2020') into one
    entry per year so each cited paper is resolved. Returns [] if not parseable.
    """
    if not frag or is_non_literature_fragment(frag):
        return []
    years = re.findall(r'\b((?:19|20)\d\d)(?:[a-z])?\b', frag)
    if not years:
        return []
    y0 = re.search(r'\b(?:19|20)\d\d', frag)
    head = frag[:y0.start()]
    init_m = re.search(r'\b([A-Z])\.\s*(?=[A-Z\u00c0-\u017e])', head)
    initial = init_m.group(1) if init_m else None
    head = re.sub(r'\bet\s+al\.?', ' ', head, flags=re.IGNORECASE)
    head = re.sub(r'\b[A-Z]\.\s*', ' ', head)
    head = head.replace('&', ' ')
    head = re.sub(r'\band\b', ' ', head, flags=re.IGNORECASE)
    multi = re.findall(
        r"(?:van\s+den|van\s+der|von|de\s+la|Dalla|Di|Del)\s+[A-Z\u00c0-\u017e][A-Za-z\u00c0-\u017e'\-]*",
        head, flags=re.IGNORECASE)
    cands = re.findall(r"[A-Z\u00c0-\u017e][A-Za-z\u00c0-\u017e'\-]*", head)
    surnames = [s.strip() for s in (multi + cands) if len(s.strip()) >= 2]
    if not surnames:
        return []
    return [{'surnames': surnames, 'year': int(y), 'initial': initial, 'raw': frag}
            for y in dict.fromkeys(years)]


def parse_atomic_fragment(frag: str):
    """Backward-compatible single-parse: first year only. Prefer parse_atomic_fragments."""
    parsed = parse_atomic_fragments(frag)
    return parsed[0] if parsed else None


def bib_first_initial(authors: str):
    """First author's given-name initial from a bib authors string ('Yang, Wentao' -> 'W').
    Returns None when no given name is recorded (never exclude on missing data)."""
    if ',' not in (authors or ''):
        return None
    given = authors.split(',', 1)[1]
    m = re.search(r'[A-Za-z\u00c0-\u017e]', given)
    return m.group(0).upper() if m else None


def simple_stem(w: str) -> str:
    """Strip common English inflectional suffixes for morphological grounding parity."""
    wl = w.lower()
    for suff in ('ations', 'ation', 'tions', 'tion', 'ies', 'ing', 'ated', 'ed', 'es', 'ly', 's'):
        if wl.endswith(suff) and len(wl) - len(suff) >= 3:
            return wl[:-len(suff)]
    return wl


def overlap_passes(ov: int, n_words: int, min_overlap: int, is_jit: bool = False) -> bool:
    """Multi-tier deterministic grounding bar:
    1. Standard absolute overlap (ov >= min_overlap).
    2. Proportionate fallback for short/medium clauses:
       - ov >= 5 and n_words > 0 and (ov / n_words) >= 0.35
       - ov >= 4 and n_words > 0 and (ov / n_words) >= 0.45
       - ov >= 3 and n_words > 0 and (ov / n_words) >= 0.55
    3. Calibrated threshold for JIT / abstract-only evidence:
       - ov >= 4 and n_words > 0 and (ov / n_words) >= 0.28
       - ov >= 3 and n_words > 0 and (ov / n_words) >= 0.40
    """
    if ov >= min_overlap:
        return True
    if n_words > 0:
        if ov >= 5 and (ov / n_words) >= 0.35:
            return True
        if ov >= 4 and (ov / n_words) >= 0.45:
            return True
        if ov >= 3 and (ov / n_words) >= 0.55:
            return True
        if is_jit:
            if ov >= 4 and (ov / n_words) >= 0.28:
                return True
            if ov >= 3 and (ov / n_words) >= 0.40:
                return True
    return False


def surname_in_text(surname: str, text: str) -> bool:
    sn, tx = surname.lower(), (text or '').lower()
    if ' ' in sn.strip():
        return sn in tx or strip_accents(sn) in strip_accents(tx)
    toks = set(re.findall(r"[a-z\u00c0-\u017e'\-]+", tx))
    return sn in toks or strip_accents(sn) in {strip_accents(t) for t in toks}


def match_bib_entries(parsed: dict, bib_entries: dict) -> list[tuple]:
    """Match parsed citation to companion-bib entries by exact year + FIRST-AUTHOR surname.

    'X et al., Year' means X is first author: matching co-authors misattributes the
    citation to the wrong paper. May return several hits for a/b same-year siblings;
    the caller accepts grounding in any of them.
    """
    hits = []
    for key, b in (bib_entries or {}).items():
        if b.get('year') != parsed['year']:
            continue
        fa = b.get('first_author', '') or ''
        if not any(surname_in_text(sn, fa) for sn in parsed['surnames']):
            continue
        # Initial-aware disambiguation: 'Y. Yang' must not match 'W. Yang'.
        # Exclude only when both sides record an initial and they differ.
        want = (parsed.get('initial') or '').upper() or None
        got = bib_first_initial(b.get('authors', ''))
        if want and got and want != got:
            continue
        hits.append((key, b))
    return hits


def load_doi_cache() -> dict:
    p = RAW_DIR / DOI_CACHE_NAME
    try:
        if p.exists():
            return json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        pass
    return {}


def save_doi_cache(cache: dict):
    try:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        (RAW_DIR / DOI_CACHE_NAME).write_text(json.dumps(cache, indent=1), encoding='utf-8')
    except Exception:
        pass


def check_doi_liveness(doi: str, bib_title: str, cache: dict, online: bool = True):
    """Gate every DOI through live Crossref. Returns (status, canonical_title).

    LIVE: resolves and canonical title matches the bib title. MISMATCH: resolves but the
    title does not match (corrupted/chimeric reference). DEAD: HTTP 404 (phantom suspect).
    UNKNOWN: rate-limited or network failure (defers, never verifies). NOT_APPLICABLE: no DOI.
    """
    if not (doi or '').strip():
        return ('NOT_APPLICABLE', '')
    d = doi.strip().lower()
    hit = cache.get(d)
    if isinstance(hit, dict) and hit.get('status') in ('LIVE', 'DEAD', 'MISMATCH'):
        return (hit['status'], hit.get('title', ''))
    if not online:
        return ('SKIPPED', '')
    url = f"https://api.crossref.org/works/{urllib.parse.quote(d)}"
    headers = {"User-Agent": "antigravity-auditor/2.0 (mailto:antigravity@research.org)"}
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=12) as resp:
                msg = json.loads(resp.read().decode('utf-8')).get('message', {})
            title = (msg.get('title') or [''])[0]
            if jaccard(set(normalize_tokens(title)), set(normalize_tokens(bib_title))) >= TITLE_MATCH_JACCARD:
                cache[d] = {'status': 'LIVE', 'title': title}
                return ('LIVE', title)
            cache[d] = {'status': 'MISMATCH', 'title': title}
            return ('MISMATCH', title)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                cache[d] = {'status': 'DEAD', 'title': ''}
                return ('DEAD', '')
            time.sleep(3)
        except Exception:
            time.sleep(3)
    return ('UNKNOWN', '')


def resolve_record_path(path_str: str) -> Path:
    """Resolve a paper_metadata path, which is usually stored relative to research-wiki/."""
    p = Path(path_str or '')
    if p.is_absolute():
        return p
    for base in (WORKSPACE_ROOT / 'research-wiki', RAW_DIR, WORKSPACE_ROOT):
        if (base / p).exists():
            return base / p
    return WORKSPACE_ROOT / 'research-wiki' / p


_FILE_HEAD_CACHE: dict[str, tuple[str, set[str]]] = {}
_EVIDENCE_QUALITY_CACHE: dict[str, str] = {}


def evidence_quality(row: dict) -> str:
    """Classify a local record by content, not provenance: FULL (substantive text),
    JIT_ONLY (abstract/snippet-level), or STUB (auto-generated placeholder that must
    never verify). Web-scraped snippets are capped at JIT_ONLY whatever their length.
    Unresolved PDF extractions are likewise treated as STUB unless fidelity policy is off."""
    active_policy = get_extraction_fidelity_policy()
    sm = (row.get('source_method') or '')
    path_key = str(row.get('path') or '')
    head_txt = ''
    try:
        p = resolve_record_path(path_key) if path_key else None
        if p is not None and p.exists():
            with p.open('r', encoding='utf-8', errors='ignore') as fh:
                head_txt = fh.read(4096)
    except Exception:
        head_txt = ''
    if head_txt.lstrip().startswith('---'):
        fm = _parse_frontmatter(head_txt.lstrip())
        if active_policy != 'off' and str(fm.get('extraction_status') or '').strip().lower() == 'unresolved':
            return 'STUB'
    manifest = _load_fidelity_manifest(WORKSPACE_ROOT / 'research-wiki')
    manifest_meta = _extract_doc_fidelity_meta(
        raw_path=path_key,
        manifest=manifest,
        extra_keys=(str(row.get('slug') or ''),),
    )
    if active_policy != 'off' and manifest_meta['extraction_status'] == 'unresolved':
        return 'STUB'

    if sm in ('verified_full_record', 'full_text_pdf'):
        return 'FULL'
    if path_key in _EVIDENCE_QUALITY_CACHE:
        return _EVIDENCE_QUALITY_CACHE[path_key]
    try:
        p = resolve_record_path(path_key)
        txt = p.read_text(encoding='utf-8', errors='ignore') if p.exists() else ''
    except Exception:
        txt = ''
    if STUB_MARKER in txt:
        body = txt.split('---', 1)[-1] if '---' in txt else txt
        if len(body) < 1000 and not sm.startswith('verified'):
            res = 'STUB'
            _EVIDENCE_QUALITY_CACHE[path_key] = res
            return res
    if sm == 'jit_web_snippet':
        res = 'JIT_ONLY'
    elif len(txt) >= MIN_EVIDENCE_CHARS:
        res = 'FULL'
    elif len(txt) >= MIN_FULLTEXT_CHARS and not sm.startswith('jit_'):
        res = 'FULL'
    else:
        res = 'JIT_ONLY'
    _EVIDENCE_QUALITY_CACHE[path_key] = res
    return res


HEAD_VERIFY_CHARS = 8000


def get_cached_file_head(path_str: str) -> tuple[str, set[str]]:
    """Returns (head_text, set_of_content_words_in_head) cached."""
    path_key = str(path_str or '')
    if path_key in _FILE_HEAD_CACHE:
        return _FILE_HEAD_CACHE[path_key]
    try:
        p = resolve_record_path(path_key)
        head = p.read_text(encoding='utf-8', errors='ignore')[:HEAD_VERIFY_CHARS] if p.exists() else ''
    except Exception:
        head = ''
    cwords = set(content_words(head)) if head else set()
    _FILE_HEAD_CACHE[path_key] = (head, cwords)
    return (head, cwords)


def candidate_file_agrees(path_str: str, bib: dict) -> bool:
    """Content-anchored identity: the candidate FILE's own head must agree with the bib
    record (its DOI or its title). Metadata-only agreement is the poison vector:
    ingest occasionally attaches a cited DOI — sometimes with a full cited title and
    same-surname author — to a file containing a different paper (luo_2026 rice-file
    and sharma_2025 wheat-file incidents, both false-VERIFIED). Honest full-text
    files carry their own title/authors/DOI in the first kilobytes, so requiring
    head agreement vetoes wrong-file candidates without hurting real matches."""
    head, head_cwords = get_cached_file_head(path_str)
    if not head:
        return False
    hl = head.lower()
    bdoi = (bib.get('doi') or '').strip().lower().rstrip('/').split('#')[0]
    if bdoi and bdoi in hl:
        return True
    btw = set(content_words(bib.get('title') or ''))
    if not btw:
        return False
    matched = btw & head_cwords
    if len(matched) < 3 or len(matched) / len(btw) < 0.5:
        return False
    bfa = (bib.get('first_author') or '').split()[0] if bib.get('first_author') else ''
    return bool(bfa) and surname_in_text(bfa, head)


def find_local_evidence(bib: dict, db_rows: list[dict]) -> list[dict]:
    """Locate the cited paper's OWN local record: DOI exact match, else title match, else
    surname+year fallback. DOI/title matches additionally require content-anchored
    identity (candidate_file_agrees). Stub records are excluded; nothing else in the
    corpus qualifies."""
    out = []
    bdoi = (bib.get('doi') or '').strip().lower().rstrip('/').split('#')[0]
    btitle = set(normalize_tokens(bib.get('title') or ''))
    byear = str(bib.get('year') or '')
    bfa = (bib.get('first_author') or '').split()[0] if bib.get('first_author') else ''
    for r in db_rows:
        score = 0
        rdoi = (r.get('doi') or '').strip().lower().rstrip('/').split('#')[0]
        if '/' in rdoi and rdoi.count('/') > 1:
            parts = rdoi.split('/')
            if len(parts) >= 3 and parts[-1].isdigit():
                rdoi = f"{parts[0]}/{parts[1]}"
        rt = set(normalize_tokens(r.get('title') or ''))
        if bdoi and rdoi and bdoi == rdoi:
            # A DOI match must ALSO agree on title or on first-author+year: local rows
            # occasionally carry a misassigned DOI from ingestion (poisoned row) or a
            # truncated/generic title. DOI + different author => poison, skip (fail-closed).
            # Same-surname+year is NOT enough (luo_2026/sharma_2025: right DOI on the
            # wrong file): the file's own head must agree with the bib record.
            title_ok = btitle and rt and jaccard(btitle, rt) >= 0.3
            auth_ok = (byear and str(r.get('year') or '') == byear and bfa
                       and surname_in_text(bfa, r.get('first_author', '') or ''))
            if (title_ok or auth_ok) and candidate_file_agrees(r.get('path'), bib):
                score = 100
            elif candidate_file_agrees(r.get('path'), bib):
                score = 90
            else:
                continue
        else:
            # Title fallback also requires first-author agreement: generic review titles
            # ('... genome editing ... plants') collide across unrelated papers.
            # The file head must agree too: row titles can be copied onto wrong files.
            if (btitle and rt and jaccard(btitle, rt) >= 0.6 and bfa
                    and surname_in_text(bfa, r.get('first_author', '') or '')
                    and candidate_file_agrees(r.get('path'), bib)):
                score = 50
            elif (bfa and surname_in_text(bfa, r.get('first_author', '') or '')
                    and candidate_file_agrees(r.get('path'), bib)
                    and byear and str(r.get('year') or '') == byear):
                # Surname + file-content agreement, same year: same paper with weak
                # row metadata (e.g. preprint file cited by its published DOI).
                # Year is required: without it, same-surname files from other years
                # match (hu_2023 files for a Hu 2025 cite).
                score = 80
            elif byear and str(r.get('year') or '') == byear and bfa and surname_in_text(
                    bfa, f"{r.get('first_author', '')} {r.get('title', '')}"):
                score = 10
        if not score:
            continue
        q = evidence_quality(r)
        if q == 'STUB':
            continue
        out.append({'path': r.get('path'), 'slug': r.get('slug'), 'quality': q, 'score': score})
    out.sort(key=lambda d: d['score'], reverse=True)
    return out


def _doc_fidelity_for_audit_path(conn: sqlite3.Connection, path_str: str) -> dict:
    """Resolve extraction fidelity metadata for an audit path from raw_documents/manifest."""
    d_cols = _sqlite_table_columns(conn, 'raw_documents')
    sql_fm = {}
    if {'extraction_status', 'extraction_pdf_path', 'extraction_flagged_pages', 'extraction_flag_reasons'} <= d_cols:
        try:
            row = conn.execute(
                'SELECT extraction_status, extraction_pdf_path, extraction_flagged_pages, extraction_flag_reasons '
                'FROM raw_documents WHERE path = ?',
                (path_str,),
            ).fetchone()
            if row is not None:
                sql_fm = {
                    'extraction_status': row[0],
                    'extraction_pdf_path': row[1],
                    'extraction_flagged_pages': row[2],
                    'extraction_flag_reasons': row[3],
                }
        except Exception:
            sql_fm = {}
    manifest = _load_fidelity_manifest(WORKSPACE_ROOT / 'research-wiki')
    return _extract_doc_fidelity_meta(
        raw_path=path_str,
        frontmatter=sql_fm,
        manifest=manifest,
        extra_keys=(Path(path_str).stem,),
    )


def ground_sentence_in_paths(conn: sqlite3.Connection, sentence: str, paths: list[str]):
    """Best content-word overlap (exact + morphological stem) between the sentence and clean passages of the given paths only.
    Returns (overlap_count, path, snippet)."""
    swords = set(content_words(sentence))
    if not swords or not paths:
        return (0, '', '')
    active_policy = get_extraction_fidelity_policy()
    p_cols = _sqlite_table_columns(conn, 'passages')
    has_p_fidelity = 'fidelity_flag' in p_cols
    best = (0, '', '')
    for p in paths:
        doc_fidelity = _doc_fidelity_for_audit_path(conn, p)
        if not allows_fidelity_flag('', doc_status=doc_fidelity['extraction_status'], policy=active_policy):
            continue
        try:
            if has_p_fidelity:
                rows = conn.execute(
                    'SELECT text, fidelity_flag FROM passages WHERE path = ?',
                    (p,),
                ).fetchall()
            else:
                rows = [(r[0], '') for r in conn.execute('SELECT text FROM passages WHERE path = ?', (p,)).fetchall()]
        except Exception:
            continue
        for ptext, pflag in rows:
            cleaned_text = _strip_page_markers(ptext or '')
            # Sentence grounding rejects unresolved passages always and rejects
            # low_fidelity passages when policy != 'off'.
            if not allows_fidelity_flag(
                pflag,
                doc_status=doc_fidelity['extraction_status'],
                text=cleaned_text,
                policy='strict' if active_policy != 'off' else 'off',
            ):
                continue
            # Token-set matching (NOT substring): 'rice' must not match 'price'.
            # Stem fallback is symmetric on both sides for inflection recall.
            ptoks = set(content_words(cleaned_text))
            if not ptoks:
                continue
            pstems = {simple_stem(t) for t in ptoks}
            ov = 0
            for w in swords:
                if w in ptoks:
                    ov += 1
                    continue
                st = simple_stem(w)
                if len(st) >= 3 and st in pstems:
                    ov += 1
            if ov > best[0]:
                snippet = re.sub(r'\s+', ' ', cleaned_text).strip()[:220]
                best = (ov, p, snippet)
    return best


def adjudicate_citation(conn, parsed, bib_entries, db_rows, doi_cache, online, min_overlap):
    """Adjudicate ONE atomic citation. Returns a dict with status and provenance.

    OK: bib + live DOI + full-text grounding above the bar. Anything else names its failure.
    """
    cite_label = parsed['raw'][:60]
    bib_hits = match_bib_entries(parsed, bib_entries)
    if not bib_hits:
        return {'status': 'MISSING_BIB', 'label': cite_label,
                'note': 'in-text citation has no companion-bib entry'}
    # Prefer the bib hit whose canonical record best supports verification.
    best, best_key = None, None
    for key, b in bib_hits:
        doi_status, canon_title = check_doi_liveness(b.get('doi', ''), b.get('title', ''), doi_cache, online)
        ev = find_local_evidence(b, db_rows)
        full = [e for e in ev if e['quality'] == 'FULL']
        jit = [e for e in ev if e['quality'] == 'JIT_ONLY']
        if doi_status == 'DEAD':
            cand = {'rank': 0, 'status': 'DOI_DEAD', 'note': f"DOI {b.get('doi')} does not resolve (phantom suspect)"}
        elif doi_status == 'MISMATCH':
            cand = {'rank': 1, 'status': 'DOI_MISMATCH',
                    'note': f"bib metadata does not match canonical record '{canon_title[:80]}'"}
        elif not ev:
            cand = {'rank': 2, 'status': 'NO_SOURCE', 'note': 'cited paper has no local record (stub or absent)'}
        elif not full:
            cand = {'rank': 5, 'status': 'DOI_OK' if doi_status == 'LIVE' else 'DOI_UNKNOWN',
                    'note': f"abstract-level record ({jit[0]['slug']})"}
            cand['paths'] = [e['path'] for e in jit]
            cand['tier'] = max(e['score'] for e in jit)
            cand['is_jit'] = True
        elif doi_status in ('UNKNOWN', 'SKIPPED'):
            cand = {'rank': 6, 'status': 'DOI_UNKNOWN',
                    'note': 'DOI liveness unconfirmed (offline or rate-limited)'}
            cand['paths'] = [e['path'] for e in full]
            cand['tier'] = max(e['score'] for e in full)
        else:
            cand = {'rank': 9, 'status': 'DOI_OK', 'note': ''}
            cand['paths'] = [e['path'] for e in full]
            cand['tier'] = max(e['score'] for e in full)
        cand.update({'bib_key': key, 'bib': b, 'doi_status': doi_status})
        if best is None or cand['rank'] > best['rank']:
            best, best_key = cand, key
    if best['status'] in ('DOI_OK', 'DOI_UNKNOWN'):
        ov, path, snippet = ground_sentence_in_paths(conn, CURRENT_SENTENCE[0], best.get('paths', []))
        n_words = len(set(content_words(CURRENT_SENTENCE[0])))
        best.update({'overlap': ov, 'evidence_path': path, 'snippet': snippet})
        fidelity_path = path or (best.get('paths') or [''])[0]
        if fidelity_path:
            dfm = _doc_fidelity_for_audit_path(conn, fidelity_path)
            ann, _ = build_fidelity_annotations(
                doc_status=dfm['extraction_status'],
                pdf_path=dfm['extraction_pdf_path'],
                flagged_pages=dfm['extraction_flagged_pages'],
                flag_reasons=dfm['extraction_flag_reasons'],
            )
            if ann['extraction_warning']:
                best['extraction_warning'] = ann['extraction_warning']
        # Quality-based, not path-based: substantive text in a jit_ file may verify
        # (content over provenance); abstract-level evidence never may (v2 guard).
        is_jit = best.get('is_jit', False)
        if not overlap_passes(ov, n_words, min_overlap, is_jit=is_jit):
            best['status'] = 'WEAK_MATCH'
            warn_suffix = f" ({best['extraction_warning']})" if best.get('extraction_warning') else ''
            best['note'] = (f"best same-paper overlap {ov}/{n_words} below bar "
                            f"in {Path(path).name if path else 'no passage'}{warn_suffix}")
        elif best.get('tier', 0) < 50:
            # Surname+year-only identity (no DOI/title agreement): common surnames
            # collide across same-year papers, so this can never verify outright.
            best['status'] = 'WEAK_IDENTITY'
            best['note'] = (f"paper identity by surname+year only ({Path(path).name if path else 'no file'}); "
                            f"confirm it is the cited paper")
        elif best['status'] == 'DOI_OK' or (best['status'] == 'DOI_UNKNOWN' and not online):
            if is_jit:
                # v2 guard: abstract-level evidence caps at JIT_ONLY even when
                # overlap passes — matches may come from the auto-generated
                # header rather than paper content. Full text required.
                best['status'] = 'JIT_ONLY'
                best['note'] = (f"abstract-level record only "
                                f"({Path(path).name if path else 'no file'}); overlap {ov}/{n_words}")
            else:
                best['status'] = 'OK'
    best['label'] = cite_label
    return best


# Bound per sentence during the audit loop (avoids threading connection state through helpers).
CURRENT_SENTENCE = ['']


HARD_UNGROUNDED = {'MISSING_BIB', 'DOI_DEAD', 'DOI_MISMATCH', 'NO_SOURCE'}
SOFT_STATUSES = {'DOI_UNKNOWN', 'JIT_ONLY', 'WEAK_IDENTITY', 'WEAK_MATCH'}
UNGROUNDED_WINS = HARD_UNGROUNDED


def combine_sentence_verdict(details: list[dict]) -> tuple[str, str]:
    """Combine per-leg verdicts into one sentence verdict. FAIL-CLOSED: a
    multi-source sentence must ground in ALL cited sources — one failing leg
    fails the sentence and names the culprit. A single OK leg never rescues
    weak legs (no multi-cite bailout). Sentences without literature legs are
    NEEDS_REVIEW (statutory/regulatory prose is Tier-2 territory)."""
    if not details:
        return ("NEEDS_REVIEW", "no literature citations (statutory/cross-reference only)")
    bad = [d for d in details if d['status'] in UNGROUNDED_WINS]
    if bad:
        first = bad[0]
        return ("UNGROUNDED", f"{first['label']} -> {first['status']}: {first['note']}")
    weak = [d for d in details if d['status'] == 'WEAK_MATCH']
    if weak:
        first = weak[0]
        return ("NEEDS_TIER2_WEAK_GROUNDING", f"{first['label']} -> {first['status']}: {first['note']}")
    soft = [d for d in details if d['status'] in SOFT_STATUSES and d['status'] != 'WEAK_MATCH']
    if soft:
        first = soft[0]
        return ("NEEDS_REVIEW", f"{first['label']} -> {first['status']}: {first['note']}")
    parts = []
    for d in details:
        ev = Path(d.get('evidence_path', '')).name
        parts.append(f"{d['label']} -> {ev} (overlap {d.get('overlap', 0)}): "
                     f"\u201c{(d.get('snippet') or '')[:140]}\u201d")
    return ("VERIFIED", " | ".join(parts))


# ---------------------------------------------------------------------------
# 5. Sentence Claim Verification Engine
# ---------------------------------------------------------------------------

def audit_sentence_soundness(sentence: str) -> list[dict]:
    """Audit sentence for biological, cytogenetic, and quantitative genetics soundness (Rule 24).
    
    Tier-1 deterministic filter with negation and mention-vs-use guards.
    Emits candidate rule hits for Tier-2 cognitive adjudication.
    """
    issues = []
    s = sentence.strip()

    def check_negation(preceding_text: str, hit_text: str) -> bool:
        clause = re.split(r'[,;:\(\)]', preceding_text)[-1]
        combo = f"{clause} {hit_text}"
        neg_m = re.search(r'\b(?:not|never|neither|no|fails?\s+to|does\s+not|did\s+not|cannot|without|unlike|rather\s+than|instead\s+of|eliminate|eliminates|eliminating)\b', combo, re.IGNORECASE)
        return bool(neg_m)

    # 1. Breeding Timeline Invariant
    duration_pat = r'(?:over\s+a\s+decade|a\s+decade|decades?|(?:(?:[7-9]|\d{2})\s*(?:[-–—]|to)\s*\d{1,2}|(?:[7-9]|\d{2}))\s*(?:years?|yrs?))'
    timeline_pat = rf'\b{duration_pat}\s*(?:per|\/)\s*(?:\w+\s+){{0,4}}(?:cycles?|generation\s+interval)\b'
    timeline_m = re.search(timeline_pat, s, re.IGNORECASE)
    if timeline_m:
        matched_str = timeline_m.group(0)
        # Exclude correct phrases if 'cultivar release' or 'commercial release'
        if not re.search(r'\b(?:commercial|cultivar|variety|release)\b', matched_str, re.IGNORECASE):
            preceding = s[:timeline_m.start()]
            is_neg = check_negation(preceding, matched_str)
            issues.append({
                "rule": "RULE_24_BREEDING_TIMELINE_CONFLATION",
                "severity": "TRIAGE",
                "matched": matched_str,
                "message": "Terminological conflation: Conflates breeding cycle / generation interval L (1-3 yrs) with varietal release pipeline (10-15 yrs). Replace 'per cycle' with 'per commercial cultivar release'.",
                "negation_suspect": is_neg,
            })

    # 2. DELLA Role Invariant
    della_pat = r'\b(?:DELLA|GAI|RGA|RGL[123])\b[^.!?]*?\b(?:transcription\s+factor|TF)s?\b'
    della_rev_pat = r'\b(?:transcription\s+factor|TF)s?\b[^.!?]*?\b(?:DELLA|GAI|RGA|RGL[123])\b'
    m_della = re.search(della_pat, s, re.IGNORECASE) or re.search(della_rev_pat, s, re.IGNORECASE)
    if m_della:
        matched_str = m_della.group(0)
        preceding = s[:m_della.start()]
        is_neg = (
            check_negation(preceding, matched_str) or
            bool(re.search(r'\b(?:coregulator|repressor|co-regulator)\b', s, re.IGNORECASE))
        )
        issues.append({
            "rule": "RULE_24_ROLE_INVARIANT_DELLA",
            "severity": "TRIAGE",
            "matched": "DELLA as transcription factor",
            "message": "Role invariant failure: DELLA proteins (GAI, RGA, RGL1-3) are transcriptional coregulators/repressors lacking canonical DNA-binding domains, never transcription factors.",
            "negation_suspect": is_neg,
        })

    # 3. MFT / TaMFT / TaPHS1 Role Invariant
    mft_pat = r'\b(?:MFT|TaMFT|TaPHS1)\b[^.!?]*?\b(?:transcription\s+factor|TF)s?\b'
    mft_rev_pat = r'\b(?:transcription\s+factor|TF)s?\b[^.!?]*?\b(?:MFT|TaMFT|TaPHS1)\b'
    m_mft = re.search(mft_pat, s, re.IGNORECASE) or re.search(mft_rev_pat, s, re.IGNORECASE)
    if m_mft:
        matched_str = m_mft.group(0)
        preceding = s[:m_mft.start()]
        is_neg = (
            check_negation(preceding, matched_str) or
            bool(re.search(r'\b(?:PEBP|signaling|phosphatidylethanolamine)\b', s, re.IGNORECASE))
        )
        issues.append({
            "rule": "RULE_24_ROLE_INVARIANT_MFT",
            "severity": "TRIAGE",
            "matched": "MFT as transcription factor",
            "message": "Role invariant failure: MFT/TaMFT/TaPHS1 are PEBP-family signaling regulators, never transcription factors.",
            "negation_suspect": is_neg,
        })

    # 4. Cassava Ploidy Invariant
    cass_pat = r'\bcassava\b[^.!?]*?\b(?:polysomic\s+polyploid|polysomic\s+inheritance)\b'
    m_cass = re.search(cass_pat, s, re.IGNORECASE)
    if m_cass:
        matched_str = m_cass.group(0)
        preceding = s[:m_cass.start()]
        is_neg = check_negation(preceding, matched_str) or bool(re.search(r'\b(?:functional\s+diploid|disomic)\b', s, re.IGNORECASE))
        issues.append({
            "rule": "RULE_24_CASSAVA_PLOIDY",
            "severity": "TRIAGE",
            "matched": "cassava as polysomic polyploid",
            "message": "Cytogenetic error: Cassava is a functional diploid (2n=2x=36) with paleopolyploid ancestry, not a polysomic polyploid.",
            "negation_suspect": is_neg,
        })

    # 5. RNP Transgenic Conflation
    rnp_pat = r'\b(?:RNP|ribonucleoprotein)s?\s+[^.!?]*?\b(?:undergo|lead\s+to|cause)\s+transgenic\s+insertion\b'
    rnp_direct = r'\b(?:RNP|ribonucleoprotein)s?\s+(?:transgenesis|transgenic\s+integration|transgenic\s+insertion)\b'
    m_rnp = re.search(rnp_direct, s, re.IGNORECASE) or re.search(rnp_pat, s, re.IGNORECASE)
    if m_rnp:
        matched_str = m_rnp.group(0)
        preceding = s[:m_rnp.start()]
        is_neg = check_negation(preceding, matched_str)
        issues.append({
            "rule": "RULE_24_RNP_TRANSGENIC_CONFLATION",
            "severity": "TRIAGE",
            "matched": "RNP transgenic insertion",
            "message": "Conceptual error: Pre-assembled RNPs contain zero recombinant DNA substrates and cannot undergo transgenic insertion.",
            "negation_suspect": is_neg,
        })

    return issues


# Claim-signal lexicon for uncited-sentence triage (recall-oriented: a hit
# queues Tier-2 review, never asserts anything about truth).
_CLAIM_VERB_STEMS = (
    "induc", "promot", "suppress", "overexpress", "requir", "caus", "encod",
    "regulat", "mediat", "confer", "demonstrat", "reveal", "confirm",
    "establish", "reduc", "increas", "enhanc", "trigger", "activat",
    "inhibit", "bind", "cleav", "edit", "disrupt", "generat",
)
_CLAIM_NOUNS = (
    "efficiency", "embryogenesis", "transformation", "regeneration",
    "recalcitrant", "translocation", "replicon", "dosage", "haplotype",
    "effector",
)
_CLAIM_VERB_RE = re.compile(
    r"\b(?:" + "|".join(_CLAIM_VERB_STEMS) + r")[a-z]*\b"
    r"|\b(?:" + "|".join(_CLAIM_NOUNS) + r")s?\b",
    re.IGNORECASE)
_CLAIM_QUANT_RE = re.compile(
    r"\b\d[\d,]*\s*%|\$\d+|[≥≤]\s*\d+|\b\d[\d,]*\s*(?:×|x)\b"
    r"|\b\d[\d,]*\s*(?:kb|bp|mb|gb|pb|tb|cm|mm|µm|nm|pm|mg|µg|ug|ng|kg|ml|µl"
    r"|mmol|mM|°c|dpi|fold|percent)\b|\bpercent\b",
    re.IGNORECASE)
_ENTITY_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’\-]{1,}")
_STRIP_CHARS = "'’\"().,;:"


def _is_entity_token(tok: str) -> bool:
    """Gene/organism-symbol-like token: internal cap (StBEL5, FreeBayes),
    symbol with digit (Cas9, TAL20), or acronym entity (TRV, UTR).
    Title-Case words (Table) and short cross-refs (S2, T1) excluded."""
    t = tok.strip(_STRIP_CHARS)
    if len(t) < 3 or not re.search(r"[A-Za-z]", t):
        return False
    if re.search(r"[a-z][A-Z]", t):
        return True
    if any(c.isdigit() for c in t):
        return True
    return t.isupper()


def uncited_claim_signals(s: str) -> list[str]:
    """Deterministic claim-signal scan for uncited sentences (Tier-1 triage).
    Returns human-readable signal descriptors; empty means no claim detected."""
    signals = []
    m = _CLAIM_QUANT_RE.search(s)
    if m:
        signals.append(f"quant:{m.group(0).strip()[:24]}")
    m = _CLAIM_VERB_RE.search(s)
    if m:
        signals.append(f"claim-verb:{m.group(0).strip()[:24]}")
    for tok in sorted(set(_ENTITY_TOKEN_RE.findall(s))):
        if _is_entity_token(tok):
            signals.append(f"entity:{tok.strip(_STRIP_CHARS)[:24]}")
            if len(signals) >= 6:
                break
    return signals


def triage_uncited_sentence(sentence: str, soundness_issues: list[dict]) -> tuple[str, str, str]:
    """Triage uncited sentences into risk tiers rather than defaulting to sound.
    Returns (verdict, reason, triage_source)."""
    if soundness_issues:
        first = soundness_issues[0]
        return ("NEEDS_TIER2_RULE_HIT", f"Matches {first['rule']}: {first['message']}", "tier1:rule")

    s_clean = sentence.strip()
    if len(s_clean) <= 5 or s_clean.lower() in ("authors:", "1.", "2.", "3.", "4.", "5."):
        return ("METADATA_OR_MARKER", "Front matter or structural enumeration marker", "tier1:structural")

    if any(r in s_clean for r in ("7 CFR", "Directive 2001/18/EC", "Regulation (EU)", "Office Memorandum", "Precision Breeding Act")):
        return ("NEEDS_TIER2_STATUTE",
                "Statutory/jurisdictional provision statement (Tier-1 keyword match only); "
                "gazette text verification required at Tier-2.",
                "tier1:statute")

    active_rules = "RULE_24_BREEDING_TIMELINE_CONFLATION, RULE_24_ROLE_INVARIANT_DELLA, RULE_24_ROLE_INVARIANT_MFT, RULE_24_CASSAVA_PLOIDY, RULE_24_RNP_TRANSGENIC_CONFLATION"

    signals = uncited_claim_signals(s_clean)
    if signals:
        return ("NEEDS_TIER2_UNCITED_CLAIM",
                f"Uncited claim-bearing sentence (Tier-1 signals: {', '.join(signals)}); "
                f"evaluated against active rules ({active_rules}); requires Tier-2 review.",
                "tier1:heuristic")

    return ("STRUCTURAL_LOW_RISK",
            f"Connective/structural narrative; evaluated against active rules ({active_rules}); NOT verified sound, low empirical risk.",
            "tier1:heuristic")


def apply_soundness_override(prior_verdict: str, prior_reason: str, soundness_issues: list[dict]) -> tuple[str, str, str]:
    """Override prior verdict when soundness issues are detected, preserving grounding context."""
    flaw_msgs = " | ".join(i["message"] for i in soundness_issues)
    reason = f"{flaw_msgs} [Prior grounding: {prior_verdict} - {prior_reason}]"
    return ("NEEDS_TIER2_RULE_HIT", reason, "tier1:rule")


def apply_tier2_resolutions(rows: list[dict], resolutions: dict[str, dict]) -> int:
    """Apply Tier-2 LLM adjudications to sentence rows with source attribution."""
    id_map = {str(r.get("id")): r for r in rows}
    for k in resolutions:
        if k not in id_map:
            raise ValueError(f"Resolution key {k} not found in manuscript rows")
    applied = 0
    for k, res in resolutions.items():
        row = id_map[k]
        row["prior_triage"] = row.get("verdict")
        row["verdict"] = res["verdict"]
        row["reason"] = res["reason"]
        row["triage_source"] = "tier2:llm"
        applied += 1
    return applied


def looks_acronym_only(frag: str, year_start: int) -> bool:
    head = frag[:year_start]
    if re.search(r'\bet\s+al\b', frag, re.IGNORECASE):
        return False
    return bool(head.strip()) and bool(re.fullmatch(r'[\sA-Z\./&\-]+', head))


def run_sentence_audit(manuscript_path: str, bib_path: str = None, auto_download: bool = True,
                       online: bool = True, min_overlap: int = MIN_OVERLAP_DEFAULT,
                       all_sentences: bool = False, db_path: str = None):
    """Execute complete sentence census, Tier-1 triage, and cite-then-ground verification."""
    global DB_PATH
    if db_path:
        DB_PATH = Path(db_path)
    print("=" * 75)
    print("🔬 ANTIGRAVITY SENTENCE CENSUS & TRIAGE ENGINE (v3.2: Tier-1 triage; Tier-2 adjudication required)")
    print(f"Manuscript: {manuscript_path}")
    print(f"Mode: {'100% ALL SENTENCES (Rule 24 Soundness + Grounding)' if all_sentences else 'Cited Sentences Only'}")
    print("=" * 75)
    
    # 1. Parse paragraphs
    paragraphs = parse_manuscript(manuscript_path)
    print(f"Parsed {len(paragraphs)} body paragraphs.")
    
    # 2. Extract sentences
    audit_sentences = []
    total_sentences = 0
    for p in paragraphs:
        sents = split_sentences(p["text"])
        total_sentences += len(sents)
        for s in sents:
            cites = extract_citations(s)
            if all_sentences or cites:
                audit_sentences.append({
                    "id": len(audit_sentences) + 1,
                    "para": p["para_num"],
                    "section": p["section"],
                    "sentence": s,
                    "citations": cites
                })
                
    print(f"Total Sentences in Manuscript: {total_sentences}")
    print(f"Auditing Units: {len(audit_sentences)}")
    
    # Fail fast with guidance when the corpus is absent (never a raw traceback,
    # and never silently create an empty DB via sqlite3.connect).
    if not Path(str(DB_PATH)).exists():
        print(f"[ERROR] Local RAG corpus not found: {DB_PATH}", file=sys.stderr)
        print("Resolve by (a) setting ANTIGRAVITY_ROOT to the workspace holding", file=sys.stderr)
        print("research-wiki/raw/raw_passage_index.sqlite3, (b) passing --db <path>,", file=sys.stderr)
        print("or (c) setting SCI_INTEGRITY_DB=<path>.", file=sys.stderr)
        raise SystemExit(2)

    # Connect SQLite
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cols = [c[1] for c in cur.execute("PRAGMA table_info(paper_metadata)").fetchall()]
    sel = [c for c in ('slug', 'path', 'title', 'first_author', 'authors', 'year',
                       'journal', 'doi', 'doi_verified', 'source_method') if c in cols]

    def load_db_rows():
        return [dict(zip(sel, r)) for r in
                cur.execute(f"SELECT {','.join(sel)} FROM paper_metadata").fetchall()]

    db_rows = load_db_rows()
    bib_entries = parse_bibtex(bib_path) if bib_path else {}
    doi_cache = load_doi_cache()

    # Parse atomic citations per sentence; classify literature vs non-literature fragments.
    for item in audit_sentences:
        atomics = []
        for c in item["citations"]:
            for sub in split_atomic_citations(c):
                parsed_list = parse_atomic_fragments(sub)
                if not parsed_list:
                    atomics.append({'raw': sub, 'parsed': None, 'kind': 'non_literature'})
                    continue
                for parsed in parsed_list:
                    kind = 'literature'
                    y_m = re.search(r'\b(?:19|20)\d\d\b', sub)
                    if y_m and looks_acronym_only(sub, y_m.start()) and not match_bib_entries(parsed, bib_entries):
                        kind = 'non_literature'
                    atomics.append({'raw': sub, 'parsed': parsed, 'kind': kind})
        item["atomics"] = atomics

    lit_total = sum(1 for it in audit_sentences for a in it["atomics"] if a["kind"] == 'literature')
    print(f"Atomic literature citations: {lit_total}")

    # JIT coverage pass: fetch only citations that resolve to bib but lack FULL local evidence.
    # Records are ingested as explicitly-marked abstract-only evidence (NEEDS_REVIEW at best).
    if auto_download:
        missing = {}
        for item in audit_sentences:
            for a in item["atomics"]:
                if a["kind"] != 'literature':
                    continue
                for key, b in match_bib_entries(a["parsed"], bib_entries):
                    if key in missing:
                        continue
                    ev = find_local_evidence(b, db_rows)
                    if not any(e['quality'] == 'FULL' for e in ev):
                        missing[key] = b
        if missing:
            print(f"\n[JIT] {len(missing)} cited papers lack local full text. Attempting download...")
            for key, b in missing.items():
                doi, title = (b.get("doi") or ""), (b.get("title") or key)
                print(f"  Fetching: {b.get('first_author', '')} ({b.get('year')}) {title[:60]}")
                fetched, origin = None, None
                if doi:
                    fetched = fetch_missing_paper_crossref(doi, title)
                    origin = "jit_abstract_only" if fetched and fetched.get("abstract") else None
                if not fetched or not fetched.get("abstract"):
                    fetched = fetch_missing_paper_europepmc(f"{title} {doi}")
                    origin = "jit_abstract_only" if fetched and fetched.get("abstract") else None
                if not fetched or not fetched.get("abstract"):
                    fetched = fetch_missing_paper_tavily(f"{title} {doi}")
                    origin = "jit_web_snippet" if fetched and fetched.get("abstract") else None
                if fetched and fetched.get("abstract"):
                    slug = re.sub(r'[^a-zA-Z0-9_]', '_', key.replace(' ', '_'))[:60].lower()
                    # The fetched record may carry its own DOI (Europe PMC
                    # returns the DOI of whatever hit it served). Store the
                    # DOI of the content actually written, and let the guard
                    # compare it against the requested one.
                    fetched_doi = (fetched.get("doi") or "").strip()
                    ingest_paper_to_local_rag(
                        slug=f"jit_{slug}",
                        title=fetched.get("title", title),
                        authors=fetched.get("authors", b.get("authors", "")),
                        year=fetched.get("year") or b.get("year") or 2024,
                        doi=fetched_doi or doi,
                        content=fetched.get("abstract", ""),
                        db_conn=conn,
                        source_method=origin or "jit_abstract_only",
                        requested_title=title,
                        requested_doi=doi,
                    )
            db_rows = load_db_rows()
    save_doi_cache(doi_cache)

    # Audit each sentence: every literature citation must ground in its own paper.
    # Enforces Rule 24: Fail-closed atomic propositional soundness.
    print("\n" + "=" * 75)
    print("AUDITING SENTENCES (#1 to #{})".format(len(audit_sentences)))
    print("=" * 75)

    results = []
    for item in audit_sentences:
        CURRENT_SENTENCE[0] = item["sentence"]
        soundness_issues = audit_sentence_soundness(item["sentence"])
        lit = [a for a in item["atomics"] if a["kind"] == 'literature']

        if lit:
            details = [adjudicate_citation(conn, a["parsed"], bib_entries, db_rows,
                                           doi_cache, online, min_overlap) for a in lit]
            verdict, reason = combine_sentence_verdict(details)
            triage_src = "tier1:literature"
            if soundness_issues:
                # Rule 24 Fail-Closed: Soundness flaw overrides literature grounding!
                verdict, reason, triage_src = apply_soundness_override(verdict, reason, soundness_issues)
        else:
            details = []
            verdict, reason, triage_src = triage_uncited_sentence(item["sentence"], soundness_issues)

        results.append({
            "id": item["id"],
            "para": item["para"],
            "section": item["section"],
            "sentence": item["sentence"],
            "citations": ", ".join(item["citations"]),
            "verdict": verdict,
            "reason": reason,
            "triage_source": triage_src,
            "detail": details,
        })

    save_doi_cache(doi_cache)
    verified_cnt = sum(1 for r in results if r["verdict"] == "VERIFIED")
    rule_hit_cnt = sum(1 for r in results if r["verdict"] == "NEEDS_TIER2_RULE_HIT")
    weak_cnt = sum(1 for r in results if r["verdict"] == "NEEDS_TIER2_WEAK_GROUNDING")
    uncited_claim_cnt = sum(1 for r in results if r["verdict"] == "NEEDS_TIER2_UNCITED_CLAIM")
    structural_cnt = sum(1 for r in results if r["verdict"] == "STRUCTURAL_LOW_RISK")
    statute_cnt = sum(1 for r in results if r["verdict"] == "NEEDS_TIER2_STATUTE")
    meta_cnt = sum(1 for r in results if r["verdict"] == "METADATA_OR_MARKER")
    ungrounded_cnt = sum(1 for r in results if r["verdict"] == "UNGROUNDED")
    review_cnt = sum(1 for r in results if r["verdict"] == "NEEDS_REVIEW")

    print(f"\nAUDIT COMPLETE (Tier-1 Triage Census):")
    print(f"  VERIFIED (CITED & GROUNDED):             {verified_cnt} / {len(results)} ({verified_cnt/len(results)*100:.1f}%)")
    print(f"  NEEDS_TIER2_RULE_HIT (SUSPECT SENSE):    {rule_hit_cnt} / {len(results)} ({rule_hit_cnt/len(results)*100:.1f}%)")
    print(f"  NEEDS_TIER2_WEAK_GROUNDING (NEAR-MISS):  {weak_cnt} / {len(results)} ({weak_cnt/len(results)*100:.1f}%)")
    print(f"  NEEDS_TIER2_UNCITED_CLAIM:               {uncited_claim_cnt} / {len(results)} ({uncited_claim_cnt/len(results)*100:.1f}%)")
    print(f"  STRUCTURAL_LOW_RISK (UNEXAMINED PROSE):  {structural_cnt} / {len(results)} ({structural_cnt/len(results)*100:.1f}%)")
    print(f"  NEEDS_TIER2_STATUTE (GAZETTE CHECK):                     {statute_cnt} / {len(results)} ({statute_cnt/len(results)*100:.1f}%)")
    print(f"  METADATA / ENUMERATIONS:                 {meta_cnt} / {len(results)} ({meta_cnt/len(results)*100:.1f}%)")
    print(f"  UNGROUNDED (HARD EPISTEMIC FAILURE):     {ungrounded_cnt} / {len(results)} ({ungrounded_cnt/len(results)*100:.1f}%)")
    print(f"  NEEDS_REVIEW (OTHER SOFT CAUSES):        {review_cnt} / {len(results)} ({review_cnt/len(results)*100:.1f}%)")

    causes: dict = {}
    for r in results:
        if r["verdict"] == "UNGROUNDED":
            for d in r["detail"]:
                if d['status'] in UNGROUNDED_WINS:
                    causes[d['status']] = causes.get(d['status'], 0) + 1
                    break
    for k in sorted(causes):
        print(f"    {k}: {causes[k]}")
    soft_causes: dict = {}
    for r in results:
        if r["verdict"] in ("NEEDS_REVIEW", "NEEDS_TIER2_WEAK_GROUNDING"):
            for d in r["detail"]:
                if d['status'] in ('DOI_UNKNOWN', 'JIT_ONLY', 'WEAK_IDENTITY', 'WEAK_MATCH'):
                    soft_causes[d['status']] = soft_causes.get(d['status'], 0) + 1
                    break
            else:
                soft_causes['NO_LITERATURE'] = soft_causes.get('NO_LITERATURE', 0) + 1
    for k in sorted(soft_causes):
        print(f"    {k}: {soft_causes[k]}")

    return results, audit_sentences


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Deterministic Sentence-Level Citation Census & Verification Engine")
    parser.add_argument("--manuscript", required=True, help="Path to manuscript (.docx or .md)")
    parser.add_argument("--bib", default=None, help="Optional companion BibTeX file")
    parser.add_argument("--save-census", default=None, help="Path to save markdown census")
    parser.add_argument("--save-report", default=None, help="Path to save verification report")
    parser.add_argument("--concise", action="store_true", help="Print concise sentence-by-sentence verdicts")
    parser.add_argument("--no-download", action="store_true", help="Disable multi-channel fallback download")
    parser.add_argument("--no-doi-check", action="store_true", help="Skip live DOI liveness gate (offline mode)")
    parser.add_argument("--min-overlap", type=int, default=MIN_OVERLAP_DEFAULT,
                        help="Minimum same-paper content-word overlap for VERIFIED (default: 6)")
    parser.add_argument("--save-json", default=None, help="Path to save machine-readable JSON results")
    parser.add_argument("--all-sentences", action="store_true",
                        help="Audit all sentences (both cited and uncited) for Rule 24 scientific soundness and citation grounding")
    parser.add_argument("--db", default=None,
                        help="Path to SQLite FTS5 corpus (default: auto-discovered research-wiki/raw/raw_passage_index.sqlite3)")
    parser.add_argument("--apply-tier2", default=None, metavar="RESOLUTIONS_JSON",
                        help="Merge Tier-2 LLM adjudications ({id: {verdict, reason}}) with tier2:llm source attribution")

    args = parser.parse_args()

    results, audited_sents = run_sentence_audit(
        manuscript_path=args.manuscript,
        bib_path=args.bib,
        auto_download=not args.no_download,
        online=not args.no_doi_check,
        min_overlap=args.min_overlap,
        all_sentences=args.all_sentences,
        db_path=args.db,
    )

    if args.apply_tier2:
        resolutions = json.loads(Path(args.apply_tier2).read_text(encoding="utf-8"))
        n_applied = apply_tier2_resolutions(results, resolutions)
        print(f"Applied {n_applied} Tier-2 resolutions from: {args.apply_tier2}")

    if args.concise:
        for r in results:
            print(f"#{r['id']} [Para {r['para']}] -> {r['verdict']} | {r['citations']}")
            
    if args.save_census:
        lines = ["# Census of Audited Sentences\n\n"]
        for item in audited_sents:
            lines.append(f"### {item['id']}. [Paragraph {item['para']}]\n")
            lines.append(f"> {item['sentence']}\n\n")
            lines.append(f"**Extracted Citations:** {', '.join(item['citations'])}\n\n---\n\n")
        Path(args.save_census).write_text("".join(lines), encoding="utf-8")
        print(f"Saved census to: {args.save_census}")
        
    if args.save_report:
        lines = ["# Sentence Verification Report (cite-then-ground v2)\n\n"]
        lines.append("| # | Para | Excerpt | Citations | Status | Provenance |\n")
        lines.append("|---|---|---|---|---|---|\n")
        for r in results:
            s_short = r['sentence'][:70].replace('|', '\\|') + "..."
            c_clean = r['citations'].replace('|', '\\|')
            reason = r['reason'].replace('|', '\\|').replace('\n', ' ')
            if len(reason) > 500:
                reason = reason[:497] + "..."
            lines.append(f"| **#{r['id']}** | P{r['para']} | {s_short} | {c_clean} | **{r['verdict']}** | {reason} |\n")
        Path(args.save_report).write_text("".join(lines), encoding="utf-8")
        print(f"Saved verification report to: {args.save_report}")

    if args.save_json:
        # Slim detail blocks: keep status/label/note/overlap/evidence, drop raw bib dicts.
        payload = []
        for r in results:
            row = {k: v for k, v in r.items() if k != 'detail'}
            slim = []
            for d in r.get('detail', []):
                entry = {k: d.get(k) for k in
                         ('label', 'status', 'note', 'doi_status', 'bib_key',
                          'overlap', 'evidence_path') if k in d}
                if d.get('snippet'):
                    entry['snippet'] = d['snippet'][:400]
                slim.append(entry)
            row['detail'] = slim
            payload.append(row)
        Path(args.save_json).write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"Saved JSON results to: {args.save_json}")

if __name__ == "__main__":
    main()
