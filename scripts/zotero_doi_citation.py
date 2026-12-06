#!/usr/bin/env python3
"""
zotero_doi_citation.py — DOI metadata, citation rendering, and review diagnostics.

Takes one or more DOIs, retrieves CSL publication metadata with local Zotero, Crossref,
exact-DOI Europe PMC, and complete exact-DOI local-corpus reference fallbacks,
and outputs:
1. In-text parenthetical citation: e.g. (Khademi et al., 2004)
2. In-text narrative citation:     e.g. Khademi et al. (2004)
3. Full bibliographic reference:  in requested style (default: APA 7th)
4. BibTeX entry:                  ready for .bib databases
5. Bookmark identifiers:         legacy anchor and a DOI-specific unique anchor

Remote renderings are checked against selected metadata. Limited local formatting
fallbacks are labeled NEEDS_REVIEW, not certified as complete CSL implementations.
Missing required metadata returns UNRESOLVED. Use --strict to fail on warnings.

Usage:
    python3 scripts/zotero_doi_citation.py 10.1126/science.1101952
    python3 scripts/zotero_doi_citation.py 10.1038/s41586-025-09696-3 --style nature
    python3 scripts/zotero_doi_citation.py --file dois.txt --style apa --output refs.txt
    python3 scripts/zotero_doi_citation.py 10.1126/science.1101952 --json
"""

import sys, os, re, json, time, html, argparse, sqlite3, shutil, subprocess, urllib.request, urllib.parse, urllib.error, concurrent.futures
import hashlib
import io
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Any

DEFAULT_STYLE = "apa7th"
APA7_ALIASES = frozenset({"apa", "apa7", "apa7th", "apa-7", "apa-7th", "apa-7th-edition"})
STYLE_TO_CSL_ID = {
    "apa": "apa",
    "apa7": "apa",
    "apa7th": "apa",
    "apa-7": "apa",
    "apa-7th": "apa",
    "apa-7th-edition": "apa",
    "apa6th": "apa-6th-edition",
    "apa-6th": "apa-6th-edition",
    "chicago": "chicago-author-date",
    "harvard": "harvard-cite-them-right",
}

HEADERS_BY_STYLE = {
    "apa": "text/x-bibliography; style=apa",
    "apa7": "text/x-bibliography; style=apa",
    "apa7th": "text/x-bibliography; style=apa",
    "apa-7": "text/x-bibliography; style=apa",
    "apa-7th": "text/x-bibliography; style=apa",
    "apa-7th-edition": "text/x-bibliography; style=apa",
    "apa6th": "text/x-bibliography; style=apa-6th-edition",
    "apa-6th": "text/x-bibliography; style=apa-6th-edition",
    "nature": "text/x-bibliography; style=nature",
    "science": "text/x-bibliography; style=science",
    "cell": "text/x-bibliography; style=cell",
    "pnas": "text/x-bibliography; style=pnas",
    "chicago": "text/x-bibliography; style=chicago-author-date",
    "harvard": "text/x-bibliography; style=harvard-cite-them-right",
    "ieee": "text/x-bibliography; style=ieee",
    "vancouver": "text/x-bibliography; style=vancouver",
}


def normalize_csl_style(style: Optional[str]) -> str:
    """Map user-facing style name (default apa7th) to canonical Zotero/CSL style ID."""
    raw = (style or DEFAULT_STYLE).strip()
    if not raw:
        return "apa"
    return STYLE_TO_CSL_ID.get(raw.lower(), raw)


def is_apa7_style(style: Optional[str]) -> bool:
    return (style or DEFAULT_STYLE).strip().lower() in APA7_ALIASES


def load_citation_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load custom citation/audit JSON config from explicit path or ZOTERO_CITATION_CONFIG."""
    explicit = bool(config_path)
    raw_path = (config_path or os.environ.get("ZOTERO_CITATION_CONFIG") or "").strip()
    if not raw_path:
        return {}
    path = Path(raw_path).expanduser()
    if not path.is_file():
        if explicit:
            raise ValueError(f"Citation config file not found: {path}")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid citation config JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Citation config must be a JSON object: {path}")
    return data


def _read_custom_csl(csl_path: Optional[str]) -> Optional[str]:
    if not csl_path:
        return None
    path = Path(csl_path).expanduser()
    if not path.is_file():
        raise ValueError(f"Custom CSL file not found: {path}")
    xml = path.read_text(encoding="utf-8").strip()
    if "<style" not in xml.lower() or "</style>" not in xml.lower():
        raise ValueError(f"Custom CSL file does not look like a valid CSL XML style: {path}")
    return xml


def _apply_doi_format(reference: str, doi: str, doi_format: str) -> str:
    if not reference or not doi or doi_format == "url":
        return reference
    url_pattern = re.compile(rf"https?://(?:dx\.)?doi\.org/{re.escape(doi)}", re.IGNORECASE)
    if doi_format == "bare":
        return url_pattern.sub(doi, reference)
    if doi_format == "prefix":
        return url_pattern.sub(f"doi:{doi}", reference)
    raise ValueError(f"Unsupported doi_format {doi_format!r}; expected 'url', 'bare', or 'prefix'")

def clean_doi(raw: str) -> str:
    doi = urllib.parse.unquote(raw.strip())
    doi = re.sub(r'^https?://(?:dx\.)?doi\.org/', '', doi, flags=re.IGNORECASE)
    doi = re.sub(r'^doi:\s*', '', doi, flags=re.IGNORECASE)
    doi = doi.strip().strip('\"').rstrip('.,;}]')
    doi = doi.lstrip('[\"{')
    while doi.startswith('(') and doi.endswith(')'):
        doi = doi[1:-1].strip()
    while doi.endswith(')') and doi.count(')') > doi.count('('):
        doi = doi[:-1]
    doi = re.sub(r'^https?://(?:dx\.)?doi\.org/', '', doi, flags=re.IGNORECASE)
    doi = re.sub(r'^doi:\s*', '', doi, flags=re.IGNORECASE)
    return doi

def title_case_author(name: str) -> str:
    if name.isupper() and len(name) > 2:
        parts = name.split('-')
        return '-'.join(p.capitalize() for p in parts)
    return name

DEFAULT_ZOTERO_ADDON_URL = 'http://127.0.0.1:23119/antigravity/resolve-doi'
_ORIG_URLOPEN = urllib.request.urlopen


def fetch_via_zotero_addon(doi: str, style: str = DEFAULT_STYLE, locale: str = 'en-US',
                           timeout: float = 10, csl_xml: Optional[str] = None,
                           zotero_url: Optional[str] = None,
                           disable_addon: bool = False) -> Optional[Dict[str, Any]]:
    """Query the local Zotero DOI resolver add-on on 127.0.0.1:23119 if installed."""
    if disable_addon or os.environ.get('ZOTERO_ADDON_DISABLE', '').strip().lower() in ('1', 'true', 'yes'):
        return None
    custom_url = zotero_url if zotero_url is not None else os.environ.get('ZOTERO_RESOLVER_URL')
    if urllib.request.urlopen is not _ORIG_URLOPEN and custom_url is None:
        return None
    base_url = (custom_url if custom_url is not None else DEFAULT_ZOTERO_ADDON_URL).strip()
    if not base_url or not base_url.startswith(('http://', 'https://')):
        return None
    c_doi = clean_doi(doi)
    csl_style_id = normalize_csl_style(style)
    if csl_xml:
        body = json.dumps({
            'doi': c_doi,
            'style': csl_style_id,
            'locale': locale,
            'csl_xml': csl_xml,
        }).encode('utf-8')
        request = urllib.request.Request(
            base_url,
            data=body,
            method='POST',
            headers={
                'Accept': 'application/json',
                'Content-Type': 'application/json',
                'User-Agent': 'AntigravityZoteroCitation/2.1',
            },
        )
    else:
        query = urllib.parse.urlencode({'doi': c_doi, 'style': csl_style_id, 'locale': locale})
        sep = '&' if '?' in base_url else '?'
        request = urllib.request.Request(
            f'{base_url}{sep}{query}',
            headers={
                'Accept': 'application/json',
                'User-Agent': 'AntigravityZoteroCitation/2.1',
            },
        )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read()
        if not raw:
            return None
        payload = json.loads(raw.decode('utf-8'))
        if not isinstance(payload, dict) or payload.get('ok') is not True:
            return None
        csl_json = payload.get('csl_json')
        if not isinstance(csl_json, dict):
            return None
        returned_doi = payload.get('doi') or csl_json.get('DOI') or csl_json.get('doi')
        if returned_doi and clean_doi(str(returned_doi)).casefold() != c_doi.casefold():
            return None
        return payload
    except urllib.error.HTTPError as exc:
        exc.close()
        return None
    except Exception:
        return None


def check_local_zotero(doi: str) -> Optional[Dict[str, Any]]:
    """Check if the DOI is already present in the user's local Zotero library."""
    db_path = os.path.expanduser(os.environ.get('ZOTERO_DB_PATH', '~/Zotero/zotero.sqlite'))
    if not os.path.exists(db_path):
        return None
    conn = None
    try:
        conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
        c = conn.cursor()
        c.execute('''
            SELECT i.itemID, idv.value
            FROM items i
            JOIN itemData id ON i.itemID = id.itemID
            JOIN itemDataValues idv ON id.valueID = idv.valueID
            JOIN fields f ON id.fieldID = f.fieldID
            WHERE f.fieldName = 'DOI'
            AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
        ''')
        rows = c.fetchall()
        item_id = next((row[0] for row in rows if clean_doi(row[1]).casefold() == clean_doi(doi).casefold()), None)
        if item_id is None:
            return None

        c.execute('''
            SELECT f.fieldName, idv.value
            FROM itemData id
            JOIN fields f ON id.fieldID = f.fieldID
            JOIN itemDataValues idv ON id.valueID = idv.valueID
            WHERE id.itemID = ?
        ''', (item_id,))
        fields = dict(c.fetchall())

        c.execute('''
            SELECT c.firstName, c.lastName, ct.creatorType
            FROM itemCreators ic
            JOIN creators c ON ic.creatorID = c.creatorID
            JOIN creatorTypes ct ON ic.creatorTypeID = ct.creatorTypeID
            WHERE ic.itemID = ?
            ORDER BY ic.orderIndex
        ''', (item_id,))
        creators = c.fetchall()
        return {'source': 'local_zotero', 'fields': fields, 'creators': creators}
    except Exception:
        return None
    finally:
        if conn is not None:
            conn.close()


def _first_value(value: Any) -> str:
    """Return a normalized scalar from CSL/Crossref fields that may be lists."""
    if isinstance(value, list):
        for item in value:
            if item is not None and str(item).strip():
                return str(item).strip()
        return ''
    if value is None or isinstance(value, dict):
        return ''
    return str(value).strip()


def _publication_dates(metadata: Dict[str, Any]) -> Dict[str, str]:
    """Keep publication dates distinct; deposit/creation dates are not publication."""
    dates = {}
    for date_key in ('issued', 'published-print', 'published-online', 'published', 'published-other'):
        date_value = metadata.get(date_key)
        year = None
        if isinstance(date_value, dict):
            date_parts = date_value.get('date-parts') or date_value.get('date_parts') or []
            if isinstance(date_parts, list) and date_parts and isinstance(date_parts[0], list) and date_parts[0]:
                year = date_parts[0][0]
        elif isinstance(date_value, str):
            match = re.match(r'^\s*([12]\d{3})(?:\D|$)', date_value)
            if match:
                year = match.group(1)
        if not isinstance(year, bool) and re.fullmatch(r'[12]\d{3}', str(year or '')):
            dates[date_key] = str(year)
    return dates


def _metadata_year(metadata: Dict[str, Any], policy: str = 'print') -> Optional[str]:
    dates = _publication_dates(metadata)
    orders = {
        'print': ('published-print', 'issued', 'published', 'published-online', 'published-other'),
        'issued': ('issued', 'published', 'published-print', 'published-online', 'published-other'),
        'online': ('published-online', 'issued', 'published', 'published-print', 'published-other'),
    }
    if policy not in orders:
        raise ValueError('Date policy must be print, issued, or online')
    return next((dates[key] for key in orders[policy] if key in dates), None)


def _display_text(value: Any) -> str:
    text = html.unescape(_first_value(value))
    text = re.sub(r'</?(?:i|b|em|strong|sub|sup|scp|span|jats:[\w-]+)\b[^>]*>', '', text, flags=re.I)
    return re.sub(r'\s+', ' ', text).strip()


def _normalized_text(value: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKD', _display_text(value)).casefold()
                   if c.isalnum())


def _norm_surname(value: str) -> str:
    """Casefolded surname preserving word boundaries for multi-word surname matching."""
    return ' '.join(''.join(c for c in unicodedata.normalize('NFKD', _display_text(value)).casefold()
                            if c.isalnum() or c in " '’-").split())


def _initials(given: str) -> str:
    return ' '.join('-'.join(part.strip('.')[0] + '.' for part in token.split('-') if part.strip('.'))
                    for token in given.split() if token.strip('.-'))


def _merge_crossref(csl_data: Dict[str, Any], crossref: Dict[str, Any]) -> None:
    """Fill missing CSL fields from a Crossref works record without overwriting CSL values."""
    mapping = {
        'title': 'title',
        'author': 'author',
        'container-title': 'container-title',
        'volume': 'volume',
        'issue': 'issue',
        'page': 'page',
        'article-number': 'article-number',
        'publisher': 'publisher',
        'type': 'type',
        'DOI': 'DOI',
    }
    for target, source in mapping.items():
        if not csl_data.get(target) and crossref.get(source):
            csl_data[target] = crossref[source]
    for date_key in ('issued', 'published-print', 'published-online', 'published', 'published-other'):
        if date_key not in _publication_dates(csl_data) and date_key in _publication_dates(crossref):
            csl_data[date_key] = crossref[date_key]


def _merge_europepmc(csl_data: Dict[str, Any], record: Dict[str, Any], doi: str) -> bool:
    """Fill missing CSL fields from an exact DOI match in Europe PMC."""
    record_doi = clean_doi(str(record.get('doi') or ''))
    if not record_doi or record_doi.casefold() != clean_doi(doi).casefold():
        return False

    def fill(target: str, value: Any) -> None:
        if not csl_data.get(target) and value:
            csl_data[target] = value

    fill('title', record.get('title'))
    fill('DOI', record_doi)

    journal_info = record.get('journalInfo') or {}
    journal = journal_info.get('journal') or {}
    fill('container-title', record.get('journalTitle') or journal.get('title'))
    fill('volume', record.get('journalVolume'))
    fill('issue', record.get('issue'))
    fill('page', record.get('pageInfo') or record.get('firstPage'))

    date_value = record.get('firstPublicationDate') or record.get('pubYear')
    if not _metadata_year(csl_data) and date_value:
        year_match = re.search(r'\b(19\d\d|20\d\d)\b', str(date_value))
        if year_match:
            csl_data['issued'] = {'date-parts': [[int(year_match.group(1))]]}

    if not csl_data.get('author'):
        author_list = record.get('authorList') or {}
        raw_authors = author_list.get('author', []) if isinstance(author_list, dict) else author_list
        if isinstance(raw_authors, dict):
            raw_authors = [raw_authors]
        authors = []
        if isinstance(raw_authors, list):
            for author in raw_authors:
                if not isinstance(author, dict):
                    continue
                family = str(author.get('lastName') or '').strip()
                given = str(author.get('firstName') or '').strip()
                if family:
                    authors.append({'family': family, 'given': given})
        if authors:
            csl_data['author'] = authors

    return True


def _merge_local_zotero(csl_data: Dict[str, Any], local_hit: Dict[str, Any]) -> None:
    """Map a local Zotero item's stored fields and author creators into CSL-like metadata."""
    fields = local_hit.get('fields', {})
    mapping = {
        'title': ('title',),
        'container-title': ('publicationTitle', 'journalAbbreviation'),
        'volume': ('volume',),
        'issue': ('issue',),
        'page': ('pages', 'page'),
        'publisher': ('publisher',),
        'DOI': ('DOI',),
    }
    for target, candidates in mapping.items():
        if csl_data.get(target):
            continue
        for field in candidates:
            if fields.get(field):
                csl_data[target] = fields[field]
                break
    if not _metadata_year(csl_data) and fields.get('date'):
        year_match = re.search(r'\b(19\d\d|20\d\d)\b', fields['date'])
        if year_match:
            csl_data['issued'] = {'date-parts': [[int(year_match.group(1))]]}
    if not csl_data.get('author'):
        creators = local_hit.get('creators', [])
        authors = [
            {'family': last, 'given': first}
            for first, last, creator_type in creators
            if creator_type == 'author' and (first or last)
        ]
        if not authors:
            authors = [
                {'family': last, 'given': first}
                for first, last, _ in creators
                if first or last
            ]
        if authors:
            csl_data['author'] = authors


_GIVEN_SUFFIX_ONLY_RE = re.compile(r'^[^,]+,\s*(?:Jr\.?|Sr\.?|II|III|IV|V|Ph\.?D\.?|M\.?D\.?)$', re.IGNORECASE)
_CORRUPT_TEXT_FIELDS = ('title', 'container-title', 'page', 'volume', 'publisher')
_CORRUPT_PAGE_YEAR_RE = re.compile(r'\(\s*(?:18|19|20)\d{2}[a-z]?\s*\)')


def _is_corrupted_given_name(given: str) -> bool:
    value = given.strip()
    if value.startswith(',') or re.search(r'\bet\s+al\.?', value, re.IGNORECASE) or '...' in value or '\u2026' in value:
        return True
    return ',' in value and not _GIVEN_SUFFIX_ONLY_RE.match(value)


def _corrupted_csl_reasons(csl_data: Dict[str, Any]) -> List[str]:
    """Reasons a local-library CSL record looks poisoned (jammed authors, publisher noise, merged references).

    Mirrors isLibraryItemCorrupted() in zotero_doi_resolver/bootstrap.js; keep both in sync.
    """
    if not isinstance(csl_data, dict):
        return []
    reasons: List[str] = []
    for role in ('author', 'editor'):
        people = csl_data.get(role)
        for person in people if isinstance(people, list) else []:
            given = str(person.get('given') or '') if isinstance(person, dict) else ''
            if given.strip() and _is_corrupted_given_name(given):
                reasons.append(f"{role} given name {given.strip()[:40]!r} is jammed or truncated")
                break
    for field in _CORRUPT_TEXT_FIELDS:
        value = csl_data.get(field)
        for text in value if isinstance(value, list) else [value]:
            if isinstance(text, (str, int, float)) and not isinstance(text, bool):
                if re.search(r'\bPortico\b', str(text), re.IGNORECASE):
                    reasons.append(f"{field} contains 'Portico'")
                if re.search(r'&amp;', str(text), re.IGNORECASE):
                    reasons.append(f"{field} contains '&amp;'")
    volume = _first_value(csl_data.get('volume'))
    if re.fullmatch(r'\d+\([^)]+\)', volume):
        reasons.append(f"volume {volume!r} embeds the issue")
    page = _first_value(csl_data.get('page'))
    if len(page) > 40 or _CORRUPT_PAGE_YEAR_RE.search(page):
        reasons.append(f"page {page[:40]!r} contains merged reference text")
    return list(dict.fromkeys(reasons))


def _parse_local_corpus_reference(text: str, doi: str) -> Optional[Dict[str, Any]]:
    """Parse a complete bibliography entry that explicitly contains this DOI.

    This is an offline fallback for a DOI whose source is already represented in
    the local literature corpus. It deliberately accepts only a structured
    author/year/title/journal/volume/locator reference; body-text DOI mentions
    and incomplete bibliography mentions do not resolve a citation.
    """
    doi_match = re.search(re.escape(clean_doi(doi)), text, flags=re.IGNORECASE)
    if not doi_match:
        return None

    prefix = text[:doi_match.start()]
    year_pattern = re.compile(
        r'\((?P<parenthesized_year>19\d{2}|20\d{2})\)\s*\.?'
        r'|(?<!\d)(?P<bare_year>19\d{2}|20\d{2})\.\s+'
    )
    year_matches = list(year_pattern.finditer(prefix))
    if not year_matches:
        return None
    year_match = year_matches[-1]
    year = year_match.group('parenthesized_year') or year_match.group('bare_year')
    before_year = prefix[:year_match.start()]

    # APA-like corpus references spell out initials with periods and separate
    # authors with commas. Keep that parser strict so a DOI mention in prose
    # cannot be mistaken for a complete bibliography record.
    author_pattern = re.compile(
        r"(?P<family>[^\W\d_][\w’'\-]*(?:\s+[^\W\d_][\w’'\-]*){0,2}),\s*"
        r"(?P<initials>(?:[A-Z]\.\s*)+)",
        flags=re.UNICODE,
    )
    suffix = before_year[-600:]
    author_matches = list(author_pattern.finditer(suffix))
    last_index = next(
        (i for i in range(len(author_matches) - 1, -1, -1)
         if re.fullmatch(r'[\s,&]*(?:and\s*)?', suffix[author_matches[i].end():])),
        None,
    )
    authors = []
    if last_index is not None:
        chain = [author_matches[last_index]]
        for previous in reversed(author_matches[:last_index]):
            gap = suffix[previous.end():chain[0].start()]
            if not re.fullmatch(r'\s*,\s*(?:(?:&|and)\s*)?', gap):
                break
            chain.insert(0, previous)
        for match in chain:
            initials = re.findall(r'([A-Z])\.', match.group('initials'))
            authors.append({
                'family': match.group('family').strip(),
                'given': ' '.join(initials),
            })

    if not authors:
        # Some corpus exports use compact references such as
        # "Dos Santos PC, Dean DR, Hu Y, Ribbe MW. 2004." rather than APA.
        # Walk the comma-delimited author sequence from the year backwards;
        # the first author can share a segment with the preceding reference's
        # PMID, so match only the segment's author-shaped suffix.
        compact_author_pattern = re.compile(
            r"(?P<family>(?:[A-Z][\w’'`-]*|de|del|dos|van|von|da|di|der|la)"
            r"(?:\s+(?:[A-Z][\w’'`-]*|de|del|dos|van|von|da|di|der|la)){0,3})"
            r"\s+(?P<initials>(?:[A-Z]\.?(?:\s+|\s*)){1,4})$"
        )
        compact_chain = []
        for segment in reversed(before_year[-800:].split(',')):
            match = compact_author_pattern.search(segment.strip().rstrip('. '))
            if not match:
                break
            initials = re.findall(r'([A-Z])\.?', match.group('initials'))
            compact_chain.append({
                'family': match.group('family').strip(),
                'given': ' '.join(initials),
            })
        authors = list(reversed(compact_chain))
    if not authors:
        return None

    rest = prefix[year_match.end():]
    rest = re.sub(
        r'(?i)\s*(?:doi\s*:?\s*)?https?://(?:dx\.)?doi\.org/\s*$', '', rest
    )
    rest = re.sub(r'(?i)\s*doi\s*:?\s*$', '', rest)
    rest = re.sub(r'[\*_`]', '', rest)
    rest = re.sub(r'\s+', ' ', rest).strip(' .\t\r\n')
    reference_match = re.fullmatch(
        r'(?P<title>.+)\.\s*(?P<journal>[^,]+),\s*'
        r'(?P<volume>\d+)\s*(?:\(\s*(?P<issue>[^)]+)\s*\))?\s*,\s*'
        r'(?P<locator>[\w–—-]+)\s*\.?',
        rest,
    )
    if not reference_match:
        # Also accept compact corpus entries in the form
        # "Title. Journal 104(2):1159–1173.".
        reference_match = re.fullmatch(
            r'(?P<title>.+?)\.\s*(?P<journal>.+?)\s+'
            r'(?P<volume>\d+)\s*(?:\(\s*(?P<issue>[^)]+)\s*\))?\s*'
            r'[:,;]\s*(?P<locator>[\w–—-]+)\s*\.?',
            rest,
        )
    if not reference_match:
        return None

    title = reference_match.group('title').strip(' .')
    journal = reference_match.group('journal').strip()
    locator = reference_match.group('locator').strip()
    if not title or not journal:
        return None

    metadata: Dict[str, Any] = {
        'DOI': clean_doi(doi),
        'title': [title],
        'author': authors,
        'issued': {'date-parts': [[int(year)]]},
        'container-title': [journal],
        'volume': reference_match.group('volume'),
    }
    if reference_match.group('issue'):
        metadata['issue'] = reference_match.group('issue').strip()
    if locator.isdigit():
        metadata['article-number'] = locator
    else:
        metadata['page'] = locator
    return metadata


def _fetch_local_corpus_metadata(doi: str) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Find an exact-DOI bibliography entry in this workspace's local corpus."""
    repo_root = Path(__file__).resolve().parents[1]
    corpus_roots = [
        repo_root / 'research-wiki' / 'raw' / 'papers',
        repo_root / 'research-wiki' / 'wiki',
    ]
    corpus_roots = [path for path in corpus_roots if path.is_dir()]
    if not corpus_roots:
        return None, None

    matching_files: List[Path] = []
    rg = shutil.which('rg')
    if rg:
        try:
            result = subprocess.run(
                [rg, '--files-with-matches', '--null', '--fixed-strings', '--ignore-case',
                 '--glob', '*.md', clean_doi(doi), *map(str, corpus_roots)],
                capture_output=True, timeout=10, check=False,
            )
            if result.returncode in (0, 1):
                matching_files = [Path(item.decode('utf-8', errors='replace'))
                                  for item in result.stdout.split(b'\0') if item]
            else:
                return None, f'Local corpus search failed with rg exit code {result.returncode}.'
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f'Local corpus search unavailable: {type(exc).__name__}: {exc}'
    else:
        # Keep the resolver functional on systems without ripgrep.
        for root in corpus_roots:
            for path in root.rglob('*.md'):
                try:
                    if clean_doi(doi).casefold() in path.read_text(
                            encoding='utf-8', errors='ignore').casefold():
                        matching_files.append(path)
                except OSError:
                    continue

    candidates: List[tuple[Dict[str, Any], Path]] = []
    for path in matching_files:
        try:
            content = path.read_text(encoding='utf-8', errors='ignore')
        except OSError:
            continue
        for line in content.splitlines():
            if clean_doi(doi).casefold() not in line.casefold():
                continue
            metadata = _parse_local_corpus_reference(line, doi)
            if metadata:
                candidates.append((metadata, path))

    if not candidates:
        return None, None

    def identity(item: tuple[Dict[str, Any], Path]) -> tuple[str, str, str]:
        metadata = item[0]
        title = re.sub(r'\W+', ' ', _first_value(metadata.get('title')).casefold()).strip()
        authors = metadata.get('author') or []
        lead = str(authors[0].get('family', '')).casefold() if authors else ''
        year = _metadata_year(metadata) or ''
        return title, lead, year

    identities = {identity(candidate) for candidate in candidates}
    if len(identities) != 1:
        return None, 'Conflicting exact-DOI bibliography records were found in the local corpus.'

    # Prefer the record that carries the most locator and issue information.
    metadata, path = max(
        candidates,
        key=lambda item: sum(bool(item[0].get(field)) for field in
                             ('container-title', 'volume', 'issue', 'page', 'article-number')),
    )
    return metadata, f'local corpus citation mention: {path.name}'


def _author_list(csl_data: Dict[str, Any]) -> List[tuple[str, str]]:
    authors = []
    raw_authors = csl_data.get('author', [])
    if not isinstance(raw_authors, list):
        return authors
    for author in raw_authors:
        if not isinstance(author, dict):
            continue
        family = author.get('family') or author.get('literal') or author.get('name') or ''
        given = author.get('given') or ''
        if family:
            authors.append((_display_text(family), _display_text(given)))
    return authors


def _apa_author_text(authors: List[tuple[str, str]]) -> str:
    formatted_authors = []
    for family, given in authors:
        initials = _initials(given)
        formatted_authors.append(f'{family}, {initials}'.strip().rstrip(','))
    if len(formatted_authors) > 20:
        author_text = ', '.join(formatted_authors[:19]) + ', … ' + formatted_authors[-1]
    elif len(formatted_authors) == 2:
        author_text = f'{formatted_authors[0]} & {formatted_authors[1]}'
    elif len(formatted_authors) > 2:
        author_text = ', '.join(formatted_authors[:-1]) + f', & {formatted_authors[-1]}'
    else:
        author_text = formatted_authors[0]

    return author_text


def _format_apa_reference(authors: List[tuple[str, str]], year: str, title: str,
                          journal: str, volume: str, issue: str, page: str,
                          doi: str) -> str:
    """Limited plain-text article fallback; not a general CSL renderer."""
    author_text = _apa_author_text(authors)
    title = title.rstrip('.,; ')
    container = journal
    volume_issue = volume + (f'({issue})' if issue else '')
    if volume_issue:
        container += f', {volume_issue}' if container else volume_issue
    elif issue:
        container += f', ({issue})' if container else f'({issue})'
    if page:
        container += f', {page}' if container else page
    source = f' {container}.' if container else ''
    return f'{author_text} ({year}). {title}.{source} https://doi.org/{doi}'


def _format_nature_reference(authors: List[tuple[str, str]], year: str, title: str,
                             journal: str, volume: str, locator: str, doi: str) -> str:
    if not authors or not year or not title or not volume or not locator:
        return ''
    journal_abbreviations = {
        'nature communications': 'Nat Commun',
    }
    journal_key = re.sub(r'\s+', ' ', journal.strip().casefold())
    journal_abbreviation = journal_abbreviations.get(journal_key)
    if not journal_abbreviation:
        return ''

    def format_author(author: tuple[str, str]) -> str:
        family, given = author
        initials = ' '.join(
            f'{part[0].upper()}.' for part in re.split(r'[\s-]+', given.strip()) if part
        )
        return f'{family}, {initials}'

    formatted_authors = ', '.join(format_author(author) for author in authors[:3])
    if len(authors) > 3:
        formatted_authors += ' et al.'
    return (f'{formatted_authors} {title.rstrip(".")}. {journal_abbreviation} '
            f'{volume}, {locator} ({year}). https://doi.org/{doi}')


def _format_bibtex(authors: List[tuple[str, str]], year: str, title: str,
                   journal: str, volume: str, issue: str, locator: str,
                   doi: str) -> str:
    """Build a deterministic BibTeX article record from resolved metadata."""
    if not authors or not year or not title:
        return ''

    def escape(value: str) -> str:
        return (str(value).replace('\\', r'\textbackslash{}')
                .replace('&', r'\&').replace('%', r'\%')
                .replace('$', r'\$').replace('#', r'\#')
                .replace('_', r'\_'))

    key_stem = re.sub(r'[^A-Za-z0-9]+', '', authors[0][0]).lower()
    title_stem = ''.join(re.findall(r'[A-Za-z0-9]+', title.lower())[:2])
    citation_key = f'{key_stem}{year}{title_stem}'
    fields = [
        ('author', ' and '.join(f'{family}, {given}'.strip().rstrip(',')
                                for family, given in authors)),
        ('title', title),
    ]
    if journal:
        fields.append(('journal', journal))
    fields.append(('year', year))
    if volume:
        fields.append(('volume', volume))
    if issue:
        fields.append(('number', issue))
    if locator:
        fields.append(('pages', locator))
    if doi:
        fields.append(('doi', doi))
    rendered = ',\n'.join(f'  {name} = {{{escape(value)}}}' for name, value in fields)
    return f'@article{{{citation_key},\n{rendered}\n}}'


def _formatted_reference_matches_metadata(reference: str, authors: List[tuple[str, str]],
                                          year: Optional[str], title: str,
                                          doi: str = '', locator: str = '', style: str = DEFAULT_STYLE,
                                          metadata: Optional[Dict[str, Any]] = None,
                                          custom_csl: bool = False) -> bool:
    """Reject placeholder or mismatched formatter output after metadata resolves."""
    if not reference:
        return False
    if re.search(r'\(\s*n\.?\s*d\.?\s*\)', reference, flags=re.IGNORECASE):
        return False
    if re.match(r'^\s*(?:unknown|anonymous)\b', reference, flags=re.IGNORECASE):
        return False

    if re.search(r'[,;]\s*\.', reference) or '<html' in reference.casefold():
        return False
    normalized_reference = _normalized_text(reference)
    if title and _normalized_text(title) not in normalized_reference:
        return False
    apa7 = is_apa7_style(style) and not custom_csl
    checked_authors = (authors[0], authors[-1]) if authors and apa7 else authors[:1]
    if authors and any(_normalized_text(a[0]) not in normalized_reference for a in checked_authors):
        return False
    year_pattern = (rf'\(\s*{re.escape(year or "")}[a-z]?\s*\)' if apa7
                    else rf'(?<!\d){re.escape(year or "")}(?!\d)')
    if year and not re.search(year_pattern, reference):
        return False
    if authors and apa7:
        prefix = re.split(r'\(\s*\d{4}[a-z]?\s*\)', reference, maxsplit=1)[0]
        if _normalized_text(prefix) != _normalized_text(_apa_author_text(authors)):
            return False
    if doi and not custom_csl:
        doi_matches = re.findall(r'10\.\d{4,9}/[^\s<>]+', reference)
        if doi_matches:
            if not any(clean_doi(value).casefold() == clean_doi(doi).casefold() for value in doi_matches):
                return False
        elif apa7:
            return False
    if locator and not custom_csl:
        bibliography = re.split(r'https?://(?:dx\.)?doi\.org/', reference, flags=re.I)[0]
        if _normalized_text(locator) not in _normalized_text(bibliography):
            return False
    if metadata and apa7:
        bibliography = re.split(r'https?://(?:dx\.)?doi\.org/', reference, flags=re.I)[0]
        journal = _display_text(metadata.get('container-title'))
        volume = _first_value(metadata.get('volume'))
        issue = _first_value(metadata.get('issue'))
        if journal and _normalized_text(journal) not in _normalized_text(bibliography):
            return False
        if volume:
            pattern = rf'(?<!\w){re.escape(volume)}(?!\w)'
            if issue:
                pattern += rf'\s*\(\s*{re.escape(issue)}\s*\)'
            if not re.search(pattern, bibliography.replace('–', '-').replace('—', '-')):
                return False
    return True

def fetch_doi_metadata(doi: str, style: str = DEFAULT_STYLE, timeout: float = 10,
                       date_policy: str = 'print', locale: str = 'en-US',
                       max_retries: int = 2, *,
                       csl_path: Optional[str] = None,
                       doi_format: str = 'url',
                       in_text_template: Optional[str] = None,
                       zotero_url: Optional[str] = None,
                       disable_zotero_addon: bool = False) -> Dict[str, Any]:
    """Fetch CSL-JSON, formatted citation in style (default APA 7th), and BibTeX for a DOI."""
    c_doi = clean_doi(doi)
    csl_style_id = normalize_csl_style(style)
    apa7 = is_apa7_style(style)
    if not re.fullmatch(r'10\.\d{4,9}/\S+', c_doi):
        return {'doi': c_doi, 'title': '', 'journal': '', 'year': None, 'lead_author': None,
                'authors': [], 'in_text_parenthetical': None, 'in_text_narrative': None,
                'bookmark_anchor': None, 'reference': None, 'bibtex': '', 'csl_metadata': {},
                'style': style, 'csl_style_id': csl_style_id,
                'validation_status': 'UNRESOLVED', 'review_required': True,
                'warnings': [], 'error': 'Invalid DOI syntax.'}

    csl_url = f"https://doi.org/{urllib.parse.quote(c_doi, safe='/') }"
    if date_policy not in ('print', 'issued', 'online'):
        raise ValueError('Date policy must be print, issued, or online')
    if timeout <= 0 or not 1 <= max_retries <= 5:
        raise ValueError('Timeout must be positive; max_retries must be between 1 and 5')
    if doi_format not in ('url', 'bare', 'prefix'):
        raise ValueError("doi_format must be 'url', 'bare', or 'prefix'")
    custom_csl_xml = _read_custom_csl(csl_path)
    headers = {'User-Agent': 'AntigravityZoteroCitation/2.1'}
    errors: List[str] = []
    sources: List[str] = []
    warnings: List[str] = []
    notices: List[str] = []
    conflicts: List[Dict[str, Any]] = []
    requests: List[Dict[str, Any]] = []
    raw_formats: Dict[str, str] = {}
    formatting_method = ''
    csl_data: Dict[str, Any] = {}
    formatted_ref = ''
    bibtex_str = ''
    addon_in_text_paren = ''
    addon_in_text_narrative = ''
    addon_resolved = False

    def request_bytes(url: str, accept: str, endpoint: str) -> Optional[bytes]:
        request = urllib.request.Request(url, headers={**headers, 'Accept': accept})
        for attempt in range(max_retries):
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    payload = response.read()
                requests.append({'endpoint': endpoint, 'url': url, 'attempt': attempt + 1, 'result': 'received'})
                return payload
            except Exception as exc:
                code = getattr(exc, 'code', None)
                requests.append({'endpoint': endpoint, 'url': url, 'attempt': attempt + 1,
                                 'result': 'failed', 'http_status': code, 'error': str(exc)})
                retry = code == 429 or (isinstance(code, int) and 500 <= code < 600) or isinstance(exc, (urllib.error.URLError, TimeoutError))
                if isinstance(exc, urllib.error.HTTPError) and code not in (429, 500, 502, 503, 504):
                    retry = False
                if not retry or attempt + 1 == max_retries:
                    errors.append(f'{endpoint}: {type(exc).__name__}: {exc}')
                    if isinstance(exc, urllib.error.HTTPError):
                        exc.close()
                    return None
                delay = min(0.5 * (2 ** attempt), 5)
                retry_after = getattr(exc, 'headers', None)
                if retry_after:
                    try:
                        delay = min(max(float(retry_after.get('Retry-After', delay)), delay), 5)
                    except (ValueError, TypeError):
                        pass
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                time.sleep(delay)
        return None

    def matching_record(record: Dict[str, Any], source: str) -> bool:
        identifier = record.get('DOI') or record.get('doi')
        if identifier and clean_doi(str(identifier)).casefold() != c_doi.casefold():
            warnings.append(f'{source} returned a different DOI; record rejected.')
            return False
        return True

    def finalize(result: Dict[str, Any]) -> Dict[str, Any]:
        review_warnings = list(dict.fromkeys(warnings))
        dates = _publication_dates(csl_data)
        result.update({
            'style': style, 'csl_style_id': csl_style_id,
            'csl_path': str(Path(csl_path).expanduser()) if csl_path else None,
            'locale': locale, 'date_policy': date_policy, 'doi_format': doi_format,
            'publication_years': dates, 'warnings': review_warnings,
            'notices': list(dict.fromkeys(notices)), 'conflicts': conflicts,
            'request_log': requests, 'lookup_errors': errors, 'raw_formatted_references': raw_formats,
            'formatting_method': formatting_method,
            'review_required': bool(review_warnings or result.get('error')),
            'validation_status': 'UNRESOLVED' if result.get('error') else 'NEEDS_REVIEW' if review_warnings else 'READY_FOR_REVIEW',
            'source': '; '.join(dict.fromkeys(sources)),
            'verification_scope': 'Bibliographic metadata and formatting checks; no scientific claim verification.',
        })
        return result

    addon_hit = fetch_via_zotero_addon(
        c_doi,
        style=csl_style_id,
        locale=locale,
        timeout=timeout,
        csl_xml=custom_csl_xml,
        zotero_url=zotero_url,
        disable_addon=disable_zotero_addon,
    )
    if addon_hit and addon_hit.get('source') == 'zotero_library':
        library_reasons = _corrupted_csl_reasons(addon_hit.get('csl_json') or {})
        if library_reasons:
            notices.append(
                f"Rejected corrupted local Zotero library record ({'; '.join(library_reasons)}); "
                "falling back to authoritative DOI metadata."
            )
            addon_hit = None
    if custom_csl_xml and (not addon_hit or addon_hit.get('custom_csl') is not True):
        return finalize({
            'doi': c_doi, 'title': '', 'journal': '', 'year': None, 'lead_author': None,
            'authors': [], 'in_text_parenthetical': None, 'in_text_narrative': None,
            'bookmark_anchor': None, 'reference': None, 'bibtex': '', 'csl_metadata': {},
            'error': (
                f"Custom CSL rendering ({csl_path}) requires Zotero running with "
                "antigravity-doi-resolver.xpi v1.1.0+; refused to silently substitute a different style."
            ),
        })
    if addon_hit:
        addon_csl = addon_hit.get('csl_json') or {}
        if isinstance(addon_csl, dict) and matching_record(addon_csl, 'Zotero add-on'):
            csl_data = addon_csl
            addon_src = addon_hit.get('source')
            sources.append('Zotero (library)' if addon_src == 'zotero_library' else 'Zotero (translator)')
            requests.append({
                'endpoint': 'Zotero add-on',
                'url': zotero_url or os.environ.get('ZOTERO_RESOLVER_URL', DEFAULT_ZOTERO_ADDON_URL),
                'attempt': 1,
                'result': 'received',
            })
            if addon_hit.get('reference'):
                raw_formats['zotero_addon'] = str(addon_hit['reference'])
                formatted_ref = _display_text(raw_formats['zotero_addon'])
                formatting_method = 'zotero_custom_csl' if custom_csl_xml else 'zotero_csl_addon'
            addon_in_text_paren = _display_text(addon_hit.get('in_text_parenthetical') or '')
            addon_in_text_narrative = _display_text(addon_hit.get('in_text_narrative') or '')
            if addon_hit.get('bibtex'):
                bibtex_str = str(addon_hit['bibtex']).strip()
            addon_resolved = bool(
                csl_data.get('title') and _author_list(csl_data) and _metadata_year(csl_data, date_policy)
                and (formatted_ref or style.lower() == 'bibtex')
            )

    if not addon_resolved:
        raw_csl = request_bytes(csl_url, 'application/vnd.citationstyles.csl+json', 'DOI CSL-JSON')
        if raw_csl:
            try:
                parsed = json.loads(raw_csl.decode('utf-8'))
                if isinstance(parsed, dict) and matching_record(parsed, 'DOI CSL-JSON'):
                    csl_data = parsed
                    if parsed.get('title') or parsed.get('author'):
                        sources.append('DOI content negotiation')
                else:
                    errors.append('DOI CSL-JSON: response was not a metadata object.')
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f'DOI CSL-JSON: invalid JSON ({exc}).')

        accept_style = HEADERS_BY_STYLE.get(style.lower(), f"text/x-bibliography; style={csl_style_id}") + f'; locale={locale}'
        raw_style = request_bytes(csl_url, accept_style, f'DOI bibliography ({style})')
        if raw_style:
            raw_formats['doi_content_negotiation'] = raw_style.decode('utf-8', errors='replace')
            formatted_ref = _display_text(raw_formats['doi_content_negotiation'])
            formatting_method = 'doi_content_negotiation'

        raw_bibtex = request_bytes(csl_url, 'application/x-bibtex', 'DOI BibTeX')
        if raw_bibtex:
            bibtex_str = raw_bibtex.decode('utf-8', errors='replace').strip()

    if not csl_data.get('title') or not _author_list(csl_data) or not _metadata_year(csl_data):
        local_hit = check_local_zotero(c_doi)
        if local_hit:
            probe: Dict[str, Any] = {}
            _merge_local_zotero(probe, local_hit)
            local_reasons = _corrupted_csl_reasons(probe)
            if local_reasons:
                notices.append(
                    f"Rejected corrupted local Zotero library record ({'; '.join(local_reasons)}); "
                    "falling back to authoritative DOI metadata."
                )
            else:
                _merge_local_zotero(csl_data, local_hit)
                sources.append('local Zotero')

    # Cross-check the identifier and retain print/online dates even when CSL is complete.
    raw_crossref = None
    if not addon_resolved:
        crossref_url = f"https://api.crossref.org/works/{urllib.parse.quote(c_doi, safe='/')}"
        raw_crossref = request_bytes(crossref_url, 'application/json', 'Crossref API')
        if raw_crossref:
            try:
                payload = json.loads(raw_crossref.decode('utf-8'))
                crossref = payload.get('message', {}) if isinstance(payload, dict) else {}
                if isinstance(crossref, dict) and crossref and matching_record(crossref, 'Crossref'):
                    for field in ('title', 'volume', 'issue', 'page', 'article-number'):
                        old, new = _first_value(csl_data.get(field)), _first_value(crossref.get(field))
                        if old and new and _normalized_text(old) != _normalized_text(new):
                            conflicts.append({'field': field, 'selected': old, 'crossref': new})
                    if csl_data.get('author') and crossref.get('author') and _author_list(csl_data) != _author_list(crossref):
                        conflicts.append({'field': 'author', 'selected': csl_data['author'], 'crossref': crossref['author']})
                    _merge_crossref(csl_data, crossref)
                    sources.append('Crossref')
                else:
                    errors.append('Crossref API: response did not contain a matching work record.')
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f'Crossref API: invalid JSON ({exc}).')

    if not csl_data.get('title') or not _author_list(csl_data) or not _metadata_year(csl_data):
        query = urllib.parse.quote(f'DOI:{c_doi}', safe='')
        europepmc_url = (
            'https://www.ebi.ac.uk/europepmc/webservices/rest/search'
            f'?query={query}&format=json&resultType=core&pageSize=5'
        )
        raw_europepmc = request_bytes(europepmc_url, 'application/json', 'Europe PMC API')
        if raw_europepmc:
            try:
                payload = json.loads(raw_europepmc.decode('utf-8'))
                results = (payload.get('resultList') or {}).get('result', []) if isinstance(payload, dict) else []
                if isinstance(results, dict):
                    results = [results]
                exact_match = next(
                    (item for item in results if isinstance(item, dict)
                     and clean_doi(str(item.get('doi') or '')).casefold() == c_doi.casefold()),
                    None,
                ) if isinstance(results, list) else None
                if exact_match:
                    if _merge_europepmc(csl_data, exact_match, c_doi):
                        sources.append('Europe PMC')
                else:
                    errors.append('Europe PMC API: no exact DOI match in response.')
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f'Europe PMC API: invalid JSON ({exc}).')

    if not csl_data.get('title') or not _author_list(csl_data) or not _metadata_year(csl_data):
        corpus_metadata, corpus_source = _fetch_local_corpus_metadata(c_doi)
        if corpus_metadata:
            _merge_crossref(csl_data, corpus_metadata)
            sources.append(corpus_source or 'local corpus citation mention')
        elif corpus_source:
            errors.append(corpus_source)

    author_list = _author_list(csl_data)
    year = _metadata_year(csl_data, date_policy)
    title = _display_text(csl_data.get('title')).rstrip('.,; ')
    journal = _display_text(csl_data.get('container-title'))
    volume = _first_value(csl_data.get('volume'))
    issue = _first_value(csl_data.get('issue'))
    page = _first_value(csl_data.get('page'))
    article_number = _first_value(csl_data.get('article-number'))

    if conflicts:
        warnings.append('Metadata sources disagree; inspect conflicts before accepting the reference.')
    if not raw_crossref and not addon_resolved:
        warnings.append('Crossref cross-check was unavailable; resolved fields are not independently cross-checked.')
    if len(set(_publication_dates(csl_data).values())) > 1:
        notices.append('Publication dates differ; the selected year follows the explicit date policy.')
        warnings.append('Publication years differ; confirm that the selected date policy matches the cited version.')
    if title != _first_value(csl_data.get('title')):
        notices.append('Display title normalized for markup, whitespace, or trailing punctuation; original retained in csl_metadata.')
    for author in csl_data.get('author', []) if isinstance(csl_data.get('author'), list) else []:
        family = author.get('family', '') if isinstance(author, dict) else ''
        if family and ' ' in family and family.split()[0].casefold() not in ('de', 'del', 'dos', 'van', 'von', 'da', 'di', 'la', 'le', 'al') and author.get('given'):
            warnings.append('Multiword personal family name needs segmentation review; no author-name correction was guessed.')
    locator = page or article_number
    if formatted_ref and not _formatted_reference_matches_metadata(
            formatted_ref, author_list, year, title, c_doi, locator, style, csl_data,
            custom_csl=bool(custom_csl_xml)):
        formatted_ref = ''
        formatting_method = ''

    if not formatted_ref and style.lower() != 'bibtex' and not custom_csl_xml:
        formatter_url = 'https://citation.doi.org/format?' + urllib.parse.urlencode({'doi': c_doi, 'style': csl_style_id, 'lang': locale})
        raw_formatter = request_bytes(formatter_url, 'text/plain', 'DOI Citation Formatter')
        if raw_formatter:
            raw_formats['doi_citation_formatter'] = raw_formatter.decode('utf-8', errors='replace')
            candidate = _display_text(raw_formats['doi_citation_formatter'])
            if _formatted_reference_matches_metadata(candidate, author_list, year, title, c_doi, locator, style, csl_data):
                formatted_ref = candidate
                formatting_method = 'doi_citation_formatter'

    if bibtex_str:
        bib_year = re.search(r'\byear\s*=\s*[{"]?(\d{4})', bibtex_str, flags=re.I)
        bib_doi = re.search(r'\bdoi\s*=\s*[{"]([^}"\s]+)', bibtex_str, flags=re.I)
        bib_title = re.search(r'\btitle\s*=\s*[{"](.+?)[}"]\s*[,}]', bibtex_str, flags=re.I | re.S)
        if (not bib_year or bib_year.group(1) != year or not bib_doi
                or clean_doi(bib_doi.group(1)).casefold() != c_doi.casefold()
                or not bib_title or _normalized_text(bib_title.group(1)) != _normalized_text(title)):
            notices.append('Remote BibTeX year, DOI, or title disagreed with selected metadata; output rejected.')
            bibtex_str = ''
    if not bibtex_str and csl_data.get('type') not in ('chapter', 'book', 'report', 'proceedings', 'paper-conference'):
        bibtex_str = _format_bibtex(
            author_list, year or '', title, journal, volume, issue,
            page or article_number, c_doi,
        )
        if bibtex_str:
            sources.append('deterministic BibTeX formatting from resolved metadata')
            notices.append('BibTeX was rebuilt from selected metadata using the limited article exporter.')

    missing = []
    if not title:
        missing.append('title')
    if not author_list:
        missing.append('author')
    if not year:
        missing.append('publication year')
    if missing:
        details = '; '.join(errors) if errors else 'No source returned complete metadata.'
        return finalize({
            'doi': c_doi, 'title': title, 'journal': journal, 'year': year,
            'lead_author': author_list[0][0] if author_list else None,
            'authors': [f'{family}, {given}'.strip().rstrip(',') for family, given in author_list],
            'in_text_parenthetical': None, 'in_text_narrative': None,
            'bookmark_anchor': None, 'reference': None, 'bibtex': bibtex_str,
            'csl_metadata': csl_data,
            'error': f"Unable to resolve {c_doi}: missing {' and '.join(missing)}. {details}",
        })

    if not formatted_ref and style.lower() == 'bibtex' and bibtex_str:
        formatted_ref = bibtex_str
        formatting_method = 'bibtex'

    if not formatted_ref:
        if apa7 and not custom_csl_xml:
            if csl_data.get('type') in ('chapter', 'book', 'report', 'proceedings', 'paper-conference'):
                return finalize({'doi': c_doi, 'title': title, 'journal': journal, 'year': year,
                                 'authors': [f'{f}, {g}'.rstrip(', ') for f, g in author_list],
                                 'reference': None, 'in_text_parenthetical': None,
                                 'bibtex': '', 'csl_metadata': csl_data,
                                 'error': 'No validated CSL rendering for this work type; article-style fallback was refused.'})
            locator = page or article_number
            formatted_ref = _format_apa_reference(author_list, year, title, journal, volume, issue, locator, c_doi)
            sources.append('deterministic APA formatting from resolved metadata')
            formatting_method = 'deterministic_apa_fallback'
            warnings.append('Reference used a limited deterministic APA fallback; full CSL compliance requires review.')
        elif style.lower() == 'nature':
            locator = page or article_number
            formatted_ref = _format_nature_reference(
                author_list, year, title, journal, volume, locator, c_doi
            )
            if formatted_ref:
                sources.append('deterministic Nature formatting from resolved metadata')
                formatting_method = 'deterministic_nature_fallback'
                warnings.append('Reference used a limited deterministic Nature fallback; review the rendering.')
            else:
                details = '; '.join(errors) if errors else 'No verified journal abbreviation and complete locator were available.'
                return finalize({
                    'doi': c_doi, 'title': title, 'journal': journal, 'year': year,
                    'lead_author': author_list[0][0],
                    'authors': [f'{family}, {given}'.strip().rstrip(',') for family, given in author_list],
                    'in_text_parenthetical': None, 'in_text_narrative': None,
                    'bookmark_anchor': None, 'reference': None, 'bibtex': bibtex_str,
                    'csl_metadata': csl_data,
                    'error': f"Unable to format style {style!r} for {c_doi}. {details}",
                })
        else:
            details = '; '.join(errors) if errors else 'No source returned a formatted reference.'
            return finalize({
                'doi': c_doi, 'title': title, 'journal': journal, 'year': year,
                'lead_author': author_list[0][0],
                'authors': [f'{family}, {given}'.strip().rstrip(',') for family, given in author_list],
                'in_text_parenthetical': None, 'in_text_narrative': None,
                'bookmark_anchor': None, 'reference': None, 'bibtex': bibtex_str,
                'csl_metadata': csl_data,
                'error': f"Unable to format style {style!r} for {c_doi}. {details}",
            })

    if len(author_list) == 1:
        lead = author_list[0][0]
        in_text_paren = f'({lead}, {year})'
        in_text_narrative = f'{lead} ({year})'
    elif len(author_list) == 2:
        lead = author_list[0][0]
        in_text_paren = f'({lead} & {author_list[1][0]}, {year})'
        in_text_narrative = f'{lead} and {author_list[1][0]} ({year})'
    else:
        lead = author_list[0][0]
        in_text_paren = f'({lead} et al., {year})'
        in_text_narrative = f'{lead} et al. ({year})'
    if addon_in_text_paren and not re.search(r'\bn\.?\s*d\.?\b|^unknown\b', addon_in_text_paren, flags=re.I):
        if not apa7 or custom_csl_xml or (year and year in addon_in_text_paren):
            in_text_paren = addon_in_text_paren
    if addon_in_text_narrative and not re.search(r'\bn\.?\s*d\.?\b|^unknown\b', addon_in_text_narrative, flags=re.I):
        if apa7 and not custom_csl_xml:
            addon_in_text_narrative = re.sub(r'\s*&\s*', ' and ', addon_in_text_narrative)
        if not apa7 or custom_csl_xml or (year and year in addon_in_text_narrative):
            in_text_narrative = addon_in_text_narrative
    if formatted_ref and doi_format != 'url':
        formatted_ref = _apply_doi_format(formatted_ref, c_doi, doi_format)
    slug = re.sub(r'[^\w]+', '', lead.lower())
    bookmark = f'Ref_{slug}_{year}'

    result = {
        'doi': c_doi, 'title': title, 'journal': journal, 'year': year,
        'lead_author': lead,
        'authors': [f'{family}, {given}'.strip().rstrip(',') for family, given in author_list],
        'in_text_parenthetical': in_text_paren, 'in_text_narrative': in_text_narrative,
        'bookmark_anchor': bookmark, 'reference': formatted_ref, 'bibtex': bibtex_str,
        'csl_metadata': csl_data, 'source': '; '.join(dict.fromkeys(sources)),
    }
    if in_text_template:
        try:
            result['custom_in_text'] = in_text_template.format_map({
                'parenthetical': in_text_paren,
                'narrative': in_text_narrative,
                'lead': lead,
                'year': year,
                'doi': c_doi,
                'bookmark_anchor': bookmark,
            })
        except KeyError as exc:
            raise ValueError(f"Unknown placeholder in in_text_template: {exc}") from exc
    result['unique_bookmark_anchor'] = bookmark + '_' + hashlib.sha256(c_doi.casefold().encode()).hexdigest()[:10]
    return finalize(result)

_AUDIT_REFS_HEADING_RE = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*)?\*{0,2}(?:references|bibliography|works\s+cited|literature\s+cited|reference\s+list)\*{0,2}\s*:?\s*$"
)
_AUDIT_NEXT_TOP_HEADING_RE = re.compile(r"(?m)^#{1,2}\s+\S")
_AUDIT_DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?(10\.\d{4,9}/[^\s<>\]\"']+)", re.IGNORECASE)
_AUDIT_DOUBLED_DOI_RE = re.compile(r"https?://(?:dx\.)?doi\.org/[^\s]+https?://(?:dx\.)?doi\.org/", re.IGNORECASE)
_AUDIT_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*(?:\n|\Z)", re.DOTALL)
_NUMERIC_STYLES = frozenset({"nature", "science", "cell", "pnas", "ieee", "vancouver"})
_NON_AUTHOR_WORDS = frozenset({
    "in", "on", "at", "by", "for", "from", "with", "since", "after", "before", "until",
    "table", "figure", "fig", "section", "chapter", "equation", "eq", "box", "panel",
    "appendix", "supplementary", "see", "reviewed", "adapted", "modified", "data",
    "model", "version", "release", "report", "act", "directive", "regulation", "law",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})


def fetch_doi_cluster(dois: List[str], style: str = DEFAULT_STYLE, locale: str = 'en-US',
                      timeout: float = 10, csl_xml: Optional[str] = None,
                      zotero_url: Optional[str] = None,
                      disable_addon: bool = False) -> Dict[str, Any]:
    """Render a multi-item citation cluster + combined bibliography (Zotero 'Copy Citation' equivalent)."""
    cleaned = []
    for d in dois:
        c = clean_doi(d)
        if c and re.fullmatch(r'10\.\d{4,9}/\S+', c):
            if c.casefold() not in {x.casefold() for x in cleaned}:
                cleaned.append(c)
    out = {'dois': cleaned, 'cluster_parenthetical': None, 'bibliography': [], 'results': [], 'via': None}
    if not cleaned:
        out['error'] = 'No valid DOIs supplied.'
        return out

    if not (disable_addon or os.environ.get('ZOTERO_ADDON_DISABLE', '').strip().lower() in ('1', 'true', 'yes')):
        custom_url = zotero_url if zotero_url is not None else os.environ.get('ZOTERO_RESOLVER_URL')
        base_url = (custom_url if custom_url is not None else DEFAULT_ZOTERO_ADDON_URL).strip()
        if urllib.request.urlopen is not _ORIG_URLOPEN and custom_url is None:
            base_url = ''
        if base_url.startswith(('http://', 'https://')):
            body = json.dumps({
                'dois': cleaned,
                'style': normalize_csl_style(style),
                'locale': locale,
                **({'csl_xml': csl_xml} if csl_xml else {}),
            }).encode('utf-8')
            request = urllib.request.Request(
                base_url, data=body, method='POST',
                headers={'Accept': 'application/json', 'Content-Type': 'application/json',
                         'User-Agent': 'AntigravityZoteroCitation/2.1'},
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                with opener.open(request, timeout=max(timeout, len(cleaned) * 8)) as response:
                    payload = json.loads(response.read().decode('utf-8'))
                poisoned = isinstance(payload, dict) and any(
                    isinstance(r, dict) and r.get('source') == 'zotero_library'
                    and _corrupted_csl_reasons(r.get('csl_json') or {})
                    for r in payload.get('results') or []
                )
                if (isinstance(payload, dict) and payload.get('ok') is True
                        and payload.get('cluster_parenthetical') and not poisoned):
                    out.update({
                        'cluster_parenthetical': payload['cluster_parenthetical'],
                        'bibliography': payload.get('bibliography') or [],
                        'results': payload.get('results') or [],
                        'via': 'zotero_addon',
                    })
                    if payload.get('errors'):
                        out['errors'] = payload['errors']
                    return out
            except Exception:
                pass

    # Deterministic compose fallback: strip parens per item, merge same-author years.
    parts: List[str] = []
    refs: List[str] = []
    by_key: Dict[str, Dict[str, Any]] = {}
    for d in cleaned:
        res = fetch_doi_metadata(d, style=style, timeout=timeout, locale=locale,
                                 csl_path=None, zotero_url=zotero_url,
                                 disable_zotero_addon=disable_addon)
        out['results'].append(res)
        if res.get('reference'):
            refs.append(res['reference'])
        paren = (res.get('in_text_parenthetical') or '').strip()
        inner = paren[1:-1].strip() if paren.startswith('(') and paren.endswith(')') else paren
        if inner:
            m = re.match(r'^(.*?)[,\s]+((?:18|19|20)\d{2}[a-z]?)$', inner)
            if m:
                key = m.group(1).strip()
                if key in by_key:
                    by_key[key]['years'].append(m.group(2))
                else:
                    by_key[key] = {'authors': key, 'years': [m.group(2)]}
            else:
                parts.append(inner)
    for grp in by_key.values():
        parts.append(f"{grp['authors']}, {', '.join(grp['years'])}")
    if parts:
        out['cluster_parenthetical'] = f"({'; '.join(parts)})"
    out['bibliography'] = refs
    out['via'] = 'compose'
    return out


def _read_document_paragraphs(doc_path: Path) -> tuple[List[tuple[int, str]], bool]:
    """Read (index, text) paragraphs from .md/.txt (line idx) or .docx (w:p idx)."""
    suffix = doc_path.suffix.lower()
    if suffix == ".docx":
        w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        r_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
        rels_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
        with zipfile.ZipFile(doc_path) as zf:
            rels: Dict[str, str] = {}
            if "word/_rels/document.xml.rels" in zf.namelist():
                rels_root = ET.fromstring(zf.read("word/_rels/document.xml.rels"))
                for rel in rels_root.findall(f"{rels_ns}Relationship"):
                    rid = rel.attrib.get("Id")
                    target = rel.attrib.get("Target", "")
                    if rid and target:
                        rels[rid] = target
            doc_root = ET.fromstring(zf.read("word/document.xml"))
        paragraphs: List[tuple[int, str]] = []
        for para_idx, para in enumerate(doc_root.iter(f"{w_ns}p")):
            parts: List[str] = []
            extra_dois: List[str] = []
            for elem in para.iter():
                if elem.tag == f"{w_ns}t" and elem.text:
                    parts.append(elem.text)
                elif elem.tag == f"{w_ns}tab":
                    parts.append(" ")
                elif elem.tag == f"{w_ns}br":
                    parts.append("\n")
                elif elem.tag == f"{w_ns}hyperlink":
                    rid = elem.attrib.get(f"{r_ns}id")
                    target = rels.get(rid or "", "")
                    if target and "10." in target:
                        extra_dois.append(target)
            text = re.sub(r"[ \t]+", " ", "".join(parts)).strip()
            for target in extra_dois:
                c = clean_doi(target)
                if c and c.casefold() not in text.casefold():
                    text = f"{text} {target}".strip()
            if text:
                paragraphs.append((para_idx, text))
        return paragraphs, True

    raw = doc_path.read_text(encoding="utf-8", errors="replace")
    raw = _AUDIT_FRONTMATTER_RE.sub("", raw, count=1)
    return [(i, ln) for i, ln in enumerate(raw.splitlines())], False


def _split_body_and_references(items: List[tuple[int, str]], is_docx: bool) -> tuple[str, List[Dict[str, Any]], bool]:
    """Split document into (body_text, [{raw, span}], has_references_heading).

    span = (line_start, line_end) for .md/.txt or (para_index, para_index) for .docx.
    """
    lines = [t for _, t in items]
    indices = [i for i, _ in items]
    ref_heading_idx = None
    for idx, line in enumerate(lines):
        if _AUDIT_REFS_HEADING_RE.match(line.strip()):
            ref_heading_idx = idx
    if ref_heading_idx is None:
        return "\n".join(lines), [], False

    body_text = "\n".join(lines[:ref_heading_idx])
    tail = list(zip(indices[ref_heading_idx + 1:], lines[ref_heading_idx + 1:]))

    ref_lines: List[tuple[int, str]] = []
    for li, line in tail:
        if not is_docx and _AUDIT_NEXT_TOP_HEADING_RE.match(line.strip()):
            break
        ref_lines.append((li, line))

    if is_docx:
        entries = [{'raw': ln.strip(), 'span': (li, li)} for li, ln in ref_lines if ln.strip()]
        return body_text, entries, True

    raw_tail = "\n".join(ln for _, ln in ref_lines).strip()
    if not raw_tail:
        return body_text, [], True

    entry_start_re = re.compile(
        r"^(?:(?:\[\d+\]|\d+[.)]|[-*•])\s+|[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+,\s+[A-Z])"
    )
    entries: List[Dict[str, Any]] = []
    blocks: List[List[tuple[int, str]]] = []
    current_block: List[tuple[int, str]] = []
    for li, ln in ref_lines:
        if ln.strip():
            current_block.append((li, ln))
        elif current_block:
            blocks.append(current_block)
            current_block = []
    if current_block:
        blocks.append(current_block)

    for block in blocks:
        sub = [(li, ln.strip()) for li, ln in block if ln.strip()]
        if not sub:
            continue
        if len(sub) > 1 and sum(1 for _, ln in sub if entry_start_re.match(ln)) >= 2:
            current: List[tuple[int, str]] = []
            for li, ln in sub:
                if current and entry_start_re.match(ln):
                    entries.append({'raw': " ".join(t for _, t in current),
                                    'span': (current[0][0], current[-1][0])})
                    current = [(li, ln)]
                else:
                    current.append((li, ln))
            if current:
                entries.append({'raw': " ".join(t for _, t in current),
                                'span': (current[0][0], current[-1][0])})
        else:
            entries.append({'raw': " ".join(t for _, t in sub),
                            'span': (sub[0][0], sub[-1][0])})
    return body_text, entries, True


def _strip_ref_decorations(entry: str) -> str:
    text = re.sub(r"^\s*(?:\[\d+\]|\d+[.)]|[-*•])\s+", "", entry).strip()
    text = re.sub(r"\s*\[\[[^\]]+\]\]\s*$", "", text).strip()
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", lambda m: m.group(2) if "doi.org/" in m.group(2).lower() else m.group(1), text)
    text = re.sub(r"[*_`]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _split_bib_entries(raw_text: str) -> List[str]:
    """Split BibTeX text into @type{key,...} entry blocks with brace-depth tracking."""
    entries: List[str] = []
    for m in re.finditer(r"@\w+\s*\{", raw_text):
        depth = 0
        for i in range(m.end() - 1, len(raw_text)):
            if raw_text[i] == "{":
                depth += 1
            elif raw_text[i] == "}":
                depth -= 1
                if depth == 0:
                    entries.append(raw_text[m.start():i + 1])
                    break
    return entries


def _extract_entry_lead_and_year(entry: str) -> tuple[str, Optional[str], str]:
    """Return (lead_surname, year_digits, year_suffix) from a reference entry."""
    clean = _strip_ref_decorations(entry)
    if clean.lstrip().startswith("@"):
        m_auth = re.search(r"\bauthor\s*=\s*[\"{]?([^}\"]+)", clean, flags=re.I)
        lead = ""
        if m_auth:
            first_author = re.split(r"\s+and\s+", m_auth.group(1).strip(), maxsplit=1)[0].strip()
            parts = re.split(r",\s*", first_author)
            lead = parts[0].strip() if len(parts) > 1 else first_author.split()[-1]
        m_yr = re.search(r"\b(?:year|date)\s*=\s*[\"{]?((?:18|19|20)\d{2})", clean, flags=re.I)
        return lead, (m_yr.group(1) if m_yr else None), ""
    m_year = re.search(r"\(\s*((?:18|19|20)\d{2})([a-z])?(?:,\s*[^)]+)?\s*\)", clean)
    if not m_year:
        m_year = re.search(r"\b((?:18|19|20)\d{2})([a-z])?\b", clean)
    year = m_year.group(1) if m_year else None
    suffix = m_year.group(2) or "" if m_year else ""

    prefix = clean[:m_year.start()].strip() if m_year else clean[:80]
    first_chunk = re.split(r"[,;]", prefix, maxsplit=1)[0].strip()
    first_chunk = re.sub(r"\s+et\s+al\.?$", "", first_chunk, flags=re.IGNORECASE).strip()
    first_chunk = re.split(r"\s+(?:&|and)\s+", first_chunk, maxsplit=1)[0].strip()
    lead = first_chunk.rstrip(".") or first_chunk
    return lead, year, suffix


_DISCOURSE_LEAD_WORDS = frozenset({
    "the", "a", "an", "and", "but", "or", "so", "yet", "nor", "as", "if", "in", "on",
    "at", "by", "to", "for", "from", "with", "we", "they", "it", "he", "she", "its",
    "his", "her", "our", "their", "this", "that", "these", "those", "both", "all",
    "any", "each", "some", "most", "such", "no", "only", "just", "even", "still",
    "also", "one", "two", "three", "first", "second", "another", "other", "new",
    "old", "early", "late", "long", "short", "high", "low", "large", "small",
    "because", "although", "though", "while", "when", "where", "since", "after",
    "before", "during", "despite", "moreover", "furthermore", "additionally",
    "however", "notably", "interestingly", "recent", "several", "many", "using",
    "based", "following", "similar", "unlike", "overall", "thus", "therefore",
    "hence", "indeed", "given", "under", "across", "within", "between", "among",
    "according", "previously", "earlier", "later", "meanwhile", "conversely",
    "consistent", "supporting", "building", "extending", "including", "beyond",
    "previous", "current", "future", "work", "works", "studies", "study",
    "reference", "references", "citation", "table", "tables", "figure",
    "figures", "cellular", "notes", "note", "comments", "comment", "status",
    "proof", "concept", "proof-of-concept", "result", "results", "outcome",
    "evidence", "mechanism", "mechanisms", "approach", "approaches", "method",
    "methods", "example", "examples", "case", "cases", "context", "overview",
})


def _extract_body_in_text_citations(body_text: str) -> List[Dict[str, Any]]:
    """Extract parenthetical and narrative author-date in-text citations from body prose."""
    cleaned_body = re.sub(r"```.*?```", " ", body_text, flags=re.DOTALL)
    cleaned_body = re.sub(r"\[\[[^\]]+\]\]", "", cleaned_body)
    citations: List[Dict[str, Any]] = []

    # 1. Parenthetical citations: (Author, 2021), (A & B, 2014; C et al., 2020a)
    _surname = (
        r"(?:(?:van|von|de|der|den|del|do|dos|das|di|da|la|le|lo|al|ten|ter|op|af|zu|bin|ibn)\s+)*"
        r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+"
        r"(?:\s+(?:de|del|der|den|do|dos|das|van|von|da|di|la|le|lo|al|bin|ibn|ten|ter|op|af|zu)\s+"
        r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+)*"
        r"(?:\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+)?"
    )
    paren_re = re.compile(r"\(([^()\n]{4,240})\)")
    item_re = re.compile(
        r"^(?:(?:e\.g\.|i\.e\.|see|cf\.|reviewed\s+in|adapted\s+from|modified\s+from)\s*,?\s*)*"
        r"(?P<authors>" + _surname +
        r"(?:\s+(?:et\s+al\.?|&|and)\s+" + _surname + r"|\s+et\s+al\.?|(?:,\s*" + _surname + r")*\s*,?\s*(?:&|and)\s+" + _surname + r")?)"
        r",?\s+(?P<years>(?:18|19|20)\d{2}[a-z]?(?:\s*,\s*(?:18|19|20)\d{2}[a-z]?)*)$"
    )
    for m in paren_re.finditer(cleaned_body):
        inner = m.group(1).strip()
        if not re.search(r"\b(?:18|19|20)\d{2}[a-z]?\b", inner):
            continue
        for seg in inner.split(";"):
            seg_clean = seg.strip()
            im = item_re.match(seg_clean)
            if not im:
                continue
            auth_part = im.group("authors").strip()
            lead = re.split(r"\s+(?:et\s+al\.?|&|and)(?=\s|$)|,", auth_part, maxsplit=1)[0].strip()
            if lead.lower() in _NON_AUTHOR_WORDS:
                continue
            for ytok in re.findall(r"((?:18|19|20)\d{2})([a-z])?", im.group("years")):
                citations.append({
                    "kind": "parenthetical",
                    "raw": f"({inner})",
                    "seg_raw": seg_clean,
                    "authors_text": auth_part,
                    "lead": lead,
                    "year": ytok[0],
                    "suffix": ytok[1],
                })

    # 2. Narrative citations: Dong et al. (2021), Smanski and Voigt (2014)
    narr_re = re.compile(
        r"\b(?P<authors>" + _surname +
        r"(?:\s+(?:et\s+al\.?|(?:and|&)\s+" + _surname + r"))?)"
        r"\s*\(\s*(?P<year>(?:18|19|20)\d{2})(?P<suffix>[a-z])?\s*\)"
    )
    for m in narr_re.finditer(cleaned_body):
        auth_part = m.group("authors").strip()
        raw = m.group(0).strip()
        # Strip a discourse/sentence word absorbed as a bogus first surname token
        # ("Because Mei et al. (2024)" -> authors "Mei et al.", lead "Mei").
        words = auth_part.split()
        while len(words) > 1 and words[0].lower() in _DISCOURSE_LEAD_WORDS:
            words.pop(0)
        auth_part = " ".join(words)
        if auth_part != m.group("authors").strip():
            pos = raw.find(auth_part)
            if pos >= 0:
                raw = raw[pos:]
        lead = re.split(r"\s+(?:et\s+al\.?|&|and)(?=\s|$)", auth_part, maxsplit=1)[0].strip()
        if lead.lower() in _NON_AUTHOR_WORDS or len(lead) < 2:
            continue
        citations.append({
            "kind": "narrative",
            "raw": raw,
            "authors_text": auth_part,
            "lead": lead,
            "year": m.group("year"),
            "suffix": m.group("suffix") or "",
        })

    return citations


def _extract_numeric_in_text_indices(body_text: str) -> set[int]:
    """Extract numeric citation indices like [1], [1, 3], [2-5] from body text."""
    indices: set[int] = set()
    cleaned_body = re.sub(r"```.*?```", " ", body_text, flags=re.DOTALL)
    for m in re.finditer(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]", cleaned_body):
        for part in m.group(1).split(","):
            part = part.strip()
            rng = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", part)
            if rng:
                lo, hi = int(rng.group(1)), int(rng.group(2))
                if hi >= lo and hi - lo <= 50:
                    indices.update(range(lo, hi + 1))
            elif part.isdigit():
                indices.add(int(part))
    return indices


def audit_document(
    doc_path: str | Path,
    *,
    style: str = DEFAULT_STYLE,
    locale: str = "en-US",
    date_policy: str = "print",
    timeout: float = 10,
    max_retries: int = 2,
    threads: int = 6,
    csl_path: Optional[str] = None,
    doi_format: str = "url",
    in_text_template: Optional[str] = None,
    zotero_url: Optional[str] = None,
    disable_zotero_addon: bool = False,
    preserve_disambiguation_suffixes: bool = True,
    require_doi_in_references: bool = True,
    resolve_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    refs_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Audit citations and references in a .md, .docx, .txt, or .bib document against Zotero CSL."""
    path = Path(doc_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    is_bib = path.suffix.lower() == ".bib"
    external_refs = False
    if is_bib:
        raw_bib = path.read_text(encoding="utf-8", errors="replace")
        ref_entries = [{'raw': blk, 'span': None, 'from_bib': True} for blk in _split_bib_entries(raw_bib)]
        lines, is_docx = [], False
        body_text, has_refs_heading = "", bool(ref_entries)
    else:
        lines, is_docx = _read_document_paragraphs(path)
        body_text, ref_entries, has_refs_heading = _split_body_and_references(lines, is_docx)
        if not has_refs_heading and refs_path:
            ext = Path(refs_path).expanduser().resolve()
            if not ext.is_file():
                raise FileNotFoundError(f"External references file not found: {ext}")
            if ext.suffix.lower() == ".bib":
                ref_entries = [
                    {'raw': blk, 'span': None, 'from_bib': True}
                    for blk in _split_bib_entries(ext.read_text(encoding="utf-8", errors="replace"))
                ]
            else:
                ext_lines, ext_is_docx = _read_document_paragraphs(ext)
                _, ref_entries, _ = _split_body_and_references(ext_lines, ext_is_docx)
            has_refs_heading = bool(ref_entries)
            external_refs = has_refs_heading
    csl_style_id = normalize_csl_style(style)
    apa7 = is_apa7_style(style) and not csl_path
    numeric_style = csl_style_id.lower() in _NUMERIC_STYLES and not csl_path

    findings: List[Dict[str, Any]] = []
    if not has_refs_heading:
        findings.append({
            "severity": "error",
            "code": "MISSING_REFERENCES_SECTION",
            "message": "No References / Bibliography heading found in document.",
        })

    # Parse entries and collect DOIs
    parsed_refs: List[Dict[str, Any]] = []
    seen_dois: Dict[str, int] = {}
    unique_dois: List[str] = []

    for idx, entry_block in enumerate(ref_entries, 1):
        raw_entry = entry_block['raw']
        clean_entry = _strip_ref_decorations(raw_entry)
        entry_findings: List[Dict[str, Any]] = []

        if _AUDIT_DOUBLED_DOI_RE.search(raw_entry):
            entry_findings.append({
                "severity": "error",
                "code": "DOUBLED_DOI_URL",
                "message": "Reference contains a concatenated/doubled DOI URL.",
            })

        found_dois: List[str] = []
        for dm in _AUDIT_DOI_RE.finditer(raw_entry):
            d = clean_doi(dm.group(1))
            d = re.split(r"https?://", d, maxsplit=1)[0].rstrip(",.;")
            if d and re.fullmatch(r"10\.\d{4,9}/\S+", d):
                if d.casefold() not in {x.casefold() for x in found_dois}:
                    found_dois.append(d)

        primary_doi = found_dois[0] if found_dois else ""
        if len(found_dois) > 1:
            entry_findings.append({
                "severity": "warning",
                "code": "MULTIPLE_DOIS_IN_ENTRY",
                "message": f"Reference entry contains multiple distinct DOIs: {', '.join(found_dois)}",
            })
        if not primary_doi:
            if require_doi_in_references:
                entry_findings.append({
                    "severity": "warning",
                    "code": "MISSING_DOI",
                    "message": "Reference entry has no DOI; verify manually (non-DOI statutory/book or missing DOI).",
                })
        else:
            key = primary_doi.casefold()
            if key in seen_dois:
                entry_findings.append({
                    "severity": "error",
                    "code": "DUPLICATE_DOI",
                    "message": f"Duplicate DOI {primary_doi} (already listed at reference #{seen_dois[key]}).",
                })
            else:
                seen_dois[key] = idx
                unique_dois.append(primary_doi)

        doc_lead, doc_year, doc_suffix = _extract_entry_lead_and_year(raw_entry)
        parsed_refs.append({
            "index": idx,
            "raw": raw_entry,
            "clean": clean_entry,
            "span": entry_block.get('span'),
            "doi": primary_doi,
            "doc_lead": doc_lead,
            "doc_year": doc_year,
            "doc_suffix": doc_suffix,
            "findings": entry_findings,
            "resolved": None,
            "from_bib": entry_block.get('from_bib', is_bib),
        })

    # Resolve all unique DOIs via the updated Zotero pathway
    resolved_by_doi: Dict[str, Dict[str, Any]] = {}
    if unique_dois:
        def _resolve_one(d: str) -> tuple[str, Dict[str, Any]]:
            key = d.casefold()
            if resolve_cache is not None and key in resolve_cache:
                return d, resolve_cache[key]
            res = fetch_doi_metadata(
                d,
                style=style,
                timeout=timeout,
                date_policy=date_policy,
                locale=locale,
                max_retries=max_retries,
                csl_path=csl_path,
                doi_format=doi_format,
                in_text_template=in_text_template,
                zotero_url=zotero_url,
                disable_zotero_addon=disable_zotero_addon,
            )
            if resolve_cache is not None:
                resolve_cache[key] = res
            return d, res

        if len(unique_dois) == 1:
            d, res = _resolve_one(unique_dois[0])
            resolved_by_doi[d.casefold()] = res
        else:
            workers = max(1, min(threads, len(unique_dois)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                for d, res in ex.map(_resolve_one, unique_dois):
                    resolved_by_doi[d.casefold()] = res

    resolved_via_zotero = 0
    resolved_via_fallback = 0
    unresolved_count = 0

    for entry in parsed_refs:
        doi = entry["doi"]
        if not doi:
            continue
        res = resolved_by_doi.get(doi.casefold())
        entry["resolved"] = res
        if not res or res.get("error"):
            unresolved_count += 1
            entry["findings"].append({
                "severity": "error",
                "code": "UNRESOLVED_DOI",
                "message": (res or {}).get("error") or f"Unable to resolve DOI {doi}.",
            })
            continue

        if res.get("formatting_method") in ("zotero_csl_addon", "zotero_custom_csl"):
            resolved_via_zotero += 1
        else:
            resolved_via_fallback += 1

        clean_entry = entry["clean"]
        norm_entry = _normalized_text(clean_entry)
        bib_part = clean_entry if entry.get("from_bib") else re.split(r"https?://(?:dx\.)?doi\.org/|doi:\s*10\.", clean_entry, maxsplit=1, flags=re.I)[0]
        norm_bib = _normalized_text(bib_part)

        # 1. Lead author & APA author roster check
        lead = res.get("lead_author") or ""
        authors = res.get("authors") or []
        if lead and _normalized_text(lead) not in norm_entry:
            entry["findings"].append({
                "severity": "error",
                "code": "AUTHOR_MISMATCH",
                "message": f"Expected lead author {lead!r} not found in reference entry.",
            })
        if apa7 and authors:
            if 2 <= len(authors) <= 20:
                if re.search(r"\bet\s+al\.?", bib_part, flags=re.I):
                    entry["findings"].append({
                        "severity": "warning",
                        "code": "STYLE_FORMAT_DRIFT",
                        "message": f"APA 7th lists all authors up to 20 (paper has {len(authors)}); entry uses 'et al.'.",
                    })
                last_family = authors[-1].split(",", 1)[0].strip()
                if last_family and _normalized_text(last_family) not in norm_bib:
                    entry["findings"].append({
                        "severity": "error",
                        "code": "AUTHOR_MISMATCH",
                        "message": f"Expected last author {last_family!r} missing from reference entry.",
                    })
                author_prefix = re.split(r"\(\s*(?:18|19|20)\d{2}[a-z]?\s*\)", bib_part, maxsplit=1)[0]
                if not entry.get("from_bib") and "&" not in author_prefix and re.search(r"\band\b", author_prefix):
                    entry["findings"].append({
                        "severity": "warning",
                        "code": "STYLE_FORMAT_DRIFT",
                        "message": "APA 7th reference list uses '&' before the final author, not 'and'.",
                    })

        # 2. Year check (preserving disambiguation suffixes like 2019a/2019b)
        canon_year = str(res.get("year") or "")
        doc_year = entry["doc_year"]
        if canon_year:
            if not doc_year:
                entry["findings"].append({
                    "severity": "error",
                    "code": "YEAR_MISMATCH",
                    "message": f"Missing publication year in reference (expected {canon_year}).",
                })
            elif doc_year != canon_year:
                alt_years = set((res.get("publication_years") or {}).values())
                note = (
                    f" (matches alternative registry date {res.get('publication_years')}; check print vs online policy)"
                    if doc_year in alt_years
                    else ""
                )
                entry["findings"].append({
                    "severity": "error",
                    "code": "YEAR_MISMATCH",
                    "message": f"Reference year {doc_year!r} disagrees with canonical year {canon_year!r}{note}.",
                })

        # 3. Title check (catches wrong DOI pasted onto wrong paper)
        canon_title = res.get("title") or ""
        if canon_title:
            norm_title = _normalized_text(canon_title)
            title_tokens = [t for t in norm_title.split() if len(t) >= 3]
            entry_tokens = set(norm_entry.split())
            overlap = (
                sum(1 for t in title_tokens if t in entry_tokens) / len(title_tokens)
                if title_tokens
                else 1.0
            )
            if norm_title not in norm_entry and overlap < 0.65:
                entry["findings"].append({
                    "severity": "error",
                    "code": "TITLE_MISMATCH",
                    "message": f"Reference title disagrees with DOI record ({overlap:.0%} token overlap; expected {canon_title!r}).",
                })

        # 4. Journal & locator check
        canon_journal = res.get("journal") or ""
        if canon_journal:
            j_tokens = [t for t in _normalized_text(canon_journal).split() if len(t) >= 4]
            if _normalized_text(canon_journal) not in norm_bib and j_tokens:
                j_hits = sum(1 for t in j_tokens if t in norm_bib)
                if j_hits == 0:
                    entry["findings"].append({
                        "severity": "warning",
                        "code": "JOURNAL_OR_LOCATOR_MISMATCH",
                        "message": f"Expected journal {canon_journal!r} not found in reference entry.",
                    })
        csl_meta = res.get("csl_metadata") or {}
        vol = _first_value(csl_meta.get("volume"))
        locator = _first_value(csl_meta.get("page")) or _first_value(csl_meta.get("article-number"))
        bib_plain = bib_part.replace("–", "-").replace("—", "-")
        if vol and not re.search(rf"(?<!\w){re.escape(vol)}(?!\w)", bib_plain):
            entry["findings"].append({
                "severity": "warning",
                "code": "JOURNAL_OR_LOCATOR_MISMATCH",
                "message": f"Expected volume {vol!r} missing from reference entry.",
            })
        if locator:
            loc_start = re.split(r"[-–—]", locator, maxsplit=1)[0].strip()
            if loc_start and not re.search(rf"(?<!\w){re.escape(loc_start)}(?!\w)", bib_plain, flags=re.I):
                entry["findings"].append({
                    "severity": "warning",
                    "code": "JOURNAL_OR_LOCATOR_MISMATCH",
                    "message": f"Expected page/article locator {locator!r} missing from reference entry.",
                })

        # 5. DOI display format & overall style drift vs Zotero verbatim rendering
        expected_ref = res.get("reference") or ""
        if expected_ref:
            if not entry.get("from_bib") and doi_format == "url" and apa7 and f"https://doi.org/{doi.lower()}" not in clean_entry.lower():
                entry["findings"].append({
                    "severity": "warning",
                    "code": "STYLE_FORMAT_DRIFT",
                    "message": f"APA 7th expects DOI formatted as https://doi.org/{doi}.",
                })
            # Compare normalized text ignoring optional disambiguation letter on year (e.g. 2019a -> 2019)
            comparable_entry = (
                re.sub(r"\((\d{4})[a-z]\)", r"(\1)", clean_entry)
                if preserve_disambiguation_suffixes
                else clean_entry
            )
            if not entry.get("from_bib") and _normalized_text(comparable_entry) != _normalized_text(expected_ref):
                already_flagged = {f["code"] for f in entry["findings"]}
                if not already_flagged & {"AUTHOR_MISMATCH", "YEAR_MISMATCH", "TITLE_MISMATCH", "STYLE_FORMAT_DRIFT"}:
                    entry["findings"].append({
                        "severity": "warning",
                        "code": "STYLE_FORMAT_DRIFT",
                        "message": f"Reference formatting differs from canonical {style} rendering.",
                    })

    # Cross-check body in-text citations <-> References
    in_text_findings: List[Dict[str, Any]] = []
    matched_ref_indices: set[int] = set()
    body_citations: List[Dict[str, Any]] = []

    if numeric_style:
        cited_nums = _extract_numeric_in_text_indices(body_text)
        max_ref = len(parsed_refs)
        for num in sorted(cited_nums):
            if 1 <= num <= max_ref:
                matched_ref_indices.add(num)
            else:
                in_text_findings.append({
                    "severity": "error",
                    "code": "ORPHAN_IN_TEXT_CITATION",
                    "citation": f"[{num}]",
                    "message": f"Numeric citation [{num}] exceeds reference list count ({max_ref}).",
                })
    else:
        body_citations = _extract_body_in_text_citations(body_text)
        for cit in body_citations:
            cit_lead_norm = _normalized_text(cit["lead"])
            cit_lead_spaced = _norm_surname(cit["lead"])
            cit_year = cit["year"]
            cit_suffix = cit["suffix"]

            # Match against reference list by lead surname (doc or Zotero) + year (or surname-only for year mismatch detection)
            exact_matches = []
            surname_matches = []
            for entry in parsed_refs:
                res = entry["resolved"] or {}
                cand_leads = {
                    _normalized_text(x)
                    for x in (entry["doc_lead"], res.get("lead_author") or "")
                    if x
                }
                cand_leads_spaced = {
                    _norm_surname(x)
                    for x in (entry["doc_lead"], res.get("lead_author") or "")
                    if x
                }
                if cit_lead_norm not in cand_leads and not any(
                    c.endswith(" " + cit_lead_spaced) or cit_lead_spaced.endswith(" " + c)
                    for c in cand_leads_spaced
                ):
                    continue
                surname_matches.append(entry)
                cand_years = {x for x in (entry["doc_year"], str(res.get("year") or "")) if x}
                if cit_year in cand_years:
                    if not cit_suffix or not entry["doc_suffix"] or cit_suffix == entry["doc_suffix"]:
                        exact_matches.append(entry)

            if not exact_matches:
                if len(surname_matches) == 1:
                    m_entry = surname_matches[0]
                    matched_ref_indices.add(m_entry["index"])
                    res = m_entry["resolved"] or {}
                    expected_year = str(res.get("year") or m_entry["doc_year"] or "")
                    in_text_findings.append({
                        "severity": "error",
                        "code": "IN_TEXT_YEAR_MISMATCH",
                        "citation": cit["raw"],
                        "seg_raw": cit.get("seg_raw"),
                        "kind": cit["kind"],
                        "doc_year": cit_year,
                        "reference_index": m_entry["index"],
                        "message": f"In-text citation {cit['raw']} uses year {cit_year}, but reference #{m_entry['index']} has year {expected_year}.",
                        "expected_parenthetical": res.get("in_text_parenthetical"),
                        "expected_narrative": res.get("in_text_narrative"),
                    })
                else:
                    in_text_findings.append({
                        "severity": "error",
                        "code": "ORPHAN_IN_TEXT_CITATION",
                        "citation": cit["raw"],
                        "seg_raw": cit.get("seg_raw"),
                        "kind": cit["kind"],
                        "message": f"In-text citation {cit['raw']} has no matching entry in References.",
                    })
                continue

            for m_entry in exact_matches:
                matched_ref_indices.add(m_entry["index"])

            # Check APA 7th in-text formatting rules against Zotero canonical author count
            if apa7 and len(exact_matches) == 1:
                m_entry = exact_matches[0]
                res = m_entry["resolved"] or {}
                authors = res.get("authors") or []
                if authors:
                    n_auth = len(authors)
                    auth_txt = cit["authors_text"]
                    has_et_al = bool(re.search(r"\bet\s+al\.?", auth_txt, flags=re.I))
                    has_amp = "&" in auth_txt
                    has_and = bool(re.search(r"\band\b", auth_txt))
                    expected = (
                        res.get("in_text_parenthetical")
                        if cit["kind"] == "parenthetical"
                        else res.get("in_text_narrative")
                    )
                    if n_auth == 1 and (has_et_al or has_amp or has_and):
                        in_text_findings.append({
                            "severity": "warning",
                            "code": "IN_TEXT_FORMAT_DISCREPANCY",
                            "citation": cit["raw"],
                            "seg_raw": cit.get("seg_raw"),
                            "kind": cit["kind"],
                            "doc_year": cit["year"],
                            "doc_suffix": cit["suffix"],
                            "reference_index": m_entry["index"],
                            "message": f"Single-author work cited as {cit['raw']}; expected {expected}.",
                            "expected": expected,
                        })
                    elif n_auth == 2:
                        if has_et_al:
                            in_text_findings.append({
                                "severity": "warning",
                                "code": "IN_TEXT_FORMAT_DISCREPANCY",
                                "citation": cit["raw"],
                                "seg_raw": cit.get("seg_raw"),
                                "kind": cit["kind"],
                                "doc_year": cit["year"],
                                "doc_suffix": cit["suffix"],
                                "reference_index": m_entry["index"],
                                "message": f"Two-author APA 7th work should list both authors, not 'et al.': {cit['raw']} -> {expected}.",
                                "expected": expected,
                            })
                        elif cit["kind"] == "parenthetical" and has_and and not has_amp:
                            in_text_findings.append({
                                "severity": "warning",
                                "code": "IN_TEXT_FORMAT_DISCREPANCY",
                                "citation": cit["raw"],
                                "seg_raw": cit.get("seg_raw"),
                                "kind": cit["kind"],
                                "doc_year": cit["year"],
                                "doc_suffix": cit["suffix"],
                                "reference_index": m_entry["index"],
                                "message": f"Parenthetical APA 7th citation uses 'and' instead of '&': {cit['raw']} -> {expected}.",
                                "expected": expected,
                            })
                        elif cit["kind"] == "narrative" and has_amp and not has_and:
                            in_text_findings.append({
                                "severity": "warning",
                                "code": "IN_TEXT_FORMAT_DISCREPANCY",
                                "citation": cit["raw"],
                                "seg_raw": cit.get("seg_raw"),
                                "kind": cit["kind"],
                                "doc_year": cit["year"],
                                "doc_suffix": cit["suffix"],
                                "reference_index": m_entry["index"],
                                "message": f"Narrative APA 7th citation uses '&' instead of 'and': {cit['raw']} -> {expected}.",
                                "expected": expected,
                            })
                    elif n_auth >= 3 and not has_et_al:
                        in_text_findings.append({
                            "severity": "warning",
                            "code": "IN_TEXT_FORMAT_DISCREPANCY",
                            "citation": cit["raw"],
                            "seg_raw": cit.get("seg_raw"),
                            "kind": cit["kind"],
                            "doc_year": cit["year"],
                            "doc_suffix": cit["suffix"],
                            "reference_index": m_entry["index"],
                            "message": f"APA 7th uses 'et al.' from first citation for 3+ authors ({n_auth} authors): {cit['raw']} -> {expected}.",
                            "expected": expected,
                        })

    # Flag uncited references (only when body text exists and refs are the document's own)
    if body_text.strip() and not external_refs:
        for entry in parsed_refs:
            if entry["index"] not in matched_ref_indices:
                entry["findings"].append({
                    "severity": "warning",
                    "code": "UNCITED_REFERENCE",
                    "message": f"Reference #{entry['index']} ({entry['doc_lead'] or entry['doi'] or 'entry'}) is not cited in the document body.",
                })

    # Aggregate summary
    discrepancies_by_code: Dict[str, int] = {}
    error_count = 0
    warning_count = 0
    for f in findings + in_text_findings:
        discrepancies_by_code[f["code"]] = discrepancies_by_code.get(f["code"], 0) + 1
        if f["severity"] == "error":
            error_count += 1
        else:
            warning_count += 1
    for entry in parsed_refs:
        for f in entry["findings"]:
            discrepancies_by_code[f["code"]] = discrepancies_by_code.get(f["code"], 0) + 1
            if f["severity"] == "error":
                error_count += 1
            else:
                warning_count += 1

    per_reference_out = []
    for entry in parsed_refs:
        res = entry["resolved"] or {}
        per_reference_out.append({
            "index": entry["index"],
            "doi": entry["doi"] or None,
            "span": entry.get("span"),
            "document_reference": entry["raw"],
            "expected_reference": res.get("reference"),
            "expected_in_text_parenthetical": res.get("in_text_parenthetical"),
            "expected_in_text_narrative": res.get("in_text_narrative"),
            "source": res.get("source"),
            "formatting_method": res.get("formatting_method"),
            "findings": entry["findings"],
        })

    return {
        "document": str(path),
        "style": style,
        "csl_style_id": csl_style_id,
        "csl_path": str(Path(csl_path).expanduser()) if csl_path else None,
        "locale": locale,
        "date_policy": date_policy,
        "doi_format": doi_format,
        "external_references": str(Path(refs_path).expanduser().resolve()) if external_refs else None,
        "summary": {
            "total_references": len(parsed_refs),
            "unique_dois": len(unique_dois),
            "resolved_via_zotero_addon": resolved_via_zotero,
            "resolved_via_fallback": resolved_via_fallback,
            "unresolved_dois": unresolved_count,
            "in_text_citations_checked": len(body_citations),
            "errors": error_count,
            "warnings": warning_count,
            "discrepancies_by_code": discrepancies_by_code,
            "status": "FAIL" if error_count else "NEEDS_REVIEW" if warning_count else "PASS",
        },
        "document_findings": findings,
        "in_text_findings": in_text_findings,
        "references": per_reference_out,
    }


_REF_REPLACE_CODES = frozenset({
    "AUTHOR_MISMATCH", "YEAR_MISMATCH", "TITLE_MISMATCH",
    "STYLE_FORMAT_DRIFT", "DOUBLED_DOI_URL", "MULTIPLE_DOIS_IN_ENTRY",
})
def _parse_orphan_citation(text: str, finding: Dict[str, Any]) -> tuple[str, str, List[str]]:
    """Extract (lead_surname, year, extra_surnames) from an orphan citation raw/seg."""
    t = (text or "").strip()
    t = re.sub(r"^\(|\)$", "", t).strip()
    m_year = re.search(r"\b((?:18|19|20)\d{2})[a-z]?\b", t)
    year = m_year.group(1) if m_year else (finding.get("doc_year") or "")
    auth = re.split(r"\b(?:18|19|20)\d{2}", t, maxsplit=1)[0]
    auth = re.sub(r"\(\s*$", "", auth).strip().rstrip(",")
    auth = re.sub(r"^(?:e\.g\.|i\.e\.|see|cf\.|reviewed\s+in)\s*,?\s*", "", auth, flags=re.I)
    names = [n.strip() for n in re.split(r"\s*(?:&|and|,)\s*", auth) if n.strip() and not re.match(r"^et\s+al\.?$", n, re.I)]
    names = [n for n in names if not re.match(r"^(?:18|19|20)\d{2}[a-z]?$", n)]
    lead = names[0] if names else ""
    lead = re.sub(r"^(?:the\s+)?((?:van|von|de|der|den|del|do|dos|das|di|da|la|le|lo|al|ten|ter|op|af|zu|bin|ibn)\s+)*"
                  r"(.*?)$", lambda m: (m.group(1) or "") + m.group(2), lead, flags=re.I).strip()
    return lead, year, names[1:]


def _crossref_query(url: str, timeout: float = 10) -> Optional[Dict[str, Any]]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "antigravity-citation-audit/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")).get("message") or {}
    except Exception:
        return None


def _surname_match(cand_norms: List[str], surname: str) -> bool:
    sn = _norm_surname(surname)
    return bool(sn) and any(
        c == sn or c.endswith(" " + sn) or sn.endswith(" " + c) for c in cand_norms
    )


_ORPHAN_BOGUS_LEAD_RE = re.compile(r"^(?:et\s+al\.?|al\.?|anonymous|unknown)$", re.IGNORECASE)
_ET_AL_FAMILY_RE = re.compile(r"\bet\s+al\.?", re.IGNORECASE)
_TITLE_CONTEXT_STOPWORDS = frozenset({
    "about", "above", "after", "again", "against", "also", "among", "because", "been", "before", "being",
    "between", "both", "could", "does", "during", "each", "from", "have", "having", "here", "into", "more",
    "most", "much", "once", "only", "other", "over", "same", "should", "some", "such", "than", "that",
    "their", "them", "then", "there", "these", "they", "this", "those", "through", "under", "until", "upon",
    "using", "very", "were", "what", "when", "where", "which", "while", "will", "with", "within", "without",
    "would", "your", "toward", "towards", "study", "analysis", "review",
})


def _title_context_tokens(title: str) -> List[str]:
    tokens = re.findall(r"[a-z]+", _display_text(title).casefold())
    return list(dict.fromkeys(t for t in tokens if len(t) >= 4 and t not in _TITLE_CONTEXT_STOPWORDS))


def _orphan_context_window(body_text: str, seg_text: str, citation: str, lead: str, year: str, radius: int = 200) -> str:
    """Text around an orphan citation in the manuscript body (empty when it cannot be located)."""
    body = re.sub(r"\s+", " ", body_text or "")
    probes = [re.sub(r"\s+", " ", re.sub(r"^\(|\)$", "", (t or "").strip())).strip() for t in (seg_text, citation)]
    for probe in probes:
        at = body.find(probe) if probe else -1
        if at >= 0:
            return body[max(0, at - radius): at + len(probe) + radius]
    if lead and year:
        match = re.search(rf"{re.escape(lead)}.{{0,80}}?\b{re.escape(year)}", body, re.IGNORECASE)
        if match:
            return body[max(0, match.start() - radius): match.end() + radius]
    return ""


def _crossref_find_orphan_doi(lead: str, year: str, extra_leads: List[str], timeout: float = 10,
                              context_text: str = "") -> Optional[str]:
    """Crossref bibliographic search for an orphan citation; returns DOI only when the
    lead author + publication year match, co-author surnames are present, and (when
    context_text is given) the work's title words are corroborated by the citing text."""
    lead = (lead or "").strip()
    if len(lead) < 2 or not year or not re.fullmatch(r"(?:18|19|20)\d{2}", year):
        return None
    norm_lead = _norm_surname(lead)
    if (not norm_lead or norm_lead in _NON_AUTHOR_WORDS or norm_lead in _DISCOURSE_LEAD_WORDS
            or _ORPHAN_BOGUS_LEAD_RE.match(lead) or _ORPHAN_BOGUS_LEAD_RE.match(norm_lead)):
        return None
    msg = _crossref_query(
        "https://api.crossref.org/works?" + urllib.parse.urlencode({
            "query.bibliographic": f"{lead} {year}",
            "filter": f"from-pub-date:{year}-01-01,until-pub-date:{year}-12-31",
            "rows": "10",
            "select": "DOI,author,title,issued",
        }),
        timeout,
    )
    context_words = set(re.findall(r"[a-z]+", (context_text or "").casefold()))
    for it in (msg or {}).get("items") or []:
        doi = clean_doi(it.get("DOI") or "")
        authors = it.get("author") or []
        fams = [_norm_surname(a.get("family", "")) for a in authors if a.get("family")]
        if not doi or not fams or not _surname_match([fams[0]], lead):
            continue
        if _ET_AL_FAMILY_RE.search(next(a for a in authors if a.get("family"))["family"]):
            continue
        if doi.casefold().startswith("10.17504/protocols.io.") and "protocols.io" not in (context_text or "").casefold():
            continue
        if extra_leads and not all(_surname_match(fams, e) for e in extra_leads):
            continue
        if context_text:
            tokens = _title_context_tokens(_first_value(it.get("title")))
            shared = sum(1 for t in tokens if t in context_words)
            if shared < 2 and not (shared >= 1 and extra_leads and len(tokens) <= 4):
                continue
        return doi
    return None


def _crossref_find_doi_by_entry(bib_part: str, doc_year: Optional[str], timeout: float = 10) -> Optional[str]:
    """Attach a DOI to a no-DOI reference via Crossref title query; verified by title overlap,
    year match, and lead-author presence in the entry text."""
    probe = re.sub(r"\s+", " ", bib_part).strip()[:160]
    if len(probe) < 15:
        return None
    msg = _crossref_query(
        "https://api.crossref.org/works?" + urllib.parse.urlencode({
            "query.bibliographic": probe,
            "rows": "5",
            "select": "DOI,author,title,issued",
        }),
        timeout,
    )
    norm_bib = _normalized_text(bib_part)
    for it in msg.get("items") or []:
        doi = clean_doi(it.get("DOI") or "")
        title = _first_value(it.get("title"))
        if not doi or not title:
            continue
        title_tokens = [t for t in _normalized_text(title).split() if len(t) >= 3]
        bib_tokens = set(norm_bib and re.sub(r"\s+", " ", " ".join(c for c in bib_part if c.isalnum() or c == " ")).split())
        overlap = sum(1 for t in title_tokens if t in bib_tokens) / len(title_tokens) if title_tokens else 0
        if overlap < 0.65:
            continue
        fams = [_norm_surname(a.get("family", "")) for a in (it.get("author") or []) if a.get("family")]
        if fams and _norm_surname(bib_part.split(",")[0].split("(")[0]) not in fams and not _surname_match(fams, bib_part.split(",")[0].split("(")[0]):
            continue
        if doc_year:
            issued = _first_value((it.get("issued") or {}).get("date-parts"))
            issued_year = str((it.get("issued") or {}).get("date-parts", [[None]])[0][0] or "")
            if issued_year and issued_year != str(doc_year):
                continue
        return doi
    return None


def _ref_cited_in_body(body_text: str, lead: str, year: str, suffix: str = "") -> bool:
    """Verify whether lead surname + year co-occur in body text (deletion safety check)."""
    bt = " ".join(_norm_surname(body_text).split())
    ln = _norm_surname(lead)
    if not ln or not year:
        return False
    for m in re.finditer(re.escape(ln), bt):
        window = bt[max(0, m.start() - 10): m.end() + 90]
        if re.search(rf"\b{re.escape(str(year))}{re.escape(suffix)}\b", window):
            return True
    return False


def _docx_append_ref_para(root, w_ns: str, text: str, template_para=None) -> None:
    """Append a new w:p (optionally cloning template formatting) before w:sectPr."""
    import copy as _copy
    body = root.find(f"{w_ns}body")
    if body is None:
        return
    sect = body.find(f"{w_ns}sectPr")
    if template_para is not None:
        newp = _copy.deepcopy(template_para)
        _docx_rewrite_para(newp, text, w_ns)
    else:
        newp = ET.Element(f"{w_ns}p")
        run = ET.SubElement(newp, f"{w_ns}r")
        t = ET.SubElement(run, f"{w_ns}t")
        t.text = text
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    if sect is not None:
        body.insert(list(body).index(sect), newp)
    else:
        body.append(newp)


_BIB_PATCH_CODES = frozenset({
    "AUTHOR_MISMATCH", "YEAR_MISMATCH", "TITLE_MISMATCH", "JOURNAL_OR_LOCATOR_MISMATCH",
    "MISSING_DOI",
})


def _bib_patch_entry(raw: str, resolved: Dict[str, Any], codes: set) -> str:
    """Patch BibTeX fields in-place with canonical metadata (citekey preserved)."""
    meta = resolved.get("csl_metadata") or {}
    patches: Dict[str, str] = {}
    if "AUTHOR_MISMATCH" in codes and resolved.get("authors"):
        patches["author"] = " and ".join(resolved["authors"])
    if "YEAR_MISMATCH" in codes and resolved.get("year"):
        patches["year"] = str(resolved["year"])
    if "TITLE_MISMATCH" in codes and resolved.get("title"):
        patches["title"] = resolved["title"]
    if "JOURNAL_OR_LOCATOR_MISMATCH" in codes:
        for field, key in (("journal", "container-title"), ("volume", "volume"),
                           ("number", "issue"), ("pages", "page")):
            val = _first_value(meta.get(key)) or _display_text(meta.get(key))
            if val:
                patches[field] = str(val)
    doi = resolved.get("doi")
    if doi:
        patches["doi"] = doi

    new = raw
    for field, value in patches.items():
        field_re = rf"(\b{field}\s*=\s*[{{\"']?)([^}}\"\n]*)"
        if re.search(field_re, new, flags=re.IGNORECASE):
            new = re.sub(
                field_re,
                lambda m, f=field, v=value: m.group(1) + v,
                new,
                count=1,
                flags=re.IGNORECASE,
            )
        else:
            # field absent: insert before the entry's closing brace
            stripped = new.rstrip()
            if stripped.endswith("}"):
                new = stripped[:-1].rstrip().rstrip(",") + f",\n  {field} = {{{value}}}\n}}"
    return new


def _docx_para_text(p, w_ns: str) -> str:
    parts: List[str] = []
    for elem in p.iter():
        if elem.tag == f"{w_ns}t" and elem.text:
            parts.append(elem.text)
        elif elem.tag == f"{w_ns}tab":
            parts.append(" ")
        elif elem.tag == f"{w_ns}br":
            parts.append("\n")
    return "".join(parts)


def _docx_rewrite_para(p, new_text: str, w_ns: str) -> None:
    xml_space = "{http://www.w3.org/XML/1998/namespace}space"
    ts = list(p.iter(f"{w_ns}t"))
    if not ts:
        run = ET.SubElement(p, f"{w_ns}r")
        t = ET.SubElement(run, f"{w_ns}t")
        t.text = new_text
        t.set(xml_space, "preserve")
        return
    ts[0].text = new_text
    ts[0].set(xml_space, "preserve")
    for t in ts[1:]:
        t.text = ""


def _docx_replace_span(p, start: int, end: int, new_text: str, w_ns: str) -> bool:
    """Replace concatenated-text span [start, end) inside a w:p, preserving run props.
    w:tab/w:br count as 1-char pseudo-runs to match _docx_para_text offsets."""
    xml_space = "{http://www.w3.org/XML/1998/namespace}space"
    ts = list(p.iter())
    offset = 0
    inserted = False
    for t in ts:
        if t.tag in (f"{w_ns}tab", f"{w_ns}br"):
            offset += 1
            continue
        if t.tag != f"{w_ns}t":
            continue
        text = t.text or ""
        t_s, t_e = offset, offset + len(text)
        offset = t_e
        if t_e <= start or t_s >= end:
            continue
        pre = text[:max(0, start - t_s)]
        post = text[max(0, end - t_s):]
        if not inserted:
            t.text = pre + new_text + post
            inserted = True
        else:
            t.text = pre + post
        t.set(xml_space, "preserve")
    return inserted


def apply_audit_fixes(
    doc_path: str | Path,
    *,
    out_path: Optional[str | Path] = None,
    style: str = DEFAULT_STYLE,
    locale: str = "en-US",
    date_policy: str = "print",
    timeout: float = 10,
    max_retries: int = 2,
    threads: int = 6,
    csl_path: Optional[str] = None,
    doi_format: str = "url",
    zotero_url: Optional[str] = None,
    disable_zotero_addon: bool = False,
    refs_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run audit, replace discrepant references/citations with Zotero canonical forms,
    write fixed document (in-place + .bak, or to out_path), and re-audit to verify."""
    path = Path(doc_path).expanduser().resolve()
    suffix = path.suffix.lower()
    is_bib = suffix == ".bib"
    is_docx = suffix == ".docx"

    cache: Dict[str, Dict[str, Any]] = {}
    report = audit_document(
        path, style=style, locale=locale, date_policy=date_policy, timeout=timeout,
        max_retries=max_retries, threads=threads, csl_path=csl_path,
        doi_format=doi_format, zotero_url=zotero_url,
        disable_zotero_addon=disable_zotero_addon, resolve_cache=cache,
        refs_path=refs_path,
    )

    ref_by_index = {r["index"]: r for r in report["references"]}
    ref_replacements: List[Dict[str, Any]] = []
    intext_replacements: List[Dict[str, Any]] = []
    ref_removals: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    external_refs = bool(report.get("external_references"))

    # Body text for UNCITED verification (recomputed locally, no network)
    if is_bib:
        body_text_for_cited = ""
    else:
        doc_lines, doc_is_docx = _read_document_paragraphs(path)
        body_text_for_cited, _, _ = _split_body_and_references(doc_lines, doc_is_docx)

    # --- Reference-level fixes ---
    for ref in report["references"]:
        codes = {f["code"] for f in ref["findings"]}
        expected = ref.get("expected_reference")
        if is_bib:
            res = cache.get((ref.get("doi") or "").casefold()) if ref.get("doi") else None
            if "MISSING_DOI" in codes and not ref.get("doi") and res is None:
                lead0, yr0, _ = _extract_entry_lead_and_year(ref["document_reference"])
                doi = _crossref_find_doi_by_entry(ref["document_reference"], yr0, timeout=timeout)
                if doi:
                    res = fetch_doi_metadata(
                        doi, style=style, timeout=timeout, date_policy=date_policy, locale=locale,
                        max_retries=max_retries, csl_path=csl_path, doi_format=doi_format,
                        zotero_url=zotero_url, disable_zotero_addon=disable_zotero_addon,
                    )
                    if res and not res.get("error"):
                        cache[doi.casefold()] = res
                    else:
                        res = None
            if codes & _BIB_PATCH_CODES and res:
                patched = _bib_patch_entry(ref["document_reference"], res, codes)
                if patched != ref["document_reference"]:
                    ref_replacements.append({"kind": "bib_entry", "old": ref["document_reference"], "new": patched, "codes": sorted(codes)})
            continue
        if external_refs:
            continue
        # UNCITED_REFERENCE: verify absence in body, then queue removal; if actually cited, fall through
        if "UNCITED_REFERENCE" in codes:
            lead0, yr0, sfx0 = _extract_entry_lead_and_year(ref["document_reference"])
            if lead0 and yr0 and not _ref_cited_in_body(body_text_for_cited, lead0, yr0, sfx0):
                if ref.get("doi"):
                    ref_removals.append(ref)
                else:
                    skipped.append({"reference": ref["document_reference"][:120], "code": "UNCITED_REFERENCE",
                                    "reason": "non-DOI/statutory reference preserved (manual review required)"})
                continue
        if "MISSING_DOI" in codes and not ref.get("doi"):
            lead0, yr0, _ = _extract_entry_lead_and_year(ref["document_reference"])
            doi = _crossref_find_doi_by_entry(ref["document_reference"], yr0, timeout=timeout)
            if doi:
                res = fetch_doi_metadata(
                    doi, style=style, timeout=timeout, date_policy=date_policy, locale=locale,
                    max_retries=max_retries, csl_path=csl_path, doi_format=doi_format,
                    zotero_url=zotero_url, disable_zotero_addon=disable_zotero_addon,
                )
                if res and not res.get("error") and res.get("reference"):
                    cache[doi.casefold()] = res
                    ref_replacements.append({"kind": "reference", "index": ref["index"], "span": ref.get("span"),
                                             "old": ref["document_reference"], "new": res["reference"],
                                             "codes": sorted(codes | {"MISSING_DOI"})})
                    continue
            skipped.append({"reference": ref["document_reference"][:120], "code": "MISSING_DOI",
                            "reason": "no verified Crossref record (statute/book/non-DOI source likely)"})
            continue
        if codes & _REF_REPLACE_CODES and expected:
            ref_replacements.append({"kind": "reference", "index": ref["index"], "span": ref.get("span"),
                                     "old": ref["document_reference"], "new": expected, "codes": sorted(codes)})

    # --- Orphan resolution via Crossref author+year search ---
    resolved_orphans: Dict[str, Dict[str, Any]] = {}
    inserted_refs: List[str] = []
    for f in report["in_text_findings"]:
        if f["code"] != "ORPHAN_IN_TEXT_CITATION":
            continue
        seg_text = f.get("seg_raw") or f.get("citation") or ""
        lead, year, extra = _parse_orphan_citation(seg_text, f)
        context = _orphan_context_window(body_text_for_cited, seg_text, f.get("citation") or "", lead, year) if lead and year else ""
        doi = _crossref_find_orphan_doi(lead, year, extra, timeout=timeout, context_text=context) if context else None
        if not doi:
            skipped.append({**f, "resolution": f"no verified Crossref match for {lead} ({year})"})
            continue
        res = fetch_doi_metadata(
            doi, style=style, timeout=timeout, date_policy=date_policy, locale=locale,
            max_retries=max_retries, csl_path=csl_path, doi_format=doi_format,
            zotero_url=zotero_url, disable_zotero_addon=disable_zotero_addon,
        )
        if not res or res.get("error"):
            skipped.append({**f, "resolution": f"Crossref DOI {doi} found but full metadata resolution failed"})
            continue
        cache[doi.casefold()] = res
        resolved_orphans[f.get("seg_raw") or f["citation"]] = res
        if not is_bib and res.get("reference") and res["reference"] not in inserted_refs:
            inserted_refs.append(res["reference"])

    # --- In-text fixes: group parenthetical findings by full parens; narrative per raw ---
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for f in report["in_text_findings"]:
        if f["code"] in ("ORPHAN_IN_TEXT_CITATION",):
            continue
        groups.setdefault(f["citation"], []).append(f)

    for raw, group in groups.items():
        kind = group[0].get("kind")
        if kind == "narrative":
            expected = group[0].get("expected") or group[0].get("expected_narrative")
            if not expected:
                orph = resolved_orphans.get(raw)
                if orph:
                    expected = orph.get("in_text_narrative")
            if expected:
                intext_replacements.append({"kind": "narrative", "old": raw, "new": expected})
            continue

        # parenthetical: rebuild inner segs; multi-year same-lead groups go through cluster
        inner = raw[1:-1]
        segs = [s.strip() for s in inner.split(";")]
        flagged = {f.get("seg_raw"): f for f in group}
        dois = []
        multi_year_same_lead = len(group) > 1 and len({f.get("seg_raw") for f in group}) == 1
        if multi_year_same_lead:
            for f in sorted(group, key=lambda x: x.get("doc_year") or ""):
                ri = f.get("reference_index")
                if ri and ref_by_index.get(ri, {}).get("doi"):
                    dois.append(ref_by_index[ri]["doi"])
        if dois and len(dois) == len(group):
            cluster = fetch_doi_cluster(
                dois, style=style, locale=locale, timeout=timeout,
                zotero_url=zotero_url, disable_addon=disable_zotero_addon,
            )
            if cluster.get("cluster_parenthetical"):
                intext_replacements.append({
                    "kind": "cluster", "old": raw, "new": cluster["cluster_parenthetical"],
                    "via": cluster.get("via"), "dois": dois,
                })
                continue

        new_inner_parts: List[str] = []
        for seg in segs:
            f = flagged.get(seg)
            if not f:
                orph = resolved_orphans.get(seg)
                if orph and orph.get("in_text_parenthetical"):
                    new_inner_parts.append(orph["in_text_parenthetical"].strip().strip("()").strip())
                else:
                    new_inner_parts.append(seg)
                continue
            expected = f.get("expected") or f.get("expected_parenthetical") or ""
            exp_inner = expected[1:-1].strip() if expected.startswith("(") and expected.endswith(")") else expected
            new_inner_parts.append(exp_inner if exp_inner else seg)
        new_paren = f"({'; '.join(new_inner_parts)})"
        if new_paren != raw:
            intext_replacements.append({"kind": "parenthetical", "old": raw, "new": new_paren})

    # --- Apply ---
    target = Path(out_path).expanduser().resolve() if out_path else path
    applied = {"references": 0, "bib_entries": 0, "in_text": 0,
               "references_added": 0, "references_removed": 0}

    if is_bib:
        text = path.read_text(encoding="utf-8", errors="replace")
        for rep in ref_replacements:
            if rep["old"] in text:
                text = text.replace(rep["old"], rep["new"], 1)
                applied["bib_entries"] += 1
    elif is_docx:
        w_uri = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        w_ns = f"{{{w_uri}}}"
        with zipfile.ZipFile(path) as zin:
            items = {i.filename: zin.read(i.filename) for i in zin.infolist()}
        raw_xml = items["word/document.xml"]
        for _evt, ns in ET.iterparse(io.BytesIO(raw_xml), events=("start-ns",)):
            prefix, uri = ns
            try:
                ET.register_namespace(prefix if prefix else "" , uri)
            except ValueError:
                pass
        root = ET.fromstring(raw_xml)
        paras = list(root.iter(f"{w_ns}p"))
        parent_map = {c: p for p in root.iter() for c in p}

        # locate References heading para index
        refs_para = None
        for i, p in enumerate(paras):
            if _AUDIT_REFS_HEADING_RE.match(_docx_para_text(p, w_ns).strip()):
                refs_para = i
        body_paras = paras[:refs_para] if refs_para is not None else paras

        for rep in intext_replacements:
            if len(rep["old"]) < 6:
                skipped.append({"citation": rep["old"], "reason": "suspiciously short replacement span"})
                continue
            hit = False
            for p in body_paras:
                ptext = _docx_para_text(p, w_ns)
                idx = ptext.find(rep["old"])
                while idx >= 0:
                    if _docx_replace_span(p, idx, idx + len(rep["old"]), rep["new"], w_ns):
                        hit = True
                    ptext = _docx_para_text(p, w_ns)
                    idx = ptext.find(rep["old"], idx + len(rep["new"]))
            if hit:
                applied["in_text"] += 1
            else:
                skipped.append({"citation": rep["old"], "reason": "span not found in body paragraphs"})

        for rep in ref_replacements:
            span = rep.get("span")
            if span and paras[span[0]] is not None:
                _docx_rewrite_para(paras[span[0]], rep["new"], w_ns)
                applied["references"] += 1

        # remove verified-uncited reference paragraphs
        for ref in ref_removals:
            span = ref.get("span")
            if span and paras[span[0]] is not None:
                parent = parent_map.get(paras[span[0]])
                if parent is not None:
                    parent.remove(paras[span[0]])
                    applied["references_removed"] += 1

        # append resolved-orphan reference entries (clone last ref para for formatting)
        # skipped when --refs supplies an external bibliography — new refs belong there
        if inserted_refs and not report.get("external_references"):
            template = paras[refs_para + 1] if refs_para is not None and refs_para + 1 < len(paras) else None
            if refs_para is None:
                _docx_append_ref_para(root, w_ns, "References", template)
            for txt in inserted_refs:
                _docx_append_ref_para(root, w_ns, txt, template)
                applied["references_added"] += 1
        elif inserted_refs:
            for txt in inserted_refs:
                skipped.append({"resolved_orphan_reference": txt,
                                "reason": "resolved via Crossref; belongs in the parent bibliography (--refs), not appended to this file"})

        items["word/document.xml"] = ET.tostring(root, xml_declaration=True, encoding="UTF-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target == path:
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zout:
            for name, data in items.items():
                zout.writestr(name, data)
    else:
        # .md / .txt — span-based ref replacement + literal in-text replacement
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        body_text, ref_blocks, has_refs = _split_body_and_references(
            [(i, ln) for i, ln in enumerate(_AUDIT_FRONTMATTER_RE.sub("", raw_text, count=1).splitlines())], False)
        lines = raw_text.splitlines()
        fm_match = _AUDIT_FRONTMATTER_RE.match(raw_text)
        fm_offset = fm_match.group(0).count("\n") if fm_match else 0
        # apply all original-index span ops bottom-up so earlier spans stay valid
        span_ops: List[tuple] = []
        for rep in ref_replacements:
            span = rep.get("span")
            if span:
                span_ops.append((span[0], span[1], rep["new"], "replace"))
        for ref in ref_removals:
            span = ref.get("span")
            if span:
                span_ops.append((span[0], span[1], None, "remove"))
        for s0, s1, new_text, op in sorted(span_ops, key=lambda x: x[0], reverse=True):
            a, b = s0 + fm_offset, s1 + fm_offset + 1
            if op == "remove":
                del lines[a:b]
                applied["references_removed"] += 1
            else:
                lines[a:b] = [new_text]
                applied["references"] += 1
        # append resolved-orphan reference entries at end of refs section (or as a new section)
        # skipped when --refs supplies an external bibliography — new refs belong there
        if inserted_refs and not report.get("external_references"):
            heading_idx = next((i for i, ln in enumerate(lines) if _AUDIT_REFS_HEADING_RE.match(ln.strip())), None)
            if heading_idx is None:
                lines += ["", "## References", ""] + inserted_refs
            else:
                tail_end = len(lines)
                for i in range(len(lines) - 1, heading_idx, -1):
                    if lines[i].strip():
                        tail_end = i + 1
                        break
                lines[tail_end:tail_end] = inserted_refs
            applied["references_added"] += len(inserted_refs)
        elif inserted_refs:
            for txt in inserted_refs:
                skipped.append({"resolved_orphan_reference": txt,
                                "reason": "resolved via Crossref; belongs in the parent bibliography (--refs), not appended to this file"})
        # in-text: operate on lines before the refs heading
        heading_line = None
        for i, ln in enumerate(lines):
            if _AUDIT_REFS_HEADING_RE.match(ln.strip()):
                heading_line = i
        bound = heading_line if heading_line is not None else len(lines)
        for rep in intext_replacements:
            if len(rep["old"]) < 6:
                skipped.append({"citation": rep["old"], "reason": "suspiciously short replacement span"})
                continue
            hit = False
            for i in range(bound):
                if rep["old"] in lines[i]:
                    lines[i] = lines[i].replace(rep["old"], rep["new"])
                    hit = True
            if hit:
                applied["in_text"] += 1
            else:
                skipped.append({"citation": rep["old"], "reason": "not found in body text"})

    if not is_docx:
        if target == path:
            bak = path.with_suffix(path.suffix + ".bak")
            shutil.copy2(path, bak)
            applied_bak = str(bak)
        else:
            applied_bak = None
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text if is_bib else "\n".join(lines) + ("\n" if raw_text.endswith("\n") else ""), encoding="utf-8")
    else:
        applied_bak = str(path.with_suffix(path.suffix + ".bak")) if target == path else None

    post = audit_document(
        target, style=style, locale=locale, date_policy=date_policy, timeout=timeout,
        max_retries=max_retries, threads=threads, csl_path=csl_path,
        doi_format=doi_format, zotero_url=zotero_url,
        disable_zotero_addon=disable_zotero_addon, resolve_cache=cache,
        refs_path=refs_path,
    )

    return {
        "document": str(path),
        "output": str(target),
        "backup": applied_bak,
        "pre_audit": report["summary"],
        "applied": applied,
        "skipped": skipped,
        "post_audit": post["summary"],
        "audit_report": report,
        "post_audit_report": post,
    }


def _format_audit_report(report: Dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"Citation & Reference Audit: {report['document']}",
        f"Style: {report['style']} (CSL: {report['csl_style_id']}{' | custom: ' + report['csl_path'] if report.get('csl_path') else ''}) | Locale: {report['locale']} | Date Policy: {report['date_policy']}",
        f"Status: {s['status']} | Errors: {s['errors']} | Warnings: {s['warnings']}",
        f"References: {s['total_references']} ({s['unique_dois']} unique DOIs: {s['resolved_via_zotero_addon']} via Zotero add-on, {s['resolved_via_fallback']} via fallback, {s['unresolved_dois']} unresolved)",
    ]
    if s["discrepancies_by_code"]:
        lines.append("Discrepancies: " + ", ".join(f"{k}={v}" for k, v in sorted(s["discrepancies_by_code"].items())))
    for f in report["document_findings"]:
        lines.append(f"  [{f['severity'].upper()}] {f['code']}: {f['message']}")
    if report["in_text_findings"]:
        lines.append("\nIn-Text Citation Discrepancies:")
        for f in report["in_text_findings"]:
            lines.append(f"  [{f['severity'].upper()}] {f['code']}: {f['message']}")
    ref_issues = [r for r in report["references"] if r["findings"]]
    if ref_issues:
        lines.append("\nReference Discrepancies:")
        for r in ref_issues:
            lines.append(f"  Ref #{r['index']} (DOI: {r['doi'] or 'NONE'} | Source: {r['source'] or 'n/a'}):")
            for f in r["findings"]:
                lines.append(f"    [{f['severity'].upper()}] {f['code']}: {f['message']}")
            if r.get("expected_reference"):
                lines.append(f"    Expected ({report['style']}): {r['expected_reference']}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Zotero-standard DOI citation, reference, and document audit engine (default: APA 7th).")
    parser.add_argument("dois", nargs="*", help="One or more DOIs to process.")
    parser.add_argument("--file", "-f", help="Text file containing one DOI per line.")
    parser.add_argument("--audit", "-a", help="Audit references and in-text citations in a document (.md, .docx, .txt, .bib) against Zotero CSL.")
    parser.add_argument("--fix", action="store_true", help="With --audit: replace discrepant references/citations with Zotero canonical forms (in-place + .bak, or --out).")
    parser.add_argument("--refs", default=None, help="With --audit: use an external reference list (.bib or document) when the audited file has no References section (e.g., supplementary files).")
    parser.add_argument("--out", help="With --fix: write fixed document here instead of modifying in place.")
    parser.add_argument("--style", "-s", default=None, help="Citation style (default: apa7th; supports nature, science, cell, pnas, chicago, harvard, ieee, vancouver, apa-6th, or any Zotero CSL style ID/URL).")
    parser.add_argument("--csl", default=None, help="Path to a custom local .csl XML style file (rendered via Zotero add-on v1.1.0+).")
    parser.add_argument("--config", "-c", default=None, help="Path to custom JSON config file (or set ZOTERO_CITATION_CONFIG).")
    parser.add_argument("--doi-format", choices=("url", "bare", "prefix"), default=None, help="DOI display format in references (default: url).")
    parser.add_argument("--in-text-template", default=None, help="Optional custom in-text format template, e.g. '{parenthetical}[[{bookmark_anchor}]]'.")
    parser.add_argument("--zotero-url", default=None, help="Override local Zotero add-on endpoint URL.")
    parser.add_argument("--no-zotero-addon", action="store_true", help="Bypass the local Zotero add-on and use remote/fallback resolvers directly.")
    parser.add_argument("--threads", "-t", type=int, default=None, help="Concurrent DOI workers (default: 6)")
    parser.add_argument("--locale", default=None, help="Citation locale (default: en-US)")
    parser.add_argument("--date-policy", choices=("print", "issued", "online"), default=None,
                        help="Publication-year priority (default: print); all returned dates remain visible")
    parser.add_argument("--timeout", type=float, default=None, help="Per-request timeout in seconds (default: 10)")
    parser.add_argument("--max-retries", type=int, default=None, help="Maximum attempts per request, 1–5 (default: 2)")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero for review warnings / style drift as well as errors")
    parser.add_argument("--json", action="store_true", help="Output full JSON object.")
    parser.add_argument("--output", "-o", help="File to write results to.")
    args = parser.parse_args()

    try:
        cfg = load_citation_config(args.config)
    except ValueError as exc:
        parser.error(str(exc))

    style = args.style or cfg.get("style") or DEFAULT_STYLE
    csl_path = args.csl or cfg.get("csl")
    locale = args.locale or cfg.get("locale") or "en-US"
    date_policy = args.date_policy or cfg.get("date_policy") or "print"
    doi_format = args.doi_format or cfg.get("doi_format") or "url"
    in_text_template = args.in_text_template if args.in_text_template is not None else cfg.get("in_text_template")
    zotero_url = args.zotero_url if args.zotero_url is not None else cfg.get("zotero_url")
    disable_zotero_addon = bool(args.no_zotero_addon or cfg.get("disable_zotero_addon", False))
    threads = args.threads if args.threads is not None else int(cfg.get("threads", 6))
    timeout = args.timeout if args.timeout is not None else float(cfg.get("timeout", 10))
    max_retries = args.max_retries if args.max_retries is not None else int(cfg.get("max_retries", 2))
    preserve_suffixes = bool(cfg.get("preserve_disambiguation_suffixes", True))
    require_doi_refs = bool(cfg.get("require_doi_in_references", True))

    if threads < 1 or timeout <= 0 or not 1 <= max_retries <= 5:
        parser.error("threads and timeout must be positive; max-retries must be between 1 and 5")
    if not re.fullmatch(r'[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*', locale):
        parser.error("invalid locale")

    if args.audit:
        try:
            if args.fix:
                result = apply_audit_fixes(
                    args.audit,
                    out_path=args.out,
                    style=style,
                    locale=locale,
                    date_policy=date_policy,
                    timeout=timeout,
                    max_retries=max_retries,
                    threads=threads,
                    csl_path=csl_path,
                    doi_format=doi_format,
                    zotero_url=zotero_url,
                    disable_zotero_addon=disable_zotero_addon,
                    refs_path=args.refs,
                )
                if args.json:
                    out_text = json.dumps(result, indent=2, ensure_ascii=False)
                else:
                    lines = [_format_audit_report(result["audit_report"])]
                    lines.append(
                        f"\nApplied fixes: {result['applied']['references']} references replaced, "
                        f"{result['applied'].get('references_added', 0)} added (orphan resolutions), "
                        f"{result['applied'].get('references_removed', 0)} removed (uncited), "
                        f"{result['applied']['bib_entries']} bib entries, "
                        f"{result['applied']['in_text']} in-text citations"
                    )
                    if result["backup"]:
                        lines.append(f"Backup: {result['backup']}")
                    lines.append(f"Output: {result['output']}")
                    if result["skipped"]:
                        lines.append(f"Skipped (manual review): {len(result['skipped'])}")
                    lines.append(
                        f"Post-fix status: {result['post_audit']['status']} "
                        f"(errors={result['post_audit']['errors']}, warnings={result['post_audit']['warnings']})"
                    )
                    out_text = "\n".join(lines)
                if args.output:
                    with open(args.output, "w", encoding="utf-8") as f:
                        f.write(out_text + "\n")
                    print(f"Fix report written to: {args.output}")
                else:
                    print(out_text)
                post = result["post_audit"]
                return 1 if post["errors"] > 0 or (args.strict and post["warnings"] > 0) else 0

            report = audit_document(
                args.audit,
                style=style,
                locale=locale,
                date_policy=date_policy,
                timeout=timeout,
                max_retries=max_retries,
                threads=threads,
                csl_path=csl_path,
                doi_format=doi_format,
                in_text_template=in_text_template,
                zotero_url=zotero_url,
                disable_zotero_addon=disable_zotero_addon,
                preserve_disambiguation_suffixes=preserve_suffixes,
                require_doi_in_references=require_doi_refs,
                refs_path=args.refs,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"Audit failed: {exc}", file=sys.stderr)
            return 2

        out_text = json.dumps(report, indent=2, ensure_ascii=False) if args.json else _format_audit_report(report)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(out_text + "\n")
            print(f"Audit report written to: {args.output}")
        else:
            print(out_text)
        summary = report["summary"]
        return 1 if summary["errors"] > 0 or (args.strict and summary["warnings"] > 0) else 0

    dois = []
    if args.dois:
        dois.extend(args.dois)
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            for line in f:
                d = clean_doi(line)
                if d and not d.startswith('#'):
                    dois.append(d)
    unique_dois = {}
    for value in dois:
        normalized = clean_doi(value)
        unique_dois.setdefault(normalized.casefold(), normalized)
    dois = list(unique_dois.values())

    if not dois:
        parser.print_help()
        sys.exit(1)

    def resolve(doi):
        return fetch_doi_metadata(
            doi,
            style=style,
            timeout=timeout,
            date_policy=date_policy,
            locale=locale,
            max_retries=max_retries,
            csl_path=csl_path,
            doi_format=doi_format,
            in_text_template=in_text_template,
            zotero_url=zotero_url,
            disable_zotero_addon=disable_zotero_addon,
        )

    if len(dois) == 1:
        results = [resolve(dois[0])]
    else:
        worker_count = max(1, min(threads, len(dois)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
            results = list(executor.map(resolve, dois))

    if args.json:
        out_text = json.dumps(results if len(results) > 1 else results[0], indent=2, ensure_ascii=False)
    else:
        blocks = []
        for r in results:
            if r.get('error'):
                blocks.append(f"DOI: {r['doi']}\nERROR: {r['error']}")
                continue
            block = (
                f"DOI:                   {r['doi']}\n"
                f"In-Text Parenthetical: {r['in_text_parenthetical']}\n"
                f"In-Text Narrative:     {r['in_text_narrative']}\n"
                f"Word Bookmark Anchor:  {r['bookmark_anchor']}\n"
                f"Reference ({style.upper()}):  {r['reference']}\n"
            )
            if r.get('custom_in_text'):
                block += f"Custom In-Text:        {r['custom_in_text']}\n"
            if r['bibtex']:
                block += f"\nBibTeX:\n{r['bibtex']}\n"
            blocks.append(block)
        out_text = ("\n" + "="*75 + "\n\n").join(blocks)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(out_text + "\n")
        print(f"Results written to: {args.output}")
    else:
        print(out_text)
    failed = [r for r in results if r.get('error')]
    for result in failed:
        print(f"Citation lookup failed for {result['doi']}: {result['error']}", file=sys.stderr)
    review = [r for r in results if r.get('review_required') and not r.get('error')]
    for result in review:
        print(f"Citation needs review for {result['doi']}: {'; '.join(result.get('warnings', []))}", file=sys.stderr)
    return 1 if failed or (args.strict and review) else 0

if __name__ == '__main__':
    sys.exit(main())
