"""High-performance, upgraded RAG engine for Antigravity Research Wiki and Raw Papers.

Upgrades:
1. Accelerated SQLite FTS5 retrieval (<100ms) with Schema v3 and weighted structural BM25.
2. Dynamic Intent-Adaptive Capping (Survey: 1, Deep-Dive: 4-6, General: 2).
3. Section-Aware Deduplication & Lexical Jaccard MMR Scoring.
4. Calibrated Entity-Level Grounding Verifier (verifying genes, QTLs, alleles, numbers).
5. Multi-Query Decomposition and Multi-Clause Reciprocal Rank Fusion (RRF k=60).
6. Domain-Specific Biotechnology Synonym Expander & Exact Entity Protection.
7. Local Claim Verification (--verify) & Citation Backfill (--backfill).
"""

from __future__ import annotations

import collections
import math
import re
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

# Setup workspace paths
HERE = Path(__file__).resolve().parent
WORKSPACE_ROOT = HERE.parent if HERE.name == "research-wiki" else HERE
WIKI_DIR = HERE / "wiki" if HERE.name == "research-wiki" else HERE / "research-wiki" / "wiki"
RAW_INDEX_PATH = HERE / "raw" / "raw_passage_index.sqlite3" if HERE.name == "research-wiki" else HERE / "research-wiki" / "raw" / "raw_passage_index.sqlite3"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

_SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from research_retrieval import (  # noqa: E402
    FullTextSearch,
    SearchResult,
    _canonical_doc_key,
    _extract_doc_fidelity_meta,
    _extract_title,
    _is_excluded_path,
    _is_reference_or_citation_passage,
    _load_fidelity_manifest,
    _normalize_fidelity_flag,
    _normalize_flagged_pages,
    _parse_frontmatter,
    _sqlite_table_columns,
    _strip_page_markers,
    allows_fidelity_flag,
    build_fidelity_annotations,
    get_extraction_fidelity_policy,
)


def _read_frontmatter_citation(rel_path: str | None, base_dirs: Sequence[Path] = ()) -> dict[str, Any]:
    """Read saved citation/reference YAML frontmatter from a source markdown file if present."""
    if not rel_path:
        return {}
    candidate = Path(rel_path)
    paths = [candidate] if candidate.is_absolute() else [d / rel_path for d in base_dirs]
    for p in paths:
        if not p.is_file():
            continue
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                head = f.read(4096)
            if not head.startswith("---"):
                return {}
            return _parse_frontmatter(head)
        except OSError:
            return {}
    return {}
from paper_catalog import PaperCatalog, catalog  # noqa: E402
from sentence_verifier import verify_summary_against_source  # noqa: E402
from paper_metadata import _clean_doi_candidate  # noqa: E402
try:  # identity gate is optional: retrieval must work without a built manifest
    from corpus_identity_gate import CorpusIdentityGate  # noqa: E402
except ImportError:  # pragma: no cover
    CorpusIdentityGate = None  # type: ignore[assignment]


QUERY_SCAFFOLDING_STOPWORDS = frozenset(
    {
        "explain", "techniques", "technique", "generating", "generate",
        "methods", "method", "describe", "description", "what", "are", "the",
        "for", "and", "with", "how", "does", "from", "into", "using", "used",
        "which", "their", "that", "this", "these", "give", "list", "all",
        "survey", "overview", "detailed", "about", "such", "some", "between",
        "through", "across", "versus", "without", "where", "when", "while",
    }
)

DOMAIN_SYNONYM_CLUSTERS: dict[str, list[str]] = {
    "vegetatively propagated": [
        "vegetative", "clonal", "rootstock", "woody", "perennial", "tuber",
        "potato", "cassava", "banana", "citrus", "poplar", "sugarcane", "grapevine", "strawberry"
    ],
    "transgene-free": [
        "transgene-free", "dna-free", "t-dna-free", "marker-free", "rnp",
        "ribonucleoprotein", "transient"
    ],
    "protoplast": [
        "protoplast", "protoplasts", "single cell", "peg transfection", "peg-mediated"
    ],
    "meristem": [
        "meristem", "meristems", "shoot apical meristem", "sam", "axillary bud"
    ],
    "viral vector": [
        "vige", "geminivirus", "trv", "pvx", "rhabdovirus", "tobravirus", "potexvirus"
    ],
}

_GENE_QTL_RE = re.compile(
    r"\b([A-Z][a-z]{1,3}[A-Z0-9][A-Za-z0-9._-]*"  # e.g., TaMFT, ZmNST2, AtFT, Cas9, DMR6-2
    r"|[a-z]{3,4}[A-Z0-9][A-Za-z0-9._-]*"  # e.g., codA, nptII, gusA, sacB, oct4
    r"|Q[A-Z][a-z]+(?:\.[a-z0-9]+-[0-9][A-Z]?(?:\.[0-9]+)?)?"  # e.g., QPhs.ocs-3A.1, QPhs
    r"|q[A-Z0-9]+-[0-9][A-Z]?"  # e.g., qPHS-3A
    r"|[A-Z]{2,6}[0-9]+(?:[A-Z0-9._-]*)"  # e.g., GBSS1, PPO, ALS
    r"|IPR[0-9]{6})\b"  # InterPro accessions
)
_PERCENTAGE_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?\s*%")
_NUMERIC_MEASURE_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s*[x×]\s*10\^?[0-9-]+|\s*bp|\s*mM|\s*μM|\s*nM|\s*mg/L|\s*g/L|°C)\b", re.IGNORECASE)

_PAPER_AUTHOR_RE = re.compile(r"\b([a-z]{3,15})[_\s]+(20\d\d|19\d\d)\b")
_SLUG_AUTHOR_YEAR_RE = re.compile(r"(?:^|_)(?:[a-z]{1,4}_)?([a-z]{2,20})(?:_[a-z]{1,4})?_(19\d\d|20\d\d)(?:_|$)")
_SCAFFOLD_PREFIX_RE = re.compile(
    r"^(?:explain|describe|what\s+(?:are|is)|list(?:\s+all)?|give(?:\s+me)?|overview\s+of|discuss|summarize|details\s+on)"
    r"(?:\s+(?:the|all|some|various|different|major|key))?"
    r"(?:\s+(?:techniques|methods|approaches|strategies|protocols|mechanisms|functions|roles|aspects))?"
    r"(?:\s+(?:for|of|in|to|about))?"
    r"(?:\s+(?:generating|producing|developing|editing|transforming|creating|making))?\s*",
    re.IGNORECASE,
)
_COMP_MATCH_RE = re.compile(r"\b(?:vs\.?|versus|compare|between)\b\s+(.+)", re.IGNORECASE)
_COMP_SPLIT_RE = re.compile(r"\b(?:and|vs\.?|versus|with|to)\b", re.IGNORECASE)
_CLEAN_SUBQUERY_PREFIX_RE = re.compile(
    r"^(?:generating|producing|developing|editing|transforming|creating|making)\s+",
    re.IGNORECASE,
)
_SEMI_COMMA_SPLIT_RE = re.compile(r";\s*|,\s*(?:and\s+)?", re.IGNORECASE)
_AND_SPLIT_RE = re.compile(r"\s+and\s+", re.IGNORECASE)
_REFERENCES_HEADING_RE = re.compile(r"(?im)^\s*#{0,6}\s*\**references\**\s*:?\s*$")
_WIKILINK_SLUG_RE = re.compile(r"\[\[([^\]|#]+?)(?:[#|][^\]]*)?\]\]")


def _compute_adaptive_window(n_tokens: int) -> int:
    """Compute dynamic proximity window scaling from 240 up to 800 chars."""
    if n_tokens <= 2:
        return 240
    return min(800, max(240, 240 + (n_tokens - 2) * 140))


@dataclass
class RAGResponse:
    query: str
    answer: str
    hits: list[dict[str, Any]]
    model: str
    retrieval_mode: str
    intent: str
    retrieval_ms: float
    synthesis_ms: float
    total_ms: float
    grounding_ok: bool
    grounding_confidence: float
    verified_entities: list[str]
    unsupported_entities: list[str]
    invalid_citations: list[str]
    verified_dois: list[str] = field(default_factory=list)
    sanitized_dois: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClaimVerificationResult:
    claim: str
    verdict: str  # "SUPPORTED" | "CONTRADICTED" | "NOT_FOUND"
    confidence: float
    reason: str
    primary_source: str | None = None
    canonical_key: str | None = None
    path: str | None = None
    section: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    evidence_snippet: str | None = None
    extraction_warning: str = ""
    extraction_pdf_path: str = ""
    extraction_flagged_pages: list[int] = field(default_factory=list)
    retrieval_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CitationBackfillResult:
    statement: str
    markdown_citation: str
    slug: str
    doi: str
    title: str
    authors: str
    year: int
    path: str
    section: str
    lines: str
    excerpt: str
    score: float = 0.0
    total_ms: float = 0.0
    extraction_warning: str = ""
    extraction_pdf_path: str = ""
    extraction_flagged_pages: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- Retrieval fusion constants -------------------------------------------------
# Reciprocal Rank Fusion damping constant (Cormack et al.); 60 is the standard.
_RRF_K = 60.0
# How deep into each ranked list RRF contributions are counted.
_RRF_LIST_DEPTH = 60
_FTS_CANDIDATE_POOL = 150

# --- Adaptive retrieval-depth constants ---------------------------------------
# Intent -> default evidence depth when top_k is None (--adaptive-k). Exemplar
# defaults: broad surveys need diversity (large), general lookups need focus
# (small). Retune against eval_rag_recall.py mean matched rank if changed.
_ADAPTIVE_TOP_K: dict[str, int] = {
    "survey_list": 15,
    "paper_deep_dive": 12,
    "mechanistic_deep_dive": 10,
    "general": 8,
}
_ADAPTIVE_MAX_K = 15
_ADAPTIVE_MIN_K = 3
# Conservative tail truncation: in adaptive mode only, drop the MMR-ordered tail
# starting at the first hit whose RRF mass falls below this fraction of the top
# hit (never below _ADAPTIVE_MIN_K). Truncation shortens from the end, so the
# adaptive result stays a strict prefix of the explicit top_k=_ADAPTIVE_MAX_K
# result. Explicit top_k requests are never truncated.
_RRF_TAIL_RATIO = 0.25


def _tokenize_text_set(text: str) -> set[str]:
    """Tokenize text into lowercase alphanumeric token set for Jaccard similarity."""
    return set(re.findall(r"\b[a-z0-9_-]{3,}\b", text.lower()))


def _jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute Jaccard token overlap between two token sets."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    if not intersection:
        return 0.0
    union = len(set_a) + len(set_b) - intersection
    return intersection / union if union > 0 else 0.0


def _extract_scientific_entities(text: str) -> set[str]:
    """Extract gene symbols, QTLs, accessions, percentages, and measurements."""
    entities = set()
    for m in _GENE_QTL_RE.finditer(text):
        token = m.group(1).strip()
        if token.lower() not in {"this", "that", "from", "with", "table", "figure", "path", "year", "ref", "rna", "dna", "crispr", "cas9", "ncbi"}:
            entities.add(token)
    for m in _PERCENTAGE_RE.finditer(text):
        entities.add(m.group(0).strip())
    for m in _NUMERIC_MEASURE_RE.finditer(text):
        entities.add(m.group(0).strip())
    return entities


DOI_EXTRACT_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>\]\)]+)", re.IGNORECASE)


def audit_and_sanitize_dois(
    answer: str,
    retrieved_hits: Sequence[dict[str, Any]] | None = None,
    paper_catalog: PaperCatalog | None = None,
) -> tuple[str, list[str], list[str]]:
    """Deterministic post-processing gate reconciling fabricated DOIs, fixing citation labels, and guaranteeing reference completeness."""
    cat = paper_catalog or catalog
    retrieved_hits = retrieved_hits or []
    retrieved_dois: set[str] = set()
    for h in retrieved_hits:
        if h.get("doi"):
            retrieved_dois.add(h["doi"].lower().strip())

    verified_dois: list[str] = []
    sanitized_dois: list[str] = []

    # 1. Normalize any stray (Evidence Chunk X)[[slug]] or (Chunk X)[[slug]] into (Author et al., Year)[[slug]]
    def _chunk_cite_repl(match):
        slug = match.group(1).strip()
        meta = cat.get_metadata(slug)
        if meta and meta.first_author and meta.year:
            return f"({meta.first_author} et al., {meta.year})[[{slug}]]"
        elif meta and meta.year:
            return f"({slug}, {meta.year})[[{slug}]]"
        return f"[[{slug}]]"

    answer = re.sub(r"\((?:Evidence\s+)?(?:Chunk|doc_?)\s*\d+\)\s*\[\[([^\]]+)\]\]", _chunk_cite_repl, answer, flags=re.IGNORECASE)

    # Normalize raw parenthesized slugs e.g. `(Florian_Veillet_2019_...)` or (Mariette_Andersson_2018_...)
    def _raw_slug_paren_repl(match):
        raw_slug = match.group(1).strip()
        meta = cat.get_metadata(raw_slug)
        if meta:
            if meta.first_author and meta.year:
                return f"({meta.first_author} et al., {meta.year})[[{meta.slug}]]"
            elif meta.year:
                return f"({meta.slug}, {meta.year})[[{meta.slug}]]"
            return f"[[{meta.slug}]]"
        return match.group(0)

    answer = re.sub(r"`?\(([A-Za-z0-9_]{12,}(?:19|20)\d{2}[A-Za-z0-9_-]*)\)`?", _raw_slug_paren_repl, answer)

    lines = answer.splitlines()
    new_lines = []

    for line in lines:
        slug_matches = _WIKILINK_SLUG_RE.findall(line)
        doi_matches = list(DOI_EXTRACT_RE.finditer(line))

        if not doi_matches:
            new_lines.append(line)
            continue

        modified_line = line
        target_slug = slug_matches[0].strip() if slug_matches else None
        target_meta = cat.get_metadata(target_slug) if target_slug else None

        for m in reversed(doi_matches):
            raw_doi = m.group(0)
            clean_doi = _clean_doi_candidate(raw_doi)
            if not clean_doi:
                continue

            clean_lower = clean_doi.lower()

            # 1. Target slug has a known verified DOI in the catalog
            if target_meta and target_meta.doi:
                expected_doi = target_meta.doi.strip()
                if clean_lower == expected_doi.lower():
                    if expected_doi not in verified_dois:
                        verified_dois.append(expected_doi)
                    continue
                else:
                    # Reconciliation: replace hallucinated DOI with true verified DOI
                    start, end = m.span()
                    prefix_match = re.search(r"https?://(?:dx\.)?doi\.org/$", modified_line[:start], re.IGNORECASE)
                    if prefix_match:
                        pref_start = prefix_match.start()
                        modified_line = modified_line[:pref_start] + f"https://doi.org/{expected_doi}" + modified_line[end:]
                    else:
                        modified_line = modified_line[:start] + expected_doi + modified_line[end:]
                    sanitized_dois.append(f"Reconciled {clean_doi} -> {expected_doi} for [[{target_slug}]]")
                    if expected_doi not in verified_dois:
                        verified_dois.append(expected_doi)
                    continue

            # 2. Target slug exists but has NO known DOI in knowledge base
            if target_meta and not target_meta.doi:
                start, end = m.span()
                prefix_match = re.search(r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*|DOI:\s*)?$", modified_line[:start], re.IGNORECASE)
                rep_start = prefix_match.start() if prefix_match else start
                modified_line = modified_line[:rep_start] + "[DOI NOT REPORTED in indexed knowledge base]" + modified_line[end:]
                sanitized_dois.append(f"Purged fabricated DOI {clean_doi} for [[{target_slug}]] (no DOI in knowledge base)")
                continue

            # 3. No target slug on this line: check if DOI is known in our corpus or retrieved hits
            if cat.is_known_doi(clean_doi) or clean_lower in retrieved_dois:
                if clean_doi not in verified_dois:
                    verified_dois.append(clean_doi)
                continue

            # 4. Unknown/ungrounded fabricated DOI
            start, end = m.span()
            prefix_match = re.search(r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*|DOI:\s*)?$", modified_line[:start], re.IGNORECASE)
            rep_start = prefix_match.start() if prefix_match else start
            modified_line = modified_line[:rep_start] + "[DOI NOT REPORTED in indexed knowledge base]" + modified_line[end:]
            sanitized_dois.append(f"Purged ungrounded fabricated DOI {clean_doi}")

        new_lines.append(modified_line)

    sanitized_text = "\n".join(new_lines)

    # 2. Ensure 1:1 Parity for ## References section
    ref_match = _REFERENCES_HEADING_RE.search(sanitized_text)
    if ref_match:
        body_part = sanitized_text[:ref_match.start()]
        ref_part = sanitized_text[ref_match.start():]
    else:
        body_part = sanitized_text
        ref_part = ""

    body_slugs = [
        s for s in list(dict.fromkeys(_WIKILINK_SLUG_RE.findall(body_part)))
        if cat.get_metadata(s) is not None or re.search(r"(?:^|_)(?:19|20)\d{2}(?:_|$)", s)
    ]
    existing_ref_slugs = set(_WIKILINK_SLUG_RE.findall(ref_part)) if ref_part else set()
    missing_slugs = [s for s in body_slugs if s not in existing_ref_slugs]

    if missing_slugs:
        added_lines = []
        for s in missing_slugs:
            meta = cat.get_metadata(s)
            if meta:
                fm = _read_frontmatter_citation(meta.path, (HERE, WORKSPACE_ROOT))
                ref = (fm.get("reference") or "").strip() or None
                if ref:
                    added_lines.append(f"{ref} [[{s}]]")
                else:
                    authors = meta.authors if meta.authors else (f"{meta.first_author} et al." if meta.first_author else s)
                    year = meta.year or "n.d."
                    title = meta.title or s
                    journal = meta.journal or "Plant Biotechnology & Genetics Knowledge Base"
                    doi_str = f"https://doi.org/{meta.doi}" if meta.doi else "[DOI NOT REPORTED in indexed knowledge base]"
                    path_str = f"Path: {meta.path} " if meta.path else ""
                    added_lines.append(f"{authors} ({year}). {title}. *{journal}*. DOI: {doi_str}. {path_str}[[{s}]]")
                if meta.doi and meta.doi not in verified_dois:
                    verified_dois.append(meta.doi)
            else:
                added_lines.append(f"{s} (n.d.). [[{s}]]")

        if ref_part:
            sanitized_text = sanitized_text.rstrip() + "\n\n" + "\n\n".join(added_lines) + "\n"
        elif added_lines:
            sanitized_text = sanitized_text.rstrip() + "\n\n## References\n\n" + "\n\n".join(added_lines) + "\n"

    return sanitized_text, verified_dois, sanitized_dois


def verify_rag_grounding(
    answer: str,
    evidence_chunks: Sequence[str],
    retrieved_paths: set[str],
    wiki_dir: Path,
    paper_catalog: PaperCatalog | None = None,
) -> tuple[bool, float, list[str], list[str], list[str]]:
    """Calibrated entity-level, citation-provenance, and DOI grounding auditor."""
    cat = paper_catalog or catalog
    full_evidence = " ".join(evidence_chunks).lower()
    
    # 1. Verify Citation Slugs
    cited_slugs = _WIKILINK_SLUG_RE.findall(answer)
    invalid_citations = []
    raw_papers_dir = wiki_dir.parent / "raw/papers"

    for slug in cited_slugs:
        slug_clean = slug.strip()
        slug_lower = slug_clean.lower()
        matches_retrieved = any(slug_lower in p.lower() for p in retrieved_paths)
        if matches_retrieved or (slug_lower in full_evidence):
            continue

        src_path = wiki_dir / f"sources/{slug_clean}.md"
        ent_path = wiki_dir / f"entities/{slug_clean}.md"
        con_path = wiki_dir / f"concepts/{slug_clean}.md"
        if (
            (src_path.exists() and not _is_excluded_path(src_path))
            or (ent_path.exists() and not _is_excluded_path(ent_path))
            or (con_path.exists() and not _is_excluded_path(con_path))
        ):
            continue

        if cat.get_metadata(slug_clean) is not None:
            continue

        # Fast direct check in raw papers subdirectories
        raw_match = False
        if raw_papers_dir.exists():
            for sub in raw_papers_dir.iterdir():
                if sub.is_dir() and not sub.name.startswith("."):
                    target = sub / f"{slug_clean}.md"
                    if target.exists() and not _is_excluded_path(target):
                        raw_match = True
                        break
            if not raw_match:
                direct_target = raw_papers_dir / f"{slug_clean}.md"
                if direct_target.exists() and not _is_excluded_path(direct_target):
                    raw_match = True
        if not raw_match:
            invalid_citations.append(slug_clean)

    # 2. Verify Scientific Entities & Exact Measurements
    body = _REFERENCES_HEADING_RE.split(answer, maxsplit=1)[0]
    extracted_entities = _extract_scientific_entities(body)
    
    verified_entities = []
    unsupported_entities = []
    
    for entity in extracted_entities:
        entity_norm = entity.lower()
        if entity_norm in full_evidence:
            verified_entities.append(entity)
        else:
            entity_relaxed = entity_norm.replace("-", " ").replace("_", " ")
            if entity_relaxed in full_evidence:
                verified_entities.append(entity)
            else:
                unsupported_entities.append(entity)

    # 3. Verify DOIs
    extracted_dois = [_clean_doi_candidate(m.group(0)) for m in DOI_EXTRACT_RE.finditer(answer)]
    for d in extracted_dois:
        if d and not (cat.is_known_doi(d) or (d.lower() in full_evidence)):
            invalid_citations.append(f"Fabricated DOI: {d}")

    total_entities = len(extracted_entities)
    confidence = 1.0 if total_entities == 0 else len(verified_entities) / total_entities
    ok = (confidence >= 0.70) and (len(invalid_citations) == 0)
    return ok, confidence, verified_entities, unsupported_entities, invalid_citations


def _slug_exists_in_corpus(slug: str, wiki_dir: Path, paper_catalog: PaperCatalog | None = None) -> bool:
    """True if a citation slug resolves anywhere in the local corpus."""
    cat = paper_catalog or catalog
    if cat.get_metadata(slug) is not None:
        return True
    slug_clean = slug.strip()
    for candidate in (
        wiki_dir / f"sources/{slug_clean}.md",
        wiki_dir / f"entities/{slug_clean}.md",
        wiki_dir / f"concepts/{slug_clean}.md",
    ):
        if candidate.exists() and not _is_excluded_path(candidate):
            return True
    raw_papers_dir = wiki_dir.parent / "raw/papers"
    if raw_papers_dir.exists():
        for sub in raw_papers_dir.iterdir():
            if sub.is_dir() and not sub.name.startswith("."):
                target = sub / f"{slug_clean}.md"
                if target.exists() and not _is_excluded_path(target):
                    return True
        direct_target = raw_papers_dir / f"{slug_clean}.md"
        if direct_target.exists() and not _is_excluded_path(direct_target):
            return True
    return False


def check_grounding(
    answer: str,
    hits: Sequence[dict[str, Any]] | None,
    wiki_dir: str | Path | None = None,
    strict_envelope: bool = False,
    paper_catalog: PaperCatalog | None = None,
) -> dict[str, Any]:
    """Deterministic citation-grounding audit over a synthesized answer.

    Every factual claim must cite a source ID verified against retrieved
    evidence -- this is the mechanical gate, not a prompt aspiration:

    - ``fabricated_dois``: DOI strings with no provenance in the retrieved
      evidence or the paper catalog.
    - ``phantom``: cited ``[[slug]]`` IDs that resolve nowhere in the corpus.
    - ``out_of_envelope`` (strict mode only): slugs that exist in the corpus
      but were NOT among the retrieved hits for this query.

    Uncited prose assertions are out of scope here (heuristic, not
    deterministic); citation presence is enforced by the synthesis prompt and
    ``sentence_verifier``.
    """
    hits = list(hits or [])
    policy = get_extraction_fidelity_policy()
    usable_hits = [
        h for h in hits
        if allows_fidelity_flag(
            h.get("fidelity_flag"),
            doc_status=h.get("extraction_status"),
            text=str(h.get("full_context") or h.get("snippet") or ""),
            policy=policy,
        )
    ]
    wiki_path = Path(wiki_dir) if wiki_dir else WIKI_DIR
    evidence_chunks = [_strip_page_markers(str(h.get("full_context") or h.get("snippet") or "")) for h in usable_hits]
    retrieved_paths = {str(h.get("path", "")) for h in usable_hits if h.get("path")}
    retrieved_slugs = {
        str(h.get("paper") or Path(str(h.get("path", ""))).stem).strip().lower()
        for h in usable_hits
        if h.get("paper") or h.get("path")
    }

    ok, confidence, verified, unsupported, invalid = verify_rag_grounding(
        answer, evidence_chunks, retrieved_paths, wiki_path, paper_catalog=paper_catalog
    )

    fabricated_dois: list[str] = []
    phantom: list[str] = []
    for entry in invalid:
        if entry.startswith("Fabricated DOI:"):
            fabricated_dois.append(entry.removeprefix("Fabricated DOI:").strip())
        elif not _slug_exists_in_corpus(entry, wiki_path, paper_catalog=paper_catalog):
            phantom.append(entry)

    out_of_envelope: list[str] = []
    if strict_envelope:
        full_evidence = " ".join(evidence_chunks).lower()
        for slug in dict.fromkeys(_WIKILINK_SLUG_RE.findall(answer)):
            slug_clean = slug.strip()
            if not slug_clean or slug_clean in phantom:
                continue
            slug_lower = slug_clean.lower()
            in_hits = slug_lower in retrieved_slugs or any(
                slug_lower in p.lower() for p in retrieved_paths
            )
            if not in_hits and slug_lower not in full_evidence:
                if _slug_exists_in_corpus(slug_clean, wiki_path, paper_catalog=paper_catalog):
                    out_of_envelope.append(slug_clean)

    strict_ok = ok and not out_of_envelope
    return {
        "ok": strict_ok if strict_envelope else ok,
        "confidence": round(confidence, 2),
        "verified_entities": verified,
        "unsupported_entities": unsupported,
        "invalid_citations": invalid,
        "fabricated_dois": fabricated_dois,
        "phantom": phantom,
        "out_of_envelope": out_of_envelope,
    }


class RAGEngine:
    """High-performance RAG engine with fast retrieval, intent-adaptive MMR, and streaming."""

    def __init__(self, wiki_folder: str | Path | None = None, raw_index_path: str | Path | None = None, *, gemma: bool = False):
        self.wiki_dir = Path(wiki_folder) if wiki_folder else WIKI_DIR
        self.project_root = self.wiki_dir.parent
        self.raw_index_path = Path(raw_index_path) if raw_index_path else (self.project_root / "raw" / "raw_passage_index.sqlite3")
        self._external_raw_index = raw_index_path is not None
        self.search_engine = FullTextSearch(wiki_folder=str(self.wiki_dir))
        self._db_conn: sqlite3.Connection | None = None
        self._db_identity: tuple[int, int] | None = None
        self._catalog_signature: tuple[tuple[int, int] | None, str | None, int | None] | None = None
        self.catalog = PaperCatalog(self.raw_index_path)
        self._gemma_instance = None
        self.gemma = gemma

    def _gemma_retriever(self):
        from gemma_retrieval import GemmaError, GemmaRetriever

        raw = self._get_db()
        if raw is None:
            raise GemmaError("Raw passage index is unavailable")
        if self._gemma_instance is None or self._gemma_instance.raw is not raw:
            self._gemma_instance = GemmaRetriever(raw, self.project_root / "raw" / "gemma_index.sqlite3")
        return self._gemma_instance

    def build_embeddings(self, progress=print):
        return self._gemma_retriever().build(progress)

    def _raw_index_identity(self) -> tuple[int, int] | None:
        try:
            stat = self.raw_index_path.stat()
        except OSError:
            return None
        return (stat.st_dev, stat.st_ino)

    def _discard_raw_handles(self) -> None:
        if self._db_conn is not None:
            try:
                self._db_conn.close()
            except Exception:
                pass
        self._db_conn = None
        self._db_identity = None
        if self._gemma_instance is not None:
            try:
                self._gemma_instance.close()
            except Exception:
                pass
            self._gemma_instance = None

    def _catalog_stamp(self, identity: tuple[int, int] | None) -> tuple[tuple[int, int] | None, str | None, int | None]:
        data_version = None
        if self._db_conn is not None:
            try:
                data_version = self._db_conn.execute("PRAGMA data_version").fetchone()[0]
            except sqlite3.Error:
                data_version = None
        return (identity, getattr(self.search_engine, "_raw_index_signature", None), data_version)

    def _refresh_catalog(self, identity: tuple[int, int] | None, *, force: bool = False) -> None:
        stamp = self._catalog_stamp(identity)
        if force or stamp != self._catalog_signature:
            self.catalog = PaperCatalog(self.raw_index_path)
            self._catalog_signature = stamp

    def _get_db(self) -> sqlite3.Connection | None:
        sync_failed = False
        identity = self._raw_index_identity()
        if self._db_conn is not None and identity != self._db_identity:
            self._discard_raw_handles()
        if not self._external_raw_index:
            try:
                self.search_engine._ensure_raw_passage_index(force=False)
            except Exception as exc:
                sync_failed = True
                print(f"[rag] raw passage index build failed: {exc}", file=sys.stderr)
                self._discard_raw_handles()

        identity = self._raw_index_identity()
        if self._db_conn is not None and identity != self._db_identity:
            self._discard_raw_handles()
        if self._db_conn is None and identity is not None and not sync_failed:
            try:
                conn = sqlite3.connect(
                    f"file:{self.raw_index_path}?mode=ro",
                    uri=True,
                    check_same_thread=False,
                )
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA mmap_size = 536870912;")  # 512MB memory map
                conn.execute("PRAGMA cache_size = -64000;")   # 64MB page cache
                conn.execute("PRAGMA temp_store = MEMORY;")
                conn.execute("PRAGMA synchronous = OFF;")
                conn.execute("PRAGMA query_only = ON;")
                self._db_conn = conn
                self._db_identity = identity
                self._refresh_catalog(identity, force=True)
            except Exception as exc:
                print(f"[rag] raw index open failed: {exc}", file=sys.stderr)
        elif self._db_conn is None and identity is None:
            print(f"[rag] raw index missing: {self.raw_index_path}", file=sys.stderr)
        if self._db_conn is not None:
            self._refresh_catalog(identity)
        return self._db_conn

    def close(self) -> None:
        """Close SQLite database connection cleanly and release resources."""
        if self._db_conn is not None:
            try:
                self._db_conn.close()
            except Exception:
                pass
            self._db_conn = None
        if self._gemma_instance is not None:
            try:
                self._gemma_instance.close()
            except Exception:
                pass
            self._gemma_instance = None
        if hasattr(self, "search_engine") and hasattr(self.search_engine, "_close_raw_index"):
            try:
                self.search_engine._close_raw_index()
            except Exception:
                pass

    def _classify_intent(self, query: str) -> tuple[str, int, str | None]:
        """Classify query intent to dynamically tune paper capping and MMR."""
        q_lower = query.lower()
        
        # 1. Paper-specific deep dive (e.g. "in Andersson 2018", "malnoy et al")
        # "advances 2020" also matches the regex, so the stem must resolve to a
        # real corpus document before the per-paper cap is widened.
        paper_author_match = _PAPER_AUTHOR_RE.search(q_lower)
        if paper_author_match:
            author_stem = paper_author_match.group(1)
            if any(author_stem in stem for stem in self.search_engine._discover_raw_papers()):
                return "paper_deep_dive", 6, author_stem

        # 2. Broad Survey / Exhaustive List
        survey_markers = ("exhaustive list", "list of all", "all methods", "all genes", "survey of", "overview of all", "compare all")
        if any(marker in q_lower for marker in survey_markers):
            return "survey_list", 1, None

        # 3. Mechanistic / Methodological / Protocol Deep-Dive
        mechanistic_markers = (
            "techniques for", "techniques to", "technique for", "technique to",
            "methods for", "method for", "methods of", "method of", "protocol",
            "transformation method", "step by step", "how does", "molecular mechanism", "promoter regulation",
        )
        if any(marker in q_lower for marker in mechanistic_markers):
            return "mechanistic_deep_dive", 3, None

        # 4. Default general query
        return "general", 2, None

    @staticmethod
    def _adaptive_top_k(intent: str) -> int:
        """Intent-aware default evidence depth (adaptive mode only)."""
        return min(_ADAPTIVE_TOP_K.get(intent, 8), _ADAPTIVE_MAX_K)

    @staticmethod
    def _truncate_weak_tail(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop the MMR-ordered tail below _RRF_TAIL_RATIO of top RRF mass.

        Truncates at the first weak hit (never below _ADAPTIVE_MIN_K), so the
        result stays a strict prefix of the untruncated ranking.
        """
        if len(hits) <= _ADAPTIVE_MIN_K:
            return hits
        top_rrf = float(hits[0].get("rrf_score") or 0.0)
        if top_rrf <= 0:
            return hits
        cutoff = top_rrf * _RRF_TAIL_RATIO
        for idx in range(_ADAPTIVE_MIN_K, len(hits)):
            if float(hits[idx].get("rrf_score") or 0.0) < cutoff:
                return hits[:idx]
        return hits

    @staticmethod
    def _clean_subquery_text(s: str) -> str:
        s = s.strip(" ?.!:;")
        s = _CLEAN_SUBQUERY_PREFIX_RE.sub("", s)
        return s.strip(" ?.!:;")

    def _decompose_query(self, query: str) -> list[str]:
        """Decompose comparative, compound, or multi-topic queries into sub-aspects.

        Test-only helper retained for coverage; production retrieval uses
        ``_decompose_and_expand_clauses``."""
        clean_q = query.strip(" ?.!:;")
        scaffold_prefix = _SCAFFOLD_PREFIX_RE.match(clean_q)
        if scaffold_prefix:
            clean_q = clean_q[scaffold_prefix.end():].strip(" ?.!:;")

        # Check for comparative phrases: "X vs Y", "compare X and Y", "between X and Y"
        comp_match = _COMP_MATCH_RE.search(clean_q)
        if comp_match:
            parts = _COMP_SPLIT_RE.split(comp_match.group(1))
            subqueries = []
            for p in parts:
                cp = self._clean_subquery_text(p)
                if len(cp) > 2 and cp not in subqueries:
                    subqueries.append(cp)
            if len(subqueries) > 1:
                return subqueries

        # Check for comma, semicolon, or coordinating and multi-topic splits
        if ";" in clean_q or "," in clean_q:
            raw_parts = _SEMI_COMMA_SPLIT_RE.split(clean_q)
            subqueries = []
            for p in raw_parts:
                if " and " in p.lower():
                    sub_parts = _AND_SPLIT_RE.split(p)
                    if all(len(sp.split()) >= 2 for sp in sub_parts):
                        for sp in sub_parts:
                            clean_sp = self._clean_subquery_text(sp)
                            if len(clean_sp) > 2 and clean_sp not in subqueries:
                                subqueries.append(clean_sp)
                        continue
                clean_p = self._clean_subquery_text(p)
                if len(clean_p) > 2 and clean_p not in subqueries:
                    subqueries.append(clean_p)
            if len(subqueries) > 1:
                return subqueries

        if " and " in clean_q.lower():
            raw_parts = _AND_SPLIT_RE.split(clean_q)
            if len(raw_parts) > 1 and all(len(p.split()) >= 2 for p in raw_parts):
                subqueries = [self._clean_subquery_text(p) for p in raw_parts if len(self._clean_subquery_text(p)) > 2]
                if len(subqueries) > 1:
                    return subqueries

        return [query]

    def _decompose_and_expand_clauses(self, query: str) -> list[tuple[str, list[str]]]:
        """Decompose query into concept clauses and expand each with domain synonyms,
        protecting exact genes, QTLs, and numeric tokens.
        Returns: list of (clause_label, fts_tokens)
        """
        clean_q = query.strip(" ?.!:;")
        if not clean_q:
            return []

        # 1. Identify protected entities across the whole query
        protected_entities: set[str] = set()
        for m in _GENE_QTL_RE.finditer(clean_q):
            tok = m.group(0).strip()
            if tok.lower() not in {"this", "that", "from", "with", "table", "figure", "path", "year", "ref", "rna", "dna", "crispr", "ncbi"}:
                protected_entities.add(tok)
        for m in _PERCENTAGE_RE.finditer(clean_q):
            protected_entities.add(m.group(0).strip())
        for m in _NUMERIC_MEASURE_RE.finditer(clean_q):
            protected_entities.add(m.group(0).strip())

        # 2. Decompose into clauses
        clauses: list[str] = []

        # Check comparative phrases
        comp_match = _COMP_MATCH_RE.search(clean_q)
        if comp_match:
            parts = _COMP_SPLIT_RE.split(comp_match.group(1))
            parts = [self._clean_subquery_text(p) for p in parts if len(self._clean_subquery_text(p)) > 2]
            if len(parts) > 1:
                clauses = parts

        # Check semicolon or comma splits
        if not clauses and (";" in clean_q or "," in clean_q):
            raw_parts = _SEMI_COMMA_SPLIT_RE.split(clean_q)
            parts = [self._clean_subquery_text(p) for p in raw_parts if len(self._clean_subquery_text(p)) > 2]
            if len(parts) > 1:
                clauses = parts

        # Check preposition / coordinating splits
        if not clauses:
            prep_parts = [
                self._clean_subquery_text(p)
                for p in re.split(r"\b(?:in|with|across|using|vs\.?|versus)\b", clean_q, flags=re.IGNORECASE)
                if len(self._clean_subquery_text(p)) > 2
            ]
            if len(prep_parts) > 1:
                clauses = prep_parts

        # Check if multiple synonym clusters match in the query
        has_multi_clusters = False
        residual_terms: list[str] = []
        if not clauses:
            matched_clusters = []
            for cluster_key in DOMAIN_SYNONYM_CLUSTERS:
                if re.search(r"\b" + re.escape(cluster_key) + r"\b", clean_q, re.IGNORECASE):
                    matched_clusters.append(cluster_key)
            if len(matched_clusters) >= 2:
                clauses = matched_clusters
                has_multi_clusters = True
                residual_q = clean_q
                for ck in matched_clusters:
                    residual_q = re.sub(r"\b" + re.escape(ck) + r"\b", " ", residual_q, flags=re.IGNORECASE)
                residual_words = [
                    re.sub(r"[^a-zA-Z0-9._-]+", "", w)
                    for w in re.split(r"\s+", residual_q)
                ]
                residual_terms = [
                    rw for rw in residual_words
                    if len(rw) > 2 and (rw.lower() not in QUERY_SCAFFOLDING_STOPWORDS or rw in protected_entities)
                ]

        if not clauses:
            clauses = [clean_q]

        # 3. For each clause, extract and expand tokens
        result: list[tuple[str, list[str]]] = []
        for clause in clauses:
            tokens: list[str] = []
            seen: set[str] = set()

            def add_token(t: str):
                t_clean = t.strip()
                if not t_clean:
                    return
                t_key = t_clean.lower()
                if t_key not in seen:
                    seen.add(t_key)
                    tokens.append(t_clean)

            # A. Protected entities present in this clause (or all if multi-cluster query)
            for ent in protected_entities:
                if has_multi_clusters or ent in clause or ent.lower() in clause.lower():
                    add_token(ent)

            # Extra: If multi-cluster, also attach all residual query terms
            if has_multi_clusters:
                for rt in residual_terms:
                    add_token(rt)
                    stem = FullTextSearch._fts_token(self.search_engine._stem(rt.lower()))
                    if stem and stem != rt.lower():
                        add_token(stem)

            # B. Synonym clusters matching this clause
            for cluster_key, cluster_syns in DOMAIN_SYNONYM_CLUSTERS.items():
                if re.search(r"\b" + re.escape(cluster_key) + r"\b", clause, re.IGNORECASE):
                    for syn in cluster_syns:
                        add_token(syn)

            # C. Words in the clause
            words = re.split(r"\s+", clause)
            for w in words:
                w_clean = re.sub(r"[^a-zA-Z0-9._-]+", "", w)
                if len(w_clean) <= 2:
                    continue
                if w_clean.lower() in QUERY_SCAFFOLDING_STOPWORDS and w_clean not in protected_entities:
                    continue

                for cluster_key, cluster_syns in DOMAIN_SYNONYM_CLUSTERS.items():
                    if w_clean.lower() == cluster_key.lower():
                        for syn in cluster_syns:
                            add_token(syn)

                add_token(w_clean)
                stem = FullTextSearch._fts_token(self.search_engine._stem(w_clean.lower()))
                if stem and stem != w_clean.lower():
                    add_token(stem)

            result.append((clause, tokens))

        return result

    @staticmethod
    def _phrase_or_proximity(text: str, tokens: list[str], window: int | None = None) -> bool:
        """True if the query terms appear as a phrase or clustered close together.

        Uses an O(N) two-pointer sliding window over sorted token locations with adaptive
        window scaling.
        """
        if len(tokens) < 2:
            return True
        if " ".join(tokens) in text:
            return True

        actual_window = window if window is not None else _compute_adaptive_window(len(tokens))
        needed = max(2, (len(tokens) + 1) // 2)

        positions: list[tuple[int, int]] = []
        found_tokens: set[int] = set()
        for idx, tok in enumerate(tokens):
            locs = 0
            start = 0
            tok_len = max(1, len(tok))
            while locs < 200:
                i = text.find(tok, start)
                if i < 0:
                    break
                positions.append((i, idx))
                found_tokens.add(idx)
                start = i + tok_len
                locs += 1

        if len(found_tokens) < needed:
            return False

        positions.sort(key=lambda x: x[0])

        # O(N) sliding window with frequency counts
        distinct_count = 0
        counts: dict[int, int] = collections.defaultdict(int)
        left = 0
        for right in range(len(positions)):
            pos_r, tok_idx_r = positions[right]
            if counts[tok_idx_r] == 0:
                distinct_count += 1
            counts[tok_idx_r] += 1

            while positions[right][0] - positions[left][0] > actual_window:
                pos_l, tok_idx_l = positions[left]
                counts[tok_idx_l] -= 1
                if counts[tok_idx_l] == 0:
                    distinct_count -= 1
                left += 1

            if distinct_count >= needed:
                return True

        return False

    def _filter_by_relevance(
        self,
        subquery: str,
        hits: list[dict[str, Any]],
        tokens_override: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Out-of-domain guardrail: drop passages that do not actually cover the sub-topic."""
        if not hits:
            return hits

        if tokens_override:
            raw_tokens = [
                re.sub(r"[^a-z0-9_-]+", "", w.lower())
                for w in tokens_override
                if len(w) > 2
            ]
            raw_tokens = [t for t in raw_tokens if t]
            # Expanded clauses carry many synonyms; one matched token is not
            # topical coverage, and proximity needs two to be meaningful.
            required = min(2, len(raw_tokens))
        else:
            raw_tokens = [
                re.sub(r"[^a-z0-9_-]+", "", w.lower())
                for w in re.split(r"\s+", subquery)
                if len(w) > 2 and w.lower() not in QUERY_SCAFFOLDING_STOPWORDS
            ]
            raw_tokens = [t for t in raw_tokens if t]
            if not raw_tokens:
                return hits
            n_tokens = len(raw_tokens)
            required = n_tokens if n_tokens <= 2 else max(2, (n_tokens + 1) // 2)

        stems = [FullTextSearch._fts_token(self.search_engine._stem(t)) for t in raw_tokens]
        token_pairs = list(zip(raw_tokens, stems))

        valid: list[dict[str, Any]] = []
        for h in hits:
            body = (h.get("full_context") or h.get("snippet") or "").lower()
            title = (h.get("title") or "").lower()
            full = f"{title} {body}"
            if _is_reference_or_citation_passage(
                h.get("section") or "", h.get("full_context") or h.get("snippet") or ""
            ):
                continue

            matched: list[str] = []
            for raw_t, stem_t in token_pairs:
                if raw_t in full:
                    matched.append(raw_t)
                elif stem_t and stem_t in full:
                    matched.append(stem_t)
            if len(matched) < required:
                continue
            if not self._phrase_or_proximity(full, matched):
                continue
            valid.append(h)
        return valid

    def _fast_fts_search(
        self,
        query: str,
        candidate_pool_size: int = 60,
        tokens_override: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Direct SQLite FTS5 search with Schema v3 and memory mapping."""
        conn = self._get_db()
        if not conn:
            return []

        tokens: list[str] = []
        if tokens_override is not None:
            tokens = list(tokens_override)
        else:
            seen: set[str] = set()
            for word in re.split(r"\s+", query):
                if len(word) <= 2:
                    continue
                raw_token = re.sub(r"[^a-zA-Z0-9._-]+", "", word.lower())
                if not raw_token or (raw_token in QUERY_SCAFFOLDING_STOPWORDS and not _GENE_QTL_RE.match(word)):
                    continue
                stemmed_token = FullTextSearch._fts_token(self.search_engine._stem(raw_token))
                for candidate in (raw_token, stemmed_token):
                    if candidate and candidate not in seen:
                        seen.add(candidate)
                        tokens.append(candidate)
            for cluster_key, cluster_syns in DOMAIN_SYNONYM_CLUSTERS.items():
                if re.search(r"\b" + re.escape(cluster_key) + r"\b", query, re.IGNORECASE):
                    for syn in cluster_syns:
                        if syn.lower() not in seen:
                            seen.add(syn.lower())
                            tokens.append(syn)
            if not tokens:
                for word in re.split(r"\s+", query):
                    raw_token = re.sub(r"[^a-zA-Z0-9._-]+", "", word.lower())
                    if raw_token and len(raw_token) > 2 and raw_token not in seen:
                        seen.add(raw_token)
                        tokens.append(raw_token)

        if not tokens:
            return []

        # Quote each token so FTS5 treats it as a literal term
        fts_query = " OR ".join(f'"{token.replace(chr(34), "")}"' for token in tokens if token.strip())
        if not fts_query:
            return []

        active_policy = get_extraction_fidelity_policy()
        p_cols = _sqlite_table_columns(conn, "passages")
        d_cols = _sqlite_table_columns(conn, "raw_documents")
        has_p_fidelity = {"pdf_page", "fidelity_flag", "fidelity_reason"} <= p_cols
        has_d_fidelity = {
            "extraction_status",
            "extraction_pdf_path",
            "extraction_flagged_pages",
            "extraction_flag_reasons",
        } <= d_cols

        select_cols = [
            "p.id", "p.path", "p.section", "p.line_start", "p.line_end", "p.text",
            "d.title", "th.score AS fts_score",
        ]
        fallback_cols = [
            "p.id", "p.path", "p.section", "p.line_start", "p.line_end", "p.text",
            "coalesce(d.title, p.path) AS title", "th.score AS fts_score",
        ]
        if has_p_fidelity:
            extra_p = "p.pdf_page, p.fidelity_flag, p.fidelity_reason"
            select_cols.append(extra_p)
            fallback_cols.append(extra_p)
        if has_d_fidelity:
            extra_d = (
                "d.extraction_status, d.extraction_pdf_path, "
                "d.extraction_flagged_pages, d.extraction_flag_reasons"
            )
            select_cols.append(extra_d)
            fallback_cols.append(extra_d)

        where_parts: list[str] = []
        if has_p_fidelity:
            where_parts.append("COALESCE(p.fidelity_flag, '') != 'unresolved'")
            if active_policy == "strict":
                where_parts.append("COALESCE(p.fidelity_flag, '') = ''")
        if has_d_fidelity and active_policy != "off":
            where_parts.append("COALESCE(d.extraction_status, '') != 'unresolved'")
        where_sql = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""
        pool_limit = candidate_pool_size * (4 if active_policy == "strict" and has_p_fidelity else 2)

        sql = f"""
        WITH top_hits AS MATERIALIZED (
            SELECT rowid AS rid, bm25(passage_fts, 5.0, 3.0, 1.0) AS score
            FROM passage_fts
            WHERE passage_fts MATCH ?
            ORDER BY score, rowid
            LIMIT ?
        )
        SELECT {', '.join(select_cols)}
        FROM top_hits th
        JOIN passages p ON th.rid = p.id
        LEFT JOIN raw_documents d ON p.path = d.path
        {where_sql}
        ORDER BY th.score, th.rid
        """

        try:
            cur = conn.cursor()
            cur.execute(sql, (fts_query, pool_limit))
            rows = cur.fetchall()
        except Exception:
            try:
                fallback_sql = f"""
                WITH top_hits AS (
                    SELECT rowid AS rid, bm25(passage_fts, 5.0, 3.0, 1.0) AS score
                    FROM passage_fts
                    WHERE passage_fts MATCH ?
                    ORDER BY score, rowid
                    LIMIT ?
                )
                SELECT {', '.join(fallback_cols)}
                FROM top_hits th
                JOIN passages p ON th.rid = p.id
                LEFT JOIN raw_documents d ON p.path = d.path
                {where_sql}
                ORDER BY th.score, th.rid
                """
                try:
                    cur.execute(fallback_sql, (fts_query, pool_limit))
                    rows = cur.fetchall()
                except Exception:
                    fallback_sql = fallback_sql.replace("bm25(passage_fts, 5.0, 3.0, 1.0)", "bm25(passage_fts)")
                    cur.execute(fallback_sql, (fts_query, pool_limit))
                    rows = cur.fetchall()
            except Exception:
                return []

        manifest = _load_fidelity_manifest(self.project_root)
        hits = []
        for r in rows:
            path_str = str(r["path"])
            if _is_excluded_path(path_str):
                continue
            section_str = str(r["section"]).strip()
            raw_text = str(r["text"]).strip()
            full_text = _strip_page_markers(raw_text)
            if _is_reference_or_citation_passage(section_str, full_text):
                continue
            clean_content = re.sub(r'<!--.*?-->', '', full_text).strip() if "<!--" in full_text else full_text
            substantive = re.sub(r'[#*_\-\s`\[\]\(\)<>|\d.:/]', '', clean_content)
            if len(substantive) < 30:
                continue
            stem = Path(path_str).stem.lower()
            p_flag = _normalize_fidelity_flag(r["fidelity_flag"]) if has_p_fidelity else ""
            p_reason = str(r["fidelity_reason"] or "") if has_p_fidelity else ""
            p_page = int(r["pdf_page"]) if (has_p_fidelity and r["pdf_page"] is not None) else None
            sql_doc_fm = (
                {
                    "extraction_status": r["extraction_status"],
                    "extraction_pdf_path": r["extraction_pdf_path"],
                    "extraction_flagged_pages": r["extraction_flagged_pages"],
                    "extraction_flag_reasons": r["extraction_flag_reasons"],
                }
                if has_d_fidelity
                else {}
            )
            doc_fidelity = _extract_doc_fidelity_meta(
                raw_path=path_str,
                frontmatter=sql_doc_fm,
                manifest=manifest,
                extra_keys=(stem,),
            )
            if not allows_fidelity_flag(
                p_flag,
                doc_status=doc_fidelity["extraction_status"],
                text=full_text,
                policy=active_policy,
            ):
                continue

            annotations, q_flags = build_fidelity_annotations(
                doc_status=doc_fidelity["extraction_status"],
                pdf_path=doc_fidelity["extraction_pdf_path"],
                flagged_pages=doc_fidelity["extraction_flagged_pages"],
                flag_reasons=doc_fidelity["extraction_flag_reasons"],
                fidelity_flag=p_flag,
                fidelity_reason=p_reason,
                pdf_page=p_page,
            )
            ev_quality = (
                0.35
                if active_policy == "annotate" and annotations["fidelity_flag"] == "low_fidelity"
                else 0.95
            )
            snippet = full_text[:350] + ("..." if len(full_text) > 350 else "")
            title_str = str(r["title"] or Path(path_str).stem)
            canon_key = _canonical_doc_key(
                doc_id=stem,
                title=title_str,
                text=full_text,
                source_path=path_str,
            )

            hit = {
                "title": title_str,
                "paper": stem,
                "doc_type": "paper",
                "score": float(r["fts_score"]),
                "evidence_quality": ev_quality,
                "quality_flags": q_flags,
                "section": section_str,
                "path": path_str,
                "lines": f"{r['line_start']}-{r['line_end']}",
                "snippet": snippet,
                "full_context": full_text,
                "canonical_key": canon_key,
                **annotations,
            }
            hits.append(hit)
        if active_policy == "annotate" and any(h.get("fidelity_flag") == "low_fidelity" for h in hits):
            clean_hits = [h for h in hits if h.get("fidelity_flag") != "low_fidelity"]
            flagged_hits = [h for h in hits if h.get("fidelity_flag") == "low_fidelity"]
            hits = clean_hits + flagged_hits
        return hits

    def _apply_section_aware_mmr(
        self,
        candidates: list[dict[str, Any]],
        top_k: int,
        max_per_paper: int,
        target_paper_stem: str | None = None,
        lambda_rel: float = 0.70,
    ) -> list[dict[str, Any]]:
        """Section-Aware Maximal Marginal Relevance (MMR) Diversification."""
        if not candidates:
            return []

        valid_candidates: list[dict[str, Any]] = []
        for c in candidates:
            path_val = c.get("path", "")
            paper_val = c.get("paper", "")
            if _is_excluded_path(path_val) or _is_excluded_path(paper_val):
                continue
            if _is_reference_or_citation_passage(c.get("section", ""), c.get("full_context", "")):
                continue
            canon = c.get("canonical_key") or _canonical_doc_key(
                doc_id=paper_val,
                title=c.get("title", ""),
                text=c.get("full_context", ""),
                source_path=path_val,
            )
            c["canonical_key"] = canon
            valid_candidates.append(c)

        if not valid_candidates:
            return []

        for c in valid_candidates:
            c["_token_set"] = _tokenize_text_set(c["full_context"])

        scores = [abs(c["score"]) for c in valid_candidates]
        min_s, max_s = min(scores), max(scores)
        span = (max_s - min_s) if (max_s - min_s) > 0 else 0.0
        for c in valid_candidates:
            if span > 0:
                c["_rel"] = (abs(c["score"]) - min_s) / span
            else:
                c["_rel"] = 1.0

        selected: list[dict[str, Any]] = []
        selected_paper_counts: collections.Counter = collections.Counter()
        selected_paper_sections: set[tuple[str, str]] = set()
        unselected = list(valid_candidates)

        while len(selected) < top_k and unselected:
            best_idx = -1
            best_mmr = -float("inf")

            for i, cand in enumerate(unselected):
                canon_key = cand["canonical_key"]
                section_key = (canon_key, cand["section"].lower())

                paper_limit = 6 if (target_paper_stem and (target_paper_stem in cand["paper"] or target_paper_stem in canon_key)) else max_per_paper
                if selected_paper_counts[canon_key] >= paper_limit:
                    continue

                if section_key in selected_paper_sections:
                    continue

                if not selected:
                    max_sim = 0.0
                else:
                    max_sim = max(_jaccard_similarity(cand["_token_set"], s["_token_set"]) for s in selected)

                if max_sim >= 0.75:
                    continue
                mmr_score = (lambda_rel * cand["_rel"]) - ((1.0 - lambda_rel) * max_sim)

                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = i

            if best_idx == -1:
                break

            chosen = unselected.pop(best_idx)
            selected.append(chosen)
            selected_paper_counts[chosen["canonical_key"]] += 1
            selected_paper_sections.add((chosen["canonical_key"], chosen["section"].lower()))

        for item in selected:
            item.pop("_token_set", None)
            item.pop("_rel", None)

        for idx, item in enumerate(selected, 1):
            item["rank"] = idx

        return selected

    def retrieve(
        self,
        query: str,
        top_k: int | None = 10,
    ) -> tuple[list[dict[str, Any]], str, float]:
        """Per-sub-query rank fusion over the raw passage index, followed by Section-Aware MMR.

        ``top_k=None`` enables intent-adaptive depth plus conservative RRF tail
        truncation. An explicit ``top_k`` is never truncated and stays strictly
        prefix-monotonic.
        """
        t0 = time.perf_counter()

        intent, max_per_paper, target_stem = self._classify_intent(query)
        adaptive = top_k is None
        effective_top_k = self._adaptive_top_k(intent) if adaptive else top_k
        clause_tuples = self._decompose_and_expand_clauses(query)
        if not clause_tuples:
            clause_tuples = [(query, [])]

        ranked_lists: list[tuple[list[dict[str, Any]], float]] = []

        # Channel A -- raw full-text passages, one ranked list per clause
        channel_a: list[list[dict[str, Any]]] = []
        for clause_label, clause_tokens in clause_tuples:
            sq_hits = self._fast_fts_search(
                clause_label,
                candidate_pool_size=_FTS_CANDIDATE_POOL,
                tokens_override=clause_tokens if clause_tokens else None,
            )
            filtered = self._filter_by_relevance(
                clause_label,
                sq_hits,
                tokens_override=clause_tokens if clause_tokens else None,
            )
            if not filtered:
                filtered = sq_hits
            channel_a.append(filtered[:_RRF_LIST_DEPTH])

        for channel in (channel_a,):
            non_empty = [lst for lst in channel if lst]
            if not non_empty:
                continue
            weight = 1.0 / len(non_empty)
            for lst in non_empty:
                ranked_lists.append((lst, weight))

        rrf_scores: dict[str, float] = collections.defaultdict(float)
        candidate_info: dict[str, dict[str, Any]] = {}
        for ranked, weight in ranked_lists:
            for rank_idx, hit in enumerate(ranked, 1):
                key = f"{hit['path']}:{hit['lines']}"
                rrf_scores[key] += weight / (_RRF_K + rank_idx)
                if key not in candidate_info:
                    candidate_info[key] = hit

        active_policy = get_extraction_fidelity_policy()
        candidate_dict: dict[str, dict[str, Any]] = {}
        for key, fused in rrf_scores.items():
            cand = candidate_info[key]
            cand["rrf_score"] = fused
            score = fused * 1000.0
            if active_policy == "annotate" and cand.get("fidelity_flag") == "low_fidelity":
                score *= 0.35
            cand["score"] = score
            candidate_dict[key] = cand

        candidates = list(candidate_dict.values())
        if self.gemma:
            candidates = self._gemma_retriever().rerank(
                query, sorted(candidates, key=lambda hit: -hit["score"])
            )
        final_hits = self._apply_section_aware_mmr(
            candidates,
            top_k=effective_top_k,
            max_per_paper=max_per_paper,
            target_paper_stem=target_stem,
            lambda_rel=0.80 if self.gemma else 0.70,
        )
        if adaptive and not self.gemma:
            final_hits = self._truncate_weak_tail(final_hits)
            for idx, item in enumerate(final_hits, 1):
                item["rank"] = idx

        manifest = _load_fidelity_manifest(self.project_root)
        retained_hits: list[dict[str, Any]] = []
        for h in final_hits:
            slug = h.get("paper") or Path(h.get("path", "")).stem
            meta = self.catalog.get_metadata(slug) or self.catalog.get_metadata(h.get("path"))
            if meta:
                h["doi"] = meta.doi
                h["first_author"] = meta.first_author
                h["authors"] = meta.authors
                h["year"] = meta.year
                h["journal"] = meta.journal
                if meta.title and (not h.get("title") or h["title"] == slug):
                    h["title"] = meta.title
            else:
                h["doi"] = ""
            fm = _read_frontmatter_citation(h.get("path"), (self.project_root, self.wiki_dir.parent, HERE))
            if fm:
                if fm.get("citation"):
                    h["citation"] = str(fm["citation"])
                if fm.get("citation_narrative"):
                    h["citation_narrative"] = str(fm["citation_narrative"])
                if fm.get("reference"):
                    h["reference"] = str(fm["reference"])
                if not h.get("doi") and fm.get("doi"):
                    h["doi"] = str(fm["doi"])
                if not h.get("authors") and fm.get("authors"):
                    h["authors"] = str(fm["authors"])
                if not h.get("year") and fm.get("year"):
                    h["year"] = fm["year"]
                if not h.get("journal") and fm.get("journal"):
                    h["journal"] = str(fm["journal"])
            merged_doc_fm = {
                **{
                    k: h.get(k)
                    for k in (
                        "extraction_status",
                        "extraction_pdf_path",
                        "extraction_flagged_pages",
                        "extraction_flag_reasons",
                    )
                    if h.get(k) not in (None, "", [])
                },
                **{
                    k: fm.get(k)
                    for k in (
                        "extraction_status",
                        "extraction_pdf_path",
                        "extraction_flagged_pages",
                        "extraction_flag_reasons",
                    )
                    if fm.get(k) not in (None, "", [])
                },
            }
            doc_fidelity = _extract_doc_fidelity_meta(
                raw_path=str(h.get("path") or ""),
                frontmatter=merged_doc_fm,
                manifest=manifest,
                extra_keys=(str(slug),),
            )
            annotations, q_flags = build_fidelity_annotations(
                doc_status=doc_fidelity["extraction_status"],
                pdf_path=doc_fidelity["extraction_pdf_path"],
                flagged_pages=doc_fidelity["extraction_flagged_pages"],
                flag_reasons=doc_fidelity["extraction_flag_reasons"],
                fidelity_flag=str(h.get("fidelity_flag") or ""),
                fidelity_reason=str(h.get("fidelity_reason") or ""),
                pdf_page=h.get("pdf_page"),
                existing_flags=list(h.get("quality_flags") or ()),
            )
            if not allows_fidelity_flag(
                annotations["fidelity_flag"],
                doc_status=annotations["extraction_status"],
                text=str(h.get("full_context") or h.get("snippet") or ""),
                policy=active_policy,
            ):
                continue
            h.update(annotations)
            h["quality_flags"] = q_flags
            retained_hits.append(h)

        final_hits = retained_hits
        for idx, item in enumerate(final_hits, 1):
            item["rank"] = idx

        # Fail-closed identity gate. A hit whose corpus file was not verified as the
        # paper it appears to be must not be served as evidence for it. Filtering
        # here, after ranking and metadata attachment, leaves the ranker untouched
        # and can only shorten the result list.
        if CorpusIdentityGate is not None:
            final_hits = CorpusIdentityGate.get().filter_hits(final_hits, root=self.project_root)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return final_hits, intent, elapsed_ms

    def check_grounding(
        self,
        answer: str,
        hits: Sequence[dict[str, Any]] | None,
        strict_envelope: bool = False,
    ) -> dict[str, Any]:
        """Deterministic citation-grounding audit (see module ``check_grounding``)."""
        return check_grounding(answer, hits, wiki_dir=self.wiki_dir, strict_envelope=strict_envelope, paper_catalog=self.catalog)

    def _filter_identity_candidates(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Apply the shared corpus-identity policy to direct FTS candidates."""
        if CorpusIdentityGate is None:
            return hits
        return CorpusIdentityGate.get().filter_hits(hits, root=self.project_root)

    def verify_claim(self, claim: str) -> ClaimVerificationResult:
        """Rapidly audit an asserted claim against local FTS5 passages (<1s)."""
        t0 = time.perf_counter()
        clean_claim = claim.strip()
        if not clean_claim:
            total_ms = (time.perf_counter() - t0) * 1000
            return ClaimVerificationResult(
                claim=claim,
                verdict="NOT_FOUND",
                confidence=0.0,
                reason="Empty claim provided.",
                total_ms=round(total_ms, 2),
            )

        # 1. Search candidate passages
        t_ret0 = time.perf_counter()
        active_policy = get_extraction_fidelity_policy()
        hits = self._filter_identity_candidates(self._fast_fts_search(clean_claim, candidate_pool_size=30))
        if active_policy != "off":
            # Claim certification requires clean (non-flagged) evidence passages.
            hits = [h for h in hits if not h.get("fidelity_flag") and h.get("extraction_status") != "unresolved"]
        ret_ms = (time.perf_counter() - t_ret0) * 1000

        t_ver0 = time.perf_counter()
        
        # 2. Check for contradiction patterns (e.g. 100% guarantee / all species claims)
        claim_lower = clean_claim.lower()
        is_absolute_claim = any(
            phrase in claim_lower
            for phrase in (
                "guarantees 100%", "100% editing efficiency", "100% transformation efficiency",
                "without off-targets in all", "zero off-targets across all",
                "zero off-target mutations in all", "100% bi-allelic mutation rate across all",
                "in all plant species", "always eliminates", "completely prevents in all"
            )
        )

        if not hits:
            total_ms = (time.perf_counter() - t0) * 1000
            return ClaimVerificationResult(
                claim=claim,
                verdict="NOT_FOUND",
                confidence=0.0,
                reason="No matching passages found in knowledge base.",
                retrieval_ms=round(ret_ms, 2),
                verification_ms=0.0,
                total_ms=round(total_ms, 2),
            )

        def normalized_sentence(text: str) -> str:
            compact = re.sub(r"\s+", " ", text.strip().lower())
            return compact.rstrip(".!?").strip()

        def context_sentences(text: str) -> list[str]:
            return [
                part.strip()
                for part in re.split(r"(?<=[.!?])\s+|\n+", text or "")
                if part.strip()
            ]

        def verification_result(hit: dict[str, Any], verdict: str, confidence: float, reason: str, evidence: str) -> ClaimVerificationResult:
            lines_val = hit.get("lines", "")
            l_start = int(lines_val.split("-")[0]) if "-" in str(lines_val) else None
            l_end = int(lines_val.split("-")[1]) if "-" in str(lines_val) else None
            h_slug = hit.get("paper", "") or Path(hit.get("path", "")).stem
            h_title = hit.get("title", "")
            h_slug_m = _SLUG_AUTHOR_YEAR_RE.search(h_slug) or _PAPER_AUTHOR_RE.search(h_slug) or re.match(r"([a-z]+)_(\d{4})_", h_slug)
            if h_slug_m:
                h_author = h_slug_m.group(1).capitalize()
                h_year = h_slug_m.group(2)
                h_source = f"{h_author} et al. ({h_year}) [[{h_slug}]]"
            else:
                h_source = f"{h_title} [[{h_slug}]]"
            ver_done_ms = (time.perf_counter() - t_ver0) * 1000
            total_done_ms = (time.perf_counter() - t0) * 1000
            return ClaimVerificationResult(
                claim=claim,
                verdict=verdict,
                confidence=round(confidence, 2),
                reason=reason,
                primary_source=h_source,
                canonical_key=hit.get("canonical_key"),
                path=hit.get("path"),
                section=hit.get("section"),
                line_start=l_start,
                line_end=l_end,
                evidence_snippet=evidence[:400],
                extraction_warning=str(hit.get("extraction_warning") or ""),
                extraction_pdf_path=str(hit.get("extraction_pdf_path") or ""),
                extraction_flagged_pages=list(hit.get("extraction_flagged_pages") or ()),
                retrieval_ms=round(ret_ms, 2),
                verification_ms=round(ver_done_ms, 2),
                total_ms=round(total_done_ms, 2),
            )

        if is_absolute_claim:
            normalized_claim = normalized_sentence(clean_claim)
            for h in hits:
                ctx = (h.get("full_context") or h.get("snippet") or "")
                for sentence in context_sentences(ctx):
                    if normalized_sentence(sentence) == normalized_claim:
                        return verification_result(
                            h,
                            "SUPPORTED",
                            0.95,
                            "Exact whole-sentence corroborating evidence found in indexed knowledge base.",
                            sentence,
                        )

            method_match = re.search(
                r"\b([\w-]+)\s+guarantees\s+100%\s+editing efficiency\b",
                clean_claim,
                flags=re.IGNORECASE,
            )
            if method_match:
                method = method_match.group(1).lower()
                range_re = re.compile(
                    rf"(?<![\w-])(?:[\w]+-)?{re.escape(method)}\s+editing\s+(?:frequencies|efficienc(?:y|ies))\s+ranged from\s+(\d+(?:\.\d+)?)%\s+to\s+(\d+(?:\.\d+)?)%",
                    flags=re.IGNORECASE,
                )
                for h in hits:
                    ctx = (h.get("full_context") or h.get("snippet") or "")
                    for sentence in context_sentences(ctx):
                        normalized_source = re.sub(r"\s+", " ", sentence.strip().lower())
                        match = range_re.search(normalized_source)
                        if not match:
                            continue
                        lower, upper = float(match.group(1)), float(match.group(2))
                        if 0 <= lower <= upper < 100:
                            return verification_result(
                                h,
                                "CONTRADICTED",
                                0.95,
                                "Corpus sentence reports a sub-100% efficiency range for the same editing method.",
                                sentence,
                            )

            ver_ms = (time.perf_counter() - t_ver0) * 1000
            total_ms = (time.perf_counter() - t0) * 1000
            return ClaimVerificationResult(
                claim=claim,
                verdict="NOT_FOUND",
                confidence=0.0,
                reason="No exact supporting sentence or same-method empirical counterexample found in knowledge base.",
                retrieval_ms=round(ret_ms, 2),
                verification_ms=round(ver_ms, 2),
                total_ms=round(total_ms, 2),
            )

        # 3. Check entity & term matching
        claim_entities = _extract_scientific_entities(clean_claim)
        claim_words = [
            w.lower() for w in re.split(r"\s+", re.sub(r"[^a-zA-Z0-9_-]+", " ", clean_claim))
            if len(w) > 2 and w.lower() not in QUERY_SCAFFOLDING_STOPWORDS
        ]

        best_supported_hit = None
        best_confidence = 0.0
        
        for h in hits:
            ctx = (h.get("full_context") or h.get("snippet") or "")
            ctx_lower = ctx.lower()
            
            if claim_entities:
                ent_matches = sum(1 for e in claim_entities if e.lower() in ctx_lower or e in ctx)
                ent_ratio = ent_matches / len(claim_entities)
                matched_words = [w for w in claim_words if w in ctx_lower]
                word_ratio = len(matched_words) / len(claim_words) if claim_words else 0.0

                if word_ratio >= 0.55 and ent_ratio >= 0.50 and self._phrase_or_proximity(ctx_lower, [e.lower() for e in claim_entities] + matched_words):
                    if verify_summary_against_source([clean_claim], ctx).confidence != 1.0:
                        continue
                    conf = min(0.98, max(0.85, 0.70 + 0.20 * word_ratio + 0.10 * ent_ratio))
                    if conf > best_confidence:
                        best_confidence = conf
                        best_supported_hit = h
            else:
                matched_words = [w for w in claim_words if w in ctx_lower]
                word_ratio = len(matched_words) / len(claim_words) if claim_words else 0.0
                subject_terms = claim_words[:2]
                subject_matched = all(st in ctx_lower for st in subject_terms)

                if word_ratio >= 0.65 and subject_matched and self._phrase_or_proximity(ctx_lower, matched_words):
                    if verify_summary_against_source([clean_claim], ctx).confidence != 1.0:
                        continue
                    conf = min(0.98, max(0.85, 0.60 + 0.35 * word_ratio))
                    if conf > best_confidence:
                        best_confidence = conf
                        best_supported_hit = h

        ver_ms = (time.perf_counter() - t_ver0) * 1000
        total_ms = (time.perf_counter() - t0) * 1000

        if best_supported_hit is not None and best_confidence >= 0.85:
            lines_val = best_supported_hit.get("lines", "")
            l_start = int(lines_val.split("-")[0]) if "-" in lines_val else None
            l_end = int(lines_val.split("-")[1]) if "-" in lines_val else None
            h_slug = best_supported_hit.get("paper", "") or Path(best_supported_hit.get("path", "")).stem
            h_title = best_supported_hit.get("title", "")
            h_slug_m = _SLUG_AUTHOR_YEAR_RE.search(h_slug) or _PAPER_AUTHOR_RE.search(h_slug) or re.match(r"([a-z]+)_(\d{4})_", h_slug)
            if h_slug_m:
                h_author = h_slug_m.group(1).capitalize()
                h_year = h_slug_m.group(2)
                h_source = f"{h_author} et al. ({h_year}) [[{h_slug}]]"
            else:
                h_source = f"{h_title} [[{h_slug}]]"

            return ClaimVerificationResult(
                claim=claim,
                verdict="SUPPORTED",
                confidence=round(best_confidence, 2),
                reason="Direct corroborating evidence found in indexed knowledge base.",
                primary_source=h_source,
                canonical_key=best_supported_hit.get("canonical_key"),
                path=best_supported_hit.get("path"),
                section=best_supported_hit.get("section"),
                line_start=l_start,
                line_end=l_end,
                evidence_snippet=best_supported_hit.get("full_context", "")[:400],
                extraction_warning=str(best_supported_hit.get("extraction_warning") or ""),
                extraction_pdf_path=str(best_supported_hit.get("extraction_pdf_path") or ""),
                extraction_flagged_pages=list(best_supported_hit.get("extraction_flagged_pages") or ()),
                retrieval_ms=round(ret_ms, 2),
                verification_ms=round(ver_ms, 2),
                total_ms=round(total_ms, 2),
            )

        return ClaimVerificationResult(
            claim=claim,
            verdict="NOT_FOUND",
            confidence=0.0,
            reason="No sufficiently high-confidence evidence found in knowledge base.",
            primary_source=None,
            canonical_key=None,
            path=None,
            section=None,
            line_start=None,
            line_end=None,
            evidence_snippet=None,
            retrieval_ms=round(ret_ms, 2),
            verification_ms=round(ver_ms, 2),
            total_ms=round(total_ms, 2),
        )

    def backfill_citation(self, statement: str) -> CitationBackfillResult:
        """Identify strongest candidate primary paper and output publication-ready citation and excerpt."""
        t0 = time.perf_counter()
        clean_stmt = statement.strip()
        if not clean_stmt:
            total_ms = (time.perf_counter() - t0) * 1000
            return CitationBackfillResult(
                statement=statement,
                markdown_citation="",
                slug="",
                doi="",
                title="",
                authors="",
                year=0,
                path="",
                section="",
                lines="",
                excerpt="",
                score=0.0,
                total_ms=round(total_ms, 2),
            )

        active_policy = get_extraction_fidelity_policy()
        hits = self._filter_identity_candidates(self._fast_fts_search(clean_stmt, candidate_pool_size=60))
        if active_policy != "off":
            hits = [h for h in hits if not h.get("fidelity_flag") and h.get("extraction_status") != "unresolved"]
        if not hits:
            total_ms = (time.perf_counter() - t0) * 1000
            return CitationBackfillResult(
                statement=statement,
                markdown_citation="",
                slug="",
                doi="",
                title="",
                authors="",
                year=0,
                path="",
                section="",
                lines="",
                excerpt="",
                score=0.0,
                total_ms=round(total_ms, 2),
            )

        # Relevance & proximity candidate re-ranking
        filtered_hits = self._filter_by_relevance(clean_stmt, hits)
        candidate_pool = filtered_hits if filtered_hits else hits

        stmt_tokens = [
            re.sub(r"[^a-z0-9_-]+", "", w.lower())
            for w in re.split(r"\s+", clean_stmt)
            if len(w) > 2 and w.lower() not in QUERY_SCAFFOLDING_STOPWORDS
        ]
        stmt_stems = [FullTextSearch._fts_token(self.search_engine._stem(t)) for t in stmt_tokens]
        token_pairs = list(zip(stmt_tokens, stmt_stems))

        def candidate_rank_key(h: dict[str, Any]) -> tuple[float, float, float, float]:
            ctx_text = (h.get("full_context") or h.get("snippet") or "").lower()
            title_text = (h.get("title") or "").lower()
            full_text_comb = f"{title_text} {ctx_text}"

            body_matches = sum(1 for r, s in token_pairs if r in ctx_text or (s and s in ctx_text))
            full_matches = sum(1 for r, s in token_pairs if r in full_text_comb or (s and s in full_text_comb))
            matched_toks = [r for r, s in token_pairs if r in ctx_text or (s and s in ctx_text)]
            body_prox = 1.0 if self._phrase_or_proximity(ctx_text, matched_toks) else 0.0

            cov = full_matches / len(token_pairs) if token_pairs else 0.0
            body_cov = body_matches / len(token_pairs) if token_pairs else 0.0
            fts_score = float(h.get("score", 0.0))
            return (body_cov, cov, body_prox, fts_score)

        sorted_candidates = sorted(candidate_pool, key=candidate_rank_key, reverse=True)
        best = sorted_candidates[0]

        path_str = str(best.get("path", ""))
        slug = best.get("paper", "") or Path(path_str).stem
        title = best.get("title", "") or slug
        section = best.get("section", "")
        lines = best.get("lines", "")
        full_text = best.get("full_context", "") or best.get("snippet", "")
        score = float(best.get("score", 0.0))

        raw_content = full_text
        doc_file = self.project_root / path_str
        if not doc_file.exists() and self.wiki_dir.parent:
            doc_file = self.wiki_dir.parent / path_str
        if doc_file.exists():
            try:
                raw_content = doc_file.read_text(encoding="utf-8")
            except Exception:
                pass

        slug_m = _SLUG_AUTHOR_YEAR_RE.search(slug) or _PAPER_AUTHOR_RE.search(slug) or re.match(r"([a-z]+)_(\d{4})_", slug)
        first_author = slug_m.group(1).capitalize() if slug_m else ""
        year = int(slug_m.group(2)) if slug_m else 0
        authors_str = f"{first_author} et al." if first_author else ""
        doi = ""

        meta = self.catalog.get_metadata(slug) or self.catalog.get_metadata(path_str)
        if meta:
            doi = meta.doi or ""
            title = meta.title or title
            authors_str = meta.authors or authors_str
            first_author = meta.first_author or first_author
            year = meta.year or year
        else:
            # Header-only fallback to avoid bibliography cross-contamination
            parts = _REFERENCES_HEADING_RE.split(raw_content, maxsplit=1)
            header_text = parts[0][:5000]
            doi_m = re.search(r"(?:doi|DOI):\s*(?:https?://[^/\s]+/)?(10\.\d{4,9}/[^\s\"<>\]\)]+)", header_text)
            if not doi_m:
                doi_m = re.search(r"\b(10\.\d{4,9}/[^\s\"<>\]\)]+)\b", header_text)
            doi = _clean_doi_candidate(doi_m.group(1)) if doi_m else ""

            slug_lower = slug.lower()
            slug_m = _SLUG_AUTHOR_YEAR_RE.search(slug_lower) or _PAPER_AUTHOR_RE.search(slug_lower) or re.match(r"([a-z]+)_(\d{4})_", slug_lower)
            if slug_m:
                first_author = slug_m.group(1).capitalize()
                year = int(slug_m.group(2))
            else:
                fallback_auth_m = re.match(r"(?:^|_)?([a-z]{2,20})_", slug_lower)
                first_author = fallback_auth_m.group(1).capitalize() if fallback_auth_m else ""
                year_in_content = re.search(r"\b(19\d\d|20\d\d)\b", raw_content)
                year = int(year_in_content.group(1)) if year_in_content else 0

            auth_m = re.search(r"^\*\*Authors:\*\*\s*(.+)$", raw_content, re.MULTILINE)
            if auth_m:
                authors_str = auth_m.group(1).strip()
            elif first_author:
                authors_str = f"{first_author} et al."

        # Only emit an author-year tag when both are real; never fabricate.
        fm_backfill = _parse_frontmatter(raw_content) if raw_content.startswith("---") else {}
        doc_fidelity = _extract_doc_fidelity_meta(
            raw_path=path_str,
            frontmatter={
                **{
                    k: best.get(k)
                    for k in (
                        "extraction_status",
                        "extraction_pdf_path",
                        "extraction_flagged_pages",
                        "extraction_flag_reasons",
                    )
                    if best.get(k) not in (None, "", [])
                },
                **{
                    k: fm_backfill.get(k)
                    for k in (
                        "extraction_status",
                        "extraction_pdf_path",
                        "extraction_flagged_pages",
                        "extraction_flag_reasons",
                    )
                    if fm_backfill.get(k) not in (None, "", [])
                },
            },
            manifest=_load_fidelity_manifest(self.project_root),
            extra_keys=(slug,),
        )
        bf_annotations, _ = build_fidelity_annotations(
            doc_status=doc_fidelity["extraction_status"],
            pdf_path=doc_fidelity["extraction_pdf_path"],
            flagged_pages=doc_fidelity["extraction_flagged_pages"],
            flag_reasons=doc_fidelity["extraction_flag_reasons"],
            fidelity_flag=str(best.get("fidelity_flag") or ""),
            fidelity_reason=str(best.get("fidelity_reason") or ""),
            pdf_page=best.get("pdf_page"),
        )
        if active_policy != "off" and bf_annotations["extraction_status"] == "unresolved":
            total_ms = (time.perf_counter() - t0) * 1000
            return CitationBackfillResult(
                statement=statement,
                markdown_citation="",
                slug="",
                doi="",
                title="",
                authors="",
                year=0,
                path="",
                section="",
                lines="",
                excerpt="",
                score=0.0,
                total_ms=round(total_ms, 2),
                extraction_warning=bf_annotations["extraction_warning"],
                extraction_pdf_path=bf_annotations["extraction_pdf_path"],
                extraction_flagged_pages=bf_annotations["extraction_flagged_pages"],
            )
        saved_cite = str(fm_backfill.get("citation") or "").strip()
        if saved_cite:
            markdown_citation = f"{saved_cite}[[{slug}]]"
        else:
            markdown_citation = f"({first_author} et al., {year})[[{slug}]]" if (first_author and year) else f"[[{slug}]]"

        total_ms = (time.perf_counter() - t0) * 1000
        return CitationBackfillResult(
            statement=statement,
            markdown_citation=markdown_citation,
            slug=slug,
            doi=doi,
            title=title,
            authors=authors_str,
            year=year,
            path=path_str,
            section=section,
            lines=lines,
            excerpt=full_text[:400],
            score=round(score, 2),
            total_ms=round(total_ms, 2),
            extraction_warning=bf_annotations["extraction_warning"],
            extraction_pdf_path=bf_annotations["extraction_pdf_path"],
            extraction_flagged_pages=bf_annotations["extraction_flagged_pages"],
        )

    def query(
        self,
        query: str,
        top_k: int | None = 10,
        mode: str = "evidence",
        doc_type: str | None = None,
        model: str | None = None,
        temperature: float = 0.1,
        stream_callback: Callable[[str], None] | None = None,
    ) -> RAGResponse:
        """Retrieve local evidence passages."""
        if mode != "evidence" or stream_callback is not None:
            raise ValueError("Local RAG is evidence-only; remote LLM synthesis has been removed")
        t_start = time.perf_counter()
        hits, intent, ret_ms = self.retrieve(query, top_k=top_k)
        total_ms = (time.perf_counter() - t_start) * 1000
        return RAGResponse(
            query=query,
            answer=f"Retrieved {len(hits)} evidence passages for query: {query!r}.",
            hits=hits,
            model="",
            retrieval_mode="evidence",
            intent=intent,
            retrieval_ms=round(ret_ms, 2),
            synthesis_ms=0.0,
            total_ms=round(total_ms, 2),
            grounding_ok=True,
            grounding_confidence=1.0,
            verified_entities=[],
            unsupported_entities=[],
            invalid_citations=[],
            verified_dois=[],
            sanitized_dois=[],
        )
