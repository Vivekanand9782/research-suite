from __future__ import annotations
import atexit
import os
import datetime
try:
    import fcntl
except ImportError:
    fcntl = None
try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None  # PyMuPDF
from pathlib import Path
import json
import hashlib
import uuid
import re
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any

from genai_client import generate_content_with_retry
import config
from pipeline_logger import PipelineLogger


# Locks are process-wide because multiple extractor instances can coexist in
# batch drivers and tests. Instance-local locks do not protect shared wiki files.
_FIDELITY_MANIFEST_LOCK = threading.Lock()

_LITEPARSE_PARSER = None
_LITEPARSE_PARSER_LOCK = threading.Lock()

_EXTRACTION_META_LOCK = threading.Lock()
_EXTRACTION_META_BY_TARGET: Dict[str, Dict[str, Any]] = {}
_DEFAULT_RAW_PREPASS_VERSION = "raw-prepass:v10-digital-fidelity"


def get_shared_liteparse_parser():
    """Return a process-wide singleton LiteParse parser (thread-safe).

    Worker processes (``pool_size``) give true parse parallelism — in-process
    parses serialize on PDFium's global lock — and ``parse_timeout`` kills
    rogue documents instead of stalling the batch.
    """
    global _LITEPARSE_PARSER
    if _LITEPARSE_PARSER is None:
        with _LITEPARSE_PARSER_LOCK:
            if _LITEPARSE_PARSER is None:
                from liteparse import LiteParse
                _LITEPARSE_PARSER = LiteParse(
                    output_format="json",
                    extract_blocks=True,
                    # "off" suppresses figure-region detection entirely, so
                    # OCR'd figure labels surface as paragraph/code blocks.
                    # placeholder keeps figure blocks for liteparse_blocks.py
                    # filtering; figure blocks themselves are skipped there.
                    image_mode="placeholder",
                    ocr_backend=getattr(config, "LITEPARSE_OCR_BACKEND", "ocria-nano"),
                    quiet=True,
                    pool_size=getattr(config, "LITEPARSE_WORKERS", 4),
                    parse_timeout=getattr(config, "LITEPARSE_TIMEOUT", 300),
                )
                # liteparse's worker-pool __del__ deadlocks at interpreter
                # shutdown on py3.14 (daemon threads already gone); closing
                # explicitly at exit avoids the abort.
                atexit.register(_LITEPARSE_PARSER.close)
    return _LITEPARSE_PARSER


_LATIN_TERMS_MAP = {
    "invitro": "*in vitro*",
    "invivo": "*in vivo*",
    "inplanta": "*in planta*",
    "etal": "*et al.*",
    "insitu": "*in situ*",
    "adhoc": "*ad hoc*",
}


def _resolve_verified_metadata(pdf_path: Path, scraped_doi: str | None):
    """Verify the scraped DOI against the PDF's own title pages and return the
    ``(doi, api_metadata)`` the summary prompt may stamp as authoritative.

    Fail-closed rule: a DOI is stamped only when the corpus-identity resolver
    confirms the page against the DOI's registry record — corpus audits found
    first-match text scrapes asserting other papers' DOIs. A verified result
    also corrects the DOI (preprint -> version of record, or discovered via
    title search when the PDF prints none). A resolver outage returns
    ``identity is None`` suppresses the scrape as well: proving that a DOI
    exists in a provider registry is not evidence that it belongs to this PDF.
    """
    import sys

    identity = None
    try:
        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from corpus_identity.lookup import resolve_pdf

        identity = resolve_pdf(pdf_path)
    except Exception as exc:
        print(f"  ├─ ⚠️ identity check unavailable ({exc}); scraped DOI unverified")

    if identity is not None:
        if identity.get("identity") == "verified" and identity.get("doi"):
            verified_doi = identity["doi"]
            if (verified_doi or "").lower() != (scraped_doi or "").lower():
                note = f" (corrected from scraped {scraped_doi})" if scraped_doi else ""
                print(f"  ├─ DOI verified -> {verified_doi}{note}")
            reg = identity.get("registry") or {}
            return verified_doi, {
                "doi": verified_doi,
                "title": reg.get("title") or "",
                "journal": reg.get("journal") or "",
                "year": reg.get("year"),
                "authors": reg.get("authors") or [],
            }
        # Resolver ran and could not verify: suppress the scraped DOI. Stamping
        # it as authoritative metadata was exactly the corpus-poison mechanism.
        print(f"  ├─ ⚠️ DOI not verified "
              f"({(identity.get('detail') or 'no registry match')[:80]}); stamping none")
        return None, None

    # Resolver unavailable (missing deps/outage): an unverified scrape is not
    # authoritative metadata for this PDF.
    return None, None


_RAW_REFERENCES_HEADING_RE = re.compile(r"(?im)^\s*#{0,6}\s*\**references\**\s*:?\s*$")
_YAML_FRONTMATTER_RE = re.compile(r"\A---\s*\n(?P<body>.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_PDF_PAGE_MARKER_RE = re.compile(
    r"^\s*<!--\s*pdf_page:\s*(?P<page>\d+)(?P<attrs>.*?)\s*-->\s*$",
    re.MULTILINE,
)


def _extract_header_doi(pdf_path: Path, raw_text: str) -> str | None:
    """Extract a DOI strictly from the header before ## References (or PDF metadata/first pages)."""
    try:
        from paper_metadata import extract_doi_from_pdf, extract_doi_from_text
    except Exception:
        return None
    body = _YAML_FRONTMATTER_RE.sub("", raw_text or "", count=1)
    header = _RAW_REFERENCES_HEADING_RE.split(body, maxsplit=1)[0][:6000]
    doi = extract_doi_from_text(header)
    if doi:
        return doi
    if pdf_path and pdf_path.exists():
        try:
            return extract_doi_from_pdf(pdf_path)
        except Exception:
            return None
    return None


def _resolve_citation_bundle(
    pdf_path: Path,
    raw_text: str,
    *,
    style: str | None = None,
    verified_doi: str | None = None,
    api_metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve verified DOI + Zotero CSL citation and formatted reference for an ingested PDF."""
    import sys

    if verified_doi is None:
        verified_doi, api_metadata = _resolve_verified_metadata(
            pdf_path, _extract_header_doi(pdf_path, raw_text)
        )
    if not verified_doi:
        return None

    citation_cfg: dict[str, Any] = {}
    zotero_result = None
    try:
        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from zotero_doi_citation import fetch_doi_metadata, load_citation_config

        citation_cfg = load_citation_config()
    except Exception:
        fetch_doi_metadata = None  # type: ignore[assignment]

    citation_style = (
        style
        or getattr(config, "CITATION_STYLE", None)
        or os.environ.get("RESEARCH_WIKI_CITATION_STYLE")
        or citation_cfg.get("style")
        or "apa7th"
    )
    csl_path = os.environ.get("RESEARCH_WIKI_CITATION_CSL") or citation_cfg.get("csl")

    if fetch_doi_metadata is not None:
        try:
            zotero_result = fetch_doi_metadata(
                verified_doi,
                style=citation_style,
                locale=citation_cfg.get("locale", "en-US"),
                date_policy=citation_cfg.get("date_policy", "print"),
                csl_path=csl_path,
                doi_format=citation_cfg.get("doi_format", "url"),
                in_text_template=citation_cfg.get("in_text_template"),
                zotero_url=citation_cfg.get("zotero_url"),
                disable_zotero_addon=bool(citation_cfg.get("disable_zotero_addon", False)),
            )
        except Exception as exc:
            print(f"  ├─ ⚠️  Zotero citation lookup unavailable ({exc})")

    meta = api_metadata or {}
    if isinstance(zotero_result, dict) and not zotero_result.get("error"):
        in_text = (zotero_result.get("in_text_parenthetical") or "").strip()
        reference = (zotero_result.get("reference") or "").strip()
        if in_text and reference:
            authors = zotero_result.get("authors") or meta.get("authors") or []
            authors_str = "; ".join(str(a).strip() for a in authors if str(a).strip()) if isinstance(authors, list) else str(authors)
            return {
                "title": (zotero_result.get("title") or meta.get("title") or "").strip(),
                "authors": authors_str,
                "year": zotero_result.get("year") or meta.get("year"),
                "journal": (zotero_result.get("journal") or meta.get("journal") or "").strip(),
                "doi": (zotero_result.get("doi") or verified_doi).strip(),
                "citation": in_text,
                "citation_narrative": (zotero_result.get("in_text_narrative") or "").strip(),
                "reference": reference,
                "citation_style": (zotero_result.get("style") or citation_style).strip(),
                "citation_source": (zotero_result.get("source") or "").strip(),
            }

    # Verified DOI without a resolved citation/reference: preserve verified metadata only;
    # never fabricate citation or reference strings.
    authors = meta.get("authors") or []
    authors_str = "; ".join(str(a).strip() for a in authors if str(a).strip()) if isinstance(authors, list) else str(authors)
    return {
        "title": str(meta.get("title") or "").strip(),
        "authors": authors_str,
        "year": meta.get("year"),
        "journal": str(meta.get("journal") or "").strip(),
        "doi": verified_doi.strip(),
    }


def _yaml_single_line_scalar(key: str, value: Any) -> str:
    if key == "year":
        s = str(value).strip()
        if re.fullmatch(r"\d{4}", s):
            return s
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    return json.dumps(cleaned, ensure_ascii=False)


def _upsert_yaml_frontmatter_lines(md_text: str, updates: dict[str, str]) -> str:
    """Update or prepend single-line YAML frontmatter entries, preserving other keys."""
    if not updates:
        return md_text
    match = _YAML_FRONTMATTER_RE.match(md_text)
    if match:
        existing_lines = match.group("body").splitlines()
        new_lines: list[str] = []
        seen: set[str] = set()
        for line in existing_lines:
            if line and not line[:1].isspace() and ":" in line:
                k = line.split(":", 1)[0].strip()
                if k in updates:
                    new_lines.append(f"{k}: {updates[k]}")
                    seen.add(k)
                    continue
            new_lines.append(line)
        for k, v in updates.items():
            if k not in seen:
                new_lines.append(f"{k}: {v}")
        rest = md_text[match.end():].lstrip("\n")
        return "---\n" + "\n".join(new_lines) + "\n---\n\n" + rest

    fm_lines = [f"{k}: {v}" for k, v in updates.items()]
    return "---\n" + "\n".join(fm_lines) + "\n---\n\n" + md_text.lstrip("\n")


def _strip_markers_and_frontmatter(text: str) -> str:
    """Remove YAML frontmatter, page marker HTML comments, and page separators."""
    body = _YAML_FRONTMATTER_RE.sub("", text or "", count=1)
    body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    body = re.sub(r"(?m)^\s*-{3,}\s*$", "", body)
    return body.strip()


def _non_marker_body_len(text: str) -> int:
    """Return substantive body length excluding YAML frontmatter and page markers."""
    return len(_strip_markers_and_frontmatter(text))


def _format_flag_reasons(flagged_pages: list[dict[str, Any]], max_chars: int = 120) -> str:
    """Summarize flagged pages compactly as ``p.6-14:reason`` groups."""
    if not flagged_pages:
        return ""
    by_reason: dict[str, list[int]] = {}
    for entry in flagged_pages:
        if not isinstance(entry, dict):
            continue
        page_raw = entry.get("page")
        if page_raw is None:
            continue
        try:
            page_num = int(page_raw)
        except (TypeError, ValueError):
            continue
        reason = str(entry.get("reason") or entry.get("status") or "flagged").strip()
        by_reason.setdefault(reason, []).append(page_num)
    parts: list[str] = []
    for reason, pages in by_reason.items():
        uniq = sorted(set(pages))
        ranges: list[str] = []
        s = e = uniq[0]
        for p in uniq[1:]:
            if p == e + 1:
                e = p
            else:
                ranges.append(f"{s}" if s == e else f"{s}-{e}")
                s = e = p
        ranges.append(f"{s}" if s == e else f"{s}-{e}")
        parts.append(f"p.{','.join(ranges)}:{reason}")
    summary = "; ".join(parts)
    if max_chars > 3 and len(summary) > max_chars:
        return summary[: max_chars - 3].rstrip() + "..."
    return summary


def _extract_flagged_page_numbers(flagged_pages: list[Any]) -> list[int]:
    nums: list[int] = []
    for item in flagged_pages or []:
        raw = item.get("page") if isinstance(item, dict) else item
        try:
            nums.append(int(raw))
        except (TypeError, ValueError):
            continue
    return sorted(set(nums))


def _infer_meta_from_markdown(
    pdf_path: Path,
    md_text: str,
    *,
    extractor: str = "",
) -> dict[str, Any]:
    """Build compact extraction metadata from inline page markers when absent."""
    flagged: list[dict[str, Any]] = []
    total_pages = 0
    usable_pages = 0
    for match in _PDF_PAGE_MARKER_RE.finditer(md_text or ""):
        total_pages += 1
        page_num = int(match.group("page"))
        attrs = match.group("attrs") or ""
        status_m = re.search(r"\bstatus=([^\s>]+)", attrs)
        reason_m = re.search(r"\breason=([^\s>]+)", attrs)
        status = (status_m.group(1) if status_m else "clean").strip().lower()
        reason = (reason_m.group(1) if reason_m else "").strip()
        if status == "clean":
            usable_pages += 1
        else:
            if status != "unresolved":
                usable_pages += 1
            flagged.append({"page": page_num, "status": status, "reason": reason, "detail": ""})
    if total_pages > 0 and usable_pages == 0:
        doc_status = "unresolved"
    elif flagged:
        doc_status = "partial"
    else:
        doc_status = "clean"
    return {
        "extraction_status": doc_status,
        "pdf_path": str(pdf_path),
        "total_pages": total_pages,
        "usable_pages": usable_pages,
        "flagged_pages": flagged,
        "flag_reasons": _format_flag_reasons(flagged, max_chars=0),
        "extractor": extractor,
    }


def _upsert_extraction_fidelity_frontmatter(
    md_text: str,
    pdf_path: Path | str | None,
    meta: dict[str, Any] | None,
) -> str:
    """Stamp compact single-line fidelity YAML keys without exceeding HEAD_CHAR_BUDGET."""
    if not meta:
        return md_text
    status = str(meta.get("extraction_status") or "").strip().lower()
    if not status:
        return md_text
    updates: dict[str, str] = {
        "extraction_status": _yaml_single_line_scalar("extraction_status", status),
    }
    pdf_str = str(meta.get("pdf_path") or pdf_path or "").strip()
    if pdf_str:
        updates["extraction_pdf_path"] = _yaml_single_line_scalar("extraction_pdf_path", pdf_str)
    page_nums = _extract_flagged_page_numbers(meta.get("flagged_pages") or [])
    if page_nums:
        updates["extraction_flagged_pages"] = "[" + ", ".join(str(p) for p in page_nums) + "]"
    reasons = str(meta.get("flag_reasons") or "").strip()
    if not reasons and meta.get("flagged_pages"):
        reasons = _format_flag_reasons(meta["flagged_pages"], max_chars=120)
    if reasons and (page_nums or status in {"partial", "unresolved"}):
        reason_cap = 80 if len(pdf_str) > 180 else 120
        if len(reasons) > reason_cap:
            reasons = reasons[: reason_cap - 3].rstrip() + "..."
        updates["extraction_flag_reasons"] = _yaml_single_line_scalar("extraction_flag_reasons", reasons)
    return _upsert_yaml_frontmatter_lines(md_text, updates)


def _current_raw_prepass_version() -> str:
    import sys as _sys
    mod = _sys.modules.get("ingest_parallel")
    if mod is not None:
        return str(getattr(mod, "RAW_PREPASS_VERSION", _DEFAULT_RAW_PREPASS_VERSION))
    return _DEFAULT_RAW_PREPASS_VERSION


def _parse_single_line_frontmatter(text: str) -> dict[str, Any]:
    """Parse single-line YAML frontmatter scalars and inline lists cleanly."""
    match = _YAML_FRONTMATTER_RE.match(text or "")
    if not match:
        return {}
    out: dict[str, Any] = {}
    for line in match.group("body").splitlines():
        if not line or line[:1].isspace() or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip()
        if v.startswith("[") and v.endswith("]"):
            out[k] = [item.strip().strip("\"'") for item in v[1:-1].split(",") if item.strip()]
        elif v.lower() in {"null", "none", "~"}:
            out[k] = None
        elif v.isdigit():
            out[k] = int(v)
        elif len(v) >= 2 and v[0] == '"' and v[-1] == '"':
            try:
                out[k] = json.loads(v)
            except json.JSONDecodeError:
                out[k] = v[1:-1]
        elif len(v) >= 2 and v[0] == "'" and v[-1] == "'":
            out[k] = v[1:-1]
        else:
            out[k] = v.strip("\"'")
    return out


def _update_extraction_fidelity_manifest(
    manifest_path: Path,
    paper_id: str,
    entry: dict[str, Any],
) -> None:
    """Atomically record a paper's extraction status in extraction_fidelity_manifest.json."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = manifest_path.with_name(f"{manifest_path.name}.lock")
    with _FIDELITY_MANIFEST_LOCK:
        with open(lock_path, "a+", encoding="utf-8") as lock_file:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                data: dict[str, Any] = {}
                if manifest_path.exists():
                    try:
                        loaded = json.loads(
                            manifest_path.read_text(encoding="utf-8", errors="replace")
                        )
                        if isinstance(loaded, dict):
                            data = loaded
                    except Exception:
                        data = {}
                papers = data.get("papers")
                if not isinstance(papers, dict):
                    papers = {
                        k: v for k, v in data.items()
                        if isinstance(v, dict) and k not in {"schema", "papers"}
                    }
                papers[paper_id] = entry
                payload = {
                    "schema": 1,
                    "updated_at": entry.get("updated_at", ""),
                    "papers": papers,
                }
                tmp_path = manifest_path.with_name(
                    f".{manifest_path.name}.{uuid.uuid4().hex}.tmp"
                )
                try:
                    tmp_path.write_text(
                        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    os.replace(tmp_path, manifest_path)
                finally:
                    tmp_path.unlink(missing_ok=True)
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _upsert_citation_frontmatter(
    md_text: str,
    bundle: dict[str, Any] | None,
    *,
    keys_subset: tuple[str, ...] | None = None,
) -> str:
    """Prepend or update single-line YAML frontmatter with verified citation & reference fields."""
    if not bundle:
        return md_text

    ordered_keys = keys_subset or (
        "title",
        "authors",
        "year",
        "journal",
        "doi",
        "citation",
        "citation_narrative",
        "reference",
        "citation_style",
        "citation_source",
    )
    updates: dict[str, str] = {}
    for key in ordered_keys:
        val = bundle.get(key)
        if val is None or str(val).strip() == "":
            continue
        updates[key] = _yaml_single_line_scalar(key, val)
    return _upsert_yaml_frontmatter_lines(md_text, updates)


def _finalize_raw_markdown(
    pdf_path: Path,
    md_text: str,
    text_path: Path,
    extraction_meta: dict[str, Any] | None = None,
) -> str:
    """Strip references, verify substantive body length, enrich YAML frontmatter, and write."""
    if getattr(config, "STRIP_REFERENCES", True):
        try:
            from scripts.strip_references import strip_references
            md_text, _ = strip_references(md_text)
        except Exception:
            pass
    # Check substantive non-marker length AFTER strip_references and BEFORE
    # frontmatter enrichment so YAML metadata cannot inflate an empty body.
    if _non_marker_body_len(md_text) <= 100:
        try:
            text_path.unlink(missing_ok=True)
        except OSError:
            pass
        return ""
    if getattr(config, "INGEST_CITATION_ENRICH", True):
        try:
            bundle = _resolve_citation_bundle(pdf_path, md_text)
            if bundle:
                md_text = _upsert_citation_frontmatter(md_text, bundle)
                if bundle.get("citation") and bundle.get("reference"):
                    src = bundle.get("citation_source") or "Zotero CSL"
                    print(f"  ├─ ✓ Saved citation & reference ({src}): {bundle['citation']}")
        except Exception as exc:
            print(f"  ├─ ⚠️  Citation enrichment skipped for {pdf_path.name}: {exc}")
    meta_for_fm = extraction_meta if extraction_meta is not None else _infer_meta_from_markdown(pdf_path, md_text)
    md_text = _upsert_extraction_fidelity_frontmatter(md_text, pdf_path, meta_for_fm)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(md_text, encoding="utf-8")
    return md_text

_MATH_INDICATORS = (
    "\\frac", "\\sum", "\\int", "\\sqrt", "\\pm", "\\times", "\\le", "\\ge",
    "\\neq", "\\approx", "\\cdot", "\\partial", "\\infty", "\\Delta", "\\mu",
    "\\sigma", "\\alpha", "\\beta", "\\gamma", "\\delta", "\\lambda", "\\theta",
    "\\varepsilon", "\\ast", "\\star", "^", "_", "\\leq", "\\geq",
)
_MATH_OP_RE = re.compile(r"[\\=<>^_+\-*/×÷]")
_CURRENCY_CODE_PREFIX_RE = re.compile(
    r"\b(?:US|CA|AU|NZ|HK|SG|TW|NT|CN|EU|us|ca|au|nz|hk|sg|tw|nt|[SAC])\$(?=\s*\d)"
)
_CURRENCY_BARE_DOLLAR_RE = re.compile(
    r"(?<!\\)\$(?=\d[\d,]*(?:\.\d+)?(?:\s*(?:thousand|million|billion|trillion|bn|mn|usd|dollars?)\b|(?![^$\n]*(?:\\[a-zA-Z]+|[=<>^_*/×÷]))))",
    re.IGNORECASE,
)


def sanitize_ocr_math(text: str) -> str:
    """Sanitize and unwrap false-positive LaTeX math blocks emitted by OCR.

    OCR pipelines can mistake italicized gene names, Latin species/tissue
    terms, and journal titles for mathematical equations, wrapping them in
    $...$ and mutating alphanumeric tokens (e.g. ZmPLA1 -> ZmPLAI, BBM1 -> BBMI).

    This function:
      1. Preserves monetary/currency `$` amounts (e.g. `US$2.9 billion`, `$2.9 billion`).
      2. Skips long non-math prose spans (`> 60` chars lacking math operators).
      3. Normalizes Latin biological expressions (in vitro, in vivo, etc.) to *text*.
      4. Unwraps journal names and prose blocks that contain no math operators.
      5. Collapses spaced letters in gene acronyms (D M P -> DMP, M i M e -> MiMe).
      6. Repairs OCR font substitutions (e.g. ZmPLAI -> ZmPLA1, R I-nj -> R1-nj).
      7. Preserves genuine math (fractions, exponents, subscripts, operators like \\pm).
    """
    if not text or "$" not in text:
        return text

    # Protect currency `$` symbols before pairing `$...$` math delimiters so
    # adjacent currency figures (`US$2.9 billion and US$3.72 billion`) never
    # pair as a bogus math block.
    sentinel = "\uE000"
    while sentinel in text:
        sentinel += "\uE000"
    protected = _CURRENCY_CODE_PREFIX_RE.sub(
        lambda m: m.group(0)[:-1] + sentinel, text
    )
    protected = _CURRENCY_BARE_DOLLAR_RE.sub(sentinel, protected)

    def _clean_block(match: re.Match) -> str:
        raw = match.group(1).strip()
        if not raw:
            return ""

        # Currency amount guard (e.g. odd currency pair that wasn't pre-masked)
        if re.match(
            r"^\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|b|bn|mn|thousand|million|billion|trillion|usd|dollars?))?$",
            raw,
            re.IGNORECASE,
        ):
            return match.group(0)

        # Skip long prose spans (> 60 chars) lacking math operators/indicators
        if len(raw) > 60 and not any(ind in raw for ind in _MATH_INDICATORS) and not _MATH_OP_RE.search(raw):
            return match.group(0)

        # 1. Check for Latin terms
        clean_letters = re.sub(r"\\[a-zA-Z]+|\s+|[{}\\,.;:]", "", raw).lower()
        if clean_letters in _LATIN_TERMS_MAP:
            return _LATIN_TERMS_MAP[clean_letters]

        # 2. Check if this contains true mathematical operators/indicators
        if any(ind in raw for ind in _MATH_INDICATORS):
            # Repair spaced gene prefixes before superscripts (e.g., "O s B B M I ^" -> "OsBBM1^")
            cleaned_raw = re.sub(
                r"([A-Za-z](?:\s+[A-Za-z0-9]){1,10})\s*\^",
                lambda m: re.sub(r"([A-Za-z]{2,})[Il]$", r"\g<1>1", "".join(m.group(1).split())) + "^",
                raw,
            )
            return f"${cleaned_raw}$"

        # 3. Check for arithmetic equations like "A = B"
        if "=" in raw and re.search(r"\d|\+|\-|\/|\*", raw):
            return f"${raw}$"

        # 4. Remove LaTeX wrappers like \mathrm, \textit, spaces, and backslashes
        stripped = re.sub(r"\\(?:mathrm|textit|text)", "", raw)
        stripped = re.sub(r"[{}\\,~]", " ", stripped)

        # Reconstruct words where OCR placed spaces between each letter: "C e l l" -> "Cell"
        words = []
        for chunk in re.split(r"\s{2,}", stripped.strip()):
            tokens = chunk.split()
            if len(tokens) > 1 and all(len(t) == 1 for t in tokens):
                words.append("".join(tokens))
            else:
                words.append(" ".join(tokens))

        reconstructed = " ".join(words).strip()
        if not reconstructed:
            return ""

        # 5. Fix common gene number/letter OCR substitutions:
        # e.g., "ZmPLAI" -> "ZmPLA1", "BnBBMl" -> "BnBBM1", "ECSI" -> "ECS1", "RI-nj" -> "R1-nj", "FixI" -> "Fix1"
        reconstructed = re.sub(r"\b([A-Z][A-Za-z0-9]*[A-Z])[Il]\b", r"\g<1>1", reconstructed)
        reconstructed = re.sub(r"\b([A-Za-z]+)I([0-9]+)\b", r"\g<1>1\2", reconstructed)
        reconstructed = re.sub(r"\bRI-nj\b", "R1-nj", reconstructed)
        reconstructed = re.sub(r"\b(Fix)[Il]\b", r"\g<1>1", reconstructed)

        # 6. Check if it is a percentage range
        if re.search(r"^\d+\s*%\s*[-–]\s*\d+\s*%", reconstructed):
            return reconstructed

        return reconstructed

    cleaned = re.sub(r"\$(.*?)\$", _clean_block, protected)
    return cleaned.replace(sentinel, "$")


# ─────────────────────────────────────────────────────────────────────────────
# Safety helpers — keep the wiki self-protecting against the failure modes we
# inventoried in this session:
#   1. Schema drift: page content that doesn't satisfy the seed-page schema
#      should never land on disk.
#   2. Silent LLM failures: responses that contain failure-text patterns
#      ("AI Error: ...", "I cannot ...", empty body) but did not raise an
#      exception should be treated as failures.
#   3. Operational hygiene: every paper run gets a per-paper post-ingest
#      lint pass, and config is validated at startup so a typo in
#      ``config.AI_MODEL`` doesn't silently fall back to another model.
#
# These helpers are intentionally pure functions (no I/O) so they're easy to
# unit-test from ``tests/test_pdf_extractor.py``.
# ─────────────────────────────────────────────────────────────────────────────

# Working models preset and dynamic active model from unified config.
_SUPPORTED_GENERAL_COMPUTE_MODELS = frozenset(
    {"claude-opus-5-thinking", "gpt-oss-120b", "minimax-m2.7", getattr(config, "GENERAL_COMPUTE_MODEL", "claude-opus-5-thinking"), getattr(config, "AI_MODEL", "claude-opus-5-thinking")}
)


def validate_ai_model_name(model_name: str | None) -> tuple[bool, str]:
    """Return whether a model is in the working General Compute allowlist."""
    if not model_name:
        return False, "AI_MODEL is empty or missing"
    if (
        model_name in _SUPPORTED_GENERAL_COMPUTE_MODELS
        or model_name == getattr(config, "GENERAL_COMPUTE_MODEL", None)
        or model_name == getattr(config, "AI_MODEL", None)
    ):
        return True, "ok"
    supported = ", ".join(sorted(_SUPPORTED_GENERAL_COMPUTE_MODELS))
    return False, (
        f"AI_MODEL='{model_name}' is not supported by General Compute "
        f"(supported: {supported})."
    )


def _truncate_utf8(text: str, max_bytes: int = 180) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore").rstrip(" ._-")


def paper_id_for(pdf_path: str | Path, pdf_root: str | Path) -> str:
    """Stable collision-safe artifact identifier for a PDF under ``pdf_root``."""
    pdf = Path(pdf_path).expanduser().resolve()
    root = Path(pdf_root).expanduser().resolve()
    try:
        identity = pdf.relative_to(root).as_posix()
    except ValueError:
        identity = pdf.as_posix()
    if pdf.parent == root and len(pdf.stem.encode("utf-8")) <= 180:
        return pdf.stem
    stem = _truncate_utf8(pdf.stem, 180) or "paper"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return f"{stem}--{digest}"


def find_pdf_files(pdf_root: Path) -> list[Path]:
    """Find PDF files recursively, regardless of extension case."""
    return sorted(
        path for path in pdf_root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )


class ResearchPaperExtractor:
    def __init__(self, pdf_folder: str = "../data", output_folder: str = "wiki/sources", text_folder: str = "raw/papers"):
        self.base_dir = Path(__file__).parent
        self.pdf_folder = (self.base_dir / pdf_folder).expanduser().resolve()
        self.output_folder = (self.base_dir / output_folder).expanduser().resolve()
        self.text_folder = (self.base_dir / text_folder).expanduser().resolve()
        self.logger = PipelineLogger(str(self.output_folder))

        # Create base directories
        self.output_folder.mkdir(parents=True, exist_ok=True)
        self.pdf_folder.mkdir(parents=True, exist_ok=True)
        self.text_folder.mkdir(parents=True, exist_ok=True)
        (self.base_dir / "wiki").mkdir(parents=True, exist_ok=True)

    def paper_id(self, pdf_path: str | Path) -> str:
        return paper_id_for(pdf_path, self.pdf_folder)

    def paper_paths(self, pdf_path: str | Path, paper_id: str | None = None) -> dict[str, Path]:
        """Canonical raw, summary, sidecar, and tree artifact paths for one PDF."""
        pdf = Path(pdf_path).expanduser().resolve()
        pid = paper_id or self.paper_id(pdf)
        raw_path = self.text_folder / f"{pid}.md"
        # Legacy topic directories remain readable for immediate children. They
        # are not used for nested PDFs, where basename collisions are unsafe.
        if pdf.parent == self.pdf_folder and not raw_path.exists():
            topic = "uncategorized" if self.pdf_folder.name == "data" else self.pdf_folder.name
            legacy = self.text_folder / topic / f"{pdf.stem}.md"
            if legacy.exists():
                raw_path = legacy
        return {
            "paper_id": pid,
            "raw": raw_path,
            "summary": self.output_folder / "uncategorized" / f"{pid}.md",
            "sidecar": self.text_folder / f"{pid}.summary.json",
        }

    def _touch_ingest_generation(self, raw_root: Path | None = None) -> None:
        try:
            base = raw_root or (
                self.text_folder.parent if getattr(self, "text_folder", None) else None
            )
            if base is not None:
                (base / ".ingest-generation").touch()
        except OSError:
            pass

    def _resolve_fidelity_manifest_path(self, text_path: Path) -> Path:
        resolved_text = text_path.expanduser().resolve()
        tf = getattr(self, "text_folder", None)
        if tf:
            resolved_tf = Path(tf).expanduser().resolve()
            try:
                resolved_text.relative_to(resolved_tf)
                return resolved_tf.parent / "extraction_fidelity_manifest.json"
            except ValueError:
                pass
        parent = resolved_text.parent
        grandparent = parent.parent
        tmp_root = Path(tempfile.gettempdir()).resolve()
        if grandparent in {Path("/"), tmp_root}:
            return parent / "extraction_fidelity_manifest.json"
        return grandparent / "extraction_fidelity_manifest.json"

    def _inspect_extraction_fidelity(
        self,
        pdf_path: Path | None,
        text_path: Path | None,
        raw_text: str,
        *,
        paper_id: str = "",
    ) -> dict[str, Any]:
        """Resolve document fidelity metadata from raw frontmatter, manifest, or markers."""
        fm = _parse_single_line_frontmatter(raw_text)
        manifest_entry: dict[str, Any] = {}
        if text_path is not None:
            manifest_path = self._resolve_fidelity_manifest_path(text_path)
            if manifest_path.exists():
                try:
                    loaded = json.loads(
                        manifest_path.read_text(encoding="utf-8", errors="replace")
                    )
                    papers = loaded.get("papers") if isinstance(loaded, dict) else None
                    if not isinstance(papers, dict) and isinstance(loaded, dict):
                        papers = loaded
                    if isinstance(papers, dict):
                        candidates = [paper_id, text_path.stem, str(text_path)]
                        if pdf_path is not None:
                            candidates.append(str(pdf_path))
                        for key in candidates:
                            if key and isinstance(papers.get(key), dict):
                                manifest_entry = papers[key]
                                break
                        if not manifest_entry and pdf_path is not None:
                            pdf_str = str(pdf_path)
                            for entry in papers.values():
                                if isinstance(entry, dict) and entry.get("pdf_path") == pdf_str:
                                    manifest_entry = entry
                                    break
                except Exception:
                    manifest_entry = {}

        marker_meta = _infer_meta_from_markdown(pdf_path or Path("unknown.pdf"), raw_text) if raw_text else {}
        status = str(
            fm.get("extraction_status")
            or manifest_entry.get("extraction_status")
            or (marker_meta.get("extraction_status") if marker_meta.get("total_pages") else "")
            or ""
        ).strip().lower()
        resolved_pdf = str(
            fm.get("extraction_pdf_path")
            or manifest_entry.get("pdf_path")
            or (str(pdf_path) if pdf_path is not None else "")
        ).strip()
        flagged_raw = fm.get("extraction_flagged_pages")
        if flagged_raw in (None, "", []):
            flagged_raw = manifest_entry.get("flagged_pages") or marker_meta.get("flagged_pages") or []
        flagged_pages = _extract_flagged_page_numbers(
            flagged_raw if isinstance(flagged_raw, list) else []
        )
        flag_reasons = str(
            fm.get("extraction_flag_reasons")
            or manifest_entry.get("flag_reasons")
            or marker_meta.get("flag_reasons")
            or ""
        ).strip()
        return {
            "extraction_status": status,
            "pdf_path": resolved_pdf,
            "flagged_pages": flagged_pages,
            "flag_reasons": flag_reasons,
        }


    # ── Ingest-time safety helpers ────────────────────────────────────────
    # These wrap LLM responses + file writes to enforce the invariants we
    # learnt the hard way during the May 2026 cleanup session. See the
    # module-level docstring of safety helpers for the failure modes.


    @staticmethod
    def _validate_runtime_config() -> None:
        """Warn at startup when configured model names look invalid."""
        for attr in ("AI_MODEL", "FILTER_MODEL"):
            val = getattr(config, attr, None)
            ok, reason = validate_ai_model_name(val)
            if not ok:
                print(f"⚠️  config.{attr}: {reason}")


    def _extract_raw_text(
        self,
        pdf_path: Path,
        pdf_part=None,
        text_path: Path | None = None,
        force: bool = False,
    ) -> str:
        """Extract to a private sibling temporary file, then publish atomically."""
        if text_path is None:
            text_path = self.paper_paths(pdf_path)["raw"] if hasattr(self, "text_folder") and self.text_folder else None
        if text_path is None:
            return ""
        if text_path.exists() and not force:
            print(f"  ├─ Found existing raw text at {text_path}, skipping extraction...")
            try:
                return text_path.read_text(encoding="utf-8")
            except OSError:
                # An unreadable cache is not proof of a textless PDF. Rebuild it.
                pass

        temporary = text_path.with_name(
            f".{text_path.name}.{uuid.uuid4().hex}.tmp"
        )
        temporary.unlink(missing_ok=True)
        meta_key = str(temporary)
        extraction_meta: dict[str, Any] | None = None
        manifest_path = self._resolve_fidelity_manifest_path(text_path)
        paper_id = text_path.stem or (
            self.paper_id(pdf_path) if hasattr(self, "pdf_folder") and self.pdf_folder else pdf_path.stem
        )
        try:
            md_text = self._extract_raw_text_impl(
                pdf_path, pdf_part, temporary, force=True,
            )
            with _EXTRACTION_META_LOCK:
                extraction_meta = _EXTRACTION_META_BY_TARGET.pop(meta_key, None)

            if not md_text or _non_marker_body_len(md_text) <= 100:
                if extraction_meta and extraction_meta.get("extraction_status") == "unresolved":
                    _update_extraction_fidelity_manifest(
                        manifest_path,
                        paper_id,
                        {
                            "paper_id": paper_id,
                            "pdf_path": str(pdf_path),
                            "raw_path": str(text_path) if text_path.exists() else "",
                            "extraction_status": "unresolved",
                            "total_pages": int(extraction_meta.get("total_pages") or 0),
                            "usable_pages": int(extraction_meta.get("usable_pages") or 0),
                            "flagged_pages": list(extraction_meta.get("flagged_pages") or []),
                            "flag_reasons": str(extraction_meta.get("flag_reasons") or ""),
                            "extractor": str(extraction_meta.get("extractor") or ""),
                            "raw_prepass_version": _current_raw_prepass_version(),
                            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                        },
                    )
                return ""
            # Publication/write errors are infrastructure failures, not empty
            # extraction. Let them propagate so the batch emits a retryable
            # failure instead of caching the PDF as permanently textless.
            if (
                not temporary.exists()
                or _non_marker_body_len(temporary.read_text(encoding="utf-8", errors="replace")) <= 100
            ):
                return ""
            temporary.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temporary, text_path)
            self._touch_ingest_generation(manifest_path.parent)
            if extraction_meta is not None:
                _update_extraction_fidelity_manifest(
                    manifest_path,
                    paper_id,
                    {
                        "paper_id": paper_id,
                        "pdf_path": str(pdf_path),
                        "raw_path": str(text_path),
                        "extraction_status": str(extraction_meta.get("extraction_status") or "clean"),
                        "total_pages": int(extraction_meta.get("total_pages") or 0),
                        "usable_pages": int(extraction_meta.get("usable_pages") or 0),
                        "flagged_pages": list(extraction_meta.get("flagged_pages") or []),
                        "flag_reasons": str(extraction_meta.get("flag_reasons") or ""),
                        "extractor": str(extraction_meta.get("extractor") or ""),
                        "raw_prepass_version": _current_raw_prepass_version(),
                        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                    },
                )
            return md_text
        finally:
            with _EXTRACTION_META_LOCK:
                _EXTRACTION_META_BY_TARGET.pop(meta_key, None)
            temporary.unlink(missing_ok=True)

    def _extract_raw_text_impl(
        self,
        pdf_path: Path,
        pdf_part=None,
        text_path: Path | None = None,
        force: bool = False,
    ) -> str:
        """Return raw markdown text for this PDF, using the cached file when present.

        Single PDF→markdown implementation for the whole pipeline: the bulk
        pre-pass in ``ingest_parallel.py`` calls this too, so there is one
        extraction path rather than two.

          1. Cached ``text_path`` if it already exists.
          2. Digital embedded-text primary path (``digital_pdf_extractor.extract_pdf_local``)
             when ``RESEARCH_WIKI_DIGITAL_PDF_EXTRACT=1``.
          3. LiteParse + OCRia-nano (local CPU ONNX) — enabled by
             ``RESEARCH_WIKI_LITEPARSE_EXTRACT=1`` when digital open fails or is off.
          4. Datalab cloud API fallback.
          5. pymupdf4llm fallback (local, free).

        ``pdf_part`` is accepted and ignored for backward compatibility.
        ``force`` re-extracts even when a cached ``text_path`` exists (used by
        the bulk pre-pass; per-PDF callers keep the cache read).
        """
        if text_path is not None and text_path.exists() and not force:
            print(f"  ├─ Found existing raw text at {text_path}, skipping extraction...")
            with open(text_path, "r", encoding="utf-8") as f:
                return f.read()

        if text_path is None:
            if hasattr(self, "text_folder") and self.text_folder:
                text_path = self.text_folder / "uncategorized" / f"{pdf_path.stem}.md"
            else:
                return ""

        meta_key = str(text_path)

        # 1. Primary: Digital PyMuPDF + pdfplumber embedded-text extractor (no OCR/cloud)
        if getattr(config, "DIGITAL_PDF_EXTRACT", True):
            try:
                from digital_pdf_extractor import extract_pdf_local

                res = extract_pdf_local(pdf_path)
                if getattr(res, "opened_ok", False):
                    extraction_meta: dict[str, Any] = {
                        "extraction_status": str(res.extraction_status or "clean"),
                        "pdf_path": str(pdf_path),
                        "total_pages": int(res.total_pages or 0),
                        "usable_pages": int(res.usable_pages or 0),
                        "flagged_pages": list(res.flagged_pages or []),
                        "flag_reasons": str(res.flag_reasons_summary or ""),
                        "extractor": str(res.extractor or "pymupdf_digital"),
                    }
                    with _EXTRACTION_META_LOCK:
                        _EXTRACTION_META_BY_TARGET[meta_key] = extraction_meta

                    if (
                        extraction_meta["extraction_status"] == "unresolved"
                        or (
                            extraction_meta["usable_pages"] == 0
                            and _non_marker_body_len(res.markdown) <= 100
                        )
                    ):
                        extraction_meta["extraction_status"] = "unresolved"
                        print(
                            f"  ├─ ⚠️  Unresolved PDF ({extraction_meta['extractor']}): "
                            f"{pdf_path} (pages={extraction_meta['total_pages']}, "
                            f"reasons={extraction_meta['flag_reasons'] or 'no_usable_text'}); "
                            "skipping OCR/cloud fallback"
                        )
                        return ""

                    finalized = _finalize_raw_markdown(
                        pdf_path,
                        res.markdown,
                        text_path,
                        extraction_meta=extraction_meta,
                    )
                    if not finalized:
                        extraction_meta["extraction_status"] = "unresolved"
                        if not extraction_meta["flag_reasons"]:
                            extraction_meta["flag_reasons"] = "post_strip_insufficient_text"
                        print(
                            f"  ├─ ⚠️  Unresolved PDF after reference stripping ({extraction_meta['extractor']}): "
                            f"{pdf_path} (pages={extraction_meta['total_pages']}, "
                            f"reasons={extraction_meta['flag_reasons']}); skipping OCR/cloud fallback"
                        )
                        return ""

                    status_note = extraction_meta["extraction_status"]
                    if status_note == "partial" and extraction_meta["flag_reasons"]:
                        status_note = f"partial: {extraction_meta['flag_reasons']}"
                    print(
                        f"  ├─ Extracted markdown via {extraction_meta['extractor']} "
                        f"({extraction_meta['usable_pages']}/{extraction_meta['total_pages']} usable pages, "
                        f"{status_note}) → {text_path}"
                    )
                    return finalized
            except ImportError:
                pass
            except Exception as dig_exc:
                print(
                    f"  ├─ ⚠️  Digital PDF extractor failed for {pdf_path.name}: "
                    f"{dig_exc}; falling back..."
                )

        # 2. Fallback: LiteParse + OCRia-nano
        if getattr(config, "LITEPARSE_EXTRACT", True):
            try:
                parser = get_shared_liteparse_parser()
                result = parser.parse(str(pdf_path))
                md_text = ""
                lp_flagged_pages: list[dict[str, Any]] = []
                pages = getattr(result, "pages", None)
                if pages:
                    try:
                        from liteparse_blocks import pages_to_markdown_with_diagnostics
                        md_text, lp_flagged_pages = pages_to_markdown_with_diagnostics(
                            pages,
                            use_blocks=getattr(config, "LITEPARSE_RESORT", True),
                        )
                    except ImportError:
                        try:
                            from liteparse_blocks import pages_to_markdown
                            md_text = pages_to_markdown(
                                pages,
                                use_blocks=getattr(config, "LITEPARSE_RESORT", True),
                            )
                        except Exception as resort_exc:
                            print(f"  ├─ ⚠️  Block render failed for {pdf_path.name}: {resort_exc}")
                    except Exception as resort_exc:
                        print(f"  ├─ ⚠️  Block render failed for {pdf_path.name}: {resort_exc}")
                    if not md_text:
                        # JSON-mode result.text may be a JSON blob — rebuild
                        # from per-page native markdown instead.
                        md_text = "\n\n-----\n\n".join(
                            (getattr(pg, "markdown", "") or "").strip()
                            for pg in pages).strip()
                if not md_text:
                    md_text = (getattr(result, "text", "") or "").strip()
                if md_text:
                    if getattr(config, "LITEPARSE_SANITIZE_MATH", True):
                        md_text = sanitize_ocr_math(md_text)
                    n_pages = getattr(result, "total_pages", None) or (len(pages) if pages else 0)
                    lp_meta = _infer_meta_from_markdown(pdf_path, md_text, extractor="liteparse")
                    if lp_flagged_pages:
                        lp_meta["flagged_pages"] = list(lp_flagged_pages)
                        lp_meta["flag_reasons"] = _format_flag_reasons(lp_flagged_pages, max_chars=0)
                        if _non_marker_body_len(md_text) <= 100:
                            lp_meta["extraction_status"] = "unresolved"
                        else:
                            lp_meta["extraction_status"] = "partial"
                    if n_pages and not lp_meta.get("total_pages"):
                        try:
                            lp_meta["total_pages"] = int(n_pages)
                            if lp_meta["extraction_status"] == "clean" and not lp_meta.get("usable_pages"):
                                lp_meta["usable_pages"] = int(n_pages)
                        except (TypeError, ValueError):
                            pass
                    finalized = ""
                    if _non_marker_body_len(md_text) > 100:
                        finalized = _finalize_raw_markdown(
                            pdf_path, md_text, text_path, extraction_meta=lp_meta
                        )
                    if finalized:
                        with _EXTRACTION_META_LOCK:
                            _EXTRACTION_META_BY_TARGET[meta_key] = lp_meta
                        print(f"  ├─ Extracted markdown via LiteParse/OCRia-nano "
                              f"({getattr(result, 'total_pages', '?')} pages) → {text_path}")
                        return finalized
                    all_lp_unresolved = (
                        bool(lp_flagged_pages)
                        and bool(pages)
                        and len(lp_flagged_pages) >= len(pages)
                        and all(
                            isinstance(f, dict) and f.get("status") == "unresolved"
                            for f in lp_flagged_pages
                        )
                    )
                    if all_lp_unresolved:
                        lp_meta["extraction_status"] = "unresolved"
                        lp_meta["usable_pages"] = 0
                        if not lp_meta.get("flag_reasons"):
                            lp_meta["flag_reasons"] = "empty_or_image_only"
                        with _EXTRACTION_META_LOCK:
                            _EXTRACTION_META_BY_TARGET[meta_key] = lp_meta
                        print(
                            f"  ├─ ⚠️  Unresolved PDF (liteparse): {pdf_path} "
                            f"(pages={lp_meta.get('total_pages', len(pages))}, "
                            f"reasons={lp_meta.get('flag_reasons')}); "
                            "skipping cloud fallback"
                        )
                        return ""
                print(f"  ├─ ⚠️  LiteParse returned insufficient markdown for {pdf_path.name}; falling back to Datalab API...")
            except ImportError:
                pass
            except Exception as lp_exc:
                print(f"  ├─ ⚠️  LiteParse failed for {pdf_path.name}: {lp_exc}; falling back to Datalab API...")

        # 3. Fallback: Datalab cloud API
        try:
            from datalab_extractor import convert_one
            full_raw_text = convert_one(pdf_path, text_path, mode="fast")
            if full_raw_text and _non_marker_body_len(full_raw_text) > 100:
                dl_meta = {
                    "extraction_status": "clean",
                    "pdf_path": str(pdf_path),
                    "total_pages": 0,
                    "usable_pages": 0,
                    "flagged_pages": [],
                    "flag_reasons": "",
                    "extractor": "datalab",
                }
                full_raw_text = _finalize_raw_markdown(
                    pdf_path, full_raw_text, text_path, extraction_meta=dl_meta
                )
                if full_raw_text:
                    with _EXTRACTION_META_LOCK:
                        _EXTRACTION_META_BY_TARGET[meta_key] = dl_meta
                    print(f"  ├─ Saved raw extracted text from Datalab API to {text_path}")
                    return full_raw_text
            print(f"  ├─ ⚠️  Datalab API returned insufficient markdown for {pdf_path.name}; falling back to pymupdf4llm...")
        except Exception as e:
            print(f"  ├─ ⚠️  Datalab API extraction failed for {pdf_path.name}: {e}; falling back to pymupdf4llm...")

        # 4. Fallback: pymupdf4llm
        try:
            import pymupdf4llm
            md_text = pymupdf4llm.to_markdown(str(pdf_path), use_ocr=False)
            if md_text and _non_marker_body_len(md_text) > 100:
                pm_meta = {
                    "extraction_status": "clean",
                    "pdf_path": str(pdf_path),
                    "total_pages": 0,
                    "usable_pages": 0,
                    "flagged_pages": [],
                    "flag_reasons": "",
                    "extractor": "pymupdf4llm",
                }
                md_text = _finalize_raw_markdown(
                    pdf_path, md_text, text_path, extraction_meta=pm_meta
                )
                if md_text:
                    with _EXTRACTION_META_LOCK:
                        _EXTRACTION_META_BY_TARGET[meta_key] = pm_meta
                    print(f"  ├─ Extracted markdown via pymupdf4llm → {text_path}")
                    return md_text
            print(f"  ├─ ⚠️  pymupdf4llm returned insufficient text for {pdf_path.name}.")
        except Exception as local_exc:
            print(f"  ├─ ⚠️  pymupdf4llm failed for {pdf_path.name}: {local_exc}.")

        return ""


    def process_single_pdf(self, pdf_path: Path, topic_folder: str, skip_summary: bool = False, paper_id: str | None = None, force_raw: bool = False, pdf_fingerprint: str | None = None):
        """Complete extraction pipeline for one PDF into topic-specific directories.

        Orchestrates the extraction steps:
          1. Raw text  (hybrid pdftext, 4llm/fitz/Datalab fallbacks)
          2. DOI extraction + OpenAlex metadata resolution
          3. Structured summary generation + validation
        Each step is independently cached, so re-runs only redo work whose sidecar is missing.
        """
        source_name = pdf_path.stem
        pdf_name = paper_id or self.paper_id(pdf_path)
        artifact_paths = self.paper_paths(pdf_path, pdf_name)
        print(f"\n📄 Processing: {source_name} (Topic: {topic_folder})")
        self.logger.start_paper(str(pdf_path))

        topic_text_folder = self.text_folder / topic_folder
        topic_text_folder.mkdir(parents=True, exist_ok=True)
        topic_wiki_folder = self.output_folder / topic_folder
        topic_wiki_folder.mkdir(parents=True, exist_ok=True)

        extraction_method = "datalab_general_compute"
        raw_refreshed = False

        try:
            text_path = artifact_paths["raw"]

            # The current raw extractor consumes the PDF path directly;
            # loading the complete PDF into an ``inline_data`` byte buffer here
            # only doubled I/O and multiplied memory use by the worker count.
            if force_raw:
                full_raw_text = self._extract_raw_text(pdf_path, None, text_path, force=True)
            else:
                # Keep the legacy four-argument call shape for test doubles and
                # external subclasses that predate the force parameter.
                full_raw_text = self._extract_raw_text(pdf_path, None, text_path)
            self.logger.current_paper["extraction_method"] = extraction_method

            if force_raw and full_raw_text and _non_marker_body_len(full_raw_text) >= 100:
                raw_refreshed = True

            fidelity = self._inspect_extraction_fidelity(
                pdf_path, text_path, full_raw_text, paper_id=pdf_name,
            )
            ext_status = fidelity.get("extraction_status", "")

            # Guard: if text extraction failed (empty / trivially short / unresolved),
            # skip the LLM summary phase rather than burning API calls or
            # hallucinating on unextractable pages.
            if (
                not full_raw_text
                or _non_marker_body_len(full_raw_text) < 100
                or ext_status == "unresolved"
            ):
                reason_note = fidelity.get("flag_reasons") or "empty or trivially short"
                print(
                    f"  └─ ⚠️  Skipping {pdf_name} ({pdf_path}): "
                    f"status={ext_status or 'no_text'}, chars={_non_marker_body_len(full_raw_text)}, "
                    f"reason={reason_note}"
                )
                self.logger.current_paper["extraction_method"] = "failed"
                self.logger.log_error(f"Raw text extraction unresolved/empty: {reason_note}")
                self.logger.finish_paper()
                skip_res: dict[str, Any] = {
                    "source_pdf": source_name,
                    "paper_id": pdf_name,
                    "pdf_path": str(pdf_path),
                    "topic_folder": topic_folder,
                    "raw_path": str(text_path),
                    "raw_refreshed": raw_refreshed,
                    "extraction_method": "failed",
                    "skipped_no_text": True,
                }
                if ext_status == "unresolved":
                    skip_res["skipped_low_fidelity"] = True
                    skip_res["extraction_status"] = "unresolved"
                    skip_res["extraction_pdf_path"] = fidelity.get("pdf_path") or str(pdf_path)
                    skip_res["extraction_flagged_pages"] = fidelity.get("flagged_pages", [])
                    skip_res["extraction_flag_reasons"] = fidelity.get("flag_reasons", "")
                return skip_res

            image_metadata = []

            complete_data = {
                "source_pdf": source_name,
                "paper_id": pdf_name,
                "pdf_path": str(pdf_path),
                "topic_folder": topic_folder,
                "raw_path": str(text_path),
                "raw_refreshed": raw_refreshed,
                "extraction_method": extraction_method,
                "images": image_metadata,
            }
            self.logger.finish_paper()
            return complete_data

        except Exception as e:
            print(f"  └─ ❌ Error processing {pdf_path.name}: {e}")
            self.logger.log_error(str(e))
            self.logger.current_paper["extraction_method"] = "failed"
            self.logger.finish_paper()
            return {
                "source_pdf": source_name,
                "paper_id": pdf_name,
                "pdf_path": str(pdf_path),
                "raw_path": str(artifact_paths["raw"]),
                "raw_refreshed": raw_refreshed,
                "extraction_method": "failed",
                "error": str(e),
                "retryable": bool(getattr(e, "retryable", False)),
            }


    def rename_pdf_if_needed(self, pdf_path: Path) -> Path:
        """Extracts title and author from the first page and renames the PDF to convention if needed."""
        # Simple check for convention: roughly matches Author_Year_Title
        if re.match(r"^[^_]+_\d{4}_[^_]+.*\.pdf$", pdf_path.name):
            return pdf_path

        print(f"\n🔄 Renaming {pdf_path.name} to convention...")
        try:
            # Extract first page text to get title and authors
            doc = fitz.open(pdf_path)
            first_page_text = doc[0].get_text()
            doc.close()

            prompt = f"""
            Analyze the following text from the first page of a scientific paper.
            Extract the primary author's last name (or first author's last name if multiple), the publication year, and a shortened, descriptive version of the title (max 6-8 words).

            Return ONLY a JSON object with this exact structure:
            {{"author": "LastName", "year": "YYYY", "title": "Short_Title_With_Underscores"}}

            Ensure the title has words separated by underscores and no special characters.
            If you cannot find the year, use "UnknownYear".
            If you cannot find the author, use "UnknownAuthor".

            Text:
            {first_page_text[:3000]}
            """

            resp = generate_content_with_retry(
                model=config.AI_MODEL,
                contents=prompt,
                thinking=False,
            )

            clean_json = resp.text.strip()
            if clean_json.startswith("```json"): clean_json = clean_json[7:-3]
            elif clean_json.startswith("```"): clean_json = clean_json[3:-3]

            metadata = json.loads(clean_json.strip())

            author = metadata.get("author", "UnknownAuthor").replace(" ", "_")
            year = metadata.get("year", "UnknownYear")
            title = metadata.get("title", "Unknown_Title").replace(" ", "_")

            # Clean up title
            title = re.sub(r'[^a-zA-Z0-9_]', '', title)

            new_name = f"{author}_{year}_{title}.pdf"
            new_path = pdf_path.parent / new_name

            # Avoid overwriting existing files
            counter = 1
            while new_path.exists() and new_path != pdf_path:
                new_name = f"{author}_{year}_{title}_{counter}.pdf"
                new_path = pdf_path.parent / new_name
                counter += 1

            if new_path != pdf_path:
                pdf_path.rename(new_path)
                print(f"  └─ Renamed to {new_name}")
                return new_path

        except Exception as e:
            print(f"  [!] Failed to auto-rename {pdf_path.name}: {e}")

        return pdf_path

    def _process_all_pdfs_unlocked(self, skip_summary: bool = False):
        """Process all PDFs in the folder, supporting subdirectories for topics."""
        # Sanity-check the runtime config before doing any LLM work — surfaces
        # typos in config.AI_MODEL / FILTER_MODEL early so a silent fallback
        # doesn't leave the wiki running on the wrong backend.
        self._validate_runtime_config()
        pdf_files = find_pdf_files(self.pdf_folder)
        print(f"🚀 Found {len(pdf_files)} PDF files to process\n")

        all_data = []
        for pdf_path in pdf_files:
            # Determine topic folder based on its parent directory name
            if pdf_path.parent == self.pdf_folder:
                if self.pdf_folder.name == "data":
                    topic_folder = "uncategorized"
                else:
                    topic_folder = self.pdf_folder.name
            else:
                topic_folder = pdf_path.parent.name

            # Rename if necessary before processing, then use the canonical
            # collision-safe paper id. Existing output names alone are never
            # trusted as proof that the current PDF was extracted.
            pdf_path = self.rename_pdf_if_needed(pdf_path)
            pdf_name = self.paper_id(pdf_path)
            paths = self.paper_paths(pdf_path, pdf_name)

            try:
                data = self.process_single_pdf(
                    pdf_path,
                    topic_folder,
                    skip_summary=skip_summary,
                    paper_id=pdf_name,
                    force_raw=True,
                )
                if data and data.get("extraction_method") != "failed":
                    all_data.append(data)
            except Exception as e:
                # Don't let one bad PDF take down the whole batch — but DO surface the
                # error so it isn't silently swallowed.
                print(f"❌ {pdf_path.name}: {e}")
                try:
                    self.logger.log_error(f"{pdf_path.name}: {e}")
                except Exception:
                    # Logger failure must never mask the original error in stdout.
                    pass

        print(f"\n✅ Processing complete!")
        self.logger.print_run_summary()
        return all_data

    def extract_all_raw(self, max_workers: int = 4):
        """Phase 1: Extract raw markdown for all PDFs (no AI).

        Delegates every PDF to :meth:`_extract_raw_text` — pymupdf4llm locally
        with a Datalab cloud fallback — so this shares one extraction
        implementation with ``ingest_parallel.py``'s bulk pre-pass instead of
        maintaining a second OpenDataLoader/JVM path. The old
        ``<paper>_data_objects.json`` sidecar is gone: it only ever carried
        tables/equations that nothing downstream consumed.

        Parameters
        ----------
        max_workers
            Number of PDFs extracted concurrently.
        """
        pdf_files = find_pdf_files(self.pdf_folder)
        print(f"🚀 Phase 1: Extracting raw markdown from {len(pdf_files)} PDFs "
              f"(workers={max_workers})\n")

        per_pdf_plan = []
        skipped_count = 0
        for pdf_path in pdf_files:
            if pdf_path.parent == self.pdf_folder:
                topic_folder = "uncategorized" if self.pdf_folder.name == "data" else self.pdf_folder.name
            else:
                topic_folder = pdf_path.parent.name

            text_path = self.paper_paths(pdf_path)["raw"]
            text_path.parent.mkdir(parents=True, exist_ok=True)
            per_pdf_plan.append((pdf_path, text_path))

        print(f"📋 To process: {len(per_pdf_plan)}, Skipped: {skipped_count}\n")
        if not per_pdf_plan:
            print("✅ Nothing to do — all markdown already present.")
            return

        def _extract(item):
            pdf_path, text_path = item
            # ``_extract_raw_text`` reports and swallows its own failures, so one
            # bad PDF never aborts the run.
            md = self._extract_raw_text(pdf_path, None, text_path, force=True)
            return (self.paper_id(pdf_path), bool(md))

        ok_count = 0
        fail_count = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_extract, item) for item in per_pdf_plan]
            for future in as_completed(futures):
                pdf_name, success = future.result()
                if success:
                    ok_count += 1
                    print(f"✓ {pdf_name}")
                else:
                    fail_count += 1
                    print(f"✗ {pdf_name}")

        print(f"\n✅ Phase 1 complete! Processed: {ok_count}, Failed: {fail_count}, Skipped: {skipped_count}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Raw markdown extraction for the research wiki (feeds the RAG pipeline directly)"
    )

    base_dir = Path(__file__).parent
    parser.add_argument("--pdf-folder", type=str, default=str(base_dir / "../data"), help="Folder containing PDFs to process")
    parser.add_argument("--output-folder", type=str, default=str(base_dir / "wiki" / "sources"), help="Folder for extracted wiki metadata")
    parser.add_argument("--text-folder", type=str, default=str(base_dir / "raw" / "papers"), help="Folder to save raw extracted markdown")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent PDFs for raw extraction. Default: 4.")

    args = parser.parse_args()

    extractor = ResearchPaperExtractor(
        pdf_folder=args.pdf_folder,
        output_folder=args.output_folder,
        text_folder=args.text_folder
    )

    from pipeline_state import pipeline_job_lock
    with pipeline_job_lock():
        extractor.extract_all_raw(max_workers=args.workers)
