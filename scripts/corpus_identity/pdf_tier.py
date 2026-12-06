#!/usr/bin/env python3
"""Stage 5 - the fallback ladder, for files stages 0-4 could not adjudicate.

The tier is deliberately starved of work. It only ever sees files whose identity
is still unknown after the offline probe, the local resolution cache, and
deduplicated Crossref lookups, and it can only help files whose source PDF was
retained. On this corpus that is a few dozen files, not a few thousand, which is
what makes a layout model or OCR affordable to run at all.

Tiers
-----
5a  PDF text layer: PyMuPDF span statistics. A title page sets its title in the
    largest type on the page, so the largest-font run in the top band of page one
    is the title. Milliseconds per PDF, and it resolves almost everything that has
    a text layer.
5b  Layout model (DocLayNet has a Title class) - only for PDFs whose text layer
    exists but whose largest-font heuristic fails. Not installed here; see
    ``TIER_AVAILABILITY``.
5c  OCR - only for image-only scans. Not installed here.

Availability is recorded rather than assumed: a tier that cannot run reports the
tier it needed and why, so the manifest states a coverage limit instead of
pretending the file was adjudicated.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .paths import PDF_TIER_PATH, RESEARCH_WIKI, WORKSPACE_ROOT

# Directories that hold PDFs unrelated to the paper corpus.
_SKIP_PARTS = {".git", ".backup", ".venv", ".venv-litellm", "node_modules", "__pycache__"}
_SKIP_DIR_NAMES = {"exam_prep", "assets"}

TIER_AVAILABILITY = {
    "5a_text_layer": "available (PyMuPDF)",
    "5b_layout_model": "not installed (docling/DocLayout-YOLO pin Python <= 3.12; this interpreter is 3.14)",
    "5c_ocr": "not installed (Indra OCR)",
}

# A title sets at least this fraction of the page's largest font size.
_TITLE_SIZE_RATIO = 0.92
# The title lives in the top band of page one.
_TITLE_BAND = 0.55


@dataclass
class PdfFinding:
    """What the PDF tier could establish about one file."""

    file: str
    pdf: str
    tier: str  # 5a | 5b | 5c | none
    doi: str = ""
    title_candidates: list[dict] = field(default_factory=list)
    pages: int = 0
    text_layer_chars: int = 0
    detail: str = ""
    unavailable_reason: str = ""


def find_companion_pdfs(roots: list[Path] | None = None) -> dict[str, Path]:
    """Map corpus slug -> source PDF, using the same convention as the metadata index.

    Every PDF under the workspace is indexed once; a corpus file is considered to
    have a companion when some PDF's stem equals the markdown file's stem.
    """
    if roots is None:
        # Whole workspace: extracted markdown does not record where its source PDF
        # came from, so a companion can sit in any staging directory.
        roots = [WORKSPACE_ROOT]
    mapping: dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        for pdf in root.rglob("*.pdf"):
            parts = set(pdf.parts)
            if parts & _SKIP_PARTS:
                continue
            if any(name in pdf.parts for name in _SKIP_DIR_NAMES):
                continue
            mapping.setdefault(pdf.stem, pdf)
    return mapping


def _fontsize_title_candidates(page) -> list[dict]:
    """Title candidates from span font sizes on one page.

    Returns the largest-type runs in the top band, in reading order, including
    the first few lines joined: title pages routinely break a title over two or
    three lines at the same size.
    """
    try:
        blocks = page.get_text("dict")["blocks"]
    except Exception:
        return []

    page_height = float(page.rect.height) or 1.0
    spans: list[tuple[float, float, str]] = []  # (size, y, text)
    for block in blocks:
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = (span.get("text") or "").strip()
                if not text:
                    continue
                size = float(span.get("size") or 0.0)
                y = float(span.get("bbox", [0, 0, 0, 0])[1])
                if size <= 0 or y > page_height * _TITLE_BAND:
                    continue
                spans.append((size, y, text))

    if not spans:
        return []

    biggest = max(size for size, _, _ in spans)
    if biggest < 7:
        return []
    threshold = biggest * _TITLE_SIZE_RATIO
    title_spans = [(size, y, text) for size, y, text in spans if size >= threshold]
    title_spans.sort(key=lambda item: item[1])

    runs: list[list[str]] = [[]]
    last_y = None
    for _, y, text in title_spans:
        if last_y is not None and y - last_y > biggest * 1.8:
            runs.append([])
        runs[-1].append(text)
        last_y = y

    from .titles import _plausibility, clean_title_text

    out: list[dict] = []
    for run in runs:
        if not run:
            continue
        single = clean_title_text(" ".join(run))
        if single:
            out.append(
                {
                    "text": single,
                    "method": "pdf_fontsize",
                    "line_no": 0,
                    "plausibility": _plausibility(single),
                }
            )
        # Over-segmented runs: adjacent lines joined pairwise.
        for width in (2, 3):
            for index in range(0, max(1, len(run) - width + 1)):
                joined = clean_title_text(" ".join(run[index : index + width]))
                if joined and joined != single:
                    out.append(
                        {
                            "text": joined,
                            "method": "pdf_fontsize",
                            "line_no": 0,
                            "plausibility": _plausibility(joined),
                        }
                    )
    # Keep the shortest run first: a whole title beats a fragment.
    out.sort(key=lambda c: (-len(c["text"].split()), c["text"]))
    return out[:10]


def probe_pdf(pdf_path: Path, file_label: str = "") -> PdfFinding:
    """Run the 5a tier on one PDF."""
    from audit_corpus_labels import extract_dois
    from paper_metadata import _clean_doi_candidate

    try:
        import pymupdf
    except ImportError:  # pragma: no cover - dependency is present in this workspace
        return PdfFinding(
            file=file_label,
            pdf=str(pdf_path),
            tier="none",
            unavailable_reason="PyMuPDF not importable",
        )

    finding = PdfFinding(file=file_label, pdf=str(pdf_path), tier="5a")
    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        finding.tier = "none"
        finding.detail = f"pdf unreadable: {exc}"
        return finding

    try:
        finding.pages = len(doc)
        text_sample = ""
        for index in range(min(2, len(doc))):
            page = doc[index]
            text_sample += page.get_text("text") + "\n"
            if index == 0:
                finding.title_candidates = _fontsize_title_candidates(page)
        finding.text_layer_chars = len(text_sample.strip())

        meta = doc.metadata or {}
        doi = _clean_doi_candidate(meta.get("doi", "") or meta.get("subject", "") or "")
        if not doi:
            for _, candidate in extract_dois(text_sample[:8000], limit=5):
                doi = candidate
                break
        finding.doi = doi or ""

        if finding.text_layer_chars < 200:
            finding.tier = "5c"
            finding.unavailable_reason = (
                "no usable text layer; this page range needs OCR, which is not installed "
                f"({TIER_AVAILABILITY['5c_ocr']})"
            )
        elif not finding.title_candidates:
            finding.tier = "5b"
            finding.unavailable_reason = (
                "text layer present but no largest-font title run found; this needs a layout "
                f"model ({TIER_AVAILABILITY['5b_layout_model']})"
            )
    finally:
        doc.close()
    return finding


def apply_findings_to_manifest(manifest: dict, findings: dict[str, PdfFinding], cache) -> dict:
    """Fold PDF-tier evidence back into the manifest and rewrite it.

    Stage 5 exists to resolve files, not to produce a report. Where the source PDF
    yields a title page, that evidence is adjudicated by the same rules as stage 2
    and replaces the row's verdict; the row records ``verified_via =
    pdf_text_layer`` so the evidence trail stays intact.

    Rows the tier could not help keep their original verdict and gain a
    ``pdf_tier`` note saying why, so a missing PDF is visible rather than being
    mistaken for a file that failed the check.
    """
    from .manifest import Row, assign_canonical, summarise
    from .resolve import ResolutionCache, judge, query_key
    from .titles import TitleCandidate

    files = manifest.get("files") or {}
    changed = 0
    for path, row in files.items():
        finding = findings.get(path)
        if finding is None:
            continue
        row["pdf_tier"] = finding.tier
        if finding.unavailable_reason:
            row["pdf_tier_note"] = finding.unavailable_reason
        if not finding.title_candidates:
            continue

        candidates = [
            TitleCandidate(c["text"], c["method"], c["line_no"], c["plausibility"])
            for c in finding.title_candidates
        ]
        registry = None
        doi = (finding.doi or row.get("asserted_doi") or "").strip()
        if doi:
            registry = cache.get(doi)
        if not (registry and ResolutionCache.is_usable(registry)):
            for cand in candidates:
                if cand.plausibility != "high":
                    continue
                hit = cache.get(query_key(cand.text))
                if hit and hit.get("title"):
                    registry = hit
                    break
        if not (registry and ResolutionCache.is_usable(registry)):
            row["pdf_tier_note"] = (
                (row.get("pdf_tier_note") or "")
                + " | PDF title page read, but no registry record to compare it against"
            ).strip(" |")
            continue

        verdict = judge(candidates, registry, Path(path).stem, None)
        if verdict.identity == "unverified":
            continue
        row.update(
            {
                "identity": verdict.identity,
                "servable": verdict.servable,
                "confidence": verdict.confidence,
                "verified_via": "pdf_text_layer" if verdict.servable else "none",
                "crossref_title": verdict.registry.get("title", ""),
                "crossref_doi": verdict.registry.get("doi", ""),
                "crossref_journal": verdict.registry.get("journal", ""),
                "crossref_year": verdict.registry.get("year"),
                "crossref_authors": list(verdict.registry.get("authors") or [])[:8],
                "title_similarity": verdict.title_similarity,
                "title_ratio": verdict.title_ratio,
                "title_containment": verdict.title_containment,
                "conflict_kind": verdict.conflict_kind,
                "detail": verdict.detail,
                "needs_review": verdict.needs_review,
                "matched_candidate": verdict.matched_candidate,
                "file_title_text": verdict.matched_candidate or row.get("file_title_text", ""),
            }
        )
        if doi and not row.get("asserted_doi"):
            row["asserted_doi"] = doi
            row["asserted_doi_source"] = "pdf_text_layer"
        changed += 1

    # Re-group, because a newly verified file may join or become canonical in a work.
    rows = []
    for path, row in files.items():
        payload = {k: v for k, v in row.items() if k in Row.__dataclass_fields__}
        payload.setdefault("slug", Path(path).stem)
        payload.setdefault("size_bytes", 0)
        payload.pop("file", None)
        rows.append(Row(file=path, **payload))
    assign_canonical(rows)
    for row in rows:
        files[row.file]["canonical_copy_of"] = row.canonical_copy_of
        files[row.file]["work_id"] = row.work_id

    previous = manifest.get("summary") or {}
    manifest["summary"] = summarise(rows, [], cache)
    manifest["summary"]["probe_files"] = previous.get("probe_files", 0)
    manifest["summary"]["files_with_asserted_doi"] = previous.get("files_with_asserted_doi", 0)
    manifest["summary"]["title_similarity_histogram"] = previous.get("title_similarity_histogram", {})
    manifest["summary"]["pdf_tier_applied"] = changed
    return manifest


def run_pdf_tier(
    residue_files: list[str],
    corpus_root: Path,
    out_path: Path = PDF_TIER_PATH,
) -> dict[str, PdfFinding]:
    """Apply the PDF ladder to the residue that has a retained source PDF."""
    pdf_map = find_companion_pdfs()
    findings: dict[str, PdfFinding] = {}
    for rel in residue_files:
        slug = Path(rel).stem
        pdf = pdf_map.get(slug)
        if pdf is None:
            findings[rel] = PdfFinding(
                file=rel,
                pdf="",
                tier="none",
                unavailable_reason="source PDF not retained; the corpus keeps extracted markdown only",
            )
            continue
        findings[rel] = probe_pdf(pdf, rel)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for finding in findings.values():
            handle.write(json.dumps(finding.__dict__, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    return findings
