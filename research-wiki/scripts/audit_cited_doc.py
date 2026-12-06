#!/usr/bin/env python3
"""
audit_cited_doc.py — mechanical Rule #7 checklist for cited documents.

Per GEMINI.md v2.3 Rule #7, every generated cited document must pass an
explicit audit checklist before being presented to the user. This script
runs the structural portion of that checklist mechanically and exits
non-zero on any failure.

Checks performed (severity in brackets):

  [ERROR]   1. The validator (Pass 3 of Rule #2) exits 0.
  [ERROR]   2. The markdown contains zero "[CITATION NEEDED]" markers.
  [ERROR]   3. The companion manifest has researcher_pass_complete=true
              and no `failures` array.
  [WARNING] 4. The number of "[NOT REPORTED]" markers is surfaced
              (these are allowed by Rule #6 but the count must be
              visible so reviewers can audit each one).
  [WARNING] 5. Every manifest entry has a non-empty `claims_supported`
              array (helps the human reviewer trace claim → source).
  [WARNING] 6. Every manifest entry includes `source_api` and
              `verified_at` (provenance).
  [WARNING] 7. Gene-symbol-shaped tokens in the markdown are surfaced
              for manual cross-check against UniProt / NCBI Gene / TAIR
              / Gramene depending on the organism (Rule #6).
  [ERROR]   8. Live DOI cross-verification against CrossRef and OpenAlex
              authoritative registries to rule out hallucinated citations
              (verifies resolution, author surname, and year).

Usage:

    python3 scripts/audit_cited_doc.py generated_content/<doc>.md
    python3 scripts/audit_cited_doc.py <doc>.md --strict           # warnings → errors
    python3 scripts/audit_cited_doc.py <doc>.md --skip-doi-verify  # offline mode
    python3 scripts/audit_cited_doc.py <doc>.md --json             # machine-readable

Exit codes:

    0  audit passed
    1  audit failed (one or more errors)
    2  prerequisite missing (markdown or manifest)
    3  invocation error
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def _find_default_validator() -> Path:
    return Path(__file__).with_name("validate_manifest.py")


DEFAULT_VALIDATOR = _find_default_validator()


# Heuristic gene-symbol matcher: 2-12 chars, mostly uppercase, may contain
# digits, dots, dashes. Tuned for plant + human gene symbols.
GENE_SYMBOL_RE = re.compile(
    r"\b("
    r"(?:[A-Z][A-Z0-9]{1,3}(?:-[A-Z0-9]{1,3})?(?:\.[0-9])?)"  # e.g. TaPHS1, MAPK3-A
    r"|(?:Ta|Os|At|Hv|Zm|Sb)[A-Z0-9]{2,8}(?:-[A-Z0-9]{1,3})?"  # plant prefixes
    r"|(?:[A-Z]{3,5}[0-9]{1,3})"  # human-style: BRCA1, TP53
    r")\b"
)

CITATION_NEEDED_RE = re.compile(r"\[CITATION NEEDED\]", re.IGNORECASE)
NOT_REPORTED_RE = re.compile(r"\[NOT REPORTED\]", re.IGNORECASE)


@dataclass
class AuditFinding:
    severity: str  # "error" | "warning" | "info"
    check_id: str
    message: str
    detail: list[str] = field(default_factory=list)

    def render(self) -> str:
        marker = {"error": "✗", "warning": "⚠", "info": "ℹ"}[self.severity]
        out = [f"  {marker} [{self.check_id}] {self.message}"]
        for d in self.detail[:10]:
            out.append(f"      · {d}")
        if len(self.detail) > 10:
            out.append(f"      · ... ({len(self.detail) - 10} more)")
        return "\n".join(out)


@dataclass
class AuditReport:
    document: Path
    manifest: Path | None
    findings: list[AuditFinding] = field(default_factory=list)

    def add(self, finding: AuditFinding) -> None:
        self.findings.append(finding)

    @property
    def errors(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    def passed(self, *, strict: bool) -> bool:
        if self.errors:
            return False
        if strict and self.warnings:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "document": str(self.document),
            "manifest": str(self.manifest) if self.manifest else None,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "findings": [
                {"severity": f.severity, "check_id": f.check_id,
                 "message": f.message, "detail": f.detail}
                for f in self.findings
            ],
        }


def find_manifest(markdown: Path) -> Path | None:
    candidate = markdown.parent / (markdown.stem + ".citations.json")
    return candidate if candidate.exists() else None


def run_validator(markdown: Path, *, validator: Path) -> tuple[int, str]:
    if not validator.exists():
        fallback = WORKSPACE_ROOT / "research-wiki/scripts/validate_manifest.py"
        if fallback.exists():
            validator = fallback
        else:
            return 127, f"validator script not found at {validator}"
    try:
        proc = subprocess.run(
            [sys.executable, str(validator), str(markdown), "--quiet"],
            capture_output=True, text=True, timeout=60,
        )
    except subprocess.TimeoutExpired:
        return 124, "validator timed out after 60s"
    return proc.returncode, proc.stdout + proc.stderr


def audit(markdown: Path, *, validator: Path, strict: bool, skip_doi_verify: bool = False) -> AuditReport:
    report = AuditReport(document=markdown, manifest=find_manifest(markdown))

    if not markdown.exists():
        report.add(AuditFinding("error", "PRE", f"markdown not found: {markdown}"))
        return report

    text = markdown.read_text(encoding="utf-8")
    manifest_path = report.manifest

    # ---- Check 1: Validator pass 0 ----
    rc, output = run_validator(markdown, validator=validator)
    if rc == 0:
        report.add(AuditFinding("info", "AUDIT-1", "validate_manifest.py exit 0"))
    else:
        # Differentiate "no manifest" vs "validation failed".
        if rc == 2:
            report.add(AuditFinding(
                "error", "AUDIT-1",
                f"validate_manifest.py exit {rc}: manifest missing or malformed",
                detail=[output.strip()] if output.strip() else [],
            ))
            # Without a manifest the rest of the checks cannot proceed meaningfully
            return report
        report.add(AuditFinding(
            "error", "AUDIT-1",
            f"validate_manifest.py exit {rc}",
            detail=[line for line in output.strip().splitlines() if line.strip()][:20],
        ))

    # ---- Check 2: [CITATION NEEDED] markers ----
    cn_hits = list(CITATION_NEEDED_RE.finditer(text))
    if cn_hits:
        details = []
        for m in cn_hits:
            line = text.count("\n", 0, m.start()) + 1
            details.append(f"line {line}")
        report.add(AuditFinding(
            "error", "AUDIT-2",
            f"{len(cn_hits)} [CITATION NEEDED] marker(s) remain — "
            "Pass 1 must resolve these before the document is presented",
            detail=details,
        ))
    else:
        report.add(AuditFinding("info", "AUDIT-2", "no [CITATION NEEDED] markers"))

    # ---- Check 3: manifest researcher_pass_complete + failures[] ----
    if manifest_path and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            report.add(AuditFinding(
                "error", "AUDIT-3",
                f"manifest is not valid JSON: {exc}",
            ))
        else:
            if not manifest.get("researcher_pass_complete", False):
                report.add(AuditFinding(
                    "error", "AUDIT-3",
                    "manifest has researcher_pass_complete=false",
                ))
            if manifest.get("failures"):
                report.add(AuditFinding(
                    "error", "AUDIT-3",
                    f"manifest records {len(manifest['failures'])} failed seed(s)",
                    detail=[
                        f"{f.get('key', '?')}: {f.get('reason', '?')}"
                        for f in manifest["failures"]
                    ],
                ))

            # ---- Check 5: claims_supported coverage ----
            no_claims = [
                c.get("key", "?")
                for c in manifest.get("citations", [])
                if not c.get("claims_supported")
            ]
            if no_claims:
                report.add(AuditFinding(
                    "warning", "AUDIT-5",
                    f"{len(no_claims)}/{len(manifest.get('citations', []))} "
                    "manifest entries have empty claims_supported (claim → source "
                    "traceability weakened)",
                    detail=no_claims,
                ))

            # ---- Check 6: provenance fields ----
            no_provenance = [
                c.get("key", "?")
                for c in manifest.get("citations", [])
                if not (c.get("source_api") and c.get("verified_at"))
            ]
            if no_provenance:
                report.add(AuditFinding(
                    "warning", "AUDIT-6",
                    f"{len(no_provenance)} manifest entries lack source_api "
                    "and/or verified_at",
                    detail=no_provenance,
                ))

    # ---- Check 4: [NOT REPORTED] markers (Rule #6) ----
    nr_hits = list(NOT_REPORTED_RE.finditer(text))
    if nr_hits:
        details = []
        for m in nr_hits:
            line = text.count("\n", 0, m.start()) + 1
            # show the surrounding 60 chars for context
            start = max(0, m.start() - 30)
            end = min(len(text), m.end() + 30)
            ctx = text[start:end].replace("\n", " ")
            details.append(f"line {line}: …{ctx}…")
        report.add(AuditFinding(
            "warning", "AUDIT-4",
            f"{len(nr_hits)} [NOT REPORTED] marker(s) — confirm each is "
            "genuinely absent from the source paper, not a research gap",
            detail=details,
        ))

    # ---- Check 7: gene-symbol surface ----
    gene_tokens = sorted({
        m.group(1)
        for m in GENE_SYMBOL_RE.finditer(text)
        # exclude obvious false positives
        if not m.group(1).isupper() or len(m.group(1)) > 2
    })
    # filter out common acronyms that are not gene symbols
    BLACKLIST = {
        "USA", "DNA", "RNA", "PCR", "ATP", "CDS", "UTR", "QTL", "GWAS",
        "RIL", "DH", "PHS", "NIL", "RILs", "BAC", "EST", "SNP", "RFLP",
        "AFLP", "SSR", "INDEL", "BAC", "BAC1", "T0", "T1", "T2", "BC1",
        "USDA", "FDA", "WHO", "ICAR", "AICRP", "PDF", "URL", "DOI",
        "JSON", "YAML", "ISO", "API", "CLI", "MCP", "GEMINI", "AI",
        "BNF", "ATCC", "PLOS", "ACS", "NOT", "PCC", "WLY78", "ORS571", "X940",
    }
    gene_tokens = [g for g in gene_tokens if g not in BLACKLIST]
    if gene_tokens:
        report.add(AuditFinding(
            "warning", "AUDIT-7",
            f"{len(gene_tokens)} gene-symbol-shaped token(s) detected — "
            "cross-check each against UniProt / NCBI Gene (or TAIR / Gramene "
            "for plants) per Rule #6",
            detail=gene_tokens,
        ))

    # ---- Check 8: Live DOI Cross-Verification (Anti-Hallucination Gate) ----
    if not skip_doi_verify:
        check_live_dois(manifest_path, text, report)

    return report


def normalize_surname(name: str) -> str:
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_only = "".join(c for c in nfkd if not unicodedata.combining(c))
    return re.sub(r"[^a-zA-Z]", "", ascii_only).lower()


def extract_candidate_surnames(cit: dict) -> set[str]:
    candidates = set()
    raw_authors = cit.get("authors", [])
    if isinstance(raw_authors, str):
        raw_authors = [raw_authors]

    first_author_str = raw_authors[0] if raw_authors else ""
    if first_author_str:
        # Strip et al. and and others
        clean = re.sub(r"\s*(?:et\s+al\.?|and\s+others)\s*$", "", first_author_str, flags=re.IGNORECASE).strip()
        first_chunk = re.split(r"\s+(?:and|&)\s+", clean, maxsplit=1)[0].strip()
        if "," in first_chunk:
            comma_parts = [p.strip() for p in first_chunk.split(",")]
            if len(comma_parts) > 2 or (len(comma_parts) >= 2 and len(comma_parts[0].split()) > 1 and len(comma_parts[1].split()) > 1):
                candidates.add(comma_parts[0].split()[-1])
            else:
                candidates.add(comma_parts[0])
        parts = first_chunk.split()
        if parts:
            candidates.add(parts[-1])
            candidates.add(parts[0])
            if len(parts) > 1:
                candidates.add(" ".join(parts[1:]))

    key = cit.get("key", "")
    if key:
        for part in key.split("_"):
            if not part.isdigit() and len(part) > 2 and part.lower() not in ("manual", "unknown", "ref", "correction"):
                candidates.add(part)
                break
    return candidates


def query_doi_registry(doi: str, timeout: int = 10) -> dict:
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "antigravity-research-bot/3.0 (mailto:scholar-audit@antigravity.org)"},
    )
    crossref_data = None
    last_error = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            crossref_data = json.loads(resp.read().decode("utf-8")).get("message", {})
    except urllib.error.HTTPError as e:
        last_error = f"HTTP_{e.code}"
    except Exception as e:
        last_error = str(e)

    if crossref_data:
        authors = crossref_data.get("author", [])
        fam = authors[0].get("family", "") if authors else ""
        all_fams = [a.get("family", "") for a in authors if a.get("family")]
        issued = crossref_data.get("issued", {}).get("date-parts", [[None]])[0][0]
        title = " ".join(crossref_data.get("title", []))
        return {
            "doi": doi,
            "status": "ok",
            "family": fam,
            "all_families": all_fams,
            "year": issued,
            "title": title,
            "api": "crossref",
        }

    # Fallback to OpenAlex if CrossRef failed (404, 429, timeout, or server error)
    oa_url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi)}"
    oa_req = urllib.request.Request(
        oa_url,
        headers={"User-Agent": "antigravity-research-bot/3.0 (mailto:scholar-audit@antigravity.org)"},
    )
    try:
        with urllib.request.urlopen(oa_req, timeout=timeout) as oa_resp:
            oa_data = json.loads(oa_resp.read().decode("utf-8"))
            oa_year = oa_data.get("publication_year")
            oa_authors = oa_data.get("authorships", [])
            all_fams = []
            for au in oa_authors:
                name = au.get("author", {}).get("display_name", "")
                if name:
                    all_fams.append(name.split()[-1])
            fam = all_fams[0] if all_fams else ""
            return {
                "doi": doi,
                "status": "ok",
                "family": fam,
                "all_families": all_fams,
                "year": oa_year,
                "title": oa_data.get("title", ""),
                "api": "openalex",
            }
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"doi": doi, "status": "404", "error": "Not found on CrossRef or OpenAlex"}
        return {"doi": doi, "status": f"HTTP_{e.code}", "error": str(e)}
    except Exception as e:
        return {"doi": doi, "status": "error", "error": str(e) if last_error is None else f"{last_error}; OpenAlex: {e}"}


def check_live_dois(manifest_path: Path | None, text: str, report: AuditReport) -> None:
    dois_to_check: dict[str, dict] = {}
    if manifest_path and manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            for cit in m.get("citations", []):
                doi = cit.get("doi")
                if doi and not str(doi).startswith("manual/"):
                    clean_doi = re.sub(
                        r"^https?://(?:dx\.)?doi\.org/", "", str(doi).strip(), flags=re.IGNORECASE
                    ).rstrip(".,;")
                    dois_to_check[clean_doi] = {
                        "key": cit.get("key"),
                        "expected_candidates": extract_candidate_surnames(cit),
                        "expected_year": cit.get("year"),
                    }
        except Exception:
            pass

    for m_doi in re.finditer(r"10\.\d{4,9}/[^\s\]\)]+", text):
        raw_doi = m_doi.group(0).rstrip(".,;")
        if raw_doi not in dois_to_check:
            dois_to_check[raw_doi] = {
                "key": "(raw in text)",
                "expected_candidates": set(),
                "expected_year": None,
            }

    if not dois_to_check:
        report.add(AuditFinding("info", "AUDIT-8", "no DOIs found to verify"))
        return

    mismatches = []
    errors = []
    verified_count = 0

    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_doi = {executor.submit(query_doi_registry, d): d for d in dois_to_check}
        for fut in as_completed(future_to_doi):
            doi = future_to_doi[fut]
            meta = dois_to_check[doi]
            res = fut.result()
            st = res.get("status")

            if st != "ok":
                errors.append(
                    f"{doi} ({meta.get('key')}): registry lookup failed [{st}] - potential hallucination"
                )
                continue

            verified_count += 1
            exp_candidates = meta.get("expected_candidates", set())
            act_fam = res.get("family", "")
            all_fams = res.get("all_families", [act_fam] if act_fam else [])
            exp_yr = meta.get("expected_year")
            act_yr = res.get("year")

            if exp_candidates and all_fams:
                matched = False
                for exp in exp_candidates:
                    norm_exp = normalize_surname(exp)
                    if not norm_exp:
                        continue
                    for reg_fam in all_fams:
                        norm_reg = normalize_surname(reg_fam)
                        if norm_reg and (norm_exp in norm_reg or norm_reg in norm_exp):
                            matched = True
                            break
                    if matched:
                        break
                if not matched:
                    mismatches.append(
                        f"{doi} ({meta.get('key')}): first author surname mismatch: expected one of {sorted(list(exp_candidates))}, registry has '{act_fam}'"
                    )

            if exp_yr and act_yr:
                try:
                    if abs(int(exp_yr) - int(act_yr)) > 1:
                        mismatches.append(
                            f"{doi} ({meta.get('key')}): year mismatch: expected {exp_yr}, registry has {act_yr}"
                        )
                except (ValueError, TypeError):
                    pass

    if errors:
        report.add(AuditFinding(
            "error", "AUDIT-8",
            f"{len(errors)} DOI(s) failed resolution against CrossRef/OpenAlex — possible hallucination:",
            detail=errors,
        ))
    if mismatches:
        report.add(AuditFinding(
            "error", "AUDIT-8",
            f"{len(mismatches)} DOI(s) metadata mismatch with registry records:",
            detail=mismatches,
        ))
    if not errors and not mismatches:
        report.add(AuditFinding(
            "info", "AUDIT-8",
            f"all {verified_count} DOI(s) cross-verified live against CrossRef/OpenAlex with 0 hallucinations",
        ))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("markdown", type=Path, help="Path to the cited markdown document")
    parser.add_argument("--validator", type=Path, default=DEFAULT_VALIDATOR,
                        help=f"Path to validate_manifest.py (default: {DEFAULT_VALIDATOR})")
    parser.add_argument("--strict", action="store_true",
                        help="Treat warnings as errors")
    parser.add_argument("--skip-doi-verify", action="store_true",
                        help="Skip live network resolution of DOIs against CrossRef/OpenAlex")
    parser.add_argument("--json", action="store_true",
                        help="Emit machine-readable JSON instead of text")
    args = parser.parse_args()

    if not args.markdown.exists():
        print(f"error: markdown not found: {args.markdown}", file=sys.stderr)
        return 2

    report = audit(args.markdown, validator=args.validator, strict=args.strict,
                   skip_doi_verify=args.skip_doi_verify)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print()
        print(f"Document : {report.document}")
        print(f"Manifest : {report.manifest if report.manifest else '(none)'}")
        print(f"Mode     : {'strict (warnings = errors)' if args.strict else 'normal'}")
        print()
        if report.errors:
            print(f"✗ {len(report.errors)} error(s):")
            for f in report.errors:
                print(f.render())
            print()
        if report.warnings:
            print(f"⚠ {len(report.warnings)} warning(s):")
            for f in report.warnings:
                print(f.render())
            print()
        info_only = [f for f in report.findings if f.severity == "info"]
        if info_only:
            for f in info_only:
                print(f.render())
            print()
        if report.passed(strict=args.strict):
            print("✓ Audit passed.\n")
        else:
            print("✗ Audit FAILED. Document is not ready to present.\n")

    return 0 if report.passed(strict=args.strict) else 1


if __name__ == "__main__":
    sys.exit(main())
