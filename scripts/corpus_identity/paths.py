#!/usr/bin/env python3
"""Canonical filesystem locations and shared configuration for the
corpus-identity pipeline.

Every stage reads its inputs and writes its outputs at a path declared here, so
the pipeline has exactly one source of truth for "where does this live".
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# scripts/corpus_identity/paths.py -> scripts/ -> <workspace root>
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_WIKI = WORKSPACE_ROOT / "research-wiki"

# The corpus of extracted markdown papers. Identity is resolved against these.
PAPERS_DIR = RESEARCH_WIKI / "raw" / "papers"

# Curated, read-only Crossref resolution cache (DOI -> {title, authors,
# journal, year, notfound}). Owned by research-wiki/scripts/audit_corpus_labels.py;
# this pipeline never writes to it.
LABEL_CACHE = RESEARCH_WIKI / ".corpus_label_doi_cache.json"

# Stage 3 output cache. Same record schema as LABEL_CACHE, so the two files are
# interchangeable and a later run reads what an earlier run fetched.
CROSSREF_CACHE = RESEARCH_WIKI / ".corpus_crossref_cache.json"

# Stage 0/1 artefact: one JSON object per corpus file (header probe).
PROBE_PATH = RESEARCH_WIKI / "raw" / "corpus_identity_probe.jsonl"

# Stage 3 artefact: one JSON object per resolved DOI / title query.
RESOLUTION_PATH = RESEARCH_WIKI / "raw" / "corpus_identity_resolution.jsonl"

# Stage 4 artefact: the fail-closed identity manifest consumed by retrieval.
MANIFEST_PATH = RESEARCH_WIKI / "raw" / "corpus_identity_manifest.json"

# Stage 5 artefact: PDF-tier adjudications for the residue.
PDF_TIER_PATH = RESEARCH_WIKI / "raw" / "corpus_identity_pdf_tier.jsonl"

# Research-wiki modules this package reuses (paper_metadata, audit_corpus_labels).
for _extra in (RESEARCH_WIKI, RESEARCH_WIKI / "scripts", WORKSPACE_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))


def contact_email() -> str:
    """Contact address for Crossref's polite pool.

    Reads ``DEFAULT_EMAIL`` from the workspace ``.env`` (or the process
    environment). Crossref gives polite-pool rate limits to requests whose
    User-Agent carries a real contact address; without one the resolver still
    works but is throttled harder.
    """
    value = (os.environ.get("DEFAULT_EMAIL") or "").strip()
    if value:
        return value
    env_file = WORKSPACE_ROOT / ".env"
    if env_file.exists():
        try:
            for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().startswith("DEFAULT_EMAIL"):
                    _, _, raw = line.partition("=")
                    candidate = raw.strip().strip("\"'")
                    if candidate:
                        return candidate
        except OSError:
            pass
    return ""


def user_agent() -> str:
    """Crossref User-Agent, including mailto when a contact address is known."""
    addr = contact_email()
    base = "AntigravityCorpusIdentity/1.0"
    return f"{base} (mailto:{addr})" if addr else base
