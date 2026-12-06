"""Corpus identity resolution pipeline.

Resolves which work each extracted markdown paper in ``research-wiki/raw/papers``
actually holds, and publishes a fail-closed manifest that retrieval can consult
before serving a document.

Stages
------
0/1  probe      offline - read each file's title page, record its identity claims
2    confirm    offline - confirm DOIs against the local Crossref resolution cache
3    resolve    network - deduplicated Crossref lookups for the residue
4    manifest   offline - group into works, pick canonical copies, quarantine
5    pdf        fallback - PDF text layer / layout / OCR for what stages 0-4
                          could not adjudicate
"""
from __future__ import annotations

__all__ = [
    "paths",
    "probe",
    "resolve",
    "manifest",
    "titles",
    "pdf_tier",
]

# Bumped when a change to extraction or scoring makes older artefacts
# incomparable with newer ones.
PIPELINE_VERSION = "1.0.0"
