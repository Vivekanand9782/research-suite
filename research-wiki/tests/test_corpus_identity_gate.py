"""Tests for the retrieval-side identity gate.

    cd /Users/vivekanandsirohi/Desktop/antigravity
    .venv/bin/python -m pytest research-wiki/tests/test_corpus_identity_gate.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

WIKI_ROOT = Path(__file__).resolve().parents[1]
if str(WIKI_ROOT) not in sys.path:
    sys.path.insert(0, str(WIKI_ROOT))

from corpus_identity_gate import CorpusIdentityGate  # noqa: E402


def _manifest(tmp_path: Path) -> Path:
    payload = {
        "files": {
            "good.md": {"identity": "verified", "servable": True, "verified_via": "cache"},
            "conflict.md": {
                "identity": "conflict",
                "servable": False,
                "conflict_kind": "doi_mismatch",
                "detail": "DOI belongs to another paper",
            },
            "unverified.md": {"identity": "unverified", "servable": False, "detail": "no DOI"},
            "ambiguous.md": {"identity": "ambiguous", "servable": False, "detail": "partial match"},
        }
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _reset():
    CorpusIdentityGate.reset()
    yield
    CorpusIdentityGate.reset()


def test_strict_serves_only_verified(tmp_path):
    gate = CorpusIdentityGate(manifest_path=_manifest(tmp_path), policy="strict")
    assert gate.is_servable("raw/papers/good.md") is True
    assert gate.is_servable("raw/papers/conflict.md") is False
    assert gate.is_servable("raw/papers/unverified.md") is False
    assert gate.is_servable("raw/papers/ambiguous.md") is False


def test_strict_refuses_documents_absent_from_the_manifest(tmp_path):
    gate = CorpusIdentityGate(manifest_path=_manifest(tmp_path), policy="strict")
    assert gate.is_servable("brand_new_paper.md") is False


def test_citation_safe_allows_unverified_but_marks_it(tmp_path):
    gate = CorpusIdentityGate(manifest_path=_manifest(tmp_path), policy="citation_safe")
    hits = [{"path": "unverified.md"}, {"path": "conflict.md"}, {"path": "good.md"}]
    kept = gate.filter_hits(hits)
    paths = [h["path"] for h in kept]
    assert paths == ["unverified.md", "good.md"]
    assert kept[0]["identity_unverified"] is True
    assert "identity_unverified" not in kept[1]


def test_annotate_policy_keeps_everything_with_verdicts(tmp_path):
    gate = CorpusIdentityGate(manifest_path=_manifest(tmp_path), policy="annotate")
    hits = [{"path": "conflict.md"}, {"path": "good.md"}]
    kept = gate.filter_hits(hits)
    assert len(kept) == 2
    assert kept[0]["identity"] == "conflict"
    assert "DOI belongs to another paper" in kept[0]["identity_blocked_because"]


def test_off_policy_does_no_work(tmp_path):
    gate = CorpusIdentityGate(manifest_path=tmp_path / "missing.json", policy="off")
    hits = [{"path": "whatever.md"}]
    assert gate.filter_hits(hits) == hits


def test_missing_manifest_degrades_visibly_not_silently(tmp_path):
    gate = CorpusIdentityGate(manifest_path=tmp_path / "missing.json", policy="strict")
    hits = [{"path": "a.md"}]
    kept = gate.filter_hits(hits)
    assert kept == hits
    assert kept[0]["identity_policy"] == "manifest_missing"


def test_basename_resolution_handles_absolute_paths(tmp_path):
    gate = CorpusIdentityGate(manifest_path=_manifest(tmp_path), policy="strict")
    absolute = str(WIKI_ROOT / "raw" / "papers" / "conflict.md")
    assert gate.is_servable(absolute) is False
    assert "identity manifest" not in gate.reason(absolute)


def test_gate_is_memoised_per_process(tmp_path):
    path = _manifest(tmp_path)
    first = CorpusIdentityGate.get(manifest_path=path)
    second = CorpusIdentityGate.get()
    assert first is second
    CorpusIdentityGate.reset()
    assert CorpusIdentityGate.get() is not first


def test_scoped_same_basename_uses_exact_relative_membership(tmp_path):
    corpus = tmp_path / "papers"
    (corpus / "alpha").mkdir(parents=True)
    (corpus / "beta").mkdir()
    (corpus / "alpha" / "same.md").write_text("alpha", encoding="utf-8")
    (corpus / "beta" / "same.md").write_text("beta", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "corpus_root": str(corpus.resolve()),
        "files": {
            "alpha/same.md": {"identity": "verified", "servable": True, "verified_via": "fixture"},
            "beta/same.md": {"identity": "conflict", "servable": False, "detail": "fixture conflict"},
        },
    }), encoding="utf-8")
    gate = CorpusIdentityGate(manifest_path=manifest, policy="strict")

    hits = gate.filter_hits(
        [{"path": "alpha/same.md"}, {"path": "beta/same.md"}],
        root=corpus,
    )
    assert [hit["path"] for hit in hits] == ["alpha/same.md"]
    assert gate.is_servable("beta/same.md", root=corpus) is False


def test_scoped_collision_does_not_inherit_unique_basename_across_directories(tmp_path):
    corpus = tmp_path / "papers"
    (corpus / "alpha").mkdir(parents=True)
    (corpus / "beta").mkdir()
    (corpus / "alpha" / "same.md").write_text("alpha", encoding="utf-8")
    (corpus / "beta" / "same.md").write_text("beta", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "corpus_root": str(corpus.resolve()),
        "files": {
            "alpha/same.md": {"identity": "verified", "servable": True, "verified_via": "fixture"},
        },
    }), encoding="utf-8")
    gate = CorpusIdentityGate(manifest_path=manifest, policy="strict")

    assert gate.entry("beta/same.md", root=corpus) is None
    assert gate.is_servable("beta/same.md", root=corpus) is False
    assert gate.is_servable("alpha/same.md", root=corpus) is True
