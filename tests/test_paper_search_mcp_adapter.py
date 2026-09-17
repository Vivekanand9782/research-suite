"""Offline tests for the paper-search-mcp discovery adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import threading
import time

import paper_search_mcp_adapter as adapter_module
from hybrid_discovery import HybridDiscovery
from paper_search_mcp_adapter import (
    DEFAULT_SOURCES,
    PaperSearchMCPAdapter,
    deduplicate_papers,
    normalize_paper,
    parse_sources,
)


def test_parse_sources_is_curated_validated_and_stable():
    assert parse_sources(None) == list(DEFAULT_SOURCES)
    assert parse_sources("pubmed,invalid,core,pubmed") == ["pubmed", "core"]
    assert "unpaywall" not in parse_sources("all")


def test_normalize_paper_preserves_useful_metadata_and_rejects_unsafe_urls():
    paper = normalize_paper(
        {
            "paper_id": 123,
            "title": "  Example preprint  ",
            "authors": [
                {"name": "Ada Lovelace"},
                {"authorName": "Grace Hopper"},
            ],
            "abstract": "An abstract.",
            "doi": "https://doi.org/10.1000/ABC.1",
            "published_date": datetime(2025, 3, 2, tzinfo=timezone.utc),
            "pdf_url": "file:///tmp/not-a-paper.pdf",
            "url": "https://example.org/record",
            "categories": ["plant biology", "genetics"],
            "citations": "7",
        },
        "biorxiv",
    )

    assert paper is not None
    assert paper["paper_id"] == "123"
    assert paper["title"] == "Example preprint"
    assert paper["authors"] == "Ada Lovelace; Grace Hopper"
    assert paper["doi"] == "10.1000/abc.1"
    assert paper["year"] == "2025"
    assert paper["url"] == "https://example.org/record"
    assert "pdf_url" not in paper
    assert "pdf_link" not in paper
    assert paper["categories"] == "plant biology; genetics"
    assert paper["citations"] == 7
    assert paper["_status"] == "preprint"
    assert paper["source"] == "paper_search_mcp:biorxiv"


def test_deduplicate_does_not_merge_conflicting_valid_dois():
    papers = deduplicate_papers(
        [
            {"title": "Same display title", "doi": "10.1000/one"},
            {"title": "Same display title", "doi": "10.1000/two"},
        ]
    )

    assert [paper["doi"] for paper in papers] == ["10.1000/one", "10.1000/two"]


def test_search_queries_isolates_failures_redacts_secrets_and_merges_metadata():
    calls = []

    class PubMedSearcher:
        def search(self, query, max_results):
            calls.append(("pubmed", query, max_results))
            return [{
                "title": "Shared paper",
                "doi": "10.1000/shared",
                "authors": "Ada Lovelace",
                "abstract": "short",
                "url": "https://pubmed.example/shared",
            }]

    class CoreSearcher:
        def search(self, query, max_results):
            calls.append(("core", query, max_results))
            if query == "second query":
                raise RuntimeError("request failed api_key=super-secret")
            return [{
                "title": "Shared paper",
                "doi": "https://doi.org/10.1000/SHARED",
                "authors": "Ada Lovelace; Grace Hopper",
                "abstract": "a much richer abstract from the repository",
                "pdf_url": "https://core.example/shared.pdf",
            }]

    adapter = PaperSearchMCPAdapter(
        sources="pubmed,core,invalid,pubmed",
        max_results_per_source=3,
        max_workers=4,
        searcher_factories={
            "pubmed": PubMedSearcher,
            "core": CoreSearcher,
        },
    )
    papers = adapter.search_queries(["first query", "second query", "first query"])

    assert adapter.sources == ["pubmed", "core"]
    assert len(calls) == 4
    assert all(max_results == 3 for _, _, max_results in calls)
    assert len(papers) == 1
    assert papers[0]["doi"] == "10.1000/shared"
    assert papers[0]["authors"] == "Ada Lovelace; Grace Hopper"
    assert papers[0]["abstract"] == "a much richer abstract from the repository"
    assert papers[0]["pdf_link"] == "https://core.example/shared.pdf"
    assert set(papers[0]["source"].split("+")) == {
        "paper_search_mcp:core",
        "paper_search_mcp:pubmed",
    }

    report = adapter.last_report
    assert report["available"] is True
    assert report["raw_total"] == 3
    assert report["total"] == 1
    assert report["source_results"] == {"pubmed": 2, "core": 1}
    assert "core" in report["errors"]
    assert "super-secret" not in repr(report["errors"])
    assert "<redacted>" in repr(report["errors"])


def test_subprocess_fallback_when_in_process_import_fails(monkeypatch):
    """Verify that when in-process dynamic import fails, subprocess fallback executes."""
    import json

    def unavailable(_module_name):
        raise ModuleNotFoundError("paper_search_mcp is not in current sys.path")

    monkeypatch.setattr(adapter_module.importlib, "import_module", unavailable)

    class FakeCompletedProcess:
        returncode = 0
        stdout = json.dumps({
            "query": "crop spectroscopy",
            "sources_used": ["pubmed"],
            "source_results": {"pubmed": 1},
            "errors": {},
            "total": 1,
            "papers": [
                {
                    "paper_id": "12345",
                    "title": "Subprocess Discovered Paper",
                    "doi": "10.1000/sub1",
                    "authors": ["Author One"],
                    "abstract": "Subprocess abstract",
                    "source": "pubmed",
                }
            ],
        })
        stderr = ""

    monkeypatch.setattr(adapter_module.subprocess, "run", lambda *args, **kwargs: FakeCompletedProcess())
    monkeypatch.setattr(adapter_module, "_find_subprocess_python", lambda: "/mock/bin/python3")

    adapter = PaperSearchMCPAdapter(sources="pubmed")
    papers = adapter.search_queries(["crop spectroscopy"])

    assert len(papers) == 1
    assert papers[0]["title"] == "Subprocess Discovered Paper"
    assert papers[0]["doi"] == "10.1000/sub1"
    assert adapter.last_report["available"] is True
    assert adapter.last_report["mode"] == "subprocess"
    assert adapter.last_report["source_results"]["pubmed"] == 1


def test_missing_package_or_connectors_degrades_to_empty_results(monkeypatch):
    """Verify that when both in-process import and subprocess fallback fail, adapter safely returns empty results."""
    def unavailable(_module_name):
        raise ModuleNotFoundError("paper_search_mcp is not installed")

    monkeypatch.setattr(adapter_module.importlib, "import_module", unavailable)
    monkeypatch.setattr(adapter_module, "_find_subprocess_python", lambda: None)
    adapter = PaperSearchMCPAdapter(sources="pubmed")

    assert adapter.search_queries(["plant genetics"]) == []
    assert adapter.last_report["available"] is False
    assert adapter.last_report["mode"] == "unavailable"
    assert "pubmed" in adapter.last_report["errors"] or "subprocess" in adapter.last_report["errors"]


def test_lazy_import_resilience():
    """Verify that importing academic platform connectors never raises ModuleNotFoundError for missing pypdf or feedparser."""
    from paper_search_mcp.academic_platforms.pubmed import PubMedSearcher
    from paper_search_mcp.academic_platforms.europepmc import EuropePMCSearcher
    from paper_search_mcp.academic_platforms.pmc import PMCSearcher
    from paper_search_mcp.academic_platforms.arxiv import ArxivSearcher
    from paper_search_mcp.academic_platforms.biorxiv import BioRxivSearcher
    from paper_search_mcp.academic_platforms.core import CORESearcher
    from paper_search_mcp.academic_platforms.iacr import IACRSearcher
    from paper_search_mcp.academic_platforms.medrxiv import MedRxivSearcher
    from paper_search_mcp.academic_platforms.semantic import SemanticSearcher

    assert PubMedSearcher is not None
    assert EuropePMCSearcher is not None
    assert PMCSearcher is not None
    assert ArxivSearcher is not None
    assert BioRxivSearcher is not None
    assert CORESearcher is not None
    assert IACRSearcher is not None
    assert MedRxivSearcher is not None
    assert SemanticSearcher is not None


def test_per_connector_diagnostic_logging_and_source_metrics():
    """Verify isolated connector failures populate source_metrics with error status while healthy connectors succeed."""
    class HealthyPubMedSearcher:
        def search(self, query, max_results):
            return [{
                "title": "Healthy PubMed Paper",
                "doi": "10.1000/healthy",
                "authors": "Jane Doe",
                "abstract": "Healthy abstract",
            }]

    class FailingPMCSearcher:
        def search(self, query, max_results):
            raise ConnectionError("PMC NCBI endpoint timeout 504")

    adapter = PaperSearchMCPAdapter(
        sources="pubmed,pmc",
        max_results_per_source=5,
        searcher_factories={
            "pubmed": HealthyPubMedSearcher,
            "pmc": FailingPMCSearcher,
        },
    )

    result_dict = adapter.search(["spectroscopy crop"])
    assert result_dict["available"] is True
    assert result_dict["mode"] == "in_process"
    assert len(result_dict["papers"]) == 1
    assert result_dict["papers"][0]["title"] == "Healthy PubMed Paper"

    metrics = result_dict["metrics"]
    assert metrics["sources_requested"] == ["pubmed", "pmc"]
    assert metrics["sources_active"] == ["pubmed", "pmc"]
    assert metrics["source_metrics"]["pubmed"]["status"] == "ok"
    assert metrics["source_metrics"]["pubmed"]["normalized"] == 1
    assert metrics["source_metrics"]["pmc"]["status"] == "error"
    assert len(metrics["source_metrics"]["pmc"]["errors"]) > 0
    assert "ConnectionError" in metrics["source_metrics"]["pmc"]["errors"][0]
    assert "pmc" in metrics["errors"]


def test_hybrid_discovery_passes_curated_sources_to_adapter(monkeypatch):
    captured = {}

    class FakeAdapter:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.last_report = {
                "available": True,
                "sources_requested": ["pubmed"],
                "sources_used": ["pubmed"],
                "source_results": {"pubmed": 1},
                "errors": {},
                "raw_total": 1,
                "total": 1,
            }

        def search_queries(self, queries):
            captured["queries"] = list(queries)
            return [{"title": "Found paper", "source": "paper_search_mcp:pubmed"}]

    monkeypatch.setattr(adapter_module, "PaperSearchMCPAdapter", FakeAdapter)
    discovery = HybridDiscovery(max_workers=1, network_workers=4)
    papers = discovery._search_paper_search_mcp(
        ["wheat dormancy"], sources=("pubmed",)
    )

    assert papers[0]["title"] == "Found paper"
    assert captured["sources"] == ("pubmed",)
    assert captured["queries"] == ["wheat dormancy"]
    assert captured["max_workers"] == 4
    assert discovery._paper_search_mcp_report["source_results"] == {"pubmed": 1}


def test_shared_connector_instance_is_serialized_across_source_aliases():
    class SharedSearcher:
        def __init__(self):
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def search(self, query, max_results):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.01)
            with self.lock:
                self.active -= 1
            return [{"title": f"{query} result"}]

    shared = SharedSearcher()
    adapter = PaperSearchMCPAdapter(
        sources="pubmed,core",
        max_workers=4,
        searcher_factories={
            "pubmed": lambda: shared,
            "core": lambda: shared,
        },
    )

    adapter.search_queries(["first query", "second query"])

    assert shared.max_active == 1
