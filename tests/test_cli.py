import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

import hybrid_discovery
import main as paper_main
from hybrid_precision import (
    ResearchScopeContract,
    ScopeFacet,
    apply_final_decisions,
)


def _precision_result(*, pdf_link=None):
    scope = ResearchScopeContract(
        research_question="Which topic paper is relevant?",
        mandatory_facets=(ScopeFacet("topic", ("topic",)),),
        source="test",
    )
    paper = {
        "title": "Topic ranked paper",
        "doi": "10.1000/example",
        "title_relevance_score": 95,
        "ranking_status": "ok",
        "ranking_model_version": paper_main.config.FILTERING_MODEL,
        "matched_query_ids": ["q01"],
        "matched_queries": ["topic"],
        "provider_ranks": [
            {"provider": "fixture", "query_id": "q01", "rank": 1}
        ],
    }
    if pdf_link:
        paper["pdf_link"] = pdf_link
    decided = apply_final_decisions([paper], scope, auto_download_threshold=80)
    return decided, {
        "initial_keywords": "topic",
        "user_answers": "",
        "effective_download_threshold": 80,
        "precision_contract_versions": {"decision": "test"},
        "research_scope": scope.to_dict(),
    }


MAIN_PATH = Path(__file__).resolve().parents[1] / "src" / "main.py"


def test_asta_help_includes_output_option():
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, str(MAIN_PATH), "asta", "--help"],
        text=True,
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout


def test_scrape_hybrid_help_includes_paper_search_controls():
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, str(MAIN_PATH), "scrape-hybrid", "--help"],
        text=True,
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--no-paper-search-mcp" in result.stdout
    assert "--paper-search-sources" in result.stdout


def test_hybrid_rank_only_skips_synthesis_and_direct_pdf_download(
    tmp_path, monkeypatch
):
    calls = {}

    class FakeDiscovery:
        def __init__(self, max_workers):
            calls["workers"] = max_workers

        def run_discovery(self, keywords, **kwargs):
            calls["run_synthesis"] = kwargs["run_synthesis"]
            calls["mcp_enabled"] = kwargs["paper_search_mcp_enabled"]
            return _precision_result(
                pdf_link="https://example.org/paper.pdf"
            )

    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", FakeDiscovery)
    monkeypatch.setattr(
        paper_main.paper_parser,
        "write_papers_to_markdown",
        lambda papers, output: calls.update(
            {"written": list(papers), "output": output}
        ),
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("rank-only attempted bulk download")
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MAIN_PATH),
            "scrape-hybrid",
            "topic",
            "--output-dir",
            str(tmp_path),
            "--rank-only",
            "--yes",
            "--no-paper-search-mcp",
        ],
    )

    paper_main.main()

    assert calls["run_synthesis"] is False
    assert calls["mcp_enabled"] is False
    assert calls["written"][0]["title"] == "Topic ranked paper"
    assert calls["output"].endswith("hybrid_final_to_download.md")


def test_hybrid_synthesize_flag_enables_synthesis(tmp_path, monkeypatch):
    """--synthesize opts back into the ASTA/Feynman agents; without it (see
    test_hybrid_rank_only_skips_synthesis) synthesis stays off by default."""
    calls = {}

    class FakeDiscovery:
        def __init__(self, max_workers):
            calls["workers"] = max_workers

        def run_discovery(self, keywords, **kwargs):
            calls["run_synthesis"] = kwargs["run_synthesis"]
            return _precision_result()

    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", FakeDiscovery)
    monkeypatch.setattr(
        paper_main.paper_parser,
        "write_papers_to_markdown",
        lambda papers, output: None,
    )
    # --rank-only keeps the test off the download path; synthesis is decided
    # by --synthesize independently and captured inside run_discovery.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MAIN_PATH),
            "scrape-hybrid",
            "topic",
            "--output-dir",
            str(tmp_path),
            "--rank-only",
            "--synthesize",
            "--yes",
            "--no-paper-search-mcp",
        ],
    )

    paper_main.main()

    assert calls["run_synthesis"] is True


def test_hybrid_cli_rejects_metadata_less_threshold_only_results(
    tmp_path, monkeypatch
):
    class LegacyDiscovery:
        def __init__(self, max_workers):
            pass

        def run_discovery(self, keywords, **kwargs):
            return ([{
                "title": "Legacy high-score paper",
                "title_relevance_score": 99,
            }], {})

    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", LegacyDiscovery)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MAIN_PATH),
            "scrape-hybrid",
            "topic",
            "--output-dir",
            str(tmp_path),
            "--rank-only",
            "--yes",
            "--no-paper-search-mcp",
        ],
    )

    with pytest.raises(RuntimeError, match="no precision contract metadata"):
        paper_main.main()


def test_manual_hybrid_download_requires_query_and_threshold_context(
    tmp_path, monkeypatch
):
    hybrid_list = tmp_path / "hybrid_final_to_download.md"
    hybrid_list.write_text("## Forged\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [str(MAIN_PATH), "download", str(hybrid_list)],
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unbound hybrid list reached downloader")
        ),
    )

    with pytest.raises(RuntimeError, match="--hybrid-keywords"):
        paper_main.main()


def test_scrape_hybrid_rejects_stale_ranking_model_at_cli_boundary(
    tmp_path, monkeypatch
):
    class FakeDiscovery:
        def __init__(self, *args, **kwargs):
            pass

        def run_discovery(self, *args, **kwargs):
            papers, metadata = _precision_result()
            papers[0]["ranking_model_version"] = "stale-model"
            return papers, metadata

    monkeypatch.setattr(hybrid_discovery, "HybridDiscovery", FakeDiscovery)
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("stale-model ranking reached downloader")
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MAIN_PATH), "scrape-hybrid", "topic", "--output-dir",
            str(tmp_path), "--yes", "--no-paper-search-mcp",
        ],
    )

    with pytest.raises(RuntimeError, match="ranking model"):
        paper_main.main()


def test_scrape_inciteful_is_review_only_even_with_forged_auto_label(
    tmp_path, monkeypatch
):
    import inciteful_discovery

    seed_file = tmp_path / "seeds.bib"
    seed_file.write_text("@article{x, title={Seed}}\n", encoding="utf-8")
    writes = {}

    class FakeDiscovery:
        def __init__(self, *args, **kwargs):
            pass

        def run_discovery(self, *args, **kwargs):
            return ([{
                "title": "Forged Inciteful result",
                "doi": "10.1000/forged",
                "precision_decision": "auto-download",
                "title_relevance_score": 99,
            }], {})

    fake_bib = types.SimpleNamespace(entries=[{
        "doi": "10.1000/seed", "title": "Seed"
    }])
    monkeypatch.setattr(
        sys.modules["inciteful_discovery"], "IncitefulDiscovery", FakeDiscovery
    )
    monkeypatch.setitem(
        sys.modules, "bibtexparser", types.SimpleNamespace(load=lambda handle: fake_bib)
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "write_papers_to_markdown",
        lambda papers, path: writes.__setitem__(Path(path).name, list(papers)),
    )
    monkeypatch.setattr(
        paper_main.paper_parser,
        "run_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("standalone Inciteful reached downloader")
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MAIN_PATH), "scrape-inciteful", str(seed_file),
            "--output-dir", str(tmp_path),
        ],
    )

    paper_main.main()

    assert [p["title"] for p in writes["inciteful_review.md"]] == [
        "Forged Inciteful result"
    ]
    assert writes["inciteful_final_to_download.md"] == []


@pytest.mark.parametrize(
    "subcmd",
    ["scrape", "pipeline", "filter", "compare", "review", "apply-feedback", "recommend"],
)
def test_purged_subcommands_are_rejected(subcmd, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), subcmd])
    with pytest.raises(SystemExit) as exc_info:
        paper_main.main()
    assert exc_info.value.code == 2

