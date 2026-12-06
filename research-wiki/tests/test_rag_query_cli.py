"""Unit and integration tests for RAG Query CLI arguments and formatters (Milestone 5 / R5)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from query import main


class TestRAGQueryCLI:
    """Milestone 5 CLI Integration Tests."""

    @pytest.mark.usefixtures("requires_passage_sqlite")
    def test_cli_verify_human_readable(self, capsys):
        """Verify --verify outputs formatted publication-grade audit report."""
        exit_code = main(["--verify", "codA negative selection enables transgene-free editing"])
        assert exit_code == 0
        captured = capsys.readouterr().out

        assert "ANTIGRAVITY CLAIM VERIFICATION AUDIT" in captured
        assert "CLAIM:" in captured
        assert "VERDICT:" in captured
        assert "PERFORMANCE:" in captured

    @pytest.mark.usefixtures("requires_passage_sqlite")
    def test_cli_verify_json(self, capsys):
        """Verify --verify --json outputs valid JSON dictionary."""
        exit_code = main(["--verify", "codA negative selection enables transgene-free editing", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr().out.strip()

        data = json.loads(captured)
        assert "claim" in data
        assert "verdict" in data
        assert "confidence" in data
        assert "primary_source" in data
        assert "total_ms" in data

    @pytest.mark.usefixtures("requires_passage_sqlite")
    def test_cli_backfill_human_readable(self, capsys, monkeypatch):
        """Verify --backfill outputs structured citation backfill report."""
        from rag_engine import CitationBackfillResult, RAGEngine
        mock_res = CitationBackfillResult(
            statement="heat treatment enhances Cas9 RNP editing",
            markdown_citation="[LeBlanc et al. (2018)](doi:10.1016/j.plantsci.2017.11.004)",
            slug="leblanc_2018_heat_treatment",
            doi="10.1016/j.plantsci.2017.11.004",
            title="Heat treatment enhances Cas9 RNP editing efficiency in plants",
            authors="LeBlanc et al.",
            year=2018,
            path="raw/papers/leblanc_2018.md",
            lines="45-52",
            section="Results",
            excerpt="Heat stress at 37C significantly elevated targeted mutation rates.",
            total_ms=1.5,
        )
        monkeypatch.setattr(RAGEngine, "backfill_citation", lambda self, *args, **kwargs: mock_res)
        with patch("socket.socket.connect") as connect:
            exit_code = main(["--backfill", "heat treatment enhances Cas9 RNP editing"])
        connect.assert_not_called()
        assert exit_code == 0
        captured = capsys.readouterr().out

        assert "ANTIGRAVITY CITATION BACKFILL" in captured
        assert "STATEMENT:" in captured
        assert "MARKDOWN CITATION:" in captured
        assert "DOI:" in captured
        assert "PERFORMANCE:" in captured

    @pytest.mark.usefixtures("requires_passage_sqlite")
    def test_cli_backfill_json(self, capsys, monkeypatch):
        """Verify --backfill --json outputs valid JSON dictionary."""
        from rag_engine import CitationBackfillResult, RAGEngine
        mock_res = CitationBackfillResult(
            statement="heat treatment enhances Cas9 RNP editing",
            markdown_citation="[LeBlanc et al. (2018)](doi:10.1016/j.plantsci.2017.11.004)",
            slug="leblanc_2018_heat_treatment",
            doi="10.1016/j.plantsci.2017.11.004",
            title="Heat treatment enhances Cas9 RNP editing efficiency in plants",
            authors="LeBlanc et al.",
            year=2018,
            path="raw/papers/leblanc_2018.md",
            lines="45-52",
            section="Results",
            excerpt="Heat stress at 37C significantly elevated targeted mutation rates.",
            total_ms=1.5,
        )
        monkeypatch.setattr(RAGEngine, "backfill_citation", lambda self, *args, **kwargs: mock_res)
        exit_code = main(["--backfill", "heat treatment enhances Cas9 RNP editing", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr().out.strip()

        data = json.loads(captured)
        assert "statement" in data
        assert "markdown_citation" in data
        assert "slug" in data
        assert "doi" in data
        assert "title" in data
        assert "total_ms" in data

    @pytest.mark.usefixtures("requires_passage_sqlite")
    def test_cli_save_flag(self, tmp_path, capsys):
        """Verify --save writes response output to specified markdown path."""
        out_file = tmp_path / "test_rag_output.md"
        exit_code = main(["TaMFT seed dormancy", "--mode", "evidence", "--save", str(out_file)])
        assert exit_code == 0

        assert out_file.exists()
        content = out_file.read_text(encoding="utf-8")
        assert len(content) > 0

    @pytest.mark.usefixtures("requires_passage_sqlite")
    def test_cli_default_mode_is_evidence(self, capsys):
        """Verify running without --mode or --llm defaults to evidence retrieval with evidence drawer."""
        exit_code = main(["maize ethanol", "--top-k", "2"])
        assert exit_code == 0
        captured = capsys.readouterr().out
        assert "Mode: Local SQLite FTS5/BM25 (Direct Cognitive Execution)" in captured
        assert "RETRIEVAL: evidence" in captured
        assert "RETRIEVED EVIDENCE SOURCES" in captured

    @pytest.mark.parametrize("args", [
        ["query", "--llm"], ["query", "--mode", "hybrid"],
        ["query", "--model", "example"], ["query", "--no-stream"],
    ])
    def test_cli_rejects_removed_generation_options(self, args):
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 2

    def test_cli_save_writes_evidence_only(self, tmp_path, capsys):
        with patch("query.RAGEngine") as mock_engine_cls:
            mock_res = type("DummyRes", (), {
                "hits": [{"rank": 1, "path": "raw/papers/a.md", "lines": "3-6",
                          "title": "Study", "section": "Results", "score": 1.0,
                          "snippet": "Observed evidence.", "doi": ""}],
                "retrieval_ms": 1.0, "intent": "general",
            })()
            mock_engine_cls.return_value.query.return_value = mock_res
            out_file = tmp_path / "test_doc.md"
            assert main(["TaMFT", "--save", str(out_file), "--json"]) == 0
            assert json.loads(capsys.readouterr().out)["hits"] == mock_res.hits
            content = out_file.read_text(encoding="utf-8")
            assert "# Evidence Retrieval: TaMFT" in content
            assert "raw/papers/a.md" in content and "Observed evidence." in content
            assert list(tmp_path.iterdir()) == [out_file]

    def test_interactive_is_evidence_only(self, monkeypatch, capsys):
        from query import interactive_loop

        inputs = iter(["/topk 3", "/evidence", "seed dormancy", "exit"])
        monkeypatch.setattr("builtins.input", lambda _: next(inputs))
        with patch("query.RAGEngine") as engine_cls:
            engine = engine_cls.return_value
            engine.query.return_value = type("DummyRes", (), {"hits": [], "retrieval_ms": 1.0})()
            interactive_loop(engine)
            engine.query.assert_called_once_with("seed dormancy", top_k=3, mode="evidence")
        output = capsys.readouterr().out
        assert "Evidence view: DISABLED" in output
        assert "RETRIEVAL: evidence" in output
        assert "MODEL:" not in output
