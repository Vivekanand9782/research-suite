"""Regression tests for the PDF-extractor seed-page generator and its
safety helpers.

These tests document and lock down the invariants we discovered during the
May 2026 cleanup session:

  1. Schema-clean seed pages are produced for both fresh creation and
     subsequent merges.
  2. Generator output is byte-identical to ``cleanup_page`` output for
     equivalent inputs (so historical pages and new pages stay in sync).
  3. LLM responses that look like failure text ("AI Error: ...", refusal
     patterns, empty body) are treated as failures even when no exception
     was raised.
  4. ``validate_seed_page_content`` accepts schema-clean pages and rejects
     missing-section / wrong-heading drift.
  5. ``validate_ai_model_name`` flags typos in ``config.AI_MODEL`` so a
     silent fallback to a different backend is loud.

Run with::

    python3 -m pytest tests/test_pdf_extractor.py -v

or directly::

    python3 tests/test_pdf_extractor.py
"""
from __future__ import annotations

import importlib.util
import re
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import get_type_hints

from sentence_verifier import SentencesResult


# ─────────────────────────────────────────────────────────────────────────────
# Minimal-stub import of pdf_extractor — the real module pulls in
# ``google.genai`` and ``opendataloader_pdf`` which aren't useful for unit
# tests. We stub them and reload so the test suite is hermetic.
# ─────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent


def _import_pdf_extractor():
    fake_config = types.ModuleType("config")
    fake_config.FILTER_MODEL = "gpt-oss-120b"
    fake_config.AI_MODEL = "gpt-oss-120b"
    sys.modules["config"] = fake_config

    fake_genai = types.ModuleType("genai_client")
    fake_genai.genai_client = None
    fake_genai.get_ai_response = lambda *a, **kw: "stub"
    fake_genai.get_embeddings = lambda *a, **kw: []
    fake_genai.generate_content_with_retry = (
        lambda **kw: types.SimpleNamespace(text="{}")
    )
    sys.modules["genai_client"] = fake_genai

    spec = importlib.util.spec_from_file_location(
        "pdf_extractor", ROOT / "pdf_extractor.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PDF = _import_pdf_extractor()
E = PDF.ResearchPaperExtractor


def test_hallucination_result_annotation_resolves():
    assert get_type_hints(E._verify_hallucinations)["return"] is SentencesResult


# Real paper stems so the cleanup_page comparison test passes its
# SOURCE_STEMS check.
SEED_PAPER = "Vu_2023_Prime_Editing_Mechanism_Applications_Plant"
NEW_PAPER = "Molla_2021_Base_Prime_Editing_Plants"


class FreshSeedPageTests(unittest.TestCase):
    """`_render_seed_page` produces a schema-clean page."""

    def test_schema_clean(self):
        page = E._render_seed_page(
            name="ZmTCP7", category="Entity",
            summary_text="ZmTCP7 is a transcription factor.",
            sources=[SEED_PAPER], today_iso="2026-05-25",
        )
        # Every required schema element present.
        self.assertIn("**Summary**:", page)
        self.assertIn("**Sources**:", page)
        self.assertIn("**Last updated**:", page)
        self.assertIn("## Related pages", page)
        # And no forbidden duplicates.
        self.assertNotRegex(page, r"^##\s+Sources\s*$")
        # Frontmatter is well-formed.
        self.assertTrue(page.startswith("---\n"))
        self.assertGreater(page.find("\n---\n"), 0)


class MergeFindingTests(unittest.TestCase):
    """`_merge_finding_into_page` updates frontmatter, **Sources**, **Last
    updated**, and inserts the finding before ## Related pages."""

    EXISTING = (
        "---\n"
        "tags: [entity]\n"
        "type: entity\n"
        "date_created: 2024-01-01\n"
        "date_updated: 2024-01-01\n"
        "source_count: 1\n"
        "---\n"
        "\n"
        "# ZmTCP7\n"
        "\n"
        "**Summary**:\n"
        "ZmTCP7 is a transcription factor.\n"
        "\n"
        "**Sources**:\n"
        f"- [[{SEED_PAPER}]]\n"
        "\n"
        "**Last updated**: 2024-01-01\n"
        "\n"
        "---\n"
        "## Related pages\n"
        "- [[zma-mirna319]]\n"
    )

    def test_full_merge(self):
        merged = E._merge_finding_into_page(
            self.EXISTING,
            pdf_name=NEW_PAPER,
            finding_text="Activates AGPase via direct binding.",
            today_iso="2026-05-25",
        )
        # Sources extended (old + new), no duplicate ## Sources heading.
        self.assertIn(f"- [[{SEED_PAPER}]]", merged)
        self.assertIn(f"- [[{NEW_PAPER}]]", merged)
        self.assertNotRegex(merged, r"(?m)^##\s+Sources\s*$")
        # Frontmatter source_count bumped, dates updated.
        self.assertIn("source_count: 2", merged)
        self.assertIn("date_updated: 2026-05-25", merged)
        # Body **Last updated** also bumped.
        self.assertIn("**Last updated**: 2026-05-25", merged)
        # Findings section present.
        self.assertIn(f"### Findings from [[{NEW_PAPER}]]", merged)
        # No triple newlines.
        self.assertNotRegex(merged, r"\n\n\n")

    def test_safety_helper_validates_merged_output(self):
        merged = E._merge_finding_into_page(
            self.EXISTING,
            pdf_name=NEW_PAPER,
            finding_text="Activates AGPase via direct binding.",
            today_iso="2026-05-25",
        )
        self.assertEqual(PDF.validate_seed_page_content(merged), [])

    def test_empty_finding_records_source_without_block(self):
        # Thin/stub snippet → finding_text=None: source recorded, no noise block.
        merged = E._merge_finding_into_page(
            self.EXISTING,
            pdf_name=NEW_PAPER,
            finding_text=None,
            today_iso="2026-05-25",
        )
        self.assertIn(f"- [[{NEW_PAPER}]]", merged)
        self.assertIn("source_count: 2", merged)
        self.assertNotIn(f"### Findings from [[{NEW_PAPER}]]", merged)


class NodeContextTests(unittest.TestCase):
    """`_node_context` keeps entities discussed in prose, drops list-only ones."""

    SUMMARY = (
        "## Key Results & Data\n"
        "[[ZmMYB31]] directly represses maize lignin biosynthesis genes.\n"
        "\n"
        "## Important Entities\n"
        "[[ZmMYB31]], [[ZmMYB42]], [[PAL]], [[C4H]]\n"
    )

    def test_discussed_entity_kept_with_context(self):
        ctx = E._node_context("ZmMYB31", self.SUMMARY)
        self.assertTrue(ctx)
        self.assertIn("represses", ctx)

    def test_list_only_entity_skipped(self):
        # PAL appears only in the bare entity list → no substantive context.
        self.assertEqual(E._node_context("PAL", self.SUMMARY), "")


class GeneratorEquivalenceTest(unittest.TestCase):
    """Generator output for a fresh page + first finding must be byte-equal
    to ``cleanup_page`` output for the equivalent buggy input. Locks in the
    invariant we established when re-anchoring the regex in
    ``_merge_finding_into_page``."""

    def test_byte_equal_to_cleanup(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from cleanup_wrong_sources import cleanup_page  # noqa: E402

        seed = E._render_seed_page(
            name="Foo", category="Concept",
            summary_text="Foo is a thing.",
            sources=[SEED_PAPER], today_iso="2026-05-25",
        )
        gen = E._merge_finding_into_page(
            seed,
            pdf_name=NEW_PAPER,
            finding_text="According to the paper, Foo behaves differently.",
            today_iso="2026-05-25",
        )
        buggy = (
            "---\n"
            "tags: [concept]\n"
            "type: concept\n"
            "date_created: 2026-05-25\n"
            "date_updated: 2026-05-25\n"
            "source_count: 1\n"
            "---\n"
            "\n"
            "# Foo\n"
            "\n"
            "**Summary**:\n"
            "Foo is a thing.\n"
            "\n"
            "**Sources**:\n"
            f"- [[{SEED_PAPER}]]\n"
            "\n"
            "**Last updated**: 2026-05-25\n"
            "\n"
            "---\n"
            "## Related pages\n"
            "\n"
            f"### Findings from [[{NEW_PAPER}]]\n"
            "According to the paper, Foo behaves differently.\n"
            "\n"
            "## Sources\n"
            f"- [[{NEW_PAPER}]]\n"
        )
        cleaned, _ = cleanup_page(buggy, today_iso="2026-05-25")
        self.assertEqual(gen, cleaned)


class LLMFailureTextTests(unittest.TestCase):
    """`is_llm_failure_text` catches LLM responses that no exception
    flagged but are still bad. This is what made `t-zeatin.md` get
    persisted as ``AI Error: ...`` — we never want to write that again."""

    def test_known_failure_strings(self):
        for s in [
            "AI Error: [Errno 8] nodename nor servname provided",
            "[Errno 8] something",
            "Error: too many requests",
            "I cannot help with that.",
            "I'm sorry, I cannot do that.",
            "Sorry, I do not have access to that.",
            "As an AI language model, I cannot",
            "",
            "   ",
            None,
        ]:
            with self.subTest(s=s):
                self.assertTrue(
                    PDF.is_llm_failure_text(s),
                    f"should flag {s!r} as failure text",
                )

    def test_legitimate_responses(self):
        for s in [
            "ZmTCP7 is a maize transcription factor that regulates AGPase.",
            "The compound is found in many plants and modulates growth.",
            "Foo and bar interact under drought stress conditions.",
        ]:
            with self.subTest(s=s):
                self.assertFalse(
                    PDF.is_llm_failure_text(s),
                    f"should NOT flag {s!r}",
                )


class SeedContentValidationTests(unittest.TestCase):
    GOOD = (
        "---\n"
        "tags: [concept]\n"
        "type: concept\n"
        "date_created: 2026-05-25\n"
        "date_updated: 2026-05-25\n"
        "source_count: 1\n"
        "---\n"
        "\n"
        "# Foo\n"
        "\n"
        "**Summary**:\n"
        "Foo is a thing.\n"
        "\n"
        "**Sources**:\n"
        "- [[paper]]\n"
        "\n"
        "**Last updated**: 2026-05-25\n"
        "\n"
        "---\n"
        "## Related pages\n"
    )

    def test_accepts_clean_page(self):
        self.assertEqual(PDF.validate_seed_page_content(self.GOOD), [])

    def test_rejects_missing_frontmatter(self):
        no_fm = self.GOOD[self.GOOD.find("# Foo"):]
        errs = PDF.validate_seed_page_content(no_fm)
        self.assertTrue(any("frontmatter" in e for e in errs))

    def test_rejects_each_missing_section(self):
        for section in ("**Summary**:", "**Sources**:", "**Last updated**:",
                        "## Related pages"):
            with self.subTest(section=section):
                broken = self.GOOD.replace(section, "_REMOVED_")
                errs = PDF.validate_seed_page_content(broken)
                self.assertTrue(
                    any(section in e for e in errs),
                    f"should flag missing {section}: got {errs}",
                )

    def test_rejects_h2_sources_heading(self):
        bad = self.GOOD + "\n## Sources\n- [[paper2]]\n"
        errs = PDF.validate_seed_page_content(bad)
        self.assertTrue(any("## Sources" in e for e in errs))


class ConfigValidationTests(unittest.TestCase):
    def test_recognised_models(self):
        for m in ("gpt-oss-120b", "minimax-m2.7"):
            with self.subTest(m=m):
                ok, _ = PDF.validate_ai_model_name(m)
                self.assertTrue(ok)

    def test_rejects_typos_and_empty(self):
        for m in ("gemini-2.5-flash", "gptoss-120b", "GPT-4", "", None):
            with self.subTest(m=m):
                ok, _ = PDF.validate_ai_model_name(m)
                self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()


class RuntimeOptimizationTests(unittest.TestCase):
    def test_node_lock_is_shared_across_extractor_instances(self):
        first = E.__new__(E)
        second = E.__new__(E)
        path = ROOT / "wiki" / "concepts" / "shared-lock-test.md"
        self.assertIs(first._get_node_lock(path), second._get_node_lock(path))

    def test_process_single_pdf_does_not_load_unused_pdf_bytes(self):
        class Logger:
            def __init__(self):
                self.current_paper = {}

            def start_paper(self, _path):
                self.current_paper = {}

            def finish_paper(self):
                return None

            def log_error(self, _message):
                return None

        with TemporaryDirectory() as directory:
            root = Path(directory)
            pdf_path = root / "paper.pdf"
            pdf_path.write_bytes(b"%PDF placeholder")

            extractor = E.__new__(E)
            extractor.base_dir = root
            extractor.pdf_folder = root
            extractor.output_folder = root / "wiki" / "sources"
            extractor.text_folder = root / "raw" / "papers"
            extractor.logger = Logger()
            extractor.output_folder.mkdir(parents=True)
            extractor.text_folder.mkdir(parents=True)

            def forbidden_load(_path):
                raise AssertionError("full PDF bytes should not be loaded")

            seen = {}

            def fake_extract(self, source, pdf_part, text_path):
                seen["pdf_part"] = pdf_part
                seen["text_path"] = text_path
                return "Extracted source text without a DOI. " * 10

            def fake_summary(self, full_text, pdf_name, extracted_doi=None,
                             api_metadata=None):
                seen["summary_called"] = True
                return (
                    "---\ntags: [test]\ntype: source\n"
                    "date_created: 2026-07-29\ndate_updated: 2026-07-29\n"
                    "source_count: 1\n---\n\n"
                    "## Title & Metadata\nSource-grounded title.\n\n"
                    "## Abstract Summary\nSource-grounded summary.\n"
                )

            extractor._load_pdf_part = forbidden_load
            extractor._extract_raw_text = types.MethodType(fake_extract, extractor)
            extractor._generate_and_validate_summary = types.MethodType(
                fake_summary, extractor
            )
            extractor.populate_wiki_nodes = lambda *_args, **_kwargs: None

            result = extractor.process_single_pdf(
                pdf_path, "uncategorized", skip_summary=False
            )
            expected_text = (
                extractor.text_folder / "paper.md"
            )
            self.assertEqual(result["extraction_method"], "datalab_general_compute")
            self.assertIsNone(seen["pdf_part"])
            self.assertEqual(seen["text_path"], expected_text)
            self.assertTrue(seen["summary_called"])
            # The `<paper>_data_objects.json` sidecar was removed; nothing in
            # the pipeline should recreate it.
            self.assertEqual(
                sorted(p.name for p in
                       extractor.text_folder.glob("*_data_objects.json")),
                [],
            )


class LiteParseExtractorTests(unittest.TestCase):
    """LiteParse/OCRia-nano extraction path in `ResearchPaperExtractor._extract_raw_text`."""

    def test_liteparse_extraction_success(self):
        with TemporaryDirectory() as tmpdir:
            extractor = E(
                pdf_folder=tmpdir,
                output_folder=Path(tmpdir) / "wiki",
                text_folder=Path(tmpdir) / "raw",
            )
            pdf_path = Path(tmpdir) / "sample.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 stub")
            text_path = Path(tmpdir) / "raw" / "sample.md"

            fake_result = types.SimpleNamespace(
                text=(
                    "## Introduction\n\n"
                    "This is text from LiteParse OCRia test with more than one hundred characters "
                    "so that it reliably passes the length check in ResearchPaperExtractor."
                ),
                total_pages=1,
            )

            class FakeParser:
                def parse(self, path):
                    return fake_result

            orig_helper = PDF.get_shared_liteparse_parser
            PDF.get_shared_liteparse_parser = lambda: FakeParser()
            try:
                res = extractor._extract_raw_text(pdf_path, text_path=text_path)
                self.assertIn("This is text from LiteParse OCRia test", res)
                self.assertTrue(text_path.exists())
                self.assertEqual(text_path.read_text(encoding="utf-8"), res)
            finally:
                PDF.get_shared_liteparse_parser = orig_helper

    def test_liteparse_blocks_resort_column_order(self):
        """Two-column pages: left column text must emit before right column."""
        with TemporaryDirectory() as tmpdir:
            extractor = E(
                pdf_folder=tmpdir,
                output_folder=Path(tmpdir) / "wiki",
                text_folder=Path(tmpdir) / "raw",
            )
            pdf_path = Path(tmpdir) / "sample.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 stub")
            text_path = Path(tmpdir) / "raw" / "sample.md"

            def blk(kind, x, y, w, text):
                return types.SimpleNamespace(
                    kind=kind, text=text, level=2, marker=None,
                    ordered=False, lines=None, lang=None,
                    header=None, rows=None,
                    bbox=types.SimpleNamespace(x=x, y=y, width=w, height=12),
                )

            left_para = ("## Left Column\n\n" +
                         "This is the left column paragraph that must come first "
                         "in reading order for the resorted renderer to be correct.")
            right_para = ("## Right Column\n\n" +
                          "This is the right column paragraph that must come second "
                          "in reading order for the resorted renderer to be correct.")
            fake_page = types.SimpleNamespace(
                blocks=[
                    blk("paragraph", 320.0, 100.0, 240.0, right_para),
                    blk("paragraph", 62.0, 100.0, 240.0, left_para),
                ],
                width=612.0, markdown="",
            )
            fake_result = types.SimpleNamespace(
                pages=[fake_page], total_pages=1, text="",
            )

            class FakeParser:
                def parse(self, path):
                    return fake_result

            orig_helper = PDF.get_shared_liteparse_parser
            PDF.get_shared_liteparse_parser = lambda: FakeParser()
            try:
                res = extractor._extract_raw_text(pdf_path, text_path=text_path)
                self.assertIn("Left Column", res)
                self.assertIn("Right Column", res)
                self.assertLess(res.index("Left Column"), res.index("Right Column"))
            finally:
                PDF.get_shared_liteparse_parser = orig_helper

    def test_liteparse_fallback_to_datalab_api(self):
        with TemporaryDirectory() as tmpdir:
            extractor = E(
                pdf_folder=tmpdir,
                output_folder=Path(tmpdir) / "wiki",
                text_folder=Path(tmpdir) / "raw",
            )
            pdf_path = Path(tmpdir) / "sample.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 stub")
            text_path = Path(tmpdir) / "raw" / "sample.md"

            fake_cfg = sys.modules["config"]
            orig_lp = getattr(fake_cfg, "LITEPARSE_EXTRACT", True)
            fake_cfg.LITEPARSE_EXTRACT = False

            fake_datalab = types.ModuleType("datalab_extractor")
            fake_datalab.convert_one = lambda p, t, mode="fast": (
                "## Section Title\n\nContent returned from Datalab API cloud fallback that exceeds "
                "one hundred characters comfortably to satisfy length requirements."
            )
            sys.modules["datalab_extractor"] = fake_datalab
            try:
                res = extractor._extract_raw_text(pdf_path, text_path=text_path)
                self.assertIn("Content returned from Datalab API", res)
                self.assertTrue(text_path.exists())
            finally:
                fake_cfg.LITEPARSE_EXTRACT = orig_lp

    def test_liteparse_and_datalab_fallback_to_pymupdf4llm(self):
        with TemporaryDirectory() as tmpdir:
            extractor = E(
                pdf_folder=tmpdir,
                output_folder=Path(tmpdir) / "wiki",
                text_folder=Path(tmpdir) / "raw",
            )
            pdf_path = Path(tmpdir) / "sample.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 stub")
            text_path = Path(tmpdir) / "raw" / "sample.md"

            fake_cfg = sys.modules["config"]
            orig_lp = getattr(fake_cfg, "LITEPARSE_EXTRACT", True)
            fake_cfg.LITEPARSE_EXTRACT = False

            fake_datalab = types.ModuleType("datalab_extractor")
            fake_datalab.convert_one = lambda p, t, mode="fast": ""
            sys.modules["datalab_extractor"] = fake_datalab

            fake_4llm = types.ModuleType("pymupdf4llm")
            fake_4llm.to_markdown = lambda p, use_ocr=False: (
                "## Fallback Section\n\nContent returned from pymupdf4llm fallback tier that exceeds "
                "one hundred characters comfortably to satisfy length requirements."
            )
            sys.modules["pymupdf4llm"] = fake_4llm
            try:
                res = extractor._extract_raw_text(pdf_path, text_path=text_path)
                self.assertIn("Content returned from pymupdf4llm fallback", res)
                self.assertTrue(text_path.exists())
            finally:
                fake_cfg.LITEPARSE_EXTRACT = orig_lp

    def test_sanitize_ocr_math_latin_and_journals(self):
        sanitize = PDF.sanitize_ocr_math
        self.assertEqual(sanitize("$i n \\, v i t r o$"), "*in vitro*")
        self.assertEqual(sanitize("$\\textit { i n } v i v o$"), "*in vivo*")
        self.assertEqual(sanitize("$e t \\ a l . ,$"), "*et al.*")
        self.assertEqual(sanitize("$C e l l$"), "Cell")
        self.assertEqual(sanitize("$H o r t i c u l t u r e \\ R e s e a r c h$"), "Horticulture Research")

    def test_sanitize_ocr_math_gene_symbols(self):
        sanitize = PDF.sanitize_ocr_math
        self.assertEqual(sanitize("$M T L / Z m P L A I / N L D$"), "MTL/ZmPLA1/NLD")
        self.assertEqual(sanitize("$B B M I$"), "BBM1")
        self.assertEqual(sanitize("$B n B B M l$"), "BnBBM1")
        self.assertEqual(sanitize("$E C S I$"), "ECS1")
        self.assertEqual(sanitize("$R I - n j$"), "R1-nj")
        self.assertEqual(sanitize("$M i M e$"), "MiMe")
        self.assertEqual(sanitize("$D M P$"), "DMP")

    def test_sanitize_ocr_math_preserves_genuine_math(self):
        sanitize = PDF.sanitize_ocr_math
        self.assertEqual(sanitize("$1 . 8 \\pm 0 . 6 \\%$"), "$1 . 8 \\pm 0 . 6 \\%$")
        self.assertEqual(sanitize("$h^2 = V_A / V_P$"), "$h^2 = V_A / V_P$")
        self.assertEqual(sanitize("$H . \\ b u l b o s u m \\ \\times \\ H . \\ v u l g a r e$"), "$H . \\ b u l b o s u m \\ \\times \\ H . \\ v u l g a r e$")
        self.assertIn("OsBBM1", sanitize("$O s B B M I ^ { [ 7 5 ] }$"))

    def test_liteparse_all_unresolved_skips_datalab_and_records_manifest(self):
        import json

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            extractor = E(
                pdf_folder=root / "data",
                output_folder=root / "wiki" / "sources",
                text_folder=root / "raw" / "papers",
            )
            (root / "data").mkdir(parents=True, exist_ok=True)
            pdf_path = root / "data" / "scanned_liteparse.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 stub")
            text_path = root / "raw" / "papers" / "scanned_liteparse.md"
            manifest_path = root / "raw" / "extraction_fidelity_manifest.json"

            fake_cfg = sys.modules["config"]
            orig_lp = getattr(fake_cfg, "LITEPARSE_EXTRACT", True)
            orig_dig = getattr(fake_cfg, "DIGITAL_PDF_EXTRACT", True)
            orig_helper = PDF.get_shared_liteparse_parser
            saved_mods = {k: sys.modules.get(k) for k in ("datalab_extractor", "pymupdf4llm")}
            orig_meta_fn = PDF._resolve_verified_metadata
            orig_cite_fn = PDF._resolve_citation_bundle

            calls = {"datalab": 0, "pymupdf4llm": 0}
            pages = [
                types.SimpleNamespace(
                    width=612.0,
                    markdown="",
                    blocks=[],
                    complexity=types.SimpleNamespace(reasons=["full-page-image"], is_garbled=False, full_page_image=True),
                    text_items=[],
                ),
                types.SimpleNamespace(
                    width=612.0,
                    markdown="",
                    blocks=[],
                    complexity=types.SimpleNamespace(reasons=["full-page-image"], is_garbled=False, full_page_image=True),
                    text_items=[],
                ),
            ]
            fake_result = types.SimpleNamespace(pages=pages, total_pages=2, text="")

            class FakeParser:
                def parse(self, path):
                    return fake_result

            fake_datalab = types.ModuleType("datalab_extractor")

            def fail_datalab(*args, **kwargs):
                calls["datalab"] += 1
                raise AssertionError("Datalab cloud API must NOT run when all LiteParse pages are unresolved")

            fake_datalab.convert_one = fail_datalab
            sys.modules["datalab_extractor"] = fake_datalab

            fake_4llm = types.ModuleType("pymupdf4llm")

            def fail_4llm(*args, **kwargs):
                calls["pymupdf4llm"] += 1
                raise AssertionError("pymupdf4llm fallback must NOT run when all LiteParse pages are unresolved")

            fake_4llm.to_markdown = fail_4llm
            sys.modules["pymupdf4llm"] = fake_4llm

            fake_cfg.DIGITAL_PDF_EXTRACT = False
            fake_cfg.LITEPARSE_EXTRACT = True
            PDF.get_shared_liteparse_parser = lambda: FakeParser()
            PDF._resolve_verified_metadata = lambda *a, **k: (None, {})
            PDF._resolve_citation_bundle = lambda *a, **k: None
            try:
                res = extractor._extract_raw_text(pdf_path, text_path=text_path, force=True)
            finally:
                fake_cfg.LITEPARSE_EXTRACT = orig_lp
                fake_cfg.DIGITAL_PDF_EXTRACT = orig_dig
                PDF.get_shared_liteparse_parser = orig_helper
                PDF._resolve_verified_metadata = orig_meta_fn
                PDF._resolve_citation_bundle = orig_cite_fn
                for mod_name, prev_mod in saved_mods.items():
                    if prev_mod is None:
                        sys.modules.pop(mod_name, None)
                    else:
                        sys.modules[mod_name] = prev_mod

            self.assertEqual(res, "")
            self.assertFalse(text_path.exists())
            self.assertEqual(calls["datalab"], 0)
            self.assertEqual(calls["pymupdf4llm"], 0)
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entry = manifest["papers"]["scanned_liteparse"]
            self.assertEqual(entry["extraction_status"], "unresolved")
            self.assertEqual(entry["raw_path"], "")
            self.assertEqual(entry["extractor"], "liteparse")
            self.assertEqual([f["page"] for f in entry["flagged_pages"]], [1, 2])


class VerifiedMetadataTests(unittest.TestCase):
    """`_resolve_verified_metadata` fail-closed ingest identity gate.

    The scraped first-match DOI is only stamped as authoritative metadata when
    the corpus-identity resolver confirms the PDF's title pages against the
    DOI's registry record; corpus conflicts showed scrapes asserting other
    papers' DOIs (e.g. a nitrogenase PDF stamped with a procollagen DOI).
    """

    def _stub_lookup(self, result=None, exc=None):
        lookup = types.ModuleType("corpus_identity.lookup")
        if exc is not None:
            def _boom(*a, **kw):
                raise exc
            lookup.resolve_pdf = _boom
        else:
            lookup.resolve_pdf = lambda *a, **kw: result
        pkg = types.ModuleType("corpus_identity")
        pkg.lookup = lookup
        saved = {k: sys.modules.get(k) for k in ("corpus_identity", "corpus_identity.lookup")}
        sys.modules["corpus_identity"] = pkg
        sys.modules["corpus_identity.lookup"] = lookup
        return saved

    def _restore(self, saved, extra=None):
        for k, v in (saved or {}).items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for k, v in (extra or {}).items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def _resolved(self, **over):
        base = {
            "doi": "10.1038/s41587-020-0703-0",
            "title": "A growth-regulating factor cofactor chimera",
            "identity": "verified",
            "confidence": 0.95,
            "detail": "title match",
            "registry": {
                "doi": "10.1038/s41587-020-0703-0",
                "title": "A growth-regulating factor cofactor chimera",
                "journal": "Nature Biotechnology",
                "year": 2020,
                "authors": ["Debernardi", "Tricoli"],
            },
        }
        base.update(over)
        return base

    def test_verified_result_stamps_registry_metadata(self):
        saved = self._stub_lookup(self._resolved())
        try:
            doi, meta = PDF._resolve_verified_metadata(Path("/tmp/x.pdf"), "10.1038/s41587-020-0703-0")
            self.assertEqual(doi, "10.1038/s41587-020-0703-0")
            self.assertEqual(meta["journal"], "Nature Biotechnology")
            self.assertEqual(meta["year"], 2020)
            self.assertEqual(meta["authors"], ["Debernardi", "Tricoli"])
        finally:
            self._restore(saved)

    def test_verified_result_corrects_scraped_doi(self):
        """A scrape asserting a different paper's DOI is overwritten by the
        resolver's verified DOI."""
        saved = self._stub_lookup(self._resolved())
        try:
            doi, meta = PDF._resolve_verified_metadata(Path("/tmp/x.pdf"), "10.1126/science.1224947")
            self.assertEqual(doi, "10.1038/s41587-020-0703-0")
            self.assertIsNotNone(meta)
        finally:
            self._restore(saved)

    def test_unverified_result_suppresses_scraped_doi(self):
        """Conflict/ambiguous verdicts stamp no DOI — the corpus-poison path."""
        saved = self._stub_lookup(self._resolved(identity="conflict", doi="10.1126/science.1224947"))
        try:
            doi, meta = PDF._resolve_verified_metadata(Path("/tmp/x.pdf"), "10.1126/science.1224947")
            self.assertIsNone(doi)
            self.assertIsNone(meta)
        finally:
            self._restore(saved)

    def test_verified_without_doi_suppresses_scrape(self):
        saved = self._stub_lookup(self._resolved(doi=""))
        try:
            doi, meta = PDF._resolve_verified_metadata(Path("/tmp/x.pdf"), "10.3389/fbioe.2014.00039")
            self.assertIsNone(doi)
            self.assertIsNone(meta)
        finally:
            self._restore(saved)

    def test_resolver_outage_suppresses_unverified_doi_without_provider_lookup(self):
        """Resolver errors suppress the scrape even when another provider knows that DOI."""
        saved = self._stub_lookup(exc=RuntimeError("resolver exploded"))
        calls = []
        meta_mod = types.ModuleType("paper_metadata")

        def resolve_metadata(doi):
            calls.append(doi)
            return {"doi": doi, "year": 2014}

        meta_mod.resolve_metadata = resolve_metadata
        saved_meta = {"paper_metadata": sys.modules.get("paper_metadata")}
        sys.modules["paper_metadata"] = meta_mod
        try:
            doi, meta = PDF._resolve_verified_metadata(Path("/tmp/x.pdf"), "10.3389/fbioe.2014.00039")
            self.assertIsNone(doi)
            self.assertIsNone(meta)
            self.assertEqual(calls, [])
        finally:
            self._restore(saved, saved_meta)

    def test_outage_with_no_scrape_returns_nothing(self):
        saved = self._stub_lookup(exc=ImportError("no resolver"))
        try:
            doi, meta = PDF._resolve_verified_metadata(Path("/tmp/x.pdf"), None)
            self.assertIsNone(doi)
            self.assertIsNone(meta)
        finally:
            self._restore(saved)


class RawIngestCitationEnrichmentTests(unittest.TestCase):
    """Citation & reference persistence in raw markdown during PDF ingestion."""

    def test_extract_raw_text_saves_zotero_citation_and_reference_frontmatter(self):
        with TemporaryDirectory() as tmpdir:
            extractor = E(
                pdf_folder=tmpdir,
                output_folder=Path(tmpdir) / "wiki",
                text_folder=Path(tmpdir) / "raw",
            )
            pdf_path = Path(tmpdir) / "smanski_2014.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 stub")
            text_path = Path(tmpdir) / "raw" / "smanski_2014.md"

            fake_result = types.SimpleNamespace(
                text=(
                    "## Functional optimization of gene clusters\n\n"
                    "We refactored a Klebsiella oxytoca nitrogen fixation gene cluster "
                    "and tested combinatorial libraries with RNA sequencing and nitrogenase assays."
                ),
                total_pages=1,
            )

            class FakeParser:
                def parse(self, path):
                    return fake_result

            fake_bundle = {
                "title": "Functional optimization of gene clusters",
                "authors": "Smanski, Michael J.; Voigt, Christopher A.",
                "year": "2014",
                "journal": "Nature Biotechnology",
                "doi": "10.1038/nbt.3063",
                "citation": "(Smanski & Voigt, 2014)",
                "citation_narrative": "Smanski and Voigt (2014)",
                "reference": (
                    "Smanski, M. J., & Voigt, C. A. (2014). Functional optimization of gene clusters. "
                    "Nature Biotechnology, 32(12), 1241-1249. https://doi.org/10.1038/nbt.3063"
                ),
                "citation_style": "apa",
                "citation_source": "Zotero (translator)",
            }

            orig_helper = PDF.get_shared_liteparse_parser
            orig_resolver = PDF._resolve_citation_bundle
            PDF.get_shared_liteparse_parser = lambda: FakeParser()
            PDF._resolve_citation_bundle = lambda *_a, **_kw: fake_bundle
            try:
                res = extractor._extract_raw_text(pdf_path, text_path=text_path)
                saved_md = text_path.read_text(encoding="utf-8")
                self.assertEqual(saved_md, res)
                self.assertTrue(saved_md.startswith("---\n"))
                self.assertIn('doi: "10.1038/nbt.3063"', saved_md)
                self.assertIn('citation: "(Smanski & Voigt, 2014)"', saved_md)
                self.assertIn('citation_narrative: "Smanski and Voigt (2014)"', saved_md)
                self.assertIn('reference: "Smanski, M. J., & Voigt, C. A. (2014).', saved_md)
                self.assertIn("## Functional optimization of gene clusters", saved_md)
            finally:
                PDF.get_shared_liteparse_parser = orig_helper
                PDF._resolve_citation_bundle = orig_resolver

    def test_upsert_citation_frontmatter_updates_existing_without_duplicating_block(self):
        existing = (
            "---\n"
            "type: source\n"
            "date_created: 2026-11-22\n"
            'doi: "10.1038/old"\n'
            "---\n\n"
            "# Title\n\nBody text.\n"
        )
        updated = PDF._upsert_citation_frontmatter(
            existing,
            {
                "doi": "10.1038/nbt.3063",
                "citation": "(Smanski et al., 2014)",
                "reference": "Smanski, M. J., et al. (2014). Title. https://doi.org/10.1038/nbt.3063",
            },
        )
        self.assertEqual(updated.count("\n---\n"), 1)
        self.assertIn("type: source", updated)
        self.assertIn("date_created: 2026-11-22", updated)
        self.assertIn('doi: "10.1038/nbt.3063"', updated)
        self.assertIn('citation: "(Smanski et al., 2014)"', updated)
        self.assertIn('reference: "Smanski, M. J., et al. (2014).', updated)

    def test_extract_header_doi_ignores_references_section(self):
        raw_text = (
            "# Paper Without Printed DOI\n\n"
            "Body text discussing nitrogenase.\n\n"
            "## References\n\n"
            "1. Cited paper (2020). https://doi.org/10.1038/cited-other-paper\n"
        )
        self.assertIsNone(PDF._extract_header_doi(Path("/tmp/missing.pdf"), raw_text))


def _make_blank_raster_pixmap(width: int = 200, height: int = 260):
    import pymupdf

    pm = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pm.clear_with(240)
    return pm


class DigitalPdfExtractionFidelityTests(unittest.TestCase):
    """Real PyMuPDF synthetic PDF tests covering every extraction fidelity failure cluster."""

    @classmethod
    def setUpClass(cls):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import digital_pdf_extractor  # noqa: E402
        import liteparse_blocks  # noqa: E402

        cls.digital = digital_pdf_extractor
        cls.lp_blocks = liteparse_blocks

    def _run_extractor_local(self, tmpdir: Path, pdf_path: Path, citation_bundle=None):
        extractor = E(
            pdf_folder=str(tmpdir),
            output_folder=tmpdir / "wiki" / "sources",
            text_folder=tmpdir / "raw" / "papers",
        )
        text_path = tmpdir / "raw" / "papers" / f"{pdf_path.stem}.md"

        def _forbid_liteparse():
            raise AssertionError("LiteParse/OCR must not be invoked on digital or unresolved PDFs")

        fake_datalab = types.ModuleType("datalab_extractor")

        def _forbid_datalab(*_a, **_kw):
            raise AssertionError("Cloud Datalab must not be invoked")

        fake_datalab.convert_one = _forbid_datalab
        saved_datalab = sys.modules.get("datalab_extractor")
        sys.modules["datalab_extractor"] = fake_datalab
        orig_lp = PDF.get_shared_liteparse_parser
        orig_cite = PDF._resolve_citation_bundle
        PDF.get_shared_liteparse_parser = _forbid_liteparse
        PDF._resolve_citation_bundle = lambda *_a, **_kw: citation_bundle
        try:
            md = extractor._extract_raw_text(pdf_path, text_path=text_path, force=True)
        finally:
            PDF.get_shared_liteparse_parser = orig_lp
            PDF._resolve_citation_bundle = orig_cite
            if saved_datalab is None:
                sys.modules.pop("datalab_extractor", None)
            else:
                sys.modules["datalab_extractor"] = saved_datalab
        manifest_path = tmpdir / "raw" / "extraction_fidelity_manifest.json"
        return md, text_path, manifest_path

    def test_watermark_margin_line_numbers_and_italic_shear_preserved(self):
        import glob
        import matplotlib
        import pymupdf

        oblique_fonts = glob.glob(
            str(matplotlib.get_data_path()) + "/fonts/ttf/*DejaVu*Oblique*.ttf"
        )
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf_path = root / "watermarked_numbered.pdf"
            doc = pymupdf.open()

            # Page 1: 45-deg ACCEPTED MANUSCRIPT watermark, 90-deg stamp, line numbers 1..30, DejaVu oblique prose
            p1 = doc.new_page(width=612, height=792)
            pivot = pymupdf.Point(90, 610)
            p1.insert_text(
                pivot,
                "ACCEPTED MANUSCRIPT",
                fontsize=52,
                morph=(pivot, pymupdf.Matrix(45)),
                color=(0.75, 0.75, 0.75),
            )
            p1.insert_text(
                (585, 620),
                "Downloaded from academic.oup.com on March 24, 2025",
                fontsize=9,
                rotate=90,
            )
            distinct_topics = [
                "mitochondrial base editing efficiencies",
                "organellar cytosine deaminase activity",
                "cytoplasmic male sterility alleles",
                "atp6 transcript editing efficiency",
                "nad9 sequence polymorphism profiles",
                "cox2 promoter deletion constructs",
                "rps12 trans-splicing intron variants",
                "cob cytochrome b catalytic motifs",
                "orf138 chimeric sterility determinants",
                "ccmC heme delivery complex subunits",
                "matR maturase intron recognition",
                "nad4L transmembrane helix conservation",
                "atp9 proton channel oligomerization",
                "sdh3 succinate dehydrogenase assembly",
                "nad7 respiratory complex I biogenesis",
                "cox3 oxidative phosphorylation rates",
                "rpl16 ribosomal subunit stoichiometry",
                "atp1 alpha subunit catalytic turnover",
                "nad2 hydrophobic domain folding",
                "ccmFN cytochrome c maturation factors",
                "mttB twin-arginine translocase pathway",
                "nad5 trans-spliced exon junctions",
                "rps3 nuclear-organellar coordination",
                "cob point mutation homoplasmy levels",
                "nad1 alternative start codon usage",
                "atp4 peripheral stalk stability tests",
                "cox1 copper center ligand mutations",
                "nad6 membrane anchor interactions",
            ]
            for i in range(1, 31):
                y = 72 + (i - 1) * 16
                p1.insert_text((42, y), str(i), fontsize=9)
                if i == 1:
                    p1.insert_text(
                        (72, y),
                        "Nucleases and deaminases in comparison",
                        fontsize=14,
                        fontname="hebo",
                    )
                elif i == 12 and oblique_fonts:
                    p1.insert_text(
                        (72, y),
                        "Table 3. Arabidopsis thaliana and Cyanothece sp. italicized phenotypes.",
                        fontsize=10,
                        fontname="DejaVuObl",
                        fontfile=oblique_fonts[0],
                    )
                else:
                    topic = distinct_topics[(i - 2) % len(distinct_topics)]
                    p1.insert_text(
                        (72, y),
                        f"Line {i:02d} evaluates {topic} across replicated greenhouse plants.",
                        fontsize=10,
                    )

            # Page 2: high line numbers 409..445 (bioRxiv preprint style)
            p2 = doc.new_page(width=612, height=792)
            for idx, ln_no in enumerate(range(409, 446)):
                y = 72 + idx * 16
                p2.insert_text((40, y), str(ln_no), fontsize=8.5)
                topic = distinct_topics[idx % len(distinct_topics)]
                p2.insert_text(
                    (74, y),
                    f"Preprint segment {ln_no} reports {topic} under nitrogen limitation.",
                    fontsize=10,
                )
            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            self.assertNotIn("ACCEPTED MANUSCRIPT", res.markdown)
            self.assertNotIn("Downloaded from", res.markdown)
            self.assertIn("Nucleases and deaminases in comparison", res.markdown)
            self.assertIn("Arabidopsis thaliana", res.markdown)
            self.assertIn("Table 3.", res.markdown)
            # Standalone margin line numbers must not leak as isolated lines or inline tokens
            standalone_digits = [
                ln.strip()
                for ln in res.markdown.splitlines()
                if ln.strip().isdigit()
            ]
            self.assertEqual(standalone_digits, [])
            self.assertLess(
                res.markdown.index("Line 02 evaluates"),
                res.markdown.index("Line 15 evaluates"),
            )
            self.assertIn("Preprint segment 409 reports", res.markdown)
            self.assertIn("Preprint segment 445 reports", res.markdown)

    def test_clipped_form_xobject_not_duplicated_and_no_strikethrough(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            draft = pymupdf.open()
            sp = draft.new_page(width=612, height=792)
            sp.insert_text((60, 40), "Agronomy 2022, 12, x FOR PEER REVIEW", fontsize=9)
            sp.insert_text((210, 410), "Visible Chart Interior", fontsize=9)
            sp.insert_text(
                (72, 610),
                "This field experiment spanned four distinct seasons across irrigated maize plots.",
                fontsize=10,
            )
            # Thin horizontal vector line outside clip box overlapping target page table coordinates
            sp.draw_line((70, 560), (450, 560), width=0.5)

            pdf_path = root / "clipped_form_xobject.pdf"
            dst = pymupdf.open()
            dp = dst.new_page(width=612, height=792)
            dp.insert_text(
                (72, 100),
                "This field experiment spanned four distinct seasons across irrigated maize plots.",
                fontsize=10,
            )
            dp.insert_text(
                (72, 140),
                "Grain nitrogen accumulation remained stable across basal and topdressing treatments.",
                fontsize=10,
            )
            dp.draw_line((72, 545), (450, 545), width=0.9)
            dp.draw_line((72, 565), (450, 565), width=0.8)
            dp.draw_line((72, 595), (450, 595), width=0.9)
            dp.insert_text((76, 558), "Depth", fontsize=9, fontname="hebo")
            dp.insert_text((220, 558), "Nitrate", fontsize=9, fontname="hebo")
            dp.insert_text((76, 582), "20-40 cm", fontsize=9)
            dp.insert_text((220, 582), "150.1", fontsize=9)
            dp.show_pdf_page(
                pymupdf.Rect(168, 329, 432, 524),
                draft,
                0,
                clip=pymupdf.Rect(168, 329, 432, 524),
            )
            dst.save(pdf_path)
            dst.close()
            draft.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            self.assertEqual(res.markdown.count("four distinct seasons"), 1)
            self.assertNotIn("FOR PEER REVIEW", res.markdown)
            self.assertNotIn("~~", res.markdown)
            self.assertIn("150.1", res.markdown)

    def test_booktabs_uniform_pitch_and_superscript_footnote_protection(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf_path = root / "booktabs_and_superscript.pdf"
            doc = pymupdf.open()
            pg = doc.new_page(width=612, height=792)

            # Booktabs Table 1: 3 horizontal rules only, uniform 8.6pt pitch, tall multi-line cols
            pg.insert_text((60, 75), "Table 1. Mechanisms and plant species for phytoremediation.", fontsize=10, fontname="hebo")
            pg.draw_line((60, 92), (550, 92), width=1.0)
            pg.draw_line((60, 112), (550, 112), width=0.8)
            pg.draw_line((60, 196), (550, 196), width=1.0)
            pg.insert_text((64, 105), "Mechanism", fontsize=9.5, fontname="hebo")
            pg.insert_text((195, 105), "Plant Species", fontsize=9.5, fontname="hebo")
            pg.insert_text((365, 105), "Process Summary", fontsize=9.5, fontname="hebo")
            vis_lines = [
                (124.0, "Phytostabilization", "Populus deltoides", "Immobilization of heavy metals"),
                (132.6, "", "and Salix alba", "within rhizosphere root zones"),
                (141.2, "Phytovolatilization", "Eucalyptus globulus,", "Conversion of selenium into"),
                (149.8, "", "Brassica juncea, and", "volatile dimethylselenide"),
                (158.4, "", "Arabidopsis thaliana", "released through leaf stomata"),
                (167.0, "Phytoextraction", "Helianthus annuus", "Accumulation of toxic metals"),
                (175.6, "", "and Pteris vittata", "into harvestable shoot biomass"),
            ]
            for y, c0, c1, c2 in vis_lines:
                if c0:
                    pg.insert_text((64, y), c0, fontsize=8.5)
                if c1:
                    pg.insert_text((195, y), c1, fontsize=8.5)
                if c2:
                    pg.insert_text((365, y), c2, fontsize=8.5)

            # Booktabs Table 2 (SIT-1 style): spanning headers 1959 / 2000 + superscript 1.00^1
            pg.draw_line((60, 260), (550, 260), width=1.0)
            pg.draw_line((185, 276), (315, 276), width=0.6)
            pg.draw_line((358, 276), (500, 276), width=0.6)
            pg.draw_line((60, 294), (550, 294), width=0.8)
            pg.draw_line((60, 340), (550, 340), width=1.0)
            pg.insert_text((235, 272), "1959", fontsize=9, fontname="hebo")
            pg.insert_text((410, 272), "2000", fontsize=9, fontname="hebo")
            pg.insert_text((64, 289), "Compound", fontsize=9, fontname="hebo")
            pg.insert_text((190, 289), "Background", fontsize=9, fontname="hebo")
            pg.insert_text((265, 289), "Volcanic", fontsize=9, fontname="hebo")
            pg.insert_text((360, 289), "Background", fontsize=9, fontname="hebo")
            pg.insert_text((440, 289), "Volcanic", fontsize=9, fontname="hebo")
            pg.insert_text((64, 312), "CFC-11", fontsize=9)
            pg.insert_text((190, 312), "1.02", fontsize=9)
            pg.insert_text((265, 312), "1.86", fontsize=9)
            pg.insert_text((360, 312), "1.00", fontsize=9)
            pg.insert_text((378, 309.5), "1", fontsize=5.5)
            pg.insert_text((440, 312), "1.39", fontsize=9)
            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")

            # Verify exact row-level associations in Table 1
            table_rows = [ln for ln in res.markdown.splitlines() if ln.startswith("|")]
            vol_row = next(r for r in table_rows if "Phytovolatilization" in r)
            ext_row = next(r for r in table_rows if "Phytoextraction" in r)
            self.assertIn("Eucalyptus globulus", vol_row)
            self.assertNotIn("Eucalyptus globulus", ext_row)
            self.assertIn("Helianthus annuus", ext_row)
            self.assertNotIn("Helianthus annuus", vol_row)

            # Verify spanning headers and superscript footnote 1.00^1 != 1.001
            self.assertIn("1959 Background", res.markdown)
            self.assertIn("2000 Background", res.markdown)
            self.assertNotIn("1.001", res.markdown)
            self.assertIn("1.00^1", res.markdown)

    def test_ruled_grid_rowspan2_subscript_hyphen_and_ragged_header_protection(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf_path = root / "ruled_rowspan_grid.pdf"
            doc = pymupdf.open()
            pg = doc.new_page(width=612, height=792)

            xs = [60, 170, 310, 430, 530]
            for x in xs:
                pg.draw_line((x, 80), (x, 210), width=0.8)
            for y in [80, 118, 168, 210]:
                pg.draw_line((60, y), (530, y), width=0.8)
            # Subrow horizontal divider only in column 1 -> cols 0, 2, 3 are rowspan=2
            pg.draw_line((170, 143), (310, 143), width=0.8)

            pg.insert_text((66, 98), "Contrast Type", fontsize=9, fontname="hebo")
            pg.insert_text((176, 98), "Comparison", fontsize=9, fontname="hebo")
            pg.insert_text((316, 98), "Effect size", fontsize=9, fontname="hebo")
            pg.insert_text((316, 111), "(± SE)", fontsize=8.5, fontname="hebo")
            pg.insert_text((436, 98), "E-", fontsize=9, fontname="hebo")
            pg.insert_text((436, 111), "value", fontsize=9, fontname="hebo")

            pg.insert_text((66, 145), "Yield Mean", fontsize=9)
            pg.insert_text((176, 133), "BAU", fontsize=9)
            pg.insert_text((176, 157), "PROVEN 40", fontsize=9)
            pg.insert_text((232, 160), "ReducedN", fontsize=6.5)
            pg.insert_text((316, 145), "+0.48 (± 0.11)", fontsize=9)
            pg.insert_text((436, 145), "1.2e-4", fontsize=9)

            pg.insert_text((66, 192), "Direct Contrast", fontsize=9)
            pg.insert_text((176, 192), "PROVEN 40 - BAU", fontsize=9)
            pg.insert_text((316, 192), "+0.31 (± 0.09)", fontsize=9)
            pg.insert_text((436, 192), "3.5e-3", fontsize=9)
            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            self.assertIn("Effect size (± SE)", res.markdown)
            self.assertIn("E-value", res.markdown)
            self.assertIn("PROVEN 40 ReducedN", res.markdown)

            rows = [ln for ln in res.markdown.splitlines() if ln.startswith("|")]
            self.assertEqual(len({len(r.split("|")) for r in rows}), 1)
            proven_row = next(r for r in rows if "PROVEN 40 ReducedN" in r)
            self.assertIn("Yield Mean", proven_row)
            self.assertIn("+0.48 (± 0.11)", proven_row)
            direct_row = next(r for r in rows if "PROVEN 40 - BAU" in r)
            self.assertIn("Direct Contrast", direct_row)
            self.assertIn("+0.31 (± 0.09)", direct_row)

        # Ragged header protection in liteparse_blocks._render_block (3-col row[0] + 5-col row[1])
        ragged_blk = types.SimpleNamespace(
            kind="merged_table",
            header=None,
            rows=[
                ["A", "B", "C"],
                ["1", "2", "3", "4", "5"],
            ],
        )
        rendered_tbl = self.lp_blocks._render_block(ragged_blk)
        tbl_lines = rendered_tbl.splitlines()
        self.assertEqual(tbl_lines[0], "|  |  |  |  |  |")
        self.assertEqual(tbl_lines[1], "|---|---|---|---|---|")
        self.assertEqual(len(tbl_lines[2].split("|")), len(tbl_lines[0].split("|")))

    def test_multicolumn_ordering_float_deferral_and_equation_numbering(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf_path = root / "layout_order_cases.pdf"
            doc = pymupdf.open()

            # Page 1: 2-column clean non-regression
            p1 = doc.new_page(width=612, height=792)
            p1.insert_text((50, 90), "Left column first paragraph discussing nodule formation.", fontsize=10)
            p1.insert_text((50, 108), "Left column second paragraph finishing analysis.", fontsize=10)
            p1.insert_text((325, 90), "Right column first paragraph summarizing markers.", fontsize=10)
            p1.insert_text((325, 108), "Right column second paragraph concluding trial.", fontsize=10)

            # Page 2: 2-column with gutter-spanning Figure 1 caption + bottom-left float deferral
            p2 = doc.new_page(width=612, height=792)
            p2.insert_text(
                (50, 75),
                "Figure 1. Full-width diagram caption spanning across the central page gutter between columns.",
                fontsize=9.5,
                fontname="hebo",
            )
            p2.insert_text((50, 120), "Nitrogen fixation across cereal lines", fontsize=10)
            p2.insert_text((50, 134), "showed high activity, as outlined", fontsize=10)
            p2.insert_text((50, 180), "Table 1. Nitrogenase activity.", fontsize=9, fontname="hebo")
            p2.draw_line((50, 195), (275, 195), width=0.8)
            p2.draw_line((50, 212), (275, 212), width=0.6)
            p2.draw_line((50, 250), (275, 250), width=0.8)
            p2.insert_text((55, 206), "Line", fontsize=8.5, fontname="hebo")
            p2.insert_text((150, 206), "Activity", fontsize=8.5, fontname="hebo")
            p2.insert_text((55, 226), "Control", fontsize=8.5)
            p2.insert_text((150, 226), "12.4", fontsize=8.5)
            p2.insert_text((55, 240), "Mutant", fontsize=8.5)
            p2.insert_text((150, 240), "28.9", fontsize=8.5)
            p2.insert_text((50, 265), "a Acetylene reduction assay values.", fontsize=8)
            p2.insert_text((320, 120), "above. Compared with control plants,", fontsize=10)
            p2.insert_text((320, 134), "inoculated plants had higher yield.", fontsize=10)

            # Page 3: 3-column layout non-interleaving + currency preservation
            p3 = doc.new_page(width=612, height=792)
            p3.insert_text((40, 80), "Col1 line A nitrogenase structure.", fontsize=9)
            p3.insert_text((40, 95), "Col1 line B iron-sulfur cluster.", fontsize=9)
            p3.insert_text((220, 80), "Col2 line A cofactor geometry.", fontsize=9)
            p3.insert_text((220, 95), "Col2 line B electron transfer.", fontsize=9)
            p3.insert_text((400, 80), "Col3 line A global savings.", fontsize=9)
            p3.insert_text((400, 95), "Col3 line B US$2.9 billion cost.", fontsize=9)

            # Page 4: single-col equation numbering (1) at slightly smaller y than NAA = Dm x Nc
            p4 = doc.new_page(width=612, height=792)
            p4.insert_text((72, 120), "Nitrogen assimilation activity was computed from dry matter and tissue percentage.", fontsize=10)
            p4.insert_text((327.1, 493.8), "NAA = Dm × Nc", fontsize=8.7, fontname="hebo")
            p4.insert_text((548.3, 493.4), "(1)", fontsize=9.4)
            p4.insert_text((72, 520), "where Dm is plant dry matter weight and Nc is nitrogen content.", fontsize=10)

            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            pages = res.markdown.split("\n\n-----\n\n")
            self.assertEqual(len(pages), 4)

            # Page 1: 2-col non-regression
            self.assertLess(pages[0].index("Left column second"), pages[0].index("Right column first"))

            # Page 2: spanning caption first, then left prose -> right continuation -> deferred Table 1 bundle
            self.assertLess(pages[1].index("Figure 1."), pages[1].index("as outlined"))
            self.assertLess(pages[1].index("as outlined"), pages[1].index("above. Compared"))
            self.assertLess(pages[1].index("above. Compared"), pages[1].index("Table 1."))

            # Page 3: 3-column order Col1 -> Col2 -> Col3 and currency $ preserved
            self.assertLess(pages[2].index("Col1 line B"), pages[2].index("Col2 line A"))
            self.assertLess(pages[2].index("Col2 line B"), pages[2].index("Col3 line A"))
            self.assertIn("US$2.9 billion", pages[2])

            # Page 4: equation (1) stays after NAA = Dm × Nc before 'where Dm...'
            self.assertIn("NAA = Dm × Nc (1)", pages[3])
            self.assertLess(pages[3].index("NAA = Dm × Nc (1)"), pages[3].index("where Dm is"))

        # Also verify liteparse_blocks block-level ordering for spanning caption, deferral, 3-col, eq (1)
        def blk(kind, x, y, w, text, h=12.0):
            return types.SimpleNamespace(
                kind=kind, text=text, level=2, marker=None,
                ordered=False, lines=None, lang=None, header=None, rows=None,
                bbox=types.SimpleNamespace(x=x, y=y, width=w, height=h),
            )

        lp_page_defer = types.SimpleNamespace(
            width=612.0,
            markdown="",
            blocks=[
                blk("paragraph", 40.0, 60.0, 500.0, "Figure 1. Gutter spanning caption across columns.", h=24.0),
                blk("paragraph", 40.0, 120.0, 220.0, "Left prose ends as outlined"),
                blk("paragraph", 40.0, 170.0, 220.0, "Table 1. Float table."),
                blk("table", 40.0, 190.0, 220.0, ""),
                blk("paragraph", 320.0, 120.0, 220.0, "above. Right continuation."),
            ],
        )
        lp_page_defer.blocks[3].header = ["Col"]
        lp_page_defer.blocks[3].rows = [["Val"]]
        rendered_defer = self.lp_blocks.render_page(lp_page_defer)
        self.assertLess(rendered_defer.index("as outlined"), rendered_defer.index("above. Right"))
        self.assertLess(rendered_defer.index("above. Right"), rendered_defer.index("Table 1."))

        lp_page_3col = types.SimpleNamespace(
            width=612.0,
            markdown="",
            blocks=[
                blk("paragraph", 400.0, 100.0, 150.0, "Three-col C"),
                blk("paragraph", 220.0, 100.0, 150.0, "Three-col B"),
                blk("paragraph", 40.0, 100.0, 150.0, "Three-col A"),
                blk("paragraph", 40.0, 125.0, 150.0, "Three-col A2"),
                blk("paragraph", 220.0, 125.0, 150.0, "Three-col B2"),
                blk("paragraph", 400.0, 125.0, 150.0, "Three-col C2"),
            ],
        )
        rendered_3col = self.lp_blocks.render_page(lp_page_3col)
        self.assertLess(rendered_3col.index("Three-col A2"), rendered_3col.index("Three-col B"))
        self.assertLess(rendered_3col.index("Three-col B2"), rendered_3col.index("Three-col C"))

        lp_page_eq = types.SimpleNamespace(
            width=612.0,
            markdown="",
            blocks=[
                blk("paragraph", 548.3, 493.4, 20.0, "(1)", h=9.4),
                blk("heading", 327.1, 493.8, 120.0, "NAA = Dm × Nc", h=8.7),
            ],
        )
        rendered_eq = self.lp_blocks.render_page(lp_page_eq)
        self.assertLess(rendered_eq.index("NAA = Dm × Nc"), rendered_eq.index("(1)"))

    def test_sanitize_ocr_math_currency_and_long_prose_preservation(self):
        sanitize = PDF.sanitize_ocr_math
        self.assertEqual(
            sanitize("Costs vary between US$2.9 billion and US$3.72 billion and $x = 1$."),
            "Costs vary between US$2.9 billion and US$3.72 billion and $x = 1$.",
        )
        self.assertEqual(
            sanitize("Annual loss ranges from $2.9 billion to $3.72 billion globally."),
            "Annual loss ranges from $2.9 billion to $3.72 billion globally.",
        )
        self.assertEqual(
            sanitize("Values in US$2.9 billion and CA$1.5 million with $i n \\, v i t r o$ assays."),
            "Values in US$2.9 billion and CA$1.5 million with *in vitro* assays.",
        )
        long_prose = "$this is a very long prose sentence wrapped accidentally without operators across many words$"
        self.assertEqual(sanitize(long_prose), long_prose)

    def test_fully_scanned_tr3_and_zero_char_pdfs_never_call_ocr_or_cloud_and_record_manifest(self):
        import json
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for label, with_tr3 in [("scanned_tr3", True), ("scanned_zero_char", False)]:
                with self.subTest(label=label):
                    pdf_path = root / f"{label}.pdf"
                    doc = pymupdf.open()
                    for _ in range(2):
                        pg = doc.new_page(width=612, height=792)
                        pg.insert_image(
                            pymupdf.Rect(10, 10, 600, 780),
                            pixmap=_make_blank_raster_pixmap(),
                        )
                        if with_tr3:
                            pg.insert_text(
                                (72, 120),
                                "weresearchingobserved Acetylene 10o v/v",
                                fontsize=11,
                                render_mode=3,
                            )
                    doc.save(pdf_path)
                    doc.close()

                    md, text_path, manifest_path = self._run_extractor_local(root, pdf_path)
                    self.assertEqual(md, "")
                    self.assertFalse(text_path.exists())
                    self.assertFalse(list(text_path.parent.glob("*.tmp")))
                    self.assertTrue(manifest_path.exists())

                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    entry = manifest["papers"][label]
                    self.assertEqual(entry["extraction_status"], "unresolved")
                    self.assertEqual(entry["pdf_path"], str(pdf_path))
                    self.assertEqual([f["page"] for f in entry["flagged_pages"]], [1, 2])
                    self.assertEqual(entry["raw_path"], "")

    def test_mixed_digital_and_image_pdf_finalizes_frontmatter_markers_and_strip_references(self):
        import json
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf_path = root / "mixed_digital_scanned.pdf"
            doc = pymupdf.open()

            # Page 1: clean digital paper with References section
            p1 = doc.new_page(width=612, height=792)
            p1.insert_text((72, 80), "Nitrogen Fixation in Transgenic Cereals", fontsize=14, fontname="hebo")
            p1.insert_text(
                (72, 110),
                "We engineered active nitrogenase clusters inside cereal plastids to evaluate catalytic efficiency.",
                fontsize=10,
            )
            p1.insert_text((72, 128), "Field trials confirmed reproducible biomass accumulation across three wheat cultivars.", fontsize=10)
            p1.insert_text((72, 160), "References", fontsize=12, fontname="hebo")
            p1.insert_text((72, 185), "1. Smith A. (2020) Plant Cell 32:100-110.", fontsize=9.5)
            p1.insert_text((72, 212), "2. Doe B. (2021) doi.org/10.1000/doe2021", fontsize=9.5)
            p1.insert_text((72, 239), "3. Lee C. (2022) Nature Genetics 54:200-210.", fontsize=9.5)

            # Page 2: image-only scanned page with 3 Tr garbage (must NOT emit OCR garbage)
            p2 = doc.new_page(width=612, height=792)
            p2.insert_image(pymupdf.Rect(10, 10, 600, 780), pixmap=_make_blank_raster_pixmap())
            p2.insert_text((72, 120), "GARBAGE_3TR_TOKEN weresearchingobserved", fontsize=11, render_mode=3)

            # Page 3: clean digital supplemental page after References + unresolved page 2
            p3 = doc.new_page(width=612, height=792)
            p3.insert_text((72, 80), "Supplementary Appendix", fontsize=12, fontname="hebo")
            p3.insert_text(
                (72, 110),
                "Supplemental greenhouse measurements confirmed stable chlorophyll retention across all lines.",
                fontsize=10,
            )
            doc.save(pdf_path)
            doc.close()

            bundle = {
                "title": "Nitrogen Fixation in Transgenic Cereals",
                "authors": "Author, A.",
                "year": 2025,
                "journal": "Plant Biotechnology Journal",
                "doi": "10.1000/mixed2025",
                "citation": "(Author, 2025)",
                "citation_narrative": "Author (2025)",
                "reference": "Author, A. (2025). Nitrogen Fixation in Transgenic Cereals. Plant Biotechnology Journal.",
                "citation_style": "apa7th",
                "citation_source": "Zotero (test)",
            }
            md, text_path, manifest_path = self._run_extractor_local(root, pdf_path, citation_bundle=bundle)
            self.assertTrue(text_path.exists())
            self.assertFalse(list(text_path.parent.glob("*.tmp")))

            # Frontmatter contains both citation fields and compact fidelity metadata
            self.assertIn('doi: "10.1000/mixed2025"', md)
            self.assertIn('citation: "(Author, 2025)"', md)
            self.assertIn('extraction_status: "partial"', md)
            self.assertIn("extraction_flagged_pages: [2]", md)
            self.assertIn("scanned_or_invisible_ocr_layer", md)

            # Page 1 references stripped, page 2 unresolved marker preserved WITHOUT 3 Tr garbage, page 3 preserved!
            self.assertNotIn("Smith A. (2020)", md)
            self.assertNotIn("GARBAGE_3TR_TOKEN", md)
            self.assertIn("<!-- pdf_page: 1 status=clean -->", md)
            self.assertIn("<!-- pdf_page: 2 status=unresolved reason=scanned_or_invisible_ocr_layer -->", md)
            self.assertIn("<!-- pdf_page: 3 status=clean -->", md)
            self.assertIn("Supplemental greenhouse measurements", md)

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["papers"]["mixed_digital_scanned"]["extraction_status"], "partial")

    def test_finalize_raw_markdown_rejects_post_strip_short_body_before_frontmatter(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf_path = root / "mostly_refs.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 stub")
            raw_out = root / "raw" / "papers" / "mostly_refs.md"

            md_text = (
                "<!-- pdf_page: 1 status=clean -->\n\n"
                "Tiny title.\n\n"
                "## References\n\n"
                "1. Ref One (2020) doi.org/10.1000/1\n"
                "2. Ref Two (2021) doi.org/10.1000/2\n"
                "3. Ref Three (2022) doi.org/10.1000/3\n"
            )
            bundle = {
                "title": "A Very Long Verified Paper Title That Would Inflate Length Past 100 Characters",
                "doi": "10.1000/short",
                "citation": "(Short, 2022)",
                "reference": "Short (2022). Very long bibliography reference string padding over 100 chars.",
            }
            orig_cite = PDF._resolve_citation_bundle
            PDF._resolve_citation_bundle = lambda *_a, **_kw: bundle
            try:
                res = PDF._finalize_raw_markdown(pdf_path, md_text, raw_out)
            finally:
                PDF._resolve_citation_bundle = orig_cite
            self.assertEqual(res, "")
            self.assertFalse(raw_out.exists())

    def test_liteparse_blocks_pages_to_markdown_with_diagnostics(self):
        def blk(kind, x, y, w, text):
            return types.SimpleNamespace(
                kind=kind, text=text, level=2, marker=None,
                ordered=False, lines=None, lang=None, header=None, rows=None,
                bbox=types.SimpleNamespace(x=x, y=y, width=w, height=12.0),
            )

        clean_pg = types.SimpleNamespace(
            width=612.0,
            markdown="",
            blocks=[blk("paragraph", 60.0, 80.0, 480.0, "Clean digital paragraph.")],
            complexity=None,
            text_items=[],
        )
        empty_pg = types.SimpleNamespace(
            width=612.0,
            markdown="",
            blocks=[],
            complexity=types.SimpleNamespace(reasons=["full-page-image"], is_garbled=False, full_page_image=True),
            text_items=[],
        )
        ocr_pg = types.SimpleNamespace(
            width=612.0,
            markdown="",
            blocks=[blk("paragraph", 60.0, 80.0, 480.0, "OCR extracted paragraph.")],
            complexity=types.SimpleNamespace(reasons=["invisible-text-layer"], is_garbled=True, full_page_image=False),
            text_items=[types.SimpleNamespace(confidence=0.8)],
        )
        md, flagged = self.lp_blocks.pages_to_markdown_with_diagnostics([clean_pg, empty_pg, ocr_pg])
        self.assertIn("<!-- pdf_page: 1 status=clean -->", md)
        self.assertIn("<!-- pdf_page: 2 status=unresolved reason=empty_or_image_only -->", md)
        self.assertIn("<!-- pdf_page: 3 status=low_fidelity reason=ocr_or_low_fidelity_source -->", md)
        self.assertEqual([f["page"] for f in flagged], [2, 3])
        self.assertEqual(flagged[0]["status"], "unresolved")
        self.assertEqual(flagged[1]["status"], "low_fidelity")

    def test_narrow_two_col_gutter_and_tight_leading_no_cross_column_fusion(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "narrow_2col_cellpress.pdf"
            doc = pymupdf.open()
            pg = doc.new_page(width=612, height=792)

            # Narrow 9.8 pt gutter between col 1 (x=54..296) and col 2 (x=305.8..548) at fontsize 8.5
            left_lines = [
                "PHR1 controls phosphate starvation signaling",
                "across root epidermal zones in transgenic rice",
                "under prolonged nutrient deprivation stress and",
                "alters shoot phosphate accumulation significantly.",
                "Consistent chromatin occupancy was confirmed at",
                "conserved P1BS motifs in field-grown seedlings.",
            ]
            right_lines = [
                "Economic modeling indicates US$2.9 billion gains",
                "from reduced synthetic fertilizer inputs across",
                "intensive cereal cropping belts worldwide over",
                "the next decade without compromising grain yield",
                "stability across irrigated and rainfed plots in",
                "multi-location smallholder evaluation trials.",
            ]
            for idx, (l_txt, r_txt) in enumerate(zip(left_lines, right_lines)):
                y = 100.0 + idx * 11.0
                pg.insert_text((54.0, y), l_txt, fontsize=8.5)
                pg.insert_text((305.8, y), r_txt, fontsize=8.5)

            # Tight-leading distinct baselines (dy=7.5 pt at fontsize 10) must not fuse into "ATPpeptide"
            pg.insert_text((54.0, 210.0), "ATP", fontsize=10.0)
            pg.insert_text((54.0, 217.5), "peptide transporter expression", fontsize=10.0)
            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            self.assertIn("PHR1 controls phosphate starvation signaling across root epidermal zones", res.markdown)
            self.assertIn("US$2.9 billion", res.markdown)
            self.assertLess(res.markdown.index("PHR1 controls"), res.markdown.index("US$2.9 billion"))
            self.assertNotIn("ATPpeptide", res.markdown)
            self.assertIn("peptide transporter expression", res.markdown)

    def test_narrow_gap_margin_line_numbers_stripped_without_dropping_prose_numbers(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "narrow_gap_margin_linenums.pdf"
            doc = pymupdf.open()
            pg = doc.new_page(width=612, height=792)

            rows = [
                ("409", "Transcript profiling across three wheat cultivars showed consistent", False),
                ("410", "2. Results", True),
                ("411", "nitrate assimilation increases across fertilized greenhouse replicates", False),
                ("412", "with sustained expression of TaNRT2.1 in developing root cortex cells.", False),
                ("413", "Quantification of root nitrate flux across treated and control lines", False),
                ("414", "413 ± 39.20 nmol nitrate accumulated per gram fresh weight.", False),
                ("415", "These measurements matched field biomass responses over two seasons.", False),
            ]
            for idx, (lnum, txt, is_bold) in enumerate(rows):
                y = 100.0 + idx * 20.0
                pg.insert_text((36.0, y), lnum, fontsize=9.0)
                pg.insert_text(
                    (66.0, y),
                    txt,
                    fontsize=12.0,
                    fontname="hebo" if is_bold else "helv",
                )
            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            self.assertIn("## 2. Results", res.markdown)
            self.assertNotIn("410 2. Results", res.markdown)
            self.assertNotIn("409 Transcript", res.markdown)
            self.assertNotIn("414 413", res.markdown)
            self.assertIn("413 ± 39.20 nmol", res.markdown)

    def test_indented_paragraph_first_line_stays_at_start_of_own_paragraph(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "indented_2col_paras.pdf"
            doc = pymupdf.open()
            pg = doc.new_page(width=612, height=792)

            # Column 1: flush-left para 1, then indented first line of para 2 followed by flush-left lines
            p1_lines = [
                (54.0, 100.0, "First paragraph establishes baseline grain yield"),
                (54.0, 114.0, "measurements in unedited control wheat lines"),
                (54.0, 128.0, "prior to CRISPR editing treatments."),
            ]
            p2_lines = [
                (68.0, 144.0, "Second paragraph opens with the breeding com-"),
                (54.0, 158.0, "munity explaining nitrogen uptake across"),
                (54.0, 172.0, "homozygous edited wheat cultivars."),
            ]
            c2_lines = [
                (320.0, 100.0, "Right column discussion begins after"),
                (320.0, 114.0, "both left-column paragraphs finish cleanly"),
                (320.0, 128.0, "without cross-column interference."),
            ]
            for x, y, txt in p1_lines + p2_lines + c2_lines:
                pg.insert_text((x, y), txt, fontsize=10.0)
            pg.insert_text(
                (54.0, 194.0),
                "A case study: MAS for soybean cyst nematode",
                fontsize=10.5,
                fontname="hebo",
            )
            pg.insert_text((54.0, 208.0), "resistance", fontsize=10.5, fontname="hebo")
            pg.insert_text(
                (54.0, 226.0),
                "Marker assisted selection accelerates breeding progress.",
                fontsize=10.0,
            )
            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            # Non-whitespace-collapsing: indented opener MUST join into one \n\n-free paragraph and de-hyphenate com-munity
            self.assertIn(
                "First paragraph establishes baseline grain yield measurements in unedited control wheat lines prior to CRISPR editing treatments.\n\n"
                "Second paragraph opens with the breeding community explaining nitrogen uptake across homozygous edited wheat cultivars.",
                res.markdown,
            )
            self.assertNotIn("com-\nmunity", res.markdown)
            self.assertNotIn("com-\n\nmunity", res.markdown)
            self.assertIn(
                "## A case study: MAS for soybean cyst nematode resistance\n\nMarker assisted selection accelerates breeding progress.",
                res.markdown,
            )
            self.assertLess(
                res.markdown.index("homozygous edited wheat cultivars."),
                res.markdown.index("Right column discussion begins"),
            )

    def test_inline_italic_span_small_baseline_and_overhang_stays_inline(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "reportlab_inline_italics.pdf"
            doc = pymupdf.open()
            pg = doc.new_page(width=612, height=792)

            # Simulate ReportLab spans where inline italics sit +2.2 pt lower in y and overhang slightly
            pg.insert_text((72.0, 120.0), "Expression analysis of ", fontsize=10.0, fontname="helv")
            pg.insert_text((174.0, 122.2), "Arabidopsis thaliana", fontsize=10.0, fontname="heit")
            pg.insert_text((266.0, 120.0), "roots under drought stress.", fontsize=10.0, fontname="helv")

            pg.insert_text((72.0, 146.0), "Comparison with", fontsize=10.0, fontname="helv")
            pg.insert_text((152.0, 148.0), "Cyanothece sp. ATCC 51142", fontsize=10.0, fontname="heit")
            pg.insert_text((284.0, 146.0), "nitrogenase cultures.", fontsize=10.0, fontname="helv")
            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            self.assertIn("Expression analysis of Arabidopsis thaliana roots under drought stress.", res.markdown)
            self.assertIn("Comparison with Cyanothece sp. ATCC 51142 nitrogenase cultures.", res.markdown)

    def test_overlapping_clipped_booktabs_dedup_nested_ten_col_grid_and_cell_lines(self):
        import pymupdf

        # Direct _normalize_cell_lines contract: preserve E-value hyphen, strip ordinary prose wrap hyphen
        self.assertEqual(self.digital._normalize_cell_lines(["E-", "value"]), "E-value")
        self.assertEqual(self.digital._normalize_cell_lines(["pro-", "cedure"]), "procedure")

        with TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "clipped_booktabs_and_nested_10col.pdf"
            doc = pymupdf.open()
            pg = doc.new_page(width=612, height=792)

            # 1) Booktabs Table 1 with overlapping duplicate clipped rules + heading 2.2. Experimental Design below
            for dy, x0, x1 in [
                (100.0, 60.0, 540.0),
                (120.0, 60.0, 540.0),
                (165.0, 60.0, 540.0),
                (102.0, 160.0, 545.0),
                (121.0, 160.0, 545.0),
                (166.0, 160.0, 545.0),
            ]:
                pg.draw_line((x0, dy), (x1, dy), width=0.8)
            pg.insert_text((65.0, 114.0), "Treatment", fontsize=9.0, fontname="hebo")
            pg.insert_text((210.0, 114.0), "Nitrogen", fontsize=9.0, fontname="hebo")
            pg.insert_text((360.0, 114.0), "Biomass", fontsize=9.0, fontname="hebo")
            pg.insert_text((65.0, 138.0), "Control", fontsize=9.0)
            pg.insert_text((210.0, 138.0), "0.00", fontsize=9.0)
            pg.insert_text((360.0, 138.0), "1.42", fontsize=9.0)
            pg.insert_text((65.0, 155.0), "Edited", fontsize=9.0)
            pg.insert_text((210.0, 155.0), "1.25", fontsize=9.0)
            pg.insert_text((360.0, 155.0), "2.18", fontsize=9.0)

            pg.insert_text((60.0, 188.0), "2.2. Experimental Design", fontsize=11.0, fontname="hebo")
            pg.insert_text((60.0, 206.0), "All plots were randomized in four blocks.", fontsize=9.5)

            # 2) Nested 10-column sub-grid inside outer 3-column shell (Table 7.15 layout)
            outer_xs = [50.0, 220.0, 390.0, 560.0]
            for x in outer_xs:
                pg.draw_line((x, 230.0), (x, 258.0), width=0.8)
            inner_xs = [50.0, 105.0, 155.0, 210.0, 260.0, 310.0, 360.0, 410.0, 460.0, 510.0, 560.0]
            for x in inner_xs:
                pg.draw_line((x, 258.0), (x, 365.0), width=0.8)
            for y in [230.0, 258.0, 290.0, 315.0, 340.0, 365.0]:
                pg.draw_line((50.0, y), (560.0, y), width=0.8)

            pg.insert_text((55.0, 248.0), "Table 7.15", fontsize=8.5, fontname="hebo")
            pg.insert_text((225.0, 248.0), "Emission Metrics", fontsize=8.5, fontname="hebo")
            pg.insert_text((395.0, 248.0), "AR6 Summary", fontsize=8.5, fontname="hebo")

            headers_10 = ["Species", "Lifetime", "RadEff", "GWP-20", "GWP-100", "GWP-500", "GTP-20", "GTP-50", "GTP-100", "CGTP-100"]
            row_ch4 = ["CH4-fossil", "11.8", "5.7e-4", "82.5", "29.8", "8.0", "132", "44", "13", "3520"]
            row_n2o = ["N2O", "109", "3.0e-3", "273", "273", "130", "290", "262", "233", "28800"]
            row_pfc = ["PFC-14", "50000", "9.9e-2", "5300", "7380", "10600", "5100", "6800", "9050", "910000"]
            for col_i, x0 in enumerate(inner_xs[:-1]):
                pg.insert_text((x0 + 3.0, 278.0), headers_10[col_i], fontsize=7.0, fontname="hebo")
                pg.insert_text((x0 + 3.0, 306.0), row_ch4[col_i], fontsize=7.0)
                pg.insert_text((x0 + 3.0, 331.0), row_n2o[col_i], fontsize=7.0)
                pg.insert_text((x0 + 3.0, 356.0), row_pfc[col_i], fontsize=7.0)

            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            # Duplicate booktabs table must not appear twice; heading 2.2 must remain intact
            self.assertEqual(res.markdown.count("| Control |"), 1)
            self.assertIn("2.2. Experimental Design", res.markdown)

            # Nested 10-col Table 7.15 must stay in one unified 10-column row (no 3+7 vertical split)
            md_lines = res.markdown.splitlines()
            ch4_row = next(ln for ln in md_lines if ln.startswith("|") and "CH4-fossil" in ln)
            pfc_row = next(ln for ln in md_lines if ln.startswith("|") and "PFC-14" in ln)
            self.assertIn("3520", ch4_row)
            self.assertIn("910000", pfc_row)

    def test_bold_reference_continuations_not_promoted_to_headings_and_stripped(self):
        import pymupdf
        from scripts.strip_references import strip_references

        with TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "bold_ref_continuations.pdf"
            doc = pymupdf.open()
            pg = doc.new_page(width=612, height=792)

            pg.insert_text((72.0, 80.0), "1. Introduction", fontsize=12.0, fontname="hebo")
            pg.insert_text(
                (72.0, 104.0),
                "Field trials across temperate barley stations showed elevated biomass yield.",
                fontsize=10.0,
            )
            pg.insert_text((72.0, 140.0), "References", fontsize=12.0, fontname="hebo")

            # Bibliography entries whose bold year/journal fragments previously promoted to "##" headings
            pg.insert_text((72.0, 166.0), "1. Smith A. Nitrogen assimilation in barley.", fontsize=9.5, fontname="helv")
            pg.insert_text((88.0, 190.0), "Biogeochem Cycles", fontsize=9.5, fontname="hebo")
            pg.insert_text((72.0, 214.0), "2. Doe B. Phosphate transporters in wheat.", fontsize=9.5, fontname="helv")
            pg.insert_text((88.0, 238.0), "2022, 48, 100-112.", fontsize=9.5, fontname="hebo")
            pg.insert_text((72.0, 262.0), "3. Lee C. Plastic-free nitrogen fixation.", fontsize=9.5, fontname="helv")
            pg.insert_text((88.0, 286.0), "Nat Plants 2023, 9, 412.", fontsize=9.5, fontname="hebo")
            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            self.assertNotIn("## Biogeochem Cycles", res.markdown)
            self.assertNotIn("## 2022, 48, 100-112.", res.markdown)

            stripped, removed_count = strip_references(res.markdown)
            self.assertGreater(removed_count, 0)
            self.assertIn("elevated biomass yield", stripped)
            self.assertNotIn("Biogeochem Cycles", stripped)
            self.assertNotIn("2022, 48, 100-112.", stripped)


class SampleCorpusNonMutationRegressionTests(unittest.TestCase):
    """Read-only non-mutating smoke regressions against local benchmark PDFs if present."""

    _SAMPLE_JSON = ROOT / "benchmarks" / "sandbox" / "liteparse_order_2026-12-06" / "sample.json"

    @classmethod
    def setUpClass(cls):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import json
        import digital_pdf_extractor  # noqa: E402

        cls.digital = digital_pdf_extractor
        cls.by_id = {}
        if cls._SAMPLE_JSON.exists():
            cls.by_id = {
                row["id"]: Path(row["pdf"])
                for row in json.loads(cls._SAMPLE_JSON.read_text(encoding="utf-8"))
                if Path(row["pdf"]).exists()
            }

    def test_sample_paper_03_04_05_06_08_regressions(self):
        if not {"paper_03", "paper_04", "paper_05", "paper_06", "paper_08"} <= set(self.by_id):
            self.skipTest("Local benchmark sample PDFs not present")

        res3 = self.digital.extract_pdf_local(self.by_id["paper_03"])
        self.assertEqual(res3.extraction_status, "unresolved")
        self.assertEqual(res3.usable_pages, 0)
        self.assertNotIn("weresearchingobserved", res3.markdown)

        res4 = self.digital.extract_pdf_local(self.by_id["paper_04"])
        self.assertNotIn("ACCEPTED MANUSCRIPT", res4.markdown)
        self.assertIn("Nucleases and deaminases in comparison", res4.markdown)

        res5 = self.digital.extract_pdf_local(self.by_id["paper_05"])
        p3 = res5.markdown.split("\n\n-----\n\n")[2]
        p4 = res5.markdown.split("\n\n-----\n\n")[3]
        self.assertEqual(p3.count("four distinct seasons"), 1)
        self.assertNotIn("FOR PEER REVIEW", p3)
        self.assertNotIn("~~", p3)
        self.assertIn("NAA = Dm × Nc (1)", p4)

        res6 = self.digital.extract_pdf_local(self.by_id["paper_06"])
        p3_6 = res6.markdown.split("\n\n-----\n\n")[2]
        vol_line = next(ln for ln in p3_6.splitlines() if ln.startswith("|") and "Phytovolatilization" in ln)
        self.assertIn("Eucalyptus globulus", vol_line)

        res8 = self.digital.extract_pdf_local(self.by_id["paper_08"])
        p15_8 = res8.markdown.split("\n\n-----\n\n")[14]
        self.assertIn("Table 3.", p15_8)
        self.assertIn("Arabidopsis", p15_8)


class ReferenceBoundaryAndBannerRegressionTests(unittest.TestCase):
    """Synthetic PDF + stripper regressions for running banners, hanging indents, and ref boundaries."""

    @classmethod
    def setUpClass(cls):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import digital_pdf_extractor  # noqa: E402
        from scripts.strip_references import strip_references  # noqa: E402

        cls.digital = digital_pdf_extractor
        cls.strip_references = staticmethod(strip_references)

    def test_cross_page_margin_banner_suppression_preserves_p1_badge_and_unique_top_prose(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "running_banners_and_top_prose.pdf"
            doc = pymupdf.open()
            pw, ph = 612.0, 792.0

            # Page 1: Review badge at y0 >= 0.11*ph (y0 ~ 100pt = 0.127*ph) must be kept
            p1 = doc.new_page(width=pw, height=ph)
            p1.insert_text((54.0, 112.0), "Review", fontsize=14.0, fontname="hebo")
            p1.insert_text((54.0, 140.0), "Engineered Symbiosis in Cereal Crops", fontsize=14.0, fontname="hebo")
            p1.insert_text(
                (54.0, 168.0),
                "Introductory synthesis of nitrogen fixation pathways across monocot hosts.",
                fontsize=10.0,
            )

            # Pages 2-4: 2-line running header below 0.055*ph (y1 > 43.6pt) + Review badge (~0.09*ph) + footer
            for pno in (2, 3, 4):
                pg = doc.new_page(width=pw, height=ph)
                pg.insert_text((54.0, 44.0), "P. Sharma", fontsize=8.5)
                pg.insert_text(
                    (220.0, 56.0),
                    "Environmental Technology & Innovation 25 (2022) 102182",
                    fontsize=8.5,
                )
                badge_x = 54.0 if pno % 2 == 1 else 495.0
                pg.insert_text((badge_x, 78.0), "Review", fontsize=13.5, fontname="hebo")
                if pno == 2:
                    # Unique top-of-page prose at y0 ~ 0.047*ph (y_base=46 -> y0~37pt, y1~48pt > 0.055*ph)
                    pg.insert_text(
                        (54.0, 46.0),
                        "%NF = (1 - atom% excess inoculated / atom% excess control) across wheat cultivars.",
                        fontsize=9.5,
                    )
                pg.insert_text(
                    (54.0, 130.0),
                    f"Page {pno} body discussion reports replicated greenhouse nitrogen uptake metrics.",
                    fontsize=10.0,
                )
                pg.insert_text((54.0, 728.0), f"Page {pno} of 4", fontsize=8.5)

            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            self.assertNotIn("P. Sharma", res.markdown)
            self.assertNotIn("Environmental Technology & Innovation 25 (2022) 102182", res.markdown)
            self.assertNotIn("Page 2 of 4", res.markdown)
            self.assertNotIn("Page 4 of 4", res.markdown)
            # Page 1 badge at y0 >= 0.11*ph stays once; pp.2-4 repeated Review badges are dropped
            self.assertEqual(res.markdown.count("Review"), 1)
            # Unique page-2 top prose at y0 ~ 0.047*ph is never clipped by a wider blind margin threshold
            self.assertIn("%NF = (1 - atom% excess inoculated / atom% excess control)", res.markdown)

    def test_paper_01_hanging_indent_and_paper_04_year_split_preserved_and_stripped(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "paper01_paper04_refs.pdf"
            doc = pymupdf.open()
            pw, ph = 612.0, 792.0

            p1 = doc.new_page(width=pw, height=ph)
            p1.insert_text((54.0, 80.0), "1. Results", fontsize=12.0, fontname="hebo")
            p1.insert_text(
                (54.0, 102.0),
                "Field inoculation with Klebsiella pneumoniae 342 enhanced nitrogen assimilation in wheat.",
                fontsize=10.0,
            )
            p1.insert_text((54.0, 130.0), "Table 1. Comparison of three wheat cultivars.", fontsize=9.5, fontname="hebo")
            for y in (144.0, 162.0, 198.0):
                p1.draw_line((54.0, y), (300.0, y), width=0.8)
            p1.insert_text((58.0, 156.0), "Cultivar", fontsize=8.5, fontname="hebo")
            p1.insert_text((180.0, 156.0), "Biomass", fontsize=8.5, fontname="hebo")
            p1.insert_text((58.0, 176.0), "Trenton", fontsize=8.5)
            p1.insert_text((180.0, 176.0), "4.12", fontsize=8.5)
            p1.insert_text((58.0, 190.0), "Russ", fontsize=8.5)
            p1.insert_text((180.0, 190.0), "2.05", fontsize=8.5)
            p1.insert_text((54.0, 212.0), "a Measurements were taken after 6 weeks of growth.", fontsize=8.0)

            p2 = doc.new_page(width=pw, height=ph)
            p2.insert_text((54.0, 80.0), "LITERATURE CITED", fontsize=12.0, fontname="hebo")
            p2.insert_text(
                (54.0, 104.0),
                "Boddey, R. M. 1995. Biological nitrogen fixation in sugar cane. Crit. Rev. Plant Sci. 14:263-279.",
                fontsize=9.0,
            )
            p2.insert_text(
                (54.0, 122.0),
                "Ladha, J. K., and P. M. Reddy. 2000. Quest for nitrogen fixation in rice. IRRI Press 12:45-60.",
                fontsize=9.0,
            )
            # paper_01 style: line 1 ends "." at x=54, wrapped continuation indented +9pt at x=63
            p2.insert_text(
                (54.0, 140.0),
                "Wu, P., G. Zhang, J. K. Ladha, S. R. McCouch, and N. Huang. 1995.",
                fontsize=9.0,
            )
            p2.insert_text(
                (63.0, 152.0),
                "Molecular-marker-facilitated investigation on the ability to stimulate N2 fixation in",
                fontsize=9.0,
            )
            p2.insert_text(
                (63.0, 164.0),
                "the rhizosphere by irrigated rice plants. Theor. Appl. Genetic. 91:1177-1183.",
                fontsize=9.0,
            )
            # paper_04 style: multi-line ALL-CAPS authors followed by "2024. Adenine..." at flush-left x=54
            p2.insert_text(
                (54.0, 182.0),
                "CHEN, L., HONG, M., LUAN, C., GAO, H., RU, G., GUO, X., ZHANG, D., ZHANG, S., LI, C.,",
                fontsize=9.0,
            )
            p2.insert_text(
                (54.0, 194.0),
                "WU, J., RANDOLPH, P. B., SOUSA, A. A., QU, C., ZHU, Y., LIU, D. R. & LI, D.",
                fontsize=9.0,
            )
            p2.insert_text(
                (54.0, 206.0),
                "2024. Adenine transversion editors enable precise, efficient A*T-to-C*G base editing",
                fontsize=9.0,
            )
            p2.insert_text(
                (54.0, 218.0),
                "in mammalian cells and embryos. Nat Biotechnol, 42, 638-650.",
                fontsize=9.0,
            )

            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            self.assertIn(
                "Wu, P., G. Zhang, J. K. Ladha, S. R. McCouch, and N. Huang. 1995. "
                "Molecular-marker-facilitated investigation on the ability to stimulate N2 fixation in "
                "the rhizosphere by irrigated rice plants. Theor. Appl. Genetic. 91:1177-1183.",
                res.markdown,
            )
            self.assertIn(
                "LI, D. 2024. Adenine transversion editors enable precise",
                res.markdown,
            )

            stripped, removed = self.strip_references(res.markdown)
            self.assertGreater(removed, 0)
            self.assertIn("Table 1. Comparison of three wheat cultivars.", stripped)
            self.assertIn("a Measurements were taken after 6 weeks of growth.", stripped)
            self.assertNotIn("Wu, P.", stripped)
            self.assertNotIn("91:1177-1183", stripped)
            self.assertNotIn("CHEN, L.", stripped)
            self.assertNotIn("2024. Adenine", stripped)

    def test_paper_06_heldout_01_hanging_indents_cross_page_in_refs_and_reset_before_figures_and_new_article(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "hanging_indents_and_post_bib.pdf"
            doc = pymupdf.open()
            pw, ph = 612.0, 792.0

            # Page 1: intro + References with paper_06 + heldout_01 hanging-indent entries
            p1 = doc.new_page(width=pw, height=ph)
            p1.insert_text((70.9, 84.0), "2. Results", fontsize=12.0, fontname="hebo")
            p1.insert_text(
                (70.9, 104.0),
                "Symbiotic nitrogen fixation requires coordinated GRAS transcription factor signaling.",
                fontsize=10.0,
            )
            p1.insert_text((70.9, 134.0), "References", fontsize=12.0, fontname="hebo")
            p1.insert_text(
                (70.9, 158.0),
                "Chen, L., Luo, S., Li, X., Wan, Y., Chen, J., Liu, C., 2014a. Interaction of Cd-hyperaccumulator",
                fontsize=9.0,
            )
            p1.insert_text(
                (106.9, 170.0),
                "Solanum nigrum L. on soil heavy metals uptake. Soil Biol. Biochem. 68, 300-308.",
                fontsize=9.0,
            )
            p1.insert_text(
                (70.9, 188.0),
                "Ortíz-Castro, R., Contreras-Cornejo, H.A., López-Bucio, J., 2009b. Plant Signal.",
                fontsize=9.0,
            )
            p1.insert_text(
                (106.9, 200.0),
                "Behav. 4 (8), 701-712.",
                fontsize=9.0,
            )
            # heldout_01 APA hanging-indent style: author line ends with "(2005)." at x=70.9, title indented at x=106.9
            p1.insert_text(
                (70.9, 218.0),
                "Kaló, P., Gleason, C., Edwards, A., Marsh, J., Mitra, R. M., Hirsch, S., . . . Oldroyd, G. E. D. (2005).",
                fontsize=9.0,
            )
            p1.insert_text(
                (106.9, 230.0),
                "Nodulation signaling in legumes requires NSP2, a member of the GRAS family of transcriptional regulators.",
                fontsize=9.0,
            )
            p1.insert_text(
                (106.9, 242.0),
                "Science, 308(5729), 1786-1789. doi:10.1126/science.1110951",
                fontsize=9.0,
            )
            p1.insert_text(
                (70.9, 260.0),
                "Karlo, M., Boschiero, C., Landerslev, K. G., Wen, J., Mysore, K. S., . . . de Bang, T. C. (2020).",
                fontsize=9.0,
            )
            p1.insert_text(
                (106.9, 272.0),
                "The CLE53-SUNN genetic pathway negatively regulates arbuscular mycorrhiza colonization.",
                fontsize=9.0,
            )
            p1.insert_text(
                (106.9, 284.0),
                "Journal of Experimental Botany, 71(16), 4972-4984. doi:10.1093/jxb/eraa193",
                fontsize=9.0,
            )

            # Page 2: flush-left single-line entries across page break (must stay separate) + APA entry
            p2 = doc.new_page(width=pw, height=ph)
            p2.insert_text(
                (70.9, 90.0),
                "Dwivedi, S., Kumar, R., 2019. Phytoremediation of cadmium by rhizosphere bacteria. Environ. Sci. 26, 100-112.",
                fontsize=9.0,
            )
            p2.insert_text(
                (70.9, 104.0),
                "Farid, M., Ali, S., 2020. Chelate-assisted phytoextraction in cereal crops. Chemosphere 240, 124900.",
                fontsize=9.0,
            )
            p2.insert_text(
                (70.9, 118.0),
                "Pervent, M., Lambert, I., Tauzin, M., Karouani, A., 2021. Systemic control of nodule number in legumes.",
                fontsize=9.0,
            )
            p2.insert_text(
                (106.9, 130.0),
                "Journal of Experimental Botany, 72(22), 7942-7956. doi:10.1093/jxb/erab349",
                fontsize=9.0,
            )

            # Page 3: post-bibliography Figure 1 + Table 1 + footnote + trailing new article
            p3 = doc.new_page(width=pw, height=ph)
            p3.insert_text(
                (70.9, 90.0),
                "Figure 1. Transition towards more sustainable nitrogen inputs in legume agriculture.",
                fontsize=9.5,
            )
            p3.insert_text(
                (70.9, 120.0),
                "Table 1. Molecular players involved in nitrate-regulated nodulation.",
                fontsize=9.5,
                fontname="hebo",
            )
            for y in (134.0, 152.0, 174.0):
                p3.draw_line((70.9, y), (420.0, y), width=0.8)
            p3.insert_text((76.0, 146.0), "Gene", fontsize=8.5, fontname="hebo")
            p3.insert_text((220.0, 146.0), "Species", fontsize=8.5, fontname="hebo")
            p3.insert_text((76.0, 166.0), "SUNN", fontsize=8.5)
            p3.insert_text((220.0, 166.0), "Medicago truncatula", fontsize=8.5)
            p3.insert_text(
                (70.9, 190.0),
                "Italics indicate that the candidate genes still need further validation.",
                fontsize=8.5,
            )
            p3.insert_text(
                (50.0, 230.0),
                "Cooperation of GGAs and AP-1 in Packaging MPRs at the Trans-Golgi Network",
                fontsize=14.0,
                fontname="hebo",
            )
            p3.insert_text(
                (70.9, 256.0),
                "The Golgi-localized adaptor proteins bind mannose phosphate receptors and mediate cargo sorting across membranes.",
                fontsize=10.0,
            )

            doc.save(pdf_path)
            doc.close()

            res = self.digital.extract_pdf_local(pdf_path)
            self.assertEqual(res.extraction_status, "clean")
            # Hanging indents stay attached to their own author lines (never detached onto Karlo, M.)
            self.assertIn(
                "Oldroyd, G. E. D. (2005). Nodulation signaling in legumes requires NSP2",
                res.markdown,
            )
            self.assertIn("Ortíz-Castro, R., Contreras-Cornejo, H.A., López-Bucio, J., 2009b. Plant Signal. Behav. 4 (8), 701-712.", res.markdown)
            # Flush-left single-line entries on continuation page stay separated on distinct blocks
            self.assertIn(
                "Dwivedi, S., Kumar, R., 2019. Phytoremediation of cadmium by rhizosphere bacteria. Environ. Sci. 26, 100-112.\n\n"
                "Farid, M., Ali, S., 2020.",
                res.markdown,
            )

            stripped, removed = self.strip_references(res.markdown)
            self.assertGreater(removed, 0)
            self.assertIn("Symbiotic nitrogen fixation requires coordinated GRAS", stripped)
            self.assertNotIn("Chen, L.", stripped)
            self.assertNotIn("Nodulation signaling in legumes requires NSP2", stripped)
            self.assertNotIn("Dwivedi, S.", stripped)
            self.assertNotIn("Pervent, M.", stripped)
            self.assertIn("Figure 1. Transition towards more sustainable nitrogen inputs", stripped)
            self.assertIn("Table 1. Molecular players involved in nitrate-regulated nodulation.", stripped)
            self.assertIn("Italics indicate that the candidate genes still need further validation.", stripped)
            self.assertIn("# Cooperation of GGAs and AP-1 in Packaging MPRs at the Trans-Golgi Network", stripped)
            self.assertIn("The Golgi-localized adaptor proteins bind mannose phosphate receptors", stripped)

    def test_paper_02_twocol_review_badge_and_heldout_04_reports_float_deferral_guard(self):
        import pymupdf

        with TemporaryDirectory() as tmpdir:
            # 1) paper_02 style: repeated Review badge (~0.09*ph) in 2-col bibliography must not bisect columns
            pdf2 = Path(tmpdir) / "paper02_twocol_review.pdf"
            doc2 = pymupdf.open()
            pw, ph = 612.0, 792.0
            for pno in (1, 2, 3):
                pg = doc2.new_page(width=pw, height=ph)
                badge_x = 54.0 if pno % 2 == 1 else 495.0
                if pno >= 2:
                    pg.insert_text((badge_x, 78.0), "Review", fontsize=13.5, fontname="hebo")
                else:
                    pg.insert_text((54.0, 112.0), "Review", fontsize=13.5, fontname="hebo")
                if pno < 3:
                    pg.insert_text((54.0, 145.0), f"Left column body paragraph on page {pno} discussing nitrogenase", fontsize=9.5)
                    pg.insert_text((54.0, 160.0), "clusters and autoregulate nodulation56 across cereal roots.", fontsize=9.5)
                    pg.insert_text((320.0, 145.0), f"Right column body paragraph on page {pno} quantifying", fontsize=9.5)
                    pg.insert_text((320.0, 160.0), "transgenic wheat nitrogen uptake efficiency.", fontsize=9.5)
                else:
                    pg.insert_text((54.0, 120.0), "REFERENCES", fontsize=11.0, fontname="hebo")
                    pg.insert_text((54.0, 144.0), "1. Alpha A. (2020) Plant Cell 32:10-20.", fontsize=9.0)
                    pg.insert_text((54.0, 160.0), "2. Beta B. (2021) Nature Plants 7:30-40.", fontsize=9.0)
                    pg.insert_text((320.0, 144.0), "3. Gamma C. (2022) Science 375:50-60.", fontsize=9.0)
                    pg.insert_text((320.0, 160.0), "4. Delta D. (2023) Cell Host Microbe 31:70-80.", fontsize=9.0)
            # Ensure >=3 pages have Review at top margin (p.2, p.3 + p.4)
            p4 = doc2.new_page(width=pw, height=ph)
            p4.insert_text((495.0, 78.0), "Review", fontsize=13.5, fontname="hebo")
            p4.insert_text((54.0, 120.0), "5. Epsilon E. (2024) Mol Plant 17:90-100.", fontsize=9.0)
            p4.insert_text((54.0, 136.0), "6. Zeta F. (2025) Nat Biotechnol 43:110-120.", fontsize=9.0)
            doc2.save(pdf2)
            doc2.close()

            res2 = self.digital.extract_pdf_local(pdf2)
            self.assertEqual(res2.extraction_status, "clean")
            self.assertEqual(res2.markdown.count("Review"), 1)
            stripped2, removed2 = self.strip_references(res2.markdown)
            self.assertGreater(removed2, 0)
            self.assertNotIn("1. Alpha A.", stripped2)
            self.assertNotIn("3. Gamma C.", stripped2)
            self.assertNotIn("6. Zeta F.", stripped2)
            self.assertIn("autoregulate nodulation56", stripped2)

            # 2) heldout_04 style: repeated "R E P O R T S" suppressed across 3 pages; Case 1 float deferral
            # must NOT inject a left-column table before a broken right-column clause without terminal punct.
            pdf4 = Path(tmpdir) / "heldout04_reports_float.pdf"
            doc4 = pymupdf.open()
            for pno in (1, 2, 3):
                pg = doc4.new_page(width=pw, height=ph)
                pg.insert_text((220.0, 60.0), "R E P O R T S", fontsize=11.0, fontname="hebo")
                if pno < 3:
                    pg.insert_text((54.0, 120.0), f"Left column analysis on page {pno} of FeMo-cofactor density.", fontsize=9.5)
                    pg.insert_text((320.0, 120.0), f"Right column discussion on page {pno} of MoFe-protein crystal.", fontsize=9.5)
                else:
                    pg.insert_text((54.0, 110.0), "Observed electron density at the center", fontsize=9.5)
                    pg.insert_text((54.0, 124.0), "of the cofactor remains", fontsize=9.5)  # no terminal punct
                    pg.insert_text((54.0, 155.0), "Table 1. Refinement statistics.", fontsize=9.0, fontname="hebo")
                    for y in (168.0, 184.0, 212.0):
                        pg.draw_line((54.0, y), (260.0, y), width=0.8)
                    pg.insert_text((58.0, 179.0), "Shell", fontsize=8.5, fontname="hebo")
                    pg.insert_text((160.0, 179.0), "Rwork", fontsize=8.5, fontname="hebo")
                    pg.insert_text((58.0, 200.0), "1.55 A", fontsize=8.5)
                    pg.insert_text((160.0, 200.0), "0.142", fontsize=8.5)
                    # Right column starts lowercase AND lacks terminal punct -> Case 1 must NOT split it
                    pg.insert_text((320.0, 110.0), "negative for all resolutions beyond", fontsize=9.5)
            doc4.save(pdf4)
            doc4.close()

            res4 = self.digital.extract_pdf_local(pdf4)
            self.assertEqual(res4.extraction_status, "clean")
            self.assertNotIn("R E P O R T S", res4.markdown)
            p3_4 = res4.markdown.split("\n\n-----\n\n")[2]
            self.assertLess(p3_4.index("Table 1. Refinement statistics."), p3_4.index("negative for all resolutions beyond"))
