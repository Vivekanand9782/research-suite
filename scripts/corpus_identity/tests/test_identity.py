"""Tests for the corpus-identity pipeline.

Run with the workspace virtualenv, which carries pytest:

    cd /Users/vivekanandsirohi/Desktop/antigravity
    .venv/bin/python -m pytest scripts/corpus_identity/tests -q

Every case below is derived from a real failure observed while building the
pipeline on the live corpus, so the suite doubles as the record of what the
scoring rules are protecting against.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from corpus_identity.manifest import (
    IdentityGate,
    _query_corroborated,
    assign_canonical,
    is_queryable_title,
    plan_queries,
    Row,
)
from corpus_identity.probe import ProbeRecord, enrich_from_metadata_index
from corpus_identity.resolve import (
    CONFIRM_THRESHOLD,
    RateGovernor,
    ResolutionCache,
    judge,
    normalise_record,
    query_key,
)
from corpus_identity.titles import (
    TitleCandidate,
    clean_registry_title,
    extract_title_candidates,
    filename_title_from_slug,
    is_nonlatin,
    title_similarity,
)


# --------------------------------------------------------------------------- #
# Title similarity
# --------------------------------------------------------------------------- #
def test_identical_titles_score_one():
    title = "Combinatorial design of gene clusters"
    assert title_similarity(title, title) == pytest.approx(1.0)


def test_truncated_subtitle_still_matches():
    # PDF extraction routinely drops a subtitle the registry carries in full.
    body = "Boosting CRISPR/Cas9 multiplex editing capability with"
    registry = "Boosting CRISPR/Cas9 multiplex editing capability with the endogenous tRNA-processing system"
    assert title_similarity(body, registry) >= CONFIRM_THRESHOLD


def test_unrelated_titles_score_low():
    body = "Radical SAM-Dependent Carbon Insertion into the Nitrogenase M-Cluster"
    registry = "Sedlin Controls the ER Export of Procollagen by Regulating the Sar1 Cycle"
    assert title_similarity(body, registry) < 0.45


def test_greek_letters_do_not_disable_comparison():
    # beta-carotene titles are Latin prose with a Greek symbol; treating them as
    # script-incompatible silently skipped ~190 real comparisons on this corpus.
    a = "Inheritance of β-carotene concentration in durum wheat"
    b = "Inheritance of beta-carotene concentration in durum wheat"
    score = title_similarity(a, b)
    assert score is not None and score > 0.8


def test_cyrillic_titles_are_not_scored():
    assert is_nonlatin("РОЛЬ ФИТОГОРМОНОВ В КОНТРОЛЕ РАЗВИТИЯ") is True
    assert title_similarity("РОЛЬ ФИТОГОРМОНОВ", "ROLE OF PHYTOHORMONES") is None


def test_page_paragraph_swallowing_title_tokens_does_not_confirm():
    """A body-paragraph candidate whose token set contains a registry title's
    vocabulary is a swallow, not a title match (measured: an arXiv intro line
    outranked "Attention Is All You Need" and confirmed a Springer chapter)."""
    from corpus_identity.lookup import _confirm_search_hit

    page = ("Introduction Recurrent neural networks, long short-term memory [13] "
            "and gated recurrent [7] neural networks, mostly gated recurrent neural "
            "networks, have reached state of the art performance in many tasks")
    chapter = "Recurrent, Long Short-Term Memory, and Gated Recurrent Unit Neural Networks"
    # Similarity alone saturates on the swallow; the search-hit gate refuses it.
    assert title_similarity(page, chapter) >= CONFIRM_THRESHOLD
    assert not _confirm_search_hit(page, {"title": chapter})


def test_search_hit_gate_accepts_truncated_and_exact_titles():
    from corpus_identity.lookup import _confirm_search_hit

    exact = "Attention Is All You Need"
    assert _confirm_search_hit(exact, {"title": exact})
    truncated = "Boosting CRISPR/Cas9 multiplex editing capability with"
    registry = ("Boosting CRISPR/Cas9 multiplex editing capability with "
                "the endogenous tRNA-processing system")
    assert _confirm_search_hit(truncated, {"title": registry})


def test_truncated_page_title_still_rescued_by_containment():
    """The legitimate containment direction: the file's title is a prefix of
    the registry's longer title."""
    page = "Attention Is All You Need Transformer"
    registry = "Attention Is All You Need"
    assert title_similarity(page, registry) >= CONFIRM_THRESHOLD


def test_accented_latin_is_not_nonlatin():
    assert is_nonlatin("Efecto del estrés hídrico en la fotosíntesis") is False


# --------------------------------------------------------------------------- #
# Registry title cleaning
# --------------------------------------------------------------------------- #
def test_registry_title_html_is_stripped():
    raw = "<scp>LYR</scp>\n                    3, a high-affinity\n                    <scp>LCO</scp>"
    cleaned = clean_registry_title(raw)
    assert "<" not in cleaned and "\n" not in cleaned
    assert cleaned.startswith("LYR 3")


def test_registry_title_html_tags_do_not_depress_similarity():
    raw = "Morphogenic Regulators\n <i>Baby boom</i>\n and <i>Wuschel</i>"
    body = "Morphogenic Regulators Baby boom and Wuschel"
    assert title_similarity(clean_registry_title(raw), body) > 0.9


# --------------------------------------------------------------------------- #
# Title-page extraction
# --------------------------------------------------------------------------- #
def test_heading_title_is_found():
    text = "## Recombining dormancy and white seed color\n\n## R. M. DE PAUW\n\nBody text."
    cands = extract_title_candidates(text)
    assert cands[0].text == "Recombining dormancy and white seed color"


def test_journal_name_heading_does_not_hide_the_real_title():
    # A PDF page header renders the journal title exactly like an article title.
    text = (
        "## Plant Science\n\n"
        "QTL mapping for lignin content and monomeric composition in maize\n\n"
        "Abstract\n\nWe studied lignin.\n"
    )
    cands = extract_title_candidates(text)
    texts = [c.text for c in cands]
    assert "QTL mapping for lignin content and monomeric composition in maize" in texts


def test_title_split_across_headings_is_merged():
    # Annual Reviews layouts break the title over three short headings.
    text = "## Biosynthesis of the\n\n## Iron-Molybdenum\n\n## Cofactor of Nitrogenase\n\nText."
    cands = extract_title_candidates(text)
    assert any(
        c.text == "Biosynthesis of the Iron-Molybdenum Cofactor of Nitrogenase" for c in cands
    )


def test_doi_stamp_line_is_not_a_title():
    text = "**DOI:** 10.4141/cjps83-074 <!-- backfilled -->\n\n## Wheat and dormancy\n"
    cands = extract_title_candidates(text)
    assert all("10.4141" not in c.text for c in cands)


def test_repository_html_table_title_is_extracted():
    text = (
        "## OKKAIDO UNIVERSITY\n\n"
        "Site-directed mutagenesis by biolistic transformation\n\n"
        "<table>\n<tr><th>Title</th><th>mutations in a targeted locus in soybean "
        "somatic embryos</th></tr>\n<tr><td>Author(s)</td><td>Adachi, Kohei</td></tr>\n</table>\n"
    )
    cands = extract_title_candidates(text)
    joined = " ".join(c.text for c in cands)
    assert "mutations in a targeted locus" in joined


def test_reviewer_furniture_is_not_title_like():
    text = (
        "Nature Communications thanks Mika Tarkka and the other, anonymous, reviewer(s) "
        "for their contribution\n"
    )
    cands = extract_title_candidates(text)
    assert all(c.plausibility == "low" for c in cands)


def test_empty_file_yields_no_candidates():
    assert extract_title_candidates("") == []


# --------------------------------------------------------------------------- #
# Filename identity
# --------------------------------------------------------------------------- #
def test_filename_title_recovered_for_curated_names():
    assert filename_title_from_slug("Barriere_2008_qtl_mapping_for_lignin_content") == (
        "qtl mapping for lignin content"
    )


def test_filename_title_absent_for_request_keys():
    assert filename_title_from_slug("jit_dbt_2022") == ""
    assert filename_title_from_slug("xie_2015") == ""


# --------------------------------------------------------------------------- #
# Verdicts
# --------------------------------------------------------------------------- #
def _cands(*texts):
    return [TitleCandidate(t, "heading", i, "high") for i, t in enumerate(texts)]


def _registry(title, doi="10.1/x", year=2014, journal="", authors=None):
    return {
        "doi": doi,
        "title": title,
        "journal": journal,
        "year": year,
        "authors": authors or [],
        "notfound": False,
    }


def test_matching_title_verifies():
    v = judge(
        _cands("Functional optimization of gene clusters by combinatorial design"),
        _registry("Functional optimization of gene clusters by combinatorial design"),
        slug="Smanski_2014_functional_optimization",
        slug_year=2014,
    )
    assert v.identity == "verified"
    assert v.servable is True


def test_body_agrees_with_filename_but_not_doi_is_a_conflict():
    # Observed: a file named for Wiig 2012 whose DOI resolves to an unrelated paper.
    v = judge(
        _cands("Radical SAM-Dependent Carbon Insertion into the Nitrogenase M-Cluster"),
        _registry("Sedlin Controls the ER Export of Procollagen by Regulating the Sar1 Cycle"),
        slug="Wiig_2012_Radical_SAM-Dependent_Carbon_Insertion_into_the_Nitrogenase",
        slug_year=2012,
    )
    assert v.identity == "conflict"
    assert v.conflict_kind == "doi_mismatch"
    assert v.servable is False


def test_unusable_registry_title_is_ambiguous_not_a_conflict():
    # Some Crossref deposits carry "Abstract" in the title field.
    v = judge(
        _cands("Plants regenerated from tissue culture contain stable epigenome changes in rice"),
        _registry("Abstract"),
        slug="Hume_Stroud_2013_Plants_regenerated_from_tissue_culture",
        slug_year=2013,
    )
    assert v.identity == "ambiguous"
    assert v.conflict_kind == "registry_title_unusable"


def test_no_extractable_title_is_unverified_not_a_conflict():
    v = judge([], _registry("Some real paper title about wheat genetics"), slug="unknown_2024_x")
    assert v.identity == "unverified"


def test_body_only_disagreement_is_a_suspicion_by_default():
    # Extraction failure and a wrong body are indistinguishable without a second
    # source, so the default verdict is review, never condemnation.
    v = judge(
        _cands("A completely different article about nitrogenase assembly"),
        _registry("Genome editing in wheat using viral replicons"),
        slug="Liang_2024_genome_editing_in_wheat_using_viral_replicons",
        slug_year=2024,
    )
    assert v.identity == "ambiguous"
    assert v.conflict_kind == "suspected_body_mismatch"
    assert v.servable is False


def test_body_only_condemnation_available_when_explicitly_enabled():
    v = judge(
        _cands("A completely different article about nitrogenase assembly"),
        _registry("Genome editing in wheat using viral replicons"),
        slug="Liang_2024_genome_editing_in_wheat_using_viral_replicons",
        slug_year=2024,
        allow_body_only_conflict=True,
    )
    assert v.identity == "conflict"


def test_version_of_record_preprint_doi_is_not_a_mismatch():
    # bioRxiv banner and the published DOI both appear; the title still agrees.
    v = judge(
        _cands("Plant genome editing with CRISPR-Cas12a in wheat"),
        _registry("Plant genome editing with CRISPR-Cas12a in wheat", doi="10.1038/s41467-023-1"),
        slug="Zhang_2023_plant_genome_editing",
        slug_year=2023,
    )
    assert v.identity == "verified"


def test_year_disagreement_does_not_block_confirmation():
    v = judge(
        _cands("A title that definitely matches the registry record exactly"),
        _registry("A title that definitely matches the registry record exactly", year=2016),
        slug="Author_2015_a_title_that_definitely_matches",
        slug_year=2015,
    )
    assert v.identity == "verified"
    assert "year" in v.detail.lower() or v.detail == ""


# --------------------------------------------------------------------------- #
# Stage-3 corroboration of title-search hits
# --------------------------------------------------------------------------- #
def test_query_hit_needs_independent_corroboration():
    record = ProbeRecord(file="a.md", slug="Smith_2019_wheat_dormancy_and_germination", size_bytes=10)
    registry = {"title": "Wheat dormancy and germination", "authors": ["Smith J"], "year": 2019}
    ok, reason = _query_corroborated(record, registry)
    assert ok, reason


def test_query_hit_rejected_when_author_disagrees():
    record = ProbeRecord(file="a.md", slug="Jones_2019_wheat_dormancy_and_germination", size_bytes=10)
    registry = {"title": "Wheat dormancy and germination", "authors": ["Smith J"], "year": 2019}
    ok, _ = _query_corroborated(record, registry)
    assert ok is False


def test_query_title_quality_filter():
    assert is_queryable_title("Development of a Csy4-processed guide RNA delivery system") is True
    assert is_queryable_title("Presented To:- Dr. Usha Nara") is False
    assert is_queryable_title("Definition: an indicator host is a plant") is False
    assert is_queryable_title("short title") is False


# --------------------------------------------------------------------------- #
# Caching
# --------------------------------------------------------------------------- #
def test_cache_merges_inputs_and_marks_fresh(tmp_path: Path):
    first = tmp_path / "a.json"
    first.write_text(json.dumps({"10.1/abc": {"title": "Old Title", "notfound": False}}))
    out = tmp_path / "b.json"
    cache = ResolutionCache(inputs=(first,), output=out)
    assert cache.get("10.1/abc")["title"] == "Old Title"
    assert cache.fresh_this_run == set()
    cache.put("10.1/new", normalise_record({"title": "New"}, "10.1/new"))
    assert cache.fresh_this_run == {"10.1/new"}
    cache.flush()
    assert "10.1/new" in json.loads(out.read_text())


def test_notfound_record_is_not_usable():
    assert ResolutionCache.is_usable({"title": "", "notfound": True}) is False
    assert ResolutionCache.is_usable({"title": "A real title", "notfound": False}) is True


def test_query_keys_are_stable():
    assert query_key("Wheat  Dormancy!") == query_key("wheat dormancy")


# --------------------------------------------------------------------------- #
# Grouping and canonical copies
# --------------------------------------------------------------------------- #
def test_canonical_copy_prefers_verified_then_size():
    rows = [
        Row(file="b_dup.md", slug="b", size_bytes=900, identity="verified", work_id="doi:10.1/x"),
        Row(file="a_dup.md", slug="a", size_bytes=500, identity="verified", work_id="doi:10.1/x"),
        Row(file="c_bad.md", slug="c", size_bytes=5000, identity="conflict", work_id="doi:10.1/x"),
    ]
    assign_canonical(rows)
    by_file = {row.file: row for row in rows}
    assert by_file["b_dup.md"].canonical_copy_of is None  # largest verified copy wins
    assert by_file["a_dup.md"].canonical_copy_of == "b_dup.md"
    assert by_file["c_bad.md"].canonical_copy_of == "b_dup.md"


def test_singleton_group_has_no_canonical_parent():
    rows = [Row(file="only.md", slug="only", size_bytes=10, identity="verified", work_id="doi:1")]
    assign_canonical(rows)
    assert rows[0].canonical_copy_of is None


# --------------------------------------------------------------------------- #
# Retrieval gate
# --------------------------------------------------------------------------- #
def _gate():
    manifest = {
        "files": {
            "good.md": {"identity": "verified", "servable": True, "verified_via": "cache"},
            "bad.md": {
                "identity": "conflict",
                "servable": False,
                "conflict_kind": "doi_mismatch",
                "detail": "wrong body",
            },
        }
    }
    return IdentityGate(manifest, strict=True)


def test_gate_serves_verified_and_refuses_conflict():
    gate = _gate()
    assert gate.is_servable("good.md") is True
    assert gate.is_servable("bad.md") is False
    assert gate.is_servable("raw/papers/bad.md") is False  # resolved by basename


def test_gate_fails_closed_for_unknown_files():
    gate = _gate()
    assert gate.is_servable("never_probed.md") is False
    assert gate.is_servable("never_probed.md", ) is False
    permissive = IdentityGate({"files": {}}, strict=False)
    assert permissive.is_servable("never_probed.md") is True


def test_gate_filter_drops_blocked_paths():
    gate = _gate()
    assert gate.filter_paths(["good.md", "bad.md"]) == ["good.md"]


# --------------------------------------------------------------------------- #
# Pacing
# --------------------------------------------------------------------------- #
def test_rate_governor_stays_within_bounds():
    gov = RateGovernor(interval=0.75)
    for _ in range(500):
        gov.on_success()
    assert gov.interval >= gov.FLOOR
    for _ in range(100):
        gov.on_throttle()
    assert gov.interval <= gov.CEILING


# --------------------------------------------------------------------------- #
# Metadata-index enrichment
# --------------------------------------------------------------------------- #
def test_enrichment_does_not_overwrite_a_masthead_doi(monkeypatch, tmp_path):
    from corpus_identity import probe as probe_module

    db = tmp_path / "raw" / "raw_passage_index.sqlite3"
    db.parent.mkdir(parents=True)
    import sqlite3

    con = sqlite3.connect(db)
    con.execute("CREATE TABLE paper_metadata (slug TEXT, doi TEXT, source_method TEXT)")
    con.executemany(
        "INSERT INTO paper_metadata VALUES (?,?,?)",
        [("has_doi", "10.9/index", "restored"), ("no_doi", "10.9/other", "restored")],
    )
    con.commit()
    con.close()

    monkeypatch.setattr(probe_module, "RESEARCH_WIKI", tmp_path)
    records = [
        ProbeRecord(file="has_doi.md", slug="has_doi", size_bytes=1, asserted_doi="10.1/masthead",
                    asserted_doi_source="masthead"),
        ProbeRecord(file="no_doi.md", slug="no_doi", size_bytes=1),
    ]
    added = enrich_from_metadata_index(records)
    assert added == 1
    assert records[0].asserted_doi == "10.1/masthead"  # untouched
    assert records[1].asserted_doi == "10.9/other"
    assert records[1].asserted_doi_source == "metadata_index"


def test_plan_queries_deduplicates_identical_titles():
    text = "## Wheat grain dormancy and preharvest sprouting resistance mechanisms\n"
    from corpus_identity.titles import extract_title_candidates

    cands = extract_title_candidates(text)
    a = ProbeRecord(file="a.md", slug="Alpha_2019_wheat_dormancy", size_bytes=1,
                    title_candidates=[c.__dict__ for c in cands])
    b = ProbeRecord(file="b.md", slug="Beta_2019_wheat_dormancy_copy", size_bytes=1,
                    title_candidates=[c.__dict__ for c in cands])
    plan = plan_queries([a, b])
    assert len(plan) == 1


# --------------------------------------------------------------------------- #
# Confirmation confidence
# --------------------------------------------------------------------------- #
def test_exact_match_confirms_with_high_confidence():
    v = judge(
        _cands("Functional optimization of gene clusters by combinatorial design"),
        _registry("Functional optimization of gene clusters by combinatorial design"),
        slug="Smanski_2014_functional_optimization",
        slug_year=2014,
    )
    assert v.identity == "verified"
    assert v.confidence == "high"


def test_shared_vocabulary_match_is_confirmed_but_provisional():
    # Observed: a file holding the Plant Signaling & Behavior commentary by Albert
    # & Felix, whose masthead DOI belongs to their JBC paper on the same topic.
    # Title alone cannot separate them, so the match is kept and flagged.
    body = "Chimeric receptors of the Arabidopsis thaliana pattern recognition receptors EFR and FLS2"
    registry = (
        "Arabidopsis thaliana Pattern Recognition Receptors for Bacterial Elongation "
        "Factor Tu and Flagellin Can Be Combined to Form Functional Chimeric Receptors"
    )
    v = judge(_cands(body), _registry(registry), slug="albert_2010_chimeric_receptors", slug_year=2010)
    assert v.identity == "verified"
    assert v.confidence == "provisional"
    assert v.title_containment is not None and v.title_containment < 0.92


def test_title_match_metrics_exposes_both_components():
    from corpus_identity.titles import title_match_metrics

    ratio, containment = title_match_metrics(
        "Boosting CRISPR/Cas9 multiplex editing capability with",
        "Boosting CRISPR/Cas9 multiplex editing capability with the endogenous tRNA-processing system",
    )
    assert containment == pytest.approx(1.0)
    assert ratio is not None and ratio < containment


# --------------------------------------------------------------------------- #
# Stage 5 - PDF tier
# --------------------------------------------------------------------------- #
def test_pdf_tier_extracts_title_and_doi_from_real_pdfs():
    # Asserted over a handful of real PDFs rather than one arbitrary file: not
    # every publisher PDF prints a DOI, but the extractor must find titles, and
    # must find DOIs where they exist.
    from corpus_identity.pdf_tier import find_companion_pdfs, probe_pdf

    mapping = find_companion_pdfs()
    if not mapping:
        pytest.skip("no source PDFs available in this checkout")

    findings = [probe_pdf(pdf) for pdf in list(mapping.values())[:6]]
    assert all(f.pages > 0 for f in findings)
    assert all(f.tier in {"5a", "5b", "5c"} for f in findings)
    text_layer = [f for f in findings if f.tier == "5a"]
    assert text_layer, "at least one sampled PDF should expose a text layer"
    assert all(f.title_candidates for f in text_layer)
    assert any(f.doi.startswith("10.") for f in text_layer)


def test_pdf_tier_reports_unavailability_rather_than_guessing(tmp_path):
    from corpus_identity.pdf_tier import run_pdf_tier

    findings = run_pdf_tier(["no_such_paper_stem.md"], tmp_path)
    finding = findings["no_such_paper_stem.md"]
    assert finding.tier == "none"
    assert "not retained" in finding.unavailable_reason


def test_pdf_findings_update_the_manifest_and_regroup(tmp_path):
    from corpus_identity.pdf_tier import PdfFinding, apply_findings_to_manifest

    manifest = {
        "files": {
            "a.md": {"identity": "ambiguous", "servable": False, "slug": "a", "work_id": "file:a"},
        },
        "summary": {},
    }
    findings = {
        "a.md": PdfFinding(
            file="a.md",
            pdf="/tmp/a.pdf",
            tier="5a",
            doi="10.1/x",
            title_candidates=[
                {"text": "Genome editing in wheat using viral replicons", "method": "pdf_fontsize",
                 "line_no": 0, "plausibility": "high"},
            ],
        )
    }

    class _Cache:
        fresh_this_run: set = set()

        def get(self, key):
            if key == "10.1/x":
                return {
                    "doi": "10.1/x",
                    "title": "Genome editing in wheat using viral replicons",
                    "journal": "Nature Plants",
                    "year": 2024,
                    "authors": ["Liang J"],
                    "notfound": False,
                }
            return None

    updated = apply_findings_to_manifest(manifest, findings, _Cache())
    row = updated["files"]["a.md"]
    assert row["identity"] == "verified"
    assert row["servable"] is True
    assert row["verified_via"] == "pdf_text_layer"
    assert row["sample"] if "sample" in row else True
    assert updated["summary"]["pdf_tier_applied"] == 1


# --------------------------------------------------------------------------- #
# Multi-word author corroboration
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "slug,stored,expected",
    [
        ("Nancy_A_Fujishige_2006_x", "Fujishige NA", True),
        ("Simon_B_Hansen_2024_x", "Hansen SB", True),
        ("Takanori_Okamoto_2025_x", "Okamoto T", True),
        ("Miyata_2023_x", "Miyata T", True),
        ("Jones_2019_x", "Smith J", False),
    ],
)
def test_query_corroboration_handles_multiword_author_slugs(slug, stored, expected):
    record = ProbeRecord(file="a.md", slug=slug, size_bytes=1)
    ok, _ = _query_corroborated(record, {"title": "t", "authors": [stored], "year": 2019})
    assert ok is expected


def test_conflict_is_not_grouped_under_the_doi_it_disputes():
    from corpus_identity.manifest import _work_id

    conflict = Row(
        file="wrong_body.md",
        slug="wrong_body",
        size_bytes=10,
        identity="conflict",
        asserted_doi="10.1/other-paper",
        registry_doi="10.1/other-paper",
        file_title_text="Combinatorial designs and tournament schemes",
    )
    good = Row(
        file="right_body.md",
        slug="right_body",
        size_bytes=10,
        identity="verified",
        asserted_doi="10.1/other-paper",
        registry_doi="10.1/other-paper",
    )
    assert _work_id(conflict) != _work_id(good)
    assert _work_id(conflict).startswith("title:")


# --------------------------------------------------------------------------- #
# Version-of-record upgrade (lookup.py)
# --------------------------------------------------------------------------- #
def _openalex_work(doi: str, title: str, locations: list[str], work_type: str = "article") -> dict:
    """Shape the bits of an OpenAlex work record the upgrade decision reads."""
    return {
        "doi": f"https://doi.org/{doi}",
        "title": title,
        "type": work_type,
        "publication_year": 2020,
        "locations": [{"landing_page_url": f"https://doi.org/{loc}"} for loc in locations],
        "authorships": [],
    }


def _page_cands(*texts):
    return [TitleCandidate(t, "pdf_size_12", i, "high") for i, t in enumerate(texts)]


def test_vor_upgrade_debernardi_shape():
    # T06: bioRxiv preprint merged into the Nature Biotechnology version of
    # record. The reprint legitimately rewrote the title (measured similarity
    # ~0.43-0.57), so the check must be a sanity floor, not the confirm band.
    from corpus_identity.lookup import vor_doi_for

    work = _openalex_work(
        "10.1038/s41587-020-0703-0",
        "A GRF-GIF chimeric protein improves the regeneration efficiency of transgenic plants",
        ["10.1038/s41587-020-0703-0", "10.1101/2020.08.23.263905"],
    )
    cands = _page_cands(
        "A chimera including a GROWTH-REGULATING FACTOR (GRF) and its cofactor "
        "GRF-INTERACTING FACTOR (GIF) increases transgenic plant regeneration efficiency"
    )
    assert vor_doi_for("10.1101/2020.08.23.263905", work, cands) == "10.1038/s41587-020-0703-0"


def test_vor_upgrade_ramirez_shape():
    # T08: bioRxiv preprint merged into the eLife version of record; here the
    # reprint only truncated the subtitle, so the title check is strong too.
    from corpus_identity.lookup import vor_doi_for

    work = _openalex_work(
        "10.7554/elife.61701",
        "The genetic architecture of host response reveals the importance of arbuscular mycorrhizae",
        ["10.7554/elife.61701", "10.1101/2020.07.06.190223"],
    )
    cands = _page_cands(
        "The genetic architecture of host response reveals the importance of "
        "arbuscular mycorrhizae to maize cultivation"
    )
    assert vor_doi_for("10.1101/2020.07.06.190223", work, cands) == "10.7554/elife.61701"


def test_vor_no_upgrade_when_no_published_version():
    # T07: bioRxiv-only record - OpenAlex knows the DOI but its canonical DOI is
    # the same preprint, so there is nothing to upgrade to.
    from corpus_identity.lookup import vor_doi_for

    work = _openalex_work(
        "10.64898/2026.05.31.728964",
        "The demonstration of a single origin for nodule evolution, with nodule "
        "engineering in a non-nodulating species",
        ["10.64898/2026.05.31.728964"],
        work_type="preprint",
    )
    cands = _page_cands(
        "The demonstration of a single origin for nodule evolution, with nodule "
        "engineering in a non-nodulating species"
    )
    assert vor_doi_for("10.64898/2026.05.31.728964", work, cands) == ""


def test_vor_no_upgrade_when_locations_do_not_carry_the_preprint():
    # A work that names a different DOI without listing the queried one is a
    # different entity, not a merge.
    from corpus_identity.lookup import vor_doi_for

    work = _openalex_work(
        "10.9999/different.work",
        "A chimera including a GROWTH-REGULATING FACTOR and its cofactor",
        ["10.9999/different.work"],
    )
    cands = _page_cands("A chimera including a GROWTH-REGULATING FACTOR and its cofactor GIF")
    assert vor_doi_for("10.1101/2020.08.23.263905", work, cands) == ""


def test_vor_no_upgrade_on_unrelated_merged_title():
    # The merge must still look like the same work: an unrelated canonical title
    # means OpenAlex miskeyed the record.
    from corpus_identity.lookup import vor_doi_for

    work = _openalex_work(
        "10.9999/other",
        "Sedlin Controls the ER Export of Procollagen by Regulating the Sar1 Cycle",
        ["10.9999/other", "10.1101/2020.08.23.263905"],
    )
    cands = _page_cands(
        "A chimera including a GROWTH-REGULATING FACTOR (GRF) and its cofactor GIF"
    )
    assert vor_doi_for("10.1101/2020.08.23.263905", work, cands) == ""


def test_vor_no_upgrade_when_openalex_does_not_know_the_work():
    from corpus_identity.lookup import vor_doi_for

    assert vor_doi_for("10.1101/2020.08.23.263905", None, _page_cands("Any title at all")) == ""


# --------------------------------------------------------------------------- #
# Version-of-record adjudication (manifest.py) - corpus-side use of the link
# --------------------------------------------------------------------------- #
def _probe_with_title(text: str, doi: str) -> ProbeRecord:
    rec = ProbeRecord(file="a.md", slug="Author_2020_something", size_bytes=1, asserted_doi=doi)
    rec.title_candidates = [{"text": text, "method": "test", "line_no": 0, "plausibility": "high"}]
    rec.file_title_text = text
    return rec


def _tmp_cache(tmp_path: Path) -> ResolutionCache:
    return ResolutionCache(inputs=(), output=tmp_path / "cache.json")


def test_adjudicate_upgrades_to_vor_when_the_page_carries_the_published_text(tmp_path: Path):
    # The file asserts a preprint DOI but holds the version of record: the
    # preprint record does not verify, the linked published record does.
    from corpus_identity.manifest import adjudicate

    cache = _tmp_cache(tmp_path)
    cache.put("10.1101/pre", normalise_record(
        {"doi": "10.1101/pre", "title": "A wholly different preprint title about nitrogenase kinetics",
         "vor_doi": "10.1038/pub"}, "10.1101/pre"))
    cache.put("10.1038/pub", normalise_record(
        {"doi": "10.1038/pub", "title": "The published title the page actually carries",
         "journal": "Nature"}, "10.1038/pub"))
    rec = _probe_with_title("The published title the page actually carries", "10.1101/pre")

    verdict, path = adjudicate(rec, cache)
    assert verdict.identity == "verified"
    assert verdict.verified_via == "vor_upgrade"
    assert verdict.registry["doi"] == "10.1038/pub"
    assert path == "doi"


def test_adjudicate_does_not_upgrade_when_the_vor_title_also_fails(tmp_path: Path):
    # The link alone proves nothing: if the page matches neither record, the
    # verdict must remain the asserted record's failure, not a forced upgrade.
    from corpus_identity.manifest import adjudicate

    cache = _tmp_cache(tmp_path)
    cache.put("10.1101/pre", normalise_record(
        {"doi": "10.1101/pre", "title": "Preprint title far from the page",
         "vor_doi": "10.1038/pub"}, "10.1101/pre"))
    cache.put("10.1038/pub", normalise_record(
        {"doi": "10.1038/pub", "title": "Published title equally far from the page"}, "10.1038/pub"))
    rec = _probe_with_title("Transgenic regeneration efficiency of cereals under drought", "10.1101/pre")

    verdict, _ = adjudicate(rec, cache)
    assert verdict.identity != "verified"
    assert verdict.verified_via != "vor_upgrade"


def test_adjudicate_verifies_the_preprint_without_upgrading(tmp_path: Path):
    # A file that genuinely is the preprint verifies against the preprint record;
    # the vor link is kept only as the work's grouping hint.
    from corpus_identity.manifest import adjudicate

    cache = _tmp_cache(tmp_path)
    cache.put("10.1101/pre", normalise_record(
        {"doi": "10.1101/pre", "title": "The preprint title the page carries verbatim",
         "vor_doi": "10.1038/pub"}, "10.1101/pre"))
    cache.put("10.1038/pub", normalise_record(
        {"doi": "10.1038/pub", "title": "The published title the page carries verbatim"}, "10.1038/pub"))
    rec = _probe_with_title("The preprint title the page carries verbatim", "10.1101/pre")

    verdict, _ = adjudicate(rec, cache)
    assert verdict.identity == "verified"
    assert verdict.verified_via in ("cache", "crossref_doi")
    assert verdict.registry["vor_doi"] == "10.1038/pub"


def test_adjudicate_rescues_a_preprint_text_file_on_a_published_doi(tmp_path: Path):
    # The corpus debernardi file: asserts the version-of-record DOI in its
    # metadata but carries the preprint's title page. With the sibling link the
    # file verifies against the preprint record and groups under the published
    # DOI.
    from corpus_identity.manifest import adjudicate

    cache = _tmp_cache(tmp_path)
    cache.put("10.1038/pub", normalise_record(
        {"doi": "10.1038/pub", "title": "The published title far from the page",
         "preprint_doi": "10.1101/pre"}, "10.1038/pub"))
    cache.put("10.1101/pre", normalise_record(
        {"doi": "10.1101/pre", "title": "The preprint title the page carries verbatim"},
        "10.1101/pre"))
    rec = _probe_with_title("The preprint title the page carries verbatim", "10.1038/pub")

    verdict, path = adjudicate(rec, cache)
    assert verdict.identity == "verified"
    assert verdict.verified_via == "vor_upgrade"
    assert verdict.registry["doi"] == "10.1101/pre"
    assert verdict.registry["vor_doi"] == "10.1038/pub"
    assert path == "doi"


def test_work_id_groups_preprint_and_published_copies_as_one_work():
    from corpus_identity.manifest import _work_id

    preprint = Row(
        file="a.md", slug="a", size_bytes=1, identity="verified",
        asserted_doi="10.1101/pre", registry_doi="10.1101/pre", vor_doi="10.1038/pub",
    )
    published = Row(
        file="b.md", slug="b", size_bytes=1, identity="verified",
        asserted_doi="10.1038/pub", registry_doi="10.1038/pub",
    )
    assert _work_id(preprint) == _work_id(published) == "doi:10.1038/pub"
