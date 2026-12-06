"""Unit tests for ``scripts/strip_references.py``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.strip_references import (  # noqa: E402
    AUTHOR_ENTRY,
    find_repeated_banners,
    main as strip_main,
    strip_references,
)


def test_strips_heading_anchored_numbered_and_author_year_references():
    text = (
        "# Nitrogen Fixation in Cereals\n\n"
        "## Results\n\n"
        "Root colonization increased grain nitrogen uptake.\n\n"
        "## References\n\n"
        "1. Smith, A., & Doe, B. (2020). Root colonization in wheat.\n"
        "   Plant Physiology, 182(1), 10-20.\n"
        "2. Lee, C. (2021). Nitrogenase activity assays.\n"
        "   https://doi.org/10.1000/test2\n"
        "3. Patel, R. et al. (2022). Cereal root microbiota.\n"
    )
    cleaned, removed = strip_references(text)
    assert removed >= 6
    assert "Root colonization increased grain nitrogen uptake." in cleaned
    assert "## References" not in cleaned
    assert "Smith, A." not in cleaned
    assert "Patel, R." not in cleaned


def test_ignores_short_false_reference_blocks_under_three_entries():
    text = (
        "# Paper\n\n"
        "## References\n\n"
        "1. Only one entry (2021).\n"
        "2. Second entry only (2022).\n"
    )
    cleaned, removed = strip_references(text)
    assert removed == 0
    assert cleaned == text


def test_preserves_post_references_sections_tables_and_multi_article_tail():
    text = (
        "# Article One\n\n"
        "Body findings here.\n\n"
        "## References and Notes\n\n"
        "[1] Alpha A. (2018) Journal 12:34-40.\n"
        "[2] Beta B. (2019) Journal 14:50-60.\n"
        "[3] Gamma C. (2020) doi.org/10.1000/abc\n\n"
        "Acknowledgements\n\n"
        "We thank the greenhouse staff.\n\n"
        "## Appendix A\n\n"
        "Additional genotype table follows.\n\n"
        "Table 1. Pathway components.\n"
    )
    cleaned, removed = strip_references(text)
    assert removed >= 4
    assert "Alpha A." not in cleaned
    assert "We thank the greenhouse staff." in cleaned
    assert "## Appendix A" in cleaned
    assert "Table 1. Pathway components." in cleaned


def test_strips_heading_entry_and_inline_references_preserving_prefix():
    text_he = (
        "# Study\n\n"
        "Body sentence.\n\n"
        "## REFERENCES [1] Author A. (2020) Title.\n"
        "[2] Author B. (2021) Another title.\n"
        "[3] Author C. (2022) Third title.\n"
    )
    cleaned_he, removed_he = strip_references(text_he)
    assert removed_he >= 3
    assert "Body sentence." in cleaned_he
    assert "Author A." not in cleaned_he

    text_inline = (
        "# Book Chapter\n\n"
        "This concluded the field trial. References Akao S. (1991) Nodulation.\n"
        "2. Kouchi H. (1995) Symbiosis.\n"
        "3. Minamisawa K. (1998) Rhizobia.\n"
    )
    cleaned_in, removed_in = strip_references(text_inline)
    assert removed_in >= 2
    assert "This concluded the field trial." in cleaned_in
    assert "Akao S." not in cleaned_in
    assert "Minamisawa K." not in cleaned_in


def test_preserves_post_references_pdf_page_markers_and_unresolved_pages():
    text = (
        "<!-- pdf_page: 1 status=clean -->\n\n"
        "# Main Paper\n\n"
        "Main scientific finding.\n\n"
        "## References\n\n"
        "1. First Ref (2019) Journal 1:10-20.\n"
        "   wrapped continuation line\n"
        "2. Second Ref (2020) doi.org/10.1000/two\n"
        "3. Third Ref (2021) Journal 3:30-40.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 2 status=unresolved reason=image_only_low_text -->\n\n"
        "-----\n\n"
        "<!-- pdf_page: 3 status=clean -->\n\n"
        "Table 1. Supplemental allele table.\n\n"
        "Regular prose sentence describing supplemental results in detail.\n"
    )
    cleaned, removed = strip_references(text)
    assert removed >= 4
    assert "First Ref" not in cleaned
    assert "Third Ref" not in cleaned
    assert "<!-- pdf_page: 1 status=clean -->" in cleaned
    assert "<!-- pdf_page: 2 status=unresolved reason=image_only_low_text -->" in cleaned
    assert "<!-- pdf_page: 3 status=clean -->" in cleaned
    assert "Table 1. Supplemental allele table." in cleaned
    assert "Regular prose sentence describing supplemental results in detail." in cleaned


def test_strips_multi_page_references_while_retaining_page_markers():
    text = (
        "<!-- pdf_page: 3 status=clean -->\n\n"
        "## Bibliography\n\n"
        "1. Ref One (2018) Plant Cell 1:1-9.\n"
        "2. Ref Two (2019) Plant Cell 2:10-19.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 4 status=clean -->\n\n"
        "3. Ref Three (2020) Plant Cell 3:20-29.\n"
        "4. Ref Four (2021) Plant Cell 4:30-39.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 5 status=clean -->\n\n"
        "## Supplementary Material\n\n"
        "Additional quantitative data reported on page five.\n"
    )
    cleaned, removed = strip_references(text)
    assert removed >= 4
    assert "Ref One" not in cleaned
    assert "Ref Four" not in cleaned
    assert "<!-- pdf_page: 3 status=clean -->" in cleaned
    assert "<!-- pdf_page: 4 status=clean -->" in cleaned
    assert "<!-- pdf_page: 5 status=clean -->" in cleaned
    assert "## Supplementary Material" in cleaned
    assert "Additional quantitative data reported on page five." in cleaned


def test_preserves_roman_section_marker_after_references():
    text = (
        "## Literature Cited\n\n"
        "1. Alpha (2010) doi.org/10.1000/1\n"
        "2. Beta (2011) doi.org/10.1000/2\n"
        "3. Gamma (2012) doi.org/10.1000/3\n\n"
        "V. SECOND CHAPTER\n\n"
        "Important second chapter content.\n"
    )
    cleaned, removed = strip_references(text)
    assert removed >= 3
    assert "Alpha" not in cleaned
    assert "V. SECOND CHAPTER" in cleaned
    assert "Important second chapter content." in cleaned


def test_cli_dry_run_and_inplace_edit(tmp_path, monkeypatch, capsys):
    md_path = tmp_path / "paper.md"
    original = (
        "# Title\n\nBody.\n\n## References\n\n"
        "1. A (2020) doi.org/10.1/a\n"
        "2. B (2021) doi.org/10.1/b\n"
        "3. C (2022) doi.org/10.1/c\n"
    )
    md_path.write_text(original, encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["strip_references.py", "--dry-run", str(md_path)])
    strip_main()
    out_dry = capsys.readouterr().out
    assert "WOULD strip paper.md" in out_dry
    assert md_path.read_text(encoding="utf-8") == original

    monkeypatch.setattr(sys, "argv", ["strip_references.py", str(md_path)])
    strip_main()
    out_real = capsys.readouterr().out
    assert "strip paper.md" in out_real
    assert "Author" not in md_path.read_text(encoding="utf-8")
    assert "## References" not in md_path.read_text(encoding="utf-8")


def test_paper_06_disambiguated_years_issue_comma_and_2line_banners_with_toc_preserved():
    text = (
        "<!-- pdf_page: 2 status=clean -->\n\n"
        "P. Sharma\n"
        "Environmental Technology & Innovation 25 (2022) 102182\n\n"
        "## Contents\n\n"
        "1. Introduction............................................................................ 2\n"
        "2. Mobilization and immobilization of metals............................................... 5\n"
        "3. Biofilm in bioremediation............................................................... 8\n"
        "8. Conclusion............................................................................. 11\n\n"
        "-----\n\n"
        "<!-- pdf_page: 3 status=clean -->\n\n"
        "P. Sharma\n"
        "Environmental Technology & Innovation 25 (2022) 102182\n\n"
        "## 1. Introduction\n\n"
        "Rhizosphere biofilms mediate heavy metal immobilization across contaminated soils.\n\n"
        "## 8. Conclusion\n\n"
        "Integrated microbe-plant remediation remains promising for field deployment.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 12 status=clean -->\n\n"
        "## References\n\n"
        "Alford, E.R., Pilon-Smits, E.A.H., Paschke, M.W., 2010. Metallophytes—a view from the rhizosphere. "
        "Plant Soil 337 (1), 33–50.\n"
        "Chen, L., Luo, S., Li, X., Wan, Y., Chen, J., Liu, C., 2014a. Interaction of Cd-hyperaccumulator "
        "Solanum nigrum L. and functional endophyte Pseudomonas sp. Lk9 on soil heavy metals uptake. Soil Biol. Biochem. 68, 300–308.\n"
        "Chen, B., Zhang, Y., Rafiq, M.T., Khan, K.Y., Pan, F., Yang, X., Feng, Y., 2014b. Improvement of "
        "cadmium uptake and accumulation in sedum alfredii by endophytic bacteria. Chemosphere 117, 367–373.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 13 status=clean -->\n\n"
        "P. Sharma\n"
        "Environmental Technology & Innovation 25 (2022) 102182\n\n"
        "Ortíz-Castro, R., Contreras-Cornejo, H.A., Macías-Rodríguez, L., López-Bucio, J., 2009b. "
        "The role of microbial signals in plant growth and development.\n"
        "Plant Signal. Behav. 4 (8), 701–712. Oves, M., Khan, M.S., Zaidi, A., 2013. Chromium reducing and "
        "plant growth promoting novel strain Pseudomonas aeruginosa OSG41 enhance chickpea growth in chromium amended soils. "
        "Eur. J. Soil Biol. 56, 72–83.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 14 status=clean -->\n\n"
        "P. Sharma\n"
        "Environmental Technology & Innovation 25 (2022) 102182\n\n"
        "Zuo, R., Zou, C., Li, Y., 2021g. Synergistic remediation of cadmium-contaminated farmland soils. "
        "Sci. Total Environ. 780, 146512.\n"
    )
    cleaned, removed = strip_references(text)
    assert removed >= 8
    assert "## Contents" in cleaned
    assert "1. Introduction............................................................................ 2" in cleaned
    assert "8. Conclusion............................................................................. 11" in cleaned
    assert "Rhizosphere biofilms mediate heavy metal immobilization" in cleaned
    assert "Integrated microbe-plant remediation remains promising" in cleaned
    assert "## References" not in cleaned
    assert "Chen, L." not in cleaned
    assert "2014a" not in cleaned
    assert "Plant Signal. Behav. 4 (8), 701–712." not in cleaned
    assert "Oves, M." not in cleaned
    assert "Zuo, R." not in cleaned
    assert "<!-- pdf_page: 12 status=clean -->" in cleaned
    assert "<!-- pdf_page: 13 status=clean -->" in cleaned
    assert "<!-- pdf_page: 14 status=clean -->" in cleaned
    # Idempotency on already-stripped output
    cleaned2, removed2 = strip_references(cleaned)
    assert removed2 == 0
    assert cleaned2 == cleaned


def test_heldout_01_apa_doi_comma_issue_and_detached_titles_stripped_preserving_figures_and_tables():
    text = (
        "<!-- pdf_page: 31 status=clean -->\n\n"
        "## Results\n\n"
        "Nitrate regulates CLE and CEP peptide signaling cascades in legume roots.\n\n"
        "## Bibliography\n\n"
        "Jiménez-Guerrero, I., Acosta-Jurado, S., del Cerro, P., Navarro-Gómez, P., López-Baena, F. J., "
        "Ollero, F. J., & Vinardell, J. M. (2018). Sinorhizobium fredii symbiosis. Frontiers in Microbiology, 9, 1234.\n"
        "Kaló, P., Gleason, C., Edwards, A., Marsh, J., Mitra, R. M., Hirsch, S., . . . Oldroyd, G. E. D. (2005).\n\n"
        "-----\n\n"
        "<!-- pdf_page: 32 status=clean -->\n\n"
        "Nodulation signaling in legumes requires NSP2, a member of the GRAS family of transcriptional regulators. "
        "Science, 308(5729), 1786-1789. doi:10.1126/science.1110951 Karlo, M., Boschiero, C., Landerslev, K. G., "
        "Blanco, G. S., Wen, J., Mysore, K. S., . . . de Bang, T. C.\n"
        "(2020). The CLE53–SUNN genetic pathway negatively regulates arbuscular mycorrhiza root colonization in "
        "Medicago truncatula. Journal of Experimental Botany, 71(16), 4972-4984. doi:10.1093/jxb/eraa193\n\n"
        "-----\n\n"
        "<!-- pdf_page: 36 status=clean -->\n\n"
        "Systemic control of nodule number by shoot-derived mobile peptides across diverse legume cultivars grown in "
        "nitrogen-limited fields. Journal of Experimental Botany, 72(22), 7942-\n"
        "7956. doi:10.1093/jxb/erab349\n"
        "Zhu, Y., Wang, L., Li, J., 2021. Current Issues in Molecular Biology, 45(6), 4612-4631. "
        "doi:10.3390/cimb45060293\n\n"
        "-----\n\n"
        "<!-- pdf_page: 41 status=clean -->\n\n"
        "Figure 1. Transition towards more sustainable nitrogen inputs in agriculture. Left: synthetic nitrogen "
        "fertilizers are produced by the Haber-Bosch process.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 46 status=clean -->\n\n"
        "Table 1. Molecular players involved in nitrate-regulated nodulation in Medicago, Lotus and soybean.\n\n"
        "| Category | Pathway component | Medicago truncatula | Lotus japonicus | Glycine max |\n"
        "|---|---|---|---|---|\n"
        "| Peptides | CLE peptide | CLE35 | CLE-RS2 | NIC1a/NIC1b |\n\n"
        "Italics indicate that the candidate genes still need further validation.\n"
    )
    cleaned, removed = strip_references(text)
    assert removed >= 6
    assert "Nitrate regulates CLE and CEP peptide signaling cascades" in cleaned
    assert "## Bibliography" not in cleaned
    assert "Jiménez-Guerrero" not in cleaned
    assert "Nodulation signaling in legumes requires NSP2" not in cleaned
    assert "308(5729), 1786-1789" not in cleaned
    assert "Systemic control of nodule number" not in cleaned
    assert "Zhu, Y." not in cleaned
    assert "Figure 1. Transition towards more sustainable nitrogen inputs" in cleaned
    assert "Table 1. Molecular players involved in nitrate-regulated nodulation" in cleaned
    assert "| Peptides | CLE peptide | CLE35 |" in cleaned
    assert "Italics indicate that the candidate genes still need further validation." in cleaned


def test_paper_01_literature_cited_long_vol_pages_entry_preserving_table_1():
    long_wrapped = (
        "Molecular-marker-facilitated investigation on the ability to stimulate N2 fixation in the rhizosphere by "
        "irrigated rice plants. Theor. Appl. Genetic. 91:1177-1183."
    )
    assert len(long_wrapped) >= 160
    text = (
        "<!-- pdf_page: 6 status=clean -->\n\n"
        "The N2 fixation phenotype described here is specific to cv. Trenton.\n\n"
        "Table 1. Comparison of three wheat cultivars for their ability to enhance growth in the greenhouse.\n\n"
        "| Cultivar | Dry weight (g) | N fixed (%) |\n"
        "|---|---|---|\n"
        "| Trenton | 4.12 | 28.4 |\n\n"
        "a Measurements were taken after 6 weeks of growth in the absence of nitrogen fertilizer.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 7 status=clean -->\n\n"
        "## LITERATURE CITED\n\n"
        "Boddey, R. M. 1995. Biological nitrogen fixation in sugar cane: a key to energetically viable biofuel "
        "production. Crit. Rev. Plant Sci. 14:263-279.\n"
        "Ladha, J. K., and P. M. Reddy. 2000. The quest for nitrogen fixation in rice. IRRI Press 12:45-60.\n"
        "Wu, P., G. Zhang, J. K. Ladha, S. R. McCouch, and N. Huang. 1995.\n"
        f"{long_wrapped}\n"
    )
    cleaned, removed = strip_references(text)
    assert removed >= 5
    assert "Table 1. Comparison of three wheat cultivars" in cleaned
    assert "| Trenton | 4.12 | 28.4 |" in cleaned
    assert "a Measurements were taken after 6 weeks of growth" in cleaned
    assert "## LITERATURE CITED" not in cleaned
    assert "Wu, P." not in cleaned
    assert "91:1177-1183" not in cleaned


def test_paper_02_repeated_review_banner_in_numbered_bib_and_author_entry_precision():
    # Tightened AUTHOR_ENTRY must match true bibliography entries but NOT scientific prose phrases
    assert AUTHOR_ENTRY.match("Chen, L., Luo, S., 2014a.")
    assert AUTHOR_ENTRY.match("CHEN, L., HONG, M., & LI, D.")
    assert AUTHOR_ENTRY.match("Kaló, P., Gleason, C., (2005).")
    for prose_phrase in (
        "In M. truncatula plants form symbiotic root nodules.",
        "The genome of L. japonicus encodes receptor-like kinases.",
        "Triticum aestivum L. cv. Trenton showed enhanced biomass.",
        "Agroinfiltrated N. benthamiana leaves accumulated active protein.",
        "Besides TML, the systemic pathway requires CRA2.",
        "P. Sharma",
    ):
        assert not AUTHOR_ENTRY.match(prose_phrase), f"false AUTHOR_ENTRY match on {prose_phrase!r}"

    # Repeated # Review banner inside a multi-page numbered bibliography must not stop stripping
    text = (
        "<!-- pdf_page: 2 status=clean -->\n\n"
        "# Review\n\n"
        "In M. truncatula plants form symbiotic root nodules.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 6 status=clean -->\n\n"
        "# Review\n\n"
        "The genome of L. japonicus encodes receptor-like kinases. Triticum aestivum L. yielded higher grain.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 10 status=clean -->\n\n"
        "## REFERENCES\n\n"
        "1. Author One A. (2019). Rhizosphere engineering. Plant Cell 31, 100-112.\n"
        "2. Author Two B. (2020). Symbiotic nitrogen fixation. Nature Plants 6, 200-210.\n"
        "16. Author Sixteen P. (2021). Cereal root microbiomes and car-\n\n"
        "# Review\n\n"
        "17. de Vries, W. (2021). Impacts of nitrogen emissions on ecosystems. Curr. Opin. Environ. Sci. 21, 100249.\n"
        "18. Boo, A., Toth, T., Yu, Q., and Voigt, C.A. (2024). Synthetic microbe-to-plant signaling. PNAS 121, 1-10.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 11 status=clean -->\n\n"
        "# Review\n\n"
        "100. Zhang, K., Wang, J., 2023. Nitrogenase expression in plastids. Mol. Plant 16, 400-415.\n"
        "101. Zhao, L., Liu, Q., 2024. Endophyte colonization of maize. Trends Plant Sci. 29, 500-512.\n"
    )
    cleaned, removed = strip_references(text)
    assert removed >= 8
    assert "In M. truncatula plants form symbiotic root nodules." in cleaned
    assert "The genome of L. japonicus encodes receptor-like kinases." in cleaned
    assert "Triticum aestivum L. yielded higher grain." in cleaned
    assert "## REFERENCES" not in cleaned
    assert "16. Author Sixteen P." not in cleaned
    assert "17. de Vries, W." not in cleaned
    assert "101. Zhao, L." not in cleaned


def test_paper_04_heldout_04_heldout_02_paper_08_and_unresolved_marker_guards():
    # 1) paper_04: CHEN, L. + 2024. Adenine stripped, Text box headings & unresolved marker preserved
    paper_04_text = (
        "<!-- pdf_page: 18 status=clean -->\n\n"
        "## Text box 1\n\nBase editing enzymes.\n\n"
        "## Text box 2\n\nPrime editing pegRNAs.\n\n"
        "## Text box 3\n\nMitochondrial TALENs.\n\n"
        "## References\n\n"
        "CHEN, L., HONG, M., LUAN, C., GAO, H., RU, G., GUO, X., ZHANG, D., ZHANG, S., LI, C., "
        "WU, J., RANDOLPH, P. B., SOUSA, A. A., QU, C., ZHU, Y., LIU, D. R. & LI, D.\n"
        "2024. Adenine transversion editors enable precise, efficient A*T-to-C*G base editing in "
        "mammalian cells and embryos. Nat Biotechnol, 42, 638-650.\n"
        "CHENG, N., LO, Y. S., ANSARI, M. I., 2017. Mitochondrial DNA replication. New Phytol, 213, 751-763.\n"
        "CHO, S. I., LEE, S., KIM, J. S. 2022. Targeted A-to-G base editing. Cell, 185, 1764-1776.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 25 status=unresolved reason=empty_or_no_text -->\n"
    )
    cleaned_04, removed_04 = strip_references(paper_04_text)
    assert removed_04 >= 4
    assert "## Text box 1" in cleaned_04
    assert "## Text box 3" in cleaned_04
    assert "CHEN, L." not in cleaned_04
    assert "2024. Adenine transversion editors" not in cleaned_04
    assert "<!-- pdf_page: 25 status=unresolved reason=empty_or_no_text -->" in cleaned_04

    # 2) heldout_04: Palmgren prose + Table S1 References + Nitrogenase article preserved;
    #    repeated ## R E P O R T S skipped across refs (25..29) while # Cooperation of GGAs... preserved.
    heldout_04_text = (
        "<!-- pdf_page: 1 status=clean -->\n\n"
        "## R E P O R T S\n\n"
        "Palmgren for discussion. The model coordinates have been deposited in the Protein Data Bank "
        "(accession code 1MHS). Supporting Online Material www.sciencemag.org/cgi/content/full/1072574/DC1\n\n"
        "Table S1 References\n\n"
        "5 April 2002; accepted 25 July 2002 Published online 8 August 2002; 10.1126/science.1072574\n\n"
        "# Nitrogenase MoFe-Protein at 1.16 Å Resolution: A Central Ligand in the FeMo-Cofactor\n\n"
        "High-resolution crystallographic analysis reveals a central ligand coordinated to six iron atoms.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 3 status=clean -->\n\n"
        "## R E P O R T S\n\n"
        "Crystallographic refinement converged cleanly at 1.16 Å resolution.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 4 status=clean -->\n\n"
        "## R E P O R T S\n\n"
        "## References and Notes\n\n"
        "1. B. E. Smith, Science 297, 1654 (2002).\n"
        "24. T. H. Rod, J. K. Nørskov, J. Am. Chem. Soc. 122, 12751 (2000).\n\n"
        "-----\n\n"
        "<!-- pdf_page: 5 status=clean -->\n\n"
        "## R E P O R T S\n\n"
        "25. K. K. Stavrev, M. C. Zerner, Chem. Eur. J. 2, 83 (1996).\n"
        "28. A. Logadottir, J. K. Nørskov, Surf. Sci. 489, 135 (2001).\n"
        "29. This work was supported by NIH and DOE Office of Basic Energy Sciences.\n\n"
        "# Cooperation of GGAs and AP-1 in Packaging MPRs at the Trans-Golgi Network\n\n"
        "Balraj Doray, Pradipta Ghosh, Stuart Kornfeld.\n"
        "The Golgi-localized adaptor proteins bind mannose 6-phosphate receptors.\n"
    )
    cleaned_h4, removed_h4 = strip_references(heldout_04_text)
    assert removed_h4 >= 6
    assert "Palmgren for discussion." in cleaned_h4
    assert "Table S1 References" in cleaned_h4
    assert "# Nitrogenase MoFe-Protein at 1.16 Å Resolution" in cleaned_h4
    assert "25. K. K. Stavrev" not in cleaned_h4
    assert "29. This work was supported by NIH" not in cleaned_h4
    assert "# Cooperation of GGAs and AP-1 in Packaging MPRs at the Trans-Golgi Network" in cleaned_h4
    assert "The Golgi-localized adaptor proteins bind mannose 6-phosphate receptors." in cleaned_h4

    # 3) heldout_02: p.25 bioRxiv preprint doi:... + Figure Legends NOT consumed after page 24 refs
    heldout_02_text = (
        "<!-- pdf_page: 24 status=clean -->\n\n"
        "## References\n\n"
        "1. Rubio, L. M., & Ludden, P. W. (2008). Biosynthesis of the iron-molybdenum cofactor of nitrogenase. "
        "Annu. Rev. Microbiol. 62, 93-111.\n"
        "2. Allen, R. S. et al. (2017). Expression of 16 nitrogenase proteins within the plant mitochondrial matrix. "
        "Front. Plant Sci. 8, 287.\n"
        "3. Burén, S. et al. (2019). Biosynthesis of nitrogenase cofactors. Nat. Commun. 10, 1234.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 25 status=clean -->\n\n"
        "bioRxiv preprint doi: https://doi.org/10.64898/2026.07.09.737459; this version posted July 14, 2026. "
        "The copyright holder for this preprint has granted bioRxiv a license to display the preprint in perpetuity.\n\n"
        "Figure Legends\n\n"
        "Fig. 1. Rice protoplast CTP selection for NifU (A) and NifS (B) variants.\n"
    )
    cleaned_h2, removed_h2 = strip_references(heldout_02_text)
    assert removed_h2 >= 3
    assert "Rubio, L. M." not in cleaned_h2
    assert "bioRxiv preprint doi: https://doi.org/10.64898/2026.07.09.737459" in cleaned_h2
    assert "Figure Legends" in cleaned_h2
    assert "Fig. 1. Rice protoplast CTP selection" in cleaned_h2

    # 4) paper_08: p.25 trailing prose preserved after references
    paper_08_text = (
        "<!-- pdf_page: 24 status=clean -->\n\n"
        "## References\n\n"
        "1. Smith, A. (2020). Cereal microbiome assemblies. Plant Soil 450, 10-25.\n"
        "2. Patel, R. (2021). Root exudates and diazotrophs. Soil Biol. Biochem. 155, 108170.\n"
        "3. Kumar, S. (2022). Nitrogen use efficiency in rice. Field Crops Res. 276, 108389.\n\n"
        "-----\n\n"
        "<!-- pdf_page: 25 status=clean -->\n\n"
        "Manuscript prepared independently. Experimental results to be incorporated upon completion of "
        "laboratory studies. Correspondence: Anshupta Mishra, College of Agriculture, Odisha University of "
        "Agriculture and Technology, Bhawanipatna, Odisha, India.\n"
    )
    cleaned_08, removed_08 = strip_references(paper_08_text)
    assert removed_08 >= 3
    assert "1. Smith, A." not in cleaned_08
    assert "Manuscript prepared independently. Experimental results to be incorporated" in cleaned_08

    # 5) Banner safety: table rows, numeric-only lines, and Text box headings are excluded from banners
    banners = find_repeated_banners([
        "| Treatment | Control |",
        "| Treatment | Control |",
        "| Treatment | Control |",
        "38.",
        "38.",
        "38.",
        "## Text box 1",
        "## Text box 1",
        "## Text box 1",
        "## R E P O R T S",
        "## R E P O R T S",
        "## R E P O R T S",
    ])
    assert "## R E P O R T S" in banners
    assert "| Treatment | Control |" not in banners
    assert "38." not in banners
    assert "## Text box 1" not in banners

