"""
Inciteful-based discovery workflow:
1. Take a list of seed papers (DOIs or titles)
2. Search Inciteful for related papers for each seed
3. Collect and deduplicate results
4. Rank by AI title relevance
"""

import json
import os
import threading
import concurrent.futures
from typing import List, Dict, Tuple
from pathlib import Path
from inciteful_api import IncitefulClient, fetch_recommendations, fetch_direct_citations
import enricher
import parser as paper_parser
import title_ranker
from genai_client import genai_client, model_config
from paper_utils import normalize_doi, normalize_title
import config

class IncitefulDiscovery:
    """Discover and rank papers using Inciteful's relationship graph."""

    def __init__(self, num_related: int = 50, max_workers: int = 10,
                 include_citations: bool = True):
        """
        Args:
            num_related: Number of related papers to fetch per seed
            max_workers: Parallel workers for enrichment
            include_citations: Also fetch direct references (papers the seed cites)
        """
        self.num_related = num_related
        self.max_workers = max_workers
        self.include_citations = include_citations
        self.inciteful = IncitefulClient()

    def _ai(self, prompt: str) -> str:
        """Call AI for analysis."""
        response = genai_client.models.generate_content(
            model=config.AI_MODEL, contents=prompt, config=model_config
        )
        return response.text.strip()

    def search_inciteful_for_seed(self, doi: str) -> List[Dict]:
        """
        Search Inciteful for papers related to a seed DOI.

        Returns list of papers with: title, authors, doi, year, abstract
        """
        doi = normalize_doi(doi)
        if not doi:
            return []

        try:
            print(f"    [*] Searching Inciteful for DOI: {doi[:20]}...")
            recs = fetch_recommendations([doi], limit_per_channel=self.num_related)

            if not recs:
                print(f"        Found 0 papers")
                return []

            # Format results
            papers = []
            for rec in recs:
                papers.append({
                    'title': rec.get('title', 'Unknown'),
                    'authors': rec.get('authors', 'Unknown'),
                    'doi': rec.get('doi', ''),
                    'year': str(rec.get('year', '')),
                    'abstract': rec.get('abstract', ''),
                    'source_seed_doi': doi,  # Track which seed this came from
                })

            print(f"        Found {len(papers)} papers")
            return papers

        except Exception as e:
            print(f"        Error: {e}")
            return []

    def fetch_direct_citations_for_seed(self, doi: str) -> List[Dict]:
        """
        Fetch direct references (papers the seed cites) for a seed DOI.

        Returns list of papers with source_seed_doi tracking.
        """
        doi = normalize_doi(doi)
        if not doi:
            return []

        try:
            print(f"    [*] Fetching direct references for DOI: {doi[:20]}...")
            references = fetch_direct_citations(doi)

            # Add source_seed_doi tracking
            for paper in references:
                paper['source_seed_doi'] = doi

            return references

        except Exception as e:
            print(f"        Error fetching direct references: {e}")
            return []

    def deduplicate_papers(self, papers: List[Dict]) -> List[Dict]:
        """Deduplicate by canonical DOI/title and preserve richer metadata."""
        deduplicated: List[Dict] = []
        doi_index: Dict[str, Dict] = {}
        title_index: Dict[str, Dict] = {}

        for raw_paper in papers:
            paper = dict(raw_paper)
            doi = normalize_doi(paper.get("doi") or paper.get("DOI"))
            title_key = normalize_title(
                paper.get("title") or paper.get("_heading")
            )
            existing = (doi_index.get(doi) if doi else None) or (
                title_index.get(title_key) if title_key else None
            )
            if existing is not None:
                for field, value in paper.items():
                    current = existing.get(field)
                    if value and not current:
                        existing[field] = value
                    elif field in {"abstract", "authors"} and value:
                        if len(str(value)) > len(str(current or "")):
                            existing[field] = value
                if doi and not normalize_doi(existing.get("doi")):
                    existing["doi"] = doi
                if doi:
                    doi_index[doi] = existing
                if title_key:
                    title_index[title_key] = existing
                continue

            if doi:
                paper["doi"] = doi
            else:
                paper.pop("doi", None)
                paper.pop("DOI", None)
            deduplicated.append(paper)
            if doi:
                doi_index[doi] = paper
            if title_key:
                title_index[title_key] = paper

        return deduplicated

    def run_discovery(
        self,
        seed_papers: List[Dict],
        output_dir: str = "pipeline_output/inciteful_discovery"
    ) -> Tuple[List[Dict], Dict]:
        """
        Full discovery workflow: Inciteful search → dedup → rank.

        Args:
            seed_papers: List of dicts with 'doi' and/or 'title'
            output_dir: Directory for output files

        Returns:
            Tuple of (ranked_papers, metadata)
        """
        os.makedirs(output_dir, exist_ok=True)

        metadata = {
            "num_seeds": len(seed_papers),
            "num_related_per_seed": self.num_related,
            "include_citations": self.include_citations,
            "total_before_dedup": 0,
            "total_after_dedup": 0,
            "total_similar": 0,
            "total_references": 0,
            "seed_results": {},
        }

        citation_label = " + direct references" if self.include_citations else ""
        print("\n" + "─" * 80)
        print(f"PHASE 1: Inciteful Discovery ({self.num_related} similar papers per seed{citation_label})")
        print("─" * 80)

        all_papers = []
        lock = threading.Lock()

        def _process_one_seed(idx_seed):
            idx, seed = idx_seed
            doi = normalize_doi(seed.get("doi") or seed.get("DOI"))
            title = seed.get("title", "Unknown")
            if not doi:
                return None, None, [], 0, 0

            # Search Inciteful for similar papers and direct references concurrently
            try:
                if self.include_citations:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as sub_exec:
                        f_recs = sub_exec.submit(fetch_recommendations, [doi], limit_per_channel=self.num_related)
                        f_refs = sub_exec.submit(fetch_direct_citations, doi)
                        recs = f_recs.result() or []
                        refs = f_refs.result() or []
                else:
                    recs = fetch_recommendations([doi], limit_per_channel=self.num_related) or []
                    refs = []
            except Exception:
                return doi, title, [], 0, 0

            papers_for_seed = []
            for rec in recs:
                papers_for_seed.append({
                    'title': rec.get('title', 'Unknown'),
                    'authors': rec.get('authors', 'Unknown'),
                    'doi': normalize_doi(rec.get('doi', '')),
                    'year': str(rec.get('year', '')),
                    'abstract': rec.get('abstract', ''),
                    'source_seed_doi': doi,
                })
            for paper in refs:
                paper_copy = dict(paper)
                paper_copy['source_seed_doi'] = doi
                if paper_copy.get('doi'):
                    paper_copy['doi'] = normalize_doi(paper_copy['doi'])
                papers_for_seed.append(paper_copy)

            return doi, title, papers_for_seed, len(recs), len(refs)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [
                executor.submit(_process_one_seed, (idx, seed))
                for idx, seed in enumerate(seed_papers, 1)
            ]
            for future in concurrent.futures.as_completed(futures):
                doi, title, papers_for_seed, sim_count, ref_count = future.result()
                if doi:
                    with lock:
                        all_papers.extend(papers_for_seed)
                        metadata["seed_results"][doi] = {
                            "title": title,
                            "similar_found": sim_count,
                            "references_found": ref_count,
                        }
                        metadata["total_similar"] += sim_count
                        metadata["total_references"] += ref_count
                    print(f"  [+] Seed: {title[:50]} → +{len(papers_for_seed)} papers")

        metadata["total_before_dedup"] = len(all_papers)

        # Phase 2: Deduplication
        print("\n" + "─" * 80)
        print("PHASE 2: Deduplication")
        print("─" * 80)

        deduplicated = self.deduplicate_papers(all_papers)
        metadata["total_after_dedup"] = len(deduplicated)

        print(f"\n[+] Deduplicated: {metadata['total_before_dedup']} → {metadata['total_after_dedup']} papers")
        print(f"    Removed {metadata['total_before_dedup'] - metadata['total_after_dedup']} duplicates")

        # Phase 3: Enrichment (get abstracts if missing)
        print("\n" + "─" * 80)
        print("PHASE 3: Enrichment (fetching missing abstracts)")
        print("─" * 80)

        enriched_md = os.path.join(output_dir, "inciteful_candidates_enriched.md")
        paper_parser.write_papers_to_markdown(deduplicated, enriched_md)

        print(f"[*] Running enrichment on {len(deduplicated)} papers...")
        enricher.run_enrichment(
            enriched_md,
            enriched_md,
            max_workers=self.max_workers,
            skip_abstract=False,
            overwrite=True,
        )

        # Re-read enriched papers
        enriched_papers = paper_parser.parse_md_entries(enriched_md)

        # Phase 4: AI Ranking
        print("\n" + "─" * 80)
        print("PHASE 4: AI Title + Abstract Ranking")
        print("─" * 80)

        # Generate a research question from the seed papers
        research_question = self._generate_research_question(seed_papers)
        print(f"\nResearch Question: {research_question}")

        # Rank enriched papers using both title and abstract evidence.
        ranker = title_ranker.TitleRanker(research_question)
        ranked_papers = ranker.rank_papers(
            enriched_papers,
            workers=self.max_workers,
            use_abstracts=True,
        )

        # Export results
        ranked_output = os.path.join(output_dir, "inciteful_ranked_papers.md")
        ranker.export_ranked_markdown(ranked_papers, ranked_output)

        print(f"\n[+] Ranked papers exported: {ranked_output}")

        # Summary
        summary = ranker.score_distribution_summary(ranked_papers)

        print("\n" + "─" * 80)
        print("SUMMARY")
        print("─" * 80)
        print(f"\nTotal papers ranked: {summary['total']}")
        print(f"Mean relevance score: {summary['mean_score']:.1f}/100")
        print(f"Highly relevant (≥80): {summary['highly_relevant_80_plus']}")
        print(f"Moderately relevant (60-79): {summary['moderately_relevant_60_79']}")
        print(f"Borderline (40-59): {summary['borderline_40_59']}")
        print(f"Low relevance (<40): {summary['low_relevance_below_40']}")

        return ranked_papers, metadata

    def _generate_research_question(self, seed_papers: List[Dict]) -> str:
        """Generate a research question from seed papers."""
        if not seed_papers:
            return "Related research papers"

        titles = [p.get("title", "")[:60] for p in seed_papers[:3]]
        titles_str = ", ".join(titles)

        prompt = f"""Based on these paper titles, generate a concise research question (1 sentence) that captures the main theme:

{titles_str}

Return ONLY the research question, nothing else."""

        return self._ai(prompt)


def main():
    """Example usage of IncitefulDiscovery."""
    import sys

    # Example seed papers
    seed_papers = [
        {
            "title": "Deep learning for crop yield prediction",
            "doi": "10.1038/s41598-023-12345"
        },
        {
            "title": "Machine learning in precision agriculture",
            "doi": "10.1109/ACCESS.2023.3264826"
        },
        # Add more seeds as needed
    ]

    print("\n" + "=" * 80)
    print("INCITEFUL-BASED DISCOVERY WORKFLOW")
    print("=" * 80)

    discovery = IncitefulDiscovery(
        num_related=50,  # 50 papers per seed
        max_workers=10
    )

    ranked_papers, metadata = discovery.run_discovery(
        seed_papers,
        output_dir="pipeline_output/inciteful_discovery"
    )

    print("\n" + "=" * 80)
    print(f"Discovery complete! Found {len(ranked_papers)} unique papers")
    print("=" * 80)


if __name__ == "__main__":
    main()
