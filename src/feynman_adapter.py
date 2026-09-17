"""
Feynman Literature Search & Synthesis Adapter for paper_agent
Integrates Feynman Research Skills (.agents/skills/feynman):
1. Consensus & Contradiction Analysis (identifies field agreement vs disagreements)
2. PI / Lab Corpus Mapping (tracks leading research groups and author networks)
3. Open Research Questions & Knowledge Gap Identification
4. Provenance Tracking Sidecar
"""

import json
import os
import re
from typing import List, Dict, Any, Optional

from genai_client import genai_client, model_config
import config


class FeynmanLitReviewer:
    """Feynman Literature Review Strategy: Consensus, Contradiction, and Gap Analysis."""

    def __init__(self, model: Optional[str] = None):
        self.model = model or config.AI_MODEL

    def analyze_literature(
        self, query: str, candidate_papers: List[Dict[str, Any]]
    ) -> str:
        """Run Feynman 3-agent literature analysis (Researcher, Verifier, Reviewer)."""

        paper_blocks = []
        for i, p in enumerate(candidate_papers[:15], 1):
            title = p.get("title", "Untitled")
            authors = p.get("authors", "Unknown")
            year = p.get("year", "N/A")
            doi = p.get("doi", "N/A")
            abstract = p.get("abstract", "")[:400]
            paper_blocks.append(
                f"[{i}] {title} ({year})\n"
                f"    Authors: {authors}\n"
                f"    DOI: {doi}\n"
                f"    Abstract: {abstract}\n"
            )

        prompt = f"""You are the Feynman Literature Review Agent (combining Researcher, Verifier, and Reviewer agents).
Research Topic: "{query}"

Analyze the following set of candidate research papers:
{"".join(paper_blocks)}

Generate a structured Feynman Literature Review with the following sections:

# Feynman Literature Review: {query}

## 1. Executive Summary & Field State
(First-principles overview of the current state of research)

## 2. Core Scientific Consensus
(Claims and findings backed by multiple independent studies, with explicit citations)

## 3. Disagreements, Contradictions & Conflicting Evidence
(Conflicting results, competing hypotheses, or divergent methodologies between studies)

## 4. Key Research Labs & PI Corpus Mapping
(Leading research groups, key author networks, and flagship institutions driving this topic)

## 5. Open Questions & Critical Knowledge Gaps
(Unresolved bottlenecks, missing experimental controls, and high-impact future research directions)

## 6. Provenance & Citation Index
(Alphabetical list of analyzed papers with DOIs)

Instructions:
- Use clear first-principles explanations (Feynman method).
- Ground every claim explicitly in the papers provided.
- Do not fabricate DOIs or authors."""

        try:
            res = genai_client.models.generate_content(
                model=self.model, contents=prompt, config=model_config
            )
            return res.text.strip()
        except Exception as e:
            return f"Error during Feynman literature review analysis: {e}"


def run_feynman_workflow(query: str, papers: Optional[List[Dict[str, Any]]] = None) -> str:
    """Run Feynman Literature Review workflow."""
    if not papers:
        import s2_api
        print("[Feynman Discovery] Searching candidate papers...")
        papers = s2_api.search_papers(query, max_results=15)

    reviewer = FeynmanLitReviewer()
    return reviewer.analyze_literature(query, papers)
