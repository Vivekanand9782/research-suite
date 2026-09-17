"""
ASTA Science Agents Adapter for paper_agent
Integrates AllenAI ASTA Agent strategies:
1. Asta-v0: Research Task Router (classifies user query intent)
2. Asta ScholarQA: Multi-pass literature synthesis & reranking (like https://asta.allen.ai/synthesize)
3. Asta DIGESTables: Automated comparative review matrix builder
4. Asta PaperFinder: Hybrid graph + full-text relevance reranker (like https://asta.allen.ai/discover)
"""

import json
import os
import re
from typing import List, Dict, Any, Optional
from pathlib import Path

from genai_client import genai_client, model_config
import config
import s2_api
import enricher
import inciteful_api
import title_ranker


class AstaTaskRouter:
    """ASTA-v0 strategy: Task Intent Classification and Pipeline Routing."""

    TASK_TYPES = {
        "scholar_qa": "Complex long-form scientific question answering requiring literature synthesis",
        "table_digest": "Requests for comparative literature matrices, structured tables, or feature comparisons",
        "paper_finder": "Paper search, discovery, and relevance ranking",
        "code_audit": "Requests to reproduce, verify, or audit code/models from a paper",
    }

    def __init__(self):
        pass

    def classify_intent(self, query: str) -> Dict[str, Any]:
        """Classify user query into ASTA task type."""
        prompt = f"""You are an ASTA-v0 scientific task classifier. Classify the following research request:
"{query}"

Available Task Classes:
- scholar_qa: Open-ended scientific question, synthesis request, or deep literature inquiry.
- table_digest: Requests for comparative tables, structured lists, or feature matrix across papers.
- paper_finder: Search for papers, find recent literature, or build reading lists.
- code_audit: Verify code, replicate paper experiments, or audit repository implementations.

Return JSON format strictly:
{{
  "task_class": "scholar_qa | table_digest | paper_finder | code_audit",
  "confidence": 0.0 to 1.0,
  "reasoning": "brief justification",
  "suggested_pipeline": "recommended workflow"
}}"""
        try:
            res = genai_client.models.generate_content(
                model=config.AI_MODEL, contents=prompt, config=model_config
            )
            text = res.text.strip()
            # Extract JSON block if wrapped in markdown
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
        except Exception as e:
            print(f"[ASTA Router] Exception during classification: {e}")

        # Fallback heuristic
        q_lower = query.lower()
        if any(k in q_lower for k in ["table", "compare", "matrix", "digest"]):
            task = "table_digest"
        elif any(k in q_lower for k in ["find", "search", "papers", "discover"]):
            task = "paper_finder"
        elif any(k in q_lower for k in ["code", "repo", "replicate", "audit"]):
            task = "code_audit"
        else:
            task = "scholar_qa"

        return {
            "task_class": task,
            "confidence": 0.8,
            "reasoning": "Heuristic fallback classification",
            "suggested_pipeline": f"asta_{task}_pipeline"
        }


class AstaTableBuilder:
    """ASTA DIGESTables strategy: Automated comparative review matrix generation."""

    def build_comparison_table(
        self, papers: List[Dict[str, Any]], topic: str
    ) -> str:
        """Extract structured comparison matrix across a list of candidate papers."""
        if not papers:
            return "No papers provided for table generation."

        paper_summaries = []
        for i, p in enumerate(papers[:15]):
            title = p.get("title", "Untitled")
            authors = ", ".join(p.get("authors", [])[:3]) if isinstance(p.get("authors"), list) else p.get("authors", "Unknown")
            year = p.get("year", "N/A")
            doi = p.get("doi", "N/A")
            abstract = p.get("abstract", "")[:300]
            paper_summaries.append(
                f"Paper {i+1}:\nTitle: {title}\nAuthors: {authors} ({year})\nDOI: {doi}\nAbstract: {abstract}\n"
            )

        prompt = f"""You are an ASTA DIGESTables agent specializing in literature review matrix generation.
Research Topic: "{topic}"

Examine the following papers and extract a markdown table comparing key dimensions.
Standard Columns:
- Study (First Author, Year)
- Target Crop / System
- Gene / Locus / Target
- Methodology / Editing Tool (e.g. CRISPR-Cas9, RNP, Nif cluster)
- Key Phenotypic Outcome / Result
- DOI Link

Papers:
{"".join(paper_summaries)}

Instructions:
1. Output ONLY the formatted GitHub Markdown table followed by a 2-3 sentence synthesis summary.
2. Be precise and extract actual facts from the provided titles/abstracts. Use 'N/R' if not reported.
3. Ensure every paper in the list is evaluated."""

        try:
            res = genai_client.models.generate_content(
                model=config.AI_MODEL, contents=prompt, config=model_config
            )
            return res.text.strip()
        except Exception as e:
            return f"Error building ASTA DIGESTable: {e}"


class AstaScholarQASynthesizer:
    """ASTA ScholarQA strategy: Multi-pass literature synthesis & reranking."""

    def __init__(self):
        pass

    def synthesize(self, query: str, candidate_papers: List[Dict[str, Any]]) -> str:
        """Multi-stage retrieval, reranking, and long-form synthesis."""

        # Stage 1: Rerank candidate papers by relevance
        ranker = title_ranker.TitleRanker(query)
        ranked_papers = ranker.rank_papers(candidate_papers, workers=4, use_abstracts=True)
        ranked = sorted(ranked_papers, key=lambda x: x.get("title_relevance_score", 0), reverse=True)

        top_papers = ranked[:8]
        context_blocks = []
        for p in top_papers:
            title = p.get("title")
            year = p.get("year")
            authors = p.get("authors")
            abstract = p.get("abstract", "")
            doi = p.get("doi", "")
            score = p.get("title_relevance_score", 0)
            context_blocks.append(
                f"### [{score}/100] {title} ({year})\n"
                f"**Authors**: {authors}\n"
                f"**DOI**: {doi}\n"
                f"**Abstract**: {abstract}\n"
            )

        # Stage 2: Long-form ScholarQA synthesis
        prompt = f"""You are an ASTA ScholarQA research agent. Provide a comprehensive, long-form literature synthesis answering:

Request: "{query}"

Retrieved & Reranked Evidence ({len(top_papers)} papers):
{"".join(context_blocks)}

Formatting Requirements:
1. Structure into clean sections: Executive Summary, Key Scientific Mechanisms, Comparative Evidence, Methodological Trade-offs, and Future Directions.
2. Ground every claim explicitly in the retrieved papers using standard citations: (Author et al., Year).
3. Conclude with a complete References list containing full titles, authors, years, and DOIs."""

        try:
            res = genai_client.models.generate_content(
                model=config.AI_MODEL, contents=prompt, config=model_config
            )
            return res.text.strip()
        except Exception as e:
            return f"Error during ASTA ScholarQA synthesis: {e}"


def run_asta_workflow(query: str, mode: Optional[str] = None) -> str:
    """Entry point for executing ASTA workflow on a query."""
    router = AstaTaskRouter()
    classification = router.classify_intent(query)
    task_class = mode or classification.get("task_class", "scholar_qa")

    print(f"[ASTA Strategy] Query: '{query}'")
    print(f"[ASTA Strategy] Classified Task: {task_class} (confidence: {classification.get('confidence')})")

    # Step 1: Discover candidate papers via Semantic Scholar / Inciteful
    print("[ASTA Discovery] Searching candidate papers...")
    s2_results = s2_api.search_papers(query, max_results=15)
    candidates = s2_results if isinstance(s2_results, list) else []

    if task_class == "table_digest":
        builder = AstaTableBuilder()
        return builder.build_comparison_table(candidates, query)
    elif task_class == "scholar_qa":
        synthesizer = AstaScholarQASynthesizer()
        return synthesizer.synthesize(query, candidates)
    else:
        # Default ScholarQA
        synthesizer = AstaScholarQASynthesizer()
        return synthesizer.synthesize(query, candidates)
