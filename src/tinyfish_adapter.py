"""
TinyFish API Adapter for Paper Agent
Provides fast, zero-cost-first functions for:
1. Free Search API (api.search.tinyfish.ai) - 0 credits - research paper discovery
2. Free Fetch API (api.fetch.tinyfish.ai) - 0 credits - fast abstract/text extraction
3. Stealth Web Agent (agent.tinyfish.ai/v1/automation/run) - uses credits - selective PDF fallback for tough/CAPTCHA paywalled sites
"""

import os
import re
import uuid
import logging
import requests
from typing import List, Dict, Any, Optional

from network_failures import SearchReachability, is_connection_failure

try:
    from config import TINYFISH_API_KEY
except ImportError:
    TINYFISH_API_KEY = os.environ.get("TINYFISH_API_KEY", "")

import random

logger = logging.getLogger(__name__)

_tf_key_index = random.randint(0, 999)

def _get_tinyfish_api_key() -> str:
    global _tf_key_index
    keys_raw = os.environ.get("TINYFISH_API_KEYS") or os.environ.get("TINYFISH_API_KEY") or ""
    keys = [k.strip() for k in keys_raw.replace(",", " ").split() if k.strip()]
    if not keys:
        return ""
    key = keys[_tf_key_index % len(keys)]
    _tf_key_index += 1
    return key


def search_research_papers(
    query: str, page: int = 0, *, reachability: SearchReachability | None = None,
) -> List[Dict[str, Any]]:
    """
    Search research papers via TinyFish Search API.
    Cost: 0 Credits (FREE).
    Latency: 1-2 seconds.
    """
    api_key = _get_tinyfish_api_key()
    if not api_key:
        logger.warning("[TinyFish] No TINYFISH_API_KEY found. Skipping Search API.")
        return []

    url = "https://api.search.tinyfish.ai"
    headers = {"X-API-Key": api_key}
    params = {
        "query": query,
        "domain_type": "research_paper",
        "page": page
    }

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=15)
        if reachability is not None:
            reachability.responded = True
        if resp.status_code == 200:
            data = resp.json()
            raw_results = data.get("results", [])
            papers = []
            for item in raw_results:
                paper_id = f"tf_{uuid.uuid4().hex[:8]}"
                doi_str = None
                
                # Check DOI in item URL or pdf_url
                item_url = item.get("url", "")
                if item_url and "10." in item_url:
                    doi_match = re.search(r'10\.\d{4,9}/[-._;()/:A-Za-z0-9]+', item_url)
                    if doi_match:
                        doi_str = doi_match.group(0).rstrip('.')
                        paper_id = f"DOI:{doi_str}"

                paper = {
                    "paperId": paper_id,
                    "title": item.get("title", "").strip(),
                    "abstract": item.get("snippet", "").strip(),
                    "year": item.get("year"),
                    "authors": [{"name": a} for a in item.get("authors", [])] if isinstance(item.get("authors"), list) else [],
                    "venue": item.get("venue", ""),
                    "citationCount": item.get("cited_by_count", 0),
                    "url": item_url,
                    "pdf_url": item.get("pdf_url"),
                    "externalIds": {"DOI": doi_str} if doi_str else {}
                }
                papers.append(paper)
            if reachability is not None and isinstance(raw_results, list):
                reachability.search_succeeded = True
            logger.info(f"[TinyFish Search] Retrieved {len(papers)} papers for query: '{query}' (Page {page})")
            return papers
        else:
            logger.warning(f"[TinyFish Search] HTTP {resp.status_code}: {resp.text}")
    except Exception as e:
        if reachability is not None and is_connection_failure(e):
            reachability.unreachable_provider = "TinyFish"
        logger.error(f"[TinyFish Search] Error: {e}")

    return []


def fetch_page_markdown(url: str) -> Optional[str]:
    """
    Fetch raw content/abstract from a paper URL via TinyFish Fetch API.
    Cost: 0 Credits (FREE).
    """
    api_key = _get_tinyfish_api_key()
    if not api_key:
        return None

    api_endpoint = "https://api.fetch.tinyfish.ai"
    headers = {"X-API-Key": api_key, "Content-Type": "application/json"}
    payload = {"urls": [url]}

    try:
        resp = requests.post(api_endpoint, headers=headers, json=payload, timeout=25)
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            if results and "content" in results[0]:
                return results[0]["content"]
    except Exception as e:
        logger.error(f"[TinyFish Fetch] Error fetching {url}: {e}")

    return None


def scrape_pdf_url_via_stealth_agent(paper_url: str) -> Optional[str]:
    """
    Locate open-access PDF download URL via TinyFish Stealth Web Agent.
    Cost: Consumes Automation Credits.
    ONLY invoke when all free open-access sources (Unpaywall, PMC, arXiv, regex) fail.
    """
    if os.environ.get(
        "PAPER_AGENT_TINYFISH_STEALTH_ENABLED", "false"
    ).strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    api_key = _get_tinyfish_api_key()
    if not api_key:
        return None
    agent_url = "https://agent.tinyfish.ai/v1/automation/run"
    headers = {"X-API-Key": api_key, "Content-Type": "application/json"}
    session_id = str(uuid.uuid4())

    payload = {
        "url": paper_url,
        "goal": "Locate direct full-text open access PDF download URL. Return JSON with key 'pdf_url'.",
        "browser_profile": "stealth",
        "session_id": session_id,
        "proxy_config": {"enabled": True, "type": "tetra", "country_code": "US"},
        "agent_config": {"max_duration_seconds": 60, "max_steps": 20}
    }

    try:
        logger.info(f"[TinyFish Stealth Agent] Invoking agent fallback for {paper_url}")
        resp = requests.post(agent_url, headers=headers, json=payload, timeout=70)
        if resp.status_code == 200:
            result_data = resp.json().get("result")
            if isinstance(result_data, dict):
                pdf_url = result_data.get("pdf_url") or result_data.get("url")
                if pdf_url and (pdf_url.endswith(".pdf") or "pdf" in pdf_url.lower()):
                    return pdf_url
    except Exception as e:
        logger.error(f"[TinyFish Stealth Agent] Exception for {paper_url}: {e}")

    return None
