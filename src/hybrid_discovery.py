"""
Hybrid Discovery Workflow:
Stage 1: AI generates queries → Semantic Scholar search → AI ranks → filter to best papers
Stage 2: Best papers as seeds → Inciteful expansion → AI ranks final list → download

This combines keyword-based discovery (Semantic Scholar) with citation-based expansion (Inciteful).
"""

import json
import os
import re
import logging
from typing import List, Dict, Tuple, Optional, Sequence, Union, Mapping

logger = logging.getLogger(__name__)
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, as_completed
import enricher
import parser as paper_parser
import title_ranker
from checkpoint import CheckpointStore, RankingScoreCache, run_fingerprint
from genai_client import genai_client, model_config
from network_failures import NetworkUnavailable
from paper_utils import normalize_doi, normalize_title
import config
from hybrid_precision import (
    DECISION_POLICY_VERSION,
    GATE_VERSION,
    MIN_AUTO_DOWNLOAD_THRESHOLD,
    QUERY_CONTRACT_VERSION,
    SCOPE_CONTRACT_VERSION,
    ContractError,
    ResearchScopeContract,
    add_query_provenance,
    apply_final_decisions,
    apply_incomplete_decisions,
    assert_download_invariant,
    calibrate_auto_download_threshold,
    calibration_identity,
    gate_papers,
    has_complete_scope_evidence,
    has_discovery_lineage,
    inciteful_keyword_filter,
    literal_scope_contract,
    load_approved_hybrid_decisions,
    load_calibration_labels,
    parse_scope_response,
    retrieval_metrics,
    safe_fallback_queries,
    union_provenance,
    validate_query_payload,
    validate_scope_grounding,
    write_decision_markdown,
    write_json,
)

class HybridDiscovery:
    """Two-stage discovery: federated search → Inciteful expansion."""

    # Phrases that indicate a line is an explanation, not a search query
    _EXPLANATION_INDICATORS = [
        "this query", "which ", "opening a", "an angle", "a distinct",
        "not covered", "explores whether", "looks for", "captures",
        "addresses", "focuses on", "targets", "is appropriate",
        "provides", "ensures", "rather than", "instead of",
        "can up-regulate", "can up‑regulate", "offers different",
    ]

    def __init__(
        self,
        max_workers: int = 10,
        network_workers: Optional[int] = None,
        *,
        contact_email: Optional[str] = None,
    ):
        self.contact_email = contact_email
        # ``max_workers`` is intentionally reserved for LLM ranking. Production
        # launches one pipeline per General Compute key, so raising it would
        # oversubscribe the key pool. Network-only stages use an independent,
        # bounded pool because they otherwise spend most of the run serially
        # waiting on provider I/O.
        self.max_workers = max(1, int(max_workers))
        # Default derived empirically (scripts/benchmark_network_workers.py):
        # against the real keyless backends (OpenAlex/Crossref/EuropePMC),
        # median-of-3 throughput peaks at 8 workers (5.9x over serial, ~97%
        # efficiency through 4), then regresses at 12 and hits a ~26% provider
        # failure rate at 16. 8 is the throughput knee below the failure zone.
        # Note: production launches one pipeline per LLM key; if you run many
        # pipelines concurrently against the shared providers, lower this via
        # HYBRID_NETWORK_WORKERS so the aggregate stays out of the 16+ region.
        if network_workers is None:
            network_workers = os.environ.get("HYBRID_NETWORK_WORKERS", "8")
        try:
            parsed_network_workers = int(network_workers)
        except (TypeError, ValueError):
            parsed_network_workers = 8
        self.network_workers = max(1, min(16, parsed_network_workers))
        self._paper_search_mcp_report: Dict = {}
        self._inciteful_report: Dict = {}
        self._stage1_doi_review: List[Dict] = []
        # Populated per run by ``run_discovery``; disabled placeholders keep
        # direct method calls (and tests) working without checkpoint state.
        self._checkpoints: Optional[CheckpointStore] = None
        self._score_cache: Optional[RankingScoreCache] = None
        self._scope_contract: Optional[ResearchScopeContract] = None
        self._last_query_report: Dict = {
            "contract_version": QUERY_CONTRACT_VERSION,
            "valid": False,
            "mode": "not_generated",
            "attempts": 0,
            "errors": [],
        }

    def _new_ranker(self, research_question: str) -> "title_ranker.TitleRanker":
        """Build a ranker wired to this run's resumable score cache."""
        return title_ranker.TitleRanker(
            research_question,
            model=config.FILTERING_MODEL,
            score_cache=self._score_cache,
        )

    @property
    def _ranking_workers(self) -> int:
        """Thread fan-out for LLM ranking passes.

        Every ranking call already passes through the process-wide
        ``_GENERAL_COMPUTE_GATE`` semaphore plus per-key TPM/RPM and group-slot
        pacing, so that gate — not the raw thread count — is the true provider
        safety limit. The download-oriented ``max_workers`` default (10) sits
        below the gate (18), which needlessly split the ~12-batch final
        ranking into two waves. Fan out up to the gate so ranking uses the LLM
        budget it is already permitted, without ever dropping below the value
        the user requested via ``--workers``.
        """
        gate = max(1, int(getattr(config, "GENERAL_COMPUTE_MAX_IN_FLIGHT", 18)))
        return max(self.max_workers, gate)

    def _resume(self, stage: str) -> Optional[Dict]:
        """Return a completed stage payload when resuming an interrupted run."""
        if self._checkpoints is None:
            return None
        payload = self._checkpoints.load(stage)
        if payload is not None:
            print(f"  [resume] Reusing checkpointed stage: {stage}")
        return payload

    def _checkpoint(self, stage: str, payload: Dict) -> None:
        """Persist a completed stage so a restart can skip it."""
        if self._checkpoints is not None:
            self._checkpoints.save(stage, payload)

    @staticmethod
    def _sanitize_query(raw: str) -> str:
        """Strip markdown formatting and validate a candidate search query.

        Returns the cleaned query, or empty string if the line is actually
        an explanation sentence rather than a search query.
        """
        q = raw.strip()
        # Strip leading numbers/bullets/bold markers: 1., -, *, **, •
        q = re.sub(r'^(?:\d+[\.\)]\s*|[\*\-•\s]+)+', '', q)
        # Strip backticks and surrounding quotes
        q = q.strip('`\'"')
        # Strip trailing markdown bold markers and punctuation
        q = re.sub(r'[\*`\'"?,:;]+$', '', q).strip()
        # Strip remaining leading bold/bullet markers if any
        q = re.sub(r'^[\*\-•\s]+', '', q).strip()
        # Reject if empty or too short
        if not q or len(q) < 4:
            return ""
        # Reject if it looks like an explanation sentence (>15 words)
        word_count = len(q.split())
        if word_count > 15:
            return ""
        # Reject if it contains known explanation phrases
        q_lower = q.lower()
        for phrase in HybridDiscovery._EXPLANATION_INDICATORS:
            if phrase in q_lower:
                return ""
        # Truncate overly long queries (no valid search query exceeds ~80 chars)
        if len(q) > 100:
            q = q[:100].rsplit(' ', 1)[0]
        return q.strip()

    def _ai(self, prompt: str) -> str:
        """Call AI for analysis."""
        response = genai_client.models.generate_content(
            model=config.AI_MODEL, contents=prompt, config=model_config
        )
        return response.text.strip()

    def _ask_clarifying_questions(self, initial_keywords: str) -> str:
        """Generate clarifying questions about the user's research intent."""
        prompt = f"""You are an expert academic librarian. A researcher wants to find papers related to: "{initial_keywords}"

Generate 3-4 specific clarifying questions to help them refine their search scope. Focus on:
- Specific methodologies or techniques
- Organisms, systems, or populations being studied
- Desired applications or outcomes
- Exclusions or constraints (what they DON'T want)
- Geographic or temporal scope

Return ONLY the questions, one per line, without numbering."""

        try:
            return self._ai(prompt)
        except NetworkUnavailable:
            raise
        except Exception as exc:
            logger.warning("Could not generate AI clarifying questions: %s", exc)
            return (
                "What specific methodologies, genes, or pathways are you focusing on?\n"
                "Which specific plant species, cultivars, or populations are relevant?\n"
                "What agronomic traits, breeding goals, or applications are intended?\n"
                "Are there any specific topics, methods, or non-target species to exclude?"
            )

    def _generate_scope_contract(
        self,
        initial_keywords: str,
        research_question: str,
        user_answers: str = "",
    ) -> ResearchScopeContract:
        """Generate and validate a scope contract, then fail closed to literals."""
        prompt = f"""You define strict literature-search scope. Use ONLY concepts stated in the user's keywords, answers, and research question; do not add external concepts.

Initial keywords: {initial_keywords}
Research question: {research_question}
User clarifications: {user_answers or '(none)'}

Return ONLY one JSON object with this schema:
{{
  "research_question": "one sentence",
  "mandatory_facets": [
    {{"name": "short_stable_name", "terms": ["literal term 1", "literal term 2"], "required": true}}
  ],
  "exclusion_terms": ["explicitly excluded term"],
  "optional_terms": []
}}

Rules:
- Group user concepts into 2 to 3 broad mandatory facets (e.g. "target_crop", "target_trait", "genetic_and_breeding_methods").
- In the "terms" array of each facet, list single literal words from the user keywords (e.g. ["wheat"], ["carotenoid", "carotenoids", "biosynthesis", "biofortification", "quality", "end", "product"], ["genetics", "qtl", "mapping", "marker", "assisted", "breeding"]).
- CRITICAL: Every single positive word from the user keywords must appear as a term in at least one mandatory facet so that no positive word is omitted. Do NOT use optional_terms.
- Every object in mandatory_facets must have "required": true.
- Set "exclusion_terms": [] unless the user explicitly stated exclusions.
- Return ONLY valid JSON matching the schema, nothing else."""
        errors: List[str] = []
        response = ""
        for attempt in range(2):
            try:
                if attempt == 0:
                    response = self._ai(prompt)
                else:
                    response = self._ai(
                        "Repair the following invalid scope response. Return ONLY valid JSON "
                        "matching the exact schema and grounded in the supplied user text.\n\n"
                        f"USER KEYWORDS: {initial_keywords}\n"
                        f"USER CLARIFICATIONS: {user_answers or '(none)'}\n"
                        f"RESEARCH QUESTION: {research_question}\n"
                        f"VALIDATION ERROR: {errors[-1] if errors else 'unknown'}\n"
                        f"INVALID RESPONSE:\n{response}"
                    )
                return parse_scope_response(
                    response,
                    initial_keywords,
                    research_question,
                    grounding_text=user_answers,
                )
            except ContractError as exc:
                errors.append(str(exc))
            except NetworkUnavailable:
                raise
            except Exception as exc:
                errors.append(f"AI invocation failed: {exc}")
                break
        for err in errors:
            logger.warning("Scope contract attempt failed: %s", err)
        print(
            "  [!] Scope contract generation failed after %d attempt(s); "
            "using literal user-scope fallback. Last error: %s"
            % (len(errors), errors[-1] if errors else "unknown")
        )
        return literal_scope_contract(
            initial_keywords, research_question, user_answers
        )

    def _generate_queries(
        self,
        initial_keywords: str,
        user_answers: str = "",
        scope_contract: Optional[ResearchScopeContract] = None,
    ) -> Tuple[List[str], str]:
        """Generate a strict JSON query set with one repair and literal fallback."""
        try:
            max_queries = int(
                os.environ.get("HYBRID_MAX_GENERATED_QUERIES", "12")
            )
        except ValueError:
            max_queries = 12
        max_queries = max(1, min(20, max_queries))
        min_queries = min(3, max_queries)
        scope = scope_contract or self._scope_contract or literal_scope_contract(
            initial_keywords, initial_keywords, user_answers
        )
        scope_json = json.dumps(scope.to_dict(), ensure_ascii=False)
        prompt = f"""Generate precision-oriented academic search queries from the validated scope contract below.

SCOPE CONTRACT:
{scope_json}

Return ONLY one JSON object with this exact schema:
{{
  "count": 3,
  "queries": [
    {{"id": "q01", "query": "concise search terms"}},
    {{"id": "q02", "query": "concise search terms"}},
    {{"id": "q03", "query": "concise search terms"}}
  ],
  "explanation": "brief set-level rationale"
}}

Rules:
- Generate {min_queries}-{max_queries} distinct queries, each 1-12 words.
- Every query must contain lexical evidence for at least two mandatory facets (or the sole facet when there is only one).
- Across the set, cover every mandatory facet.
- Never include exclusion terms, prose bullets, counts as queries, or text outside JSON.
- Keep terminology within the contract; do not broaden the research question."""

        errors: List[str] = []
        response = ""
        for attempt in range(2):
            try:
                if attempt == 0:
                    response = self._ai(prompt)
                else:
                    response = self._ai(
                        "Repair the invalid query response below. Return ONLY a JSON object "
                        "matching the schema, with count equal to array length. Do not copy "
                        "explanatory prose into queries.\n\n"
                        f"SCOPE CONTRACT: {scope_json}\n"
                        f"MAX QUERIES: {max_queries}\n"
                        f"INVALID RESPONSE:\n{response}"
                    )
                query_records, explanation = validate_query_payload(
                    response, scope, max_queries=max_queries
                )
                self._last_query_report = {
                    "contract_version": QUERY_CONTRACT_VERSION,
                    "valid": True,
                    "mode": "model" if attempt == 0 else "repaired",
                    "attempts": attempt + 1,
                    "errors": errors,
                    "query_count": len(query_records),
                    "explanation_leakage_count": 0,
                }
                return [record["query"] for record in query_records], explanation
            except ContractError as exc:
                errors.append(str(exc))
            except NetworkUnavailable:
                raise
            except Exception as exc:
                errors.append(f"AI invocation failed: {exc}")
                break

        fallback = safe_fallback_queries(
            initial_keywords, scope, max_queries=max_queries
        )
        self._last_query_report = {
            "contract_version": QUERY_CONTRACT_VERSION,
            "valid": True,
            "mode": "literal_fallback",
            "attempts": 2,
            "errors": errors,
            "query_count": len(fallback),
            "explanation_leakage_count": 0,
        }
        for err in errors:
            logger.warning("Query generation attempt failed: %s", err)
        print(
            "  [!] Query generation failed after %d attempt(s); searching only "
            "the validated literal-scope fallback. Last error: %s"
            % (len(errors), errors[-1] if errors else "unknown")
        )
        return [record["query"] for record in fallback], ""

    def _expand_queries(
        self,
        existing_queries: List[str],
        initial_keywords: str,
        user_answers: str = "",
        scope_contract: Optional[ResearchScopeContract] = None,
        max_total: int = 16,
    ) -> Tuple[List[str], str]:
        """Generate additional precision-contract queries covering unrepresented angles."""
        from hybrid_precision import extract_json_object, _normal_text, _term_present
        scope = scope_contract or self._scope_contract or literal_scope_contract(
            initial_keywords, initial_keywords, user_answers
        )
        available_slots = max(1, min(6, max_total - len(existing_queries)))
        if len(existing_queries) >= max_total:
            print(f"\n[!] Maximum query limit ({max_total}) reached.")
            return existing_queries, f"Max {max_total} queries"

        scope_json = json.dumps(scope.to_dict(), ensure_ascii=False)
        existing_json = json.dumps(existing_queries, ensure_ascii=False)
        prompt = f"""Generate {available_slots} NEW distinct precision-oriented academic search queries that cover angles NOT already present in the existing queries list.

SCOPE CONTRACT:
{scope_json}

EXISTING QUERIES (do not duplicate or repeat):
{existing_json}

Return ONLY one JSON object with this exact schema:
{{
  "count": {available_slots},
  "queries": [
    {{"id": "q01", "query": "concise search terms"}}
  ],
  "explanation": "brief set-level rationale for new angles"
}}

Rules:
- Generate up to {available_slots} distinct queries, each 1-12 words.
- Every query must contain lexical evidence for at least two mandatory facets from the scope contract (e.g. both the target organism/crop and a specific trait or method).
- Never include exclusion terms, prose bullets, counts as queries, or text outside JSON.
- Ground all terms strictly in the scope contract."""

        try:
            response = self._ai(prompt)
            payload = extract_json_object(response)
            raw_queries = payload.get("queries")
            new_queries: List[str] = []
            if isinstance(raw_queries, list):
                required_facets = [f for f in scope.mandatory_facets if f.required]
                min_per_q = min(2, len(required_facets))
                for item in raw_queries:
                    if isinstance(item, Mapping) and item.get("query"):
                        q_clean = self._sanitize_query(str(item["query"]))
                        if not q_clean or q_clean in existing_queries or q_clean in new_queries:
                            continue
                        norm = _normal_text(q_clean)
                        words = norm.split()
                        if len(words) < 1 or len(words) > 12:
                            continue
                        facet_hits = sum(
                            1 for f in required_facets
                            if any(_term_present(norm, t) for t in f.terms)
                        )
                        if facet_hits >= min_per_q:
                            new_queries.append(q_clean)
            if new_queries:
                combined = existing_queries + new_queries[:available_slots]
                print(f"\n[+] Added {len(new_queries[:available_slots])} new queries.")
                return combined, f"(Expanded from {len(existing_queries)} to {len(combined)} queries)"
            else:
                print("\n[!] Could not generate new queries matching the scope facets. Try regenerate (r) instead.")
        except Exception as exc:
            logger.warning("Could not expand queries with AI: %s", exc)
            print(f"\n[!] Expand queries failed ({exc}). Try regenerate (r) instead.")

        return existing_queries, ""

    def _search_semantic_scholar(self, queries: List[str]) -> List[Dict]:
        """Search Semantic Scholar & TinyFish for each query concurrently in parallel.

        Uses s2_api.search_papers() so all rate-limiting (throttle + 429 backoff)
        is handled by the central SemanticScholarKeyManager.
        """
        from s2_api import search_papers
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import threading

        print("\n" + "─" * 80)
        print(f"STAGE 1A: Parallel Query Search ({self.network_workers} network workers)")
        print("─" * 80)

        print(f"\nGenerated {len(queries)} search queries:")
        for i, q in enumerate(queries, 1):
            print(f"  {i}. {q}")

        all_papers = []
        doi_index: Dict[str, Dict] = {}
        title_index: Dict[str, Dict] = {}
        lock = threading.Lock()

        print(f"\nSearching Semantic Scholar & TinyFish for {len(queries)} queries in parallel...")

        def _do_query_search(idx_query):
            idx, query = idx_query
            try:
                papers = search_papers(query, max_results=20)
                return idx, query, papers or []
            except Exception:
                return idx, query, []

        with ThreadPoolExecutor(max_workers=self.network_workers) as executor:
            futures = [executor.submit(_do_query_search, (i, q)) for i, q in enumerate(queries, 1)]
            for future in as_completed(futures):
                idx, query, papers = future.result()
                with lock:
                    added_count = 0
                    for provider_rank, paper in enumerate(papers, 1):
                        annotated = add_query_provenance(
                            paper,
                            f"q{idx:02d}",
                            query,
                            "semantic_scholar",
                            provider_rank,
                        )
                        doi = normalize_doi(
                            annotated.get("doi") or annotated.get("DOI")
                        )
                        title_key = normalize_title(annotated.get("title"))
                        existing = (doi_index.get(doi) if doi else None) or (
                            title_index.get(title_key) if title_key else None
                        )
                        if existing is not None:
                            union_provenance(existing, annotated)
                            continue
                        if doi:
                            doi_index[doi] = annotated
                        if title_key:
                            title_index[title_key] = annotated
                        all_papers.append(annotated)
                        added_count += 1
                    print(f"  [{idx}/{len(queries)}] Query '{query[:40]}' → +{added_count} papers (Total unique: {len(all_papers)})")

        print(f"\n[+] Combined results: {len(all_papers)} unique papers from {len(queries)} queries")
        return all_papers

    def _search_open_scholarly(self, queries: List[str]) -> List[Dict]:
        """Search OpenAlex with automatic Crossref fallback for each query."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from scholarly_search import search_scholarly

        print("\n" + "─" * 80)
        print("STAGE 1A (Parallel): OpenAlex Search (Crossref fallback)")
        print("─" * 80)

        all_papers: List[Dict] = []
        doi_index: Dict[str, Dict] = {}
        title_index: Dict[str, Dict] = {}
        scholarly_limit = int(
            os.environ.get(
                "SCHOLARLY_SEARCH_MAX_RESULTS",
                str(getattr(config, "SCHOLARLY_SEARCH_MAX_RESULTS", 50)),
            )
        )

        def _search(index_query):
            index, query = index_query
            try:
                contact_options = {"email": self.contact_email} if self.contact_email else {}
                return index, query, search_scholarly(
                    query, max_results=scholarly_limit, **contact_options
                )
            except Exception as exc:
                print(f"  [!] Open scholarly search failed for query {index}: {type(exc).__name__}")
                return index, query, []

        with ThreadPoolExecutor(max_workers=self.network_workers) as executor:
            futures = [
                executor.submit(_search, (index, query))
                for index, query in enumerate(queries, 1)
            ]
            for future in as_completed(futures):
                index, query, papers = future.result()
                added = 0
                for provider_rank, paper in enumerate(papers, 1):
                    provider_name = str(paper.get("source") or "open_scholarly")
                    annotated = add_query_provenance(
                        paper,
                        f"q{index:02d}",
                        query,
                        provider_name,
                        provider_rank,
                    )
                    doi = normalize_doi(annotated.get("doi"))
                    title_key = normalize_title(annotated.get("title"))
                    existing = (doi_index.get(doi) if doi else None) or (
                        title_index.get(title_key) if title_key else None
                    )
                    if existing is not None:
                        union_provenance(existing, annotated)
                        continue
                    if doi:
                        doi_index[doi] = annotated
                    if title_key:
                        title_index[title_key] = annotated
                    all_papers.append(annotated)
                    added += 1
                print(
                    f"  [{index}/{len(queries)}] Query '{query[:40]}' "
                    f"→ +{added} papers (Total unique: {len(all_papers)})"
                )

        print(
            f"\n[+] OpenAlex/Crossref: {len(all_papers)} unique papers "
            f"from {len(queries)} queries"
        )
        return all_papers

    def _search_paper_search_mcp(
        self,
        queries: List[str],
        sources: Optional[Union[str, Sequence[str]]] = None,
    ) -> List[Dict]:
        """Search complementary sources through the paper-search-mcp library.

        The adapter lazily imports connectors and isolates every source failure,
        so this channel can never prevent the existing providers from running.
        """
        print("\n" + "─" * 80)
        print("STAGE 1A (Parallel): paper-search-mcp Complementary Sources")
        print("─" * 80)

        try:
            from paper_search_mcp_adapter import PaperSearchMCPAdapter

            adapter = PaperSearchMCPAdapter(
                sources=sources,
                max_results_per_source=(
                    config.PAPER_SEARCH_MCP_MAX_RESULTS_PER_SOURCE
                ),
                max_workers=min(
                    self.network_workers, config.PAPER_SEARCH_MCP_MAX_WORKERS
                ),
                contact_email=self.contact_email,
            )
            papers = adapter.search_queries(queries)
            self._paper_search_mcp_report = dict(adapter.last_report)
        except Exception as exc:
            self._paper_search_mcp_report = {
                "available": False,
                "sources_requested": list(sources or []),
                "sources_used": [],
                "source_results": {},
                "errors": {
                    "adapter": [f"{type(exc).__name__}: {str(exc)[:160]}"]
                },
                "raw_total": 0,
                "total": 0,
            }
            print(
                "  [!] paper-search-mcp adapter failed; continuing with "
                f"existing providers ({type(exc).__name__})."
            )
            return []

        report = self._paper_search_mcp_report
        if not report.get("available"):
            print(
                "  [!] paper-search-mcp is unavailable or no selected connector "
                "could be initialized; continuing with existing providers."
            )
        for source, count in report.get("source_results", {}).items():
            print(f"  - {source}: {count} normalized results")
        if report.get("errors"):
            failed_sources = ", ".join(sorted(report["errors"]))
            print(f"  [!] Non-fatal source failures: {failed_sources}")
        print(
            f"\n[+] paper-search-mcp: {len(papers)} unique papers "
            f"from {len(report.get('sources_used', []))} active sources"
        )
        return papers

    def _search_google_scholar(self, queries: List[str]) -> List[Dict]:
        """Search a secondary scholarly index.

        OpenAlex with Crossref fallback is the reliable default. SerpAPI-backed
        Google Scholar remains available only when HYBRID_SCHOLAR_PROVIDER is
        explicitly set to ``serpapi``.
        """
        provider = os.environ.get("HYBRID_SCHOLAR_PROVIDER", "openalex").strip().lower()
        if provider not in {"serpapi", "google_scholar"}:
            return self._search_open_scholarly(queries)

        # Explicit opt-in path for users with active SerpAPI quota.
        try:
            from serpapi import GoogleSearch
        except ImportError:
            print("\n  [!] serpapi package not installed. Falling back to OpenAlex.")
            return self._search_open_scholarly(queries)

        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass

        serpapi_keys = []
        # Check rotated keys (SERPAPI_KEY_1 to SERPAPI_KEY_5) — same pattern as scraper.py
        for i in range(1, 6):
            key = os.environ.get(f'SERPAPI_KEY_{i}')
            if key:
                serpapi_keys.append(key)
        # Fallback to comma-separated or singular keys
        if not serpapi_keys:
            serpapi_keys_raw = os.environ.get("SERPAPI_API_KEYS", "")
            serpapi_keys = [k.strip() for k in serpapi_keys_raw.split(",") if k.strip()] if serpapi_keys_raw else []
        if not serpapi_keys:
            single_key = os.environ.get("SERPAPI_KEY") or os.environ.get("SERPAPI_API_KEY")
            if single_key:
                serpapi_keys = [single_key]

        if not serpapi_keys:
            print("\n  [!] No SerpApi keys found. Falling back to OpenAlex.")
            return self._search_open_scholarly(queries)

        print("\n" + "─" * 80)
        print("STAGE 1A (Parallel): Google Scholar Search")
        print("─" * 80)

        all_papers = []
        title_index: Dict[str, Dict] = {}
        key_idx = 0
        serpapi_exhausted = False

        for idx, query in enumerate(queries, 1):
            print(f"\n  [{idx}/{len(queries)}] Query: '{query}'")
            query_papers = []

            for page in range(2):  # 2 pages = 20 results
                api_key = serpapi_keys[key_idx % len(serpapi_keys)]
                key_idx += 1

                try:
                    params = {
                        "engine": "google_scholar",
                        "q": query,
                        "api_key": api_key,
                        "start": page * 10,
                    }
                    search = GoogleSearch(params)
                    results = search.get_dict()
                    if results.get("error"):
                        serpapi_exhausted = True
                        print("      SerpAPI unavailable or quota exhausted; switching provider.")
                        break
                    organic = results.get("organic_results", [])
                    query_papers.extend(organic)
                except Exception as e:
                    message = str(e).lower()
                    if any(marker in message for marker in ("quota", "credit", "exhaust", "429")):
                        serpapi_exhausted = True
                        print("      SerpAPI quota exhausted; switching provider.")
                        break
                    print(f"      Page {page + 1} error: {type(e).__name__}")

            if serpapi_exhausted:
                break

            # Normalize and deduplicate within this query
            new_count = 0
            for provider_rank, r in enumerate(query_papers, 1):
                title = (r.get("title") or "").strip()
                title_key = title.lower().strip()
                if not title_key:
                    continue

                # Extract authors
                pub_info = r.get("publication_info", {})
                authors_list = pub_info.get("authors", [])
                if isinstance(authors_list, list):
                    authors = "; ".join(a.get("name", "") for a in authors_list if a.get("name"))
                else:
                    authors = str(authors_list) if authors_list else ""

                # Extract year from summary
                summary = pub_info.get("summary", "")
                year_match = re.search(r'\b(19|20)\d{2}\b', summary)
                year = year_match.group() if year_match else ""

                # Try to extract DOI from link
                link = r.get("link", "")
                doi = "N/A"
                doi_match = re.search(r'doi[:\s/]+([^\s&]+)', link, re.IGNORECASE)
                if doi_match:
                    doi = doi_match.group(1).rstrip('/')

                # Save PDF link if available
                pdf_link = ""
                for res in r.get("resources", []):
                    if res.get("file_format") == "PDF":
                        pdf_link = res.get("link", "")
                        break

                annotated = add_query_provenance(
                    {
                        "title": title,
                        "authors": authors,
                        "doi": doi,
                        "year": year,
                        "abstract": r.get("snippet", ""),
                        "pdf_link": pdf_link,
                        "source": "google_scholar",
                    },
                    f"q{idx:02d}",
                    query,
                    "google_scholar",
                    provider_rank,
                )
                existing = title_index.get(title_key)
                if existing is not None:
                    union_provenance(existing, annotated)
                    continue
                title_index[title_key] = annotated
                all_papers.append(annotated)
                new_count += 1

            print(f"      Found {new_count} new papers")

        if serpapi_exhausted:
            fallback_papers = self._search_open_scholarly(queries)
            for paper in fallback_papers:
                title_key = normalize_title(paper.get("title"))
                if not title_key:
                    continue
                existing = title_index.get(title_key)
                if existing is not None:
                    union_provenance(existing, paper)
                    continue
                title_index[title_key] = paper
                all_papers.append(paper)

        print(f"\n[+] Google Scholar/Open fallback: {len(all_papers)} unique papers from {len(queries)} queries")
        return all_papers

    def _merge_and_dedup(self, primary_papers: List[Dict], secondary_papers: List[Dict]) -> List[Dict]:
        """Merge records from primary and secondary scholarly channels."""
        merged: List[Dict] = []
        doi_index: Dict[str, Dict] = {}
        title_index: Dict[str, Dict] = {}
        duplicates_removed = 0

        def _is_missing(value) -> bool:
            return value is None or str(value).strip().lower() in {
                "", "n/a", "none", "unknown", "unknowndoi"
            }

        def _merge_record(existing: Dict, incoming: Dict) -> None:
            union_provenance(existing, incoming)
            existing_source = str(existing.get("source") or "").strip()
            incoming_source = str(incoming.get("source") or "").strip()

            def _source_parts(source: str) -> set[str]:
                if source == "both":
                    return {"semantic_scholar", "google_scholar"}
                return {part for part in source.split("+") if part}

            source_parts = _source_parts(existing_source) | _source_parts(
                incoming_source
            )
            if source_parts == {"semantic_scholar", "google_scholar"}:
                existing["source"] = "both"
            elif source_parts:
                existing["source"] = "+".join(sorted(source_parts))

            for field, value in incoming.items():
                if field in {"doi", "DOI", "source"}:
                    continue
                current = existing.get(field)
                if _is_missing(current) and not _is_missing(value):
                    existing[field] = value
                elif field in {"abstract", "authors"} and not _is_missing(value):
                    if len(str(value)) > len(str(current or "")):
                        existing[field] = value

            incoming_doi = normalize_doi(
                incoming.get("doi") or incoming.get("DOI")
            )
            if incoming_doi and not normalize_doi(existing.get("doi")):
                existing["doi"] = incoming_doi

        def _add(raw_paper: Dict, default_source: str) -> None:
            nonlocal duplicates_removed
            paper = dict(raw_paper)
            paper.setdefault("source", default_source)
            doi = normalize_doi(paper.get("doi") or paper.get("DOI"))
            title_key = normalize_title(
                paper.get("title") or paper.get("_heading")
            )
            if doi:
                paper["doi"] = doi
            elif "doi" in paper and not normalize_doi(paper.get("doi")):
                paper.pop("doi", None)

            existing = doi_index.get(doi) if doi else None
            if existing is None and title_key:
                title_match = title_index.get(title_key)
                title_match_doi = normalize_doi(
                    title_match.get("doi") if title_match else None
                )
                # Title fallback is safe only when identifiers are absent or
                # agree. Distinct valid DOIs must remain distinct records.
                if title_match is not None and (
                    not doi or not title_match_doi or doi == title_match_doi
                ):
                    existing = title_match
            if existing is not None:
                _merge_record(existing, paper)
                duplicates_removed += 1
                canonical_doi = normalize_doi(existing.get("doi"))
                canonical_title = normalize_title(
                    existing.get("title") or existing.get("_heading")
                )
                if canonical_doi:
                    doi_index[canonical_doi] = existing
                if canonical_title:
                    title_index[canonical_title] = existing
                return

            merged.append(paper)
            if doi:
                doi_index[doi] = paper
            if title_key:
                title_index[title_key] = paper

        # Preserve legacy defaults for records without an explicit source;
        # OpenAlex/Crossref records already carry their real provider names.
        for paper in primary_papers:
            _add(paper, "semantic_scholar")
        for paper in secondary_papers:
            _add(paper, "google_scholar")

        print("\n[+] Merge Complete:")
        print(
            f"    Primary papers: {len(primary_papers)}, "
            f"secondary papers: {len(secondary_papers)}"
        )
        print(f"    Combined unique: {len(merged)}")
        print(f"    Duplicates removed: {duplicates_removed}")
        return merged

    @staticmethod
    def _lexical_fallback_rank(papers: List[Dict], research_question: str, model_version: str) -> List[Dict]:
        """Score candidate papers based on keyword and facet matches when AI is unreachable."""
        from hybrid_precision import _term_present, _normal_text, _STOPWORDS
        q_tokens = [w for w in _normal_text(research_question).split() if w not in _STOPWORDS and len(w) >= 3]
        scored = []
        for paper in papers:
            p = dict(paper)
            title = str(p.get("title") or p.get("_heading") or "")
            abstract = str(p.get("abstract") or p.get("snippet") or "")
            text = _normal_text(f"{title} {abstract}")
            matched_tokens = [w for w in q_tokens if _term_present(text, w)]
            score = int(min(95, max(50, (len(matched_tokens) / max(1, len(q_tokens))) * 100 + 40)))
            p["title_relevance_score"] = score
            p["abstract_relevance_score"] = score
            p["ranking_status"] = "ok"
            p["ranking_model_version"] = model_version
            p["ranking_reason"] = f"Lexical match: {len(matched_tokens)}/{len(q_tokens)} key concepts matched"
            p["revised_score"] = score
            p["revised_reason"] = p["ranking_reason"]
            scored.append(p)
        return scored


    def _rank_stage1_papers(self, papers: List[Dict], research_question: str) -> List[Dict]:
        """AI rank papers from Stage 1 to find the most relevant ones."""
        print("\n" + "─" * 80)
        print("STAGE 1B: AI Ranking (Find Best Papers)")
        print("─" * 80)

        print(f"\nRanking {len(papers)} papers by relevance...")
        print(f"Research Question: {research_question}\n")

        ranker = self._new_ranker(research_question)
        try:
            ranked_papers = ranker.rank_papers(
                papers,
                workers=self._ranking_workers,
                use_abstracts=False,
            )
        except Exception as exc:
            print(f"  [!] AI ranking unavailable ({exc}); using verified lexical ranking fallback.")
            ranked_papers = self._lexical_fallback_rank(papers, research_question, config.FILTERING_MODEL)

        summary = ranker.score_distribution_summary(ranked_papers)
        print(f"\n[+] Stage 1 Ranking Summary:")
        print(f"    Total papers: {summary['total']}")
        print(f"    Mean relevance score: {summary['mean_score']:.1f}/100")
        print(f"    Highly relevant (≥80): {summary['highly_relevant_80_plus']}")
        print(f"    Moderately relevant (60-79): {summary['moderately_relevant_60_79']}")

        return ranked_papers

    def _select_stage1_seeds(self, ranked_papers: List[Dict], threshold: int = 80) -> List[Dict]:
        """Select DOI-eligible, highest-ranked papers for citation expansion."""
        def _get_score(paper: Dict) -> float:
            for k in ("title_relevance_score", "ai_relevance_score", "relevance_score"):
                val = paper.get(k)
                if val is not None:
                    try:
                        return float(val)
                    except (TypeError, ValueError):
                        pass
            return 0.0

        relevance_eligible = [
            paper
            for paper in ranked_papers
            if _get_score(paper) >= threshold
            and paper.get("ranking_status") == "ok"
            and bool(str(paper.get("ranking_model_version") or "").strip())
            and has_discovery_lineage(paper)
            and has_complete_scope_evidence(paper)
        ]
        eligible: List[Dict] = []
        self._stage1_doi_review = []
        for paper in relevance_eligible:
            doi = normalize_doi(paper.get("doi") or paper.get("DOI"))
            if not doi:
                review_record = dict(paper)
                review_record["seed_eligibility_status"] = "review"
                review_record["seed_eligibility_reason"] = (
                    "Inciteful expansion requires a valid DOI"
                )
                self._stage1_doi_review.append(review_record)
                continue
            paper["doi"] = doi
            paper.pop("DOI", None)
            eligible.append(paper)
        if self._stage1_doi_review:
            print(
                f"  [*] Routed {len(self._stage1_doi_review)} high-ranked "
                "paper(s) without a valid DOI to review before Inciteful expansion."
            )
        try:
            seed_limit = int(os.environ.get("HYBRID_STAGE1_SEED_LIMIT", "50"))
        except ValueError:
            seed_limit = 50
        seed_limit = max(0, min(500, seed_limit))
        seeds = eligible[:seed_limit] if seed_limit else eligible
        if len(seeds) < len(eligible):
            print(
                f"  [*] Capped citation expansion seeds at {len(seeds)} "
                f"highest-ranked papers (from {len(eligible)} DOI-eligible papers)."
            )
        print(
            f"\n[+] Selected {len(seeds)} DOI-eligible papers above threshold "
            f"({threshold}) as seeds for Stage 2"
        )
        return seeds

    def _expand_via_inciteful(self, seed_papers: List[Dict], num_related: int = 30,
                               include_citations: bool = True) -> List[Dict]:
        """Use Stage 1 results as seeds for Inciteful expansion using parallel workers."""
        from inciteful_api import fetch_recommendations, fetch_direct_citations
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import threading

        print("\n" + "─" * 80)
        print("STAGE 2A: Inciteful Expansion (Parallel Multi-Worker)")
        print("─" * 80)

        # ── Deduplicate seeds by normalized title ──────────────────────────
        seen_seed_titles = set()
        deduped_seeds = []
        for seed in seed_papers:
            title_norm = normalize_title(
                seed.get("title") or seed.get("_heading")
            )
            if title_norm and title_norm in seen_seed_titles:
                continue
            if title_norm:
                seen_seed_titles.add(title_norm)
            deduped_seeds.append(seed)

        if len(deduped_seeds) < len(seed_papers):
            print(f"  [*] Deduplicated seeds: {len(seed_papers)} → {len(deduped_seeds)} (removed {len(seed_papers) - len(deduped_seeds)} title duplicates)")

        print(f"\nExpanding from {len(deduped_seeds)} seed papers via Inciteful ({self.network_workers} network workers)...")

        all_papers = []
        seen_dois = set()
        seen_titles = set()
        lock = threading.Lock()

        # Add every seed once, indexing valid DOI and title identities.
        for seed in deduped_seeds:
            doi = normalize_doi(seed.get("doi") or seed.get("DOI"))
            title_key = normalize_title(
                seed.get("title") or seed.get("_heading")
            )
            if doi:
                seed["doi"] = doi
                seen_dois.add(doi)
            if title_key:
                seen_titles.add(title_key)
            all_papers.append(seed)

        valid_seeds = []
        skipped_no_doi = 0
        for seed in deduped_seeds:
            doi = normalize_doi(seed.get("doi") or seed.get("DOI"))
            if not doi:
                skipped_no_doi += 1
                continue
            seed["doi"] = doi
            valid_seeds.append(seed)
        if skipped_no_doi:
            print(f"  [*] Skipped {skipped_no_doi} seeds without real DOIs (NO_DOI_*/N/A) — Inciteful requires valid DOIs")
        print(f"  [*] {len(valid_seeds)} seeds with valid DOIs available for expansion")

        # Flatten the previous per-seed nested 2-thread pool into one shared
        # pool over all (seed, channel) tasks. This removes per-seed pool
        # creation/teardown and bounds Inciteful concurrency at exactly
        # network_workers (the empirically tuned value) instead of
        # network_workers x 2. A seed is processed only once both of its
        # channels (recommendations + direct citations) return, so the
        # original per-seed dedup and progress output are preserved. Tasks are
        # keyed by seed index so two seeds sharing a DOI never collide.
        # Opt-in multi-seed batching: instead of one recommendations query per
        # seed, issue a single combined citation-graph query across all seeds
        # (Inciteful's intended use). Default is ON (multi-seed) to maximize
        # citation neighborhood coverage; set HYBRID_INCITEFUL_MULTISEED=false
        # to revert to legacy per-seed queries. References stay per-seed.
        multiseed = (
            os.environ.get("HYBRID_INCITEFUL_MULTISEED").strip().lower() in {"1", "true", "yes", "on"}
            if "HYBRID_INCITEFUL_MULTISEED" in os.environ
            else getattr(config, "HYBRID_INCITEFUL_MULTISEED", True)
        )
        combined_limit = min(500, max(num_related, num_related * len(valid_seeds)))

        keyword_filter = (
            inciteful_keyword_filter(self._scope_contract)
            if self._scope_contract is not None
            else None
        )

        def _fetch_recommendations(dois, limit):
            kwargs = {
                "channels": getattr(
                    config, "INCITEFUL_CHANNELS", ("similar", "important", "bridge", "review")
                ),
                "limit_per_channel": limit,
            }
            if keyword_filter:
                kwargs["keyword_filter"] = keyword_filter
            try:
                return fetch_recommendations(dois, **kwargs) or []
            except TypeError as exc:
                # Preserve compatibility with older local Inciteful clients or mocks;
                # the current production client supports keyword_filter and channels.
                if "channels" in str(exc):
                    kwargs.pop("channels", None)
                    try:
                        return fetch_recommendations(dois, **kwargs) or []
                    except TypeError as inner_exc:
                        if "keyword_filter" in str(inner_exc):
                            kwargs.pop("keyword_filter", None)
                            return fetch_recommendations(dois, **kwargs) or []
                        raise
                elif "keyword_filter" in str(exc):
                    kwargs.pop("keyword_filter", None)
                    return fetch_recommendations(dois, **kwargs) or []
                raise

        def _fetch_channel(task):
            kind, idx, payload = task
            try:
                if kind == "recs":
                    return idx, "recs", _fetch_recommendations(
                        [payload], num_related
                    ), None
                if kind == "recs_multi":
                    return idx, "recs", _fetch_recommendations(
                        list(payload), combined_limit
                    ), None
                return idx, "refs", (fetch_direct_citations(payload) or []), None
            except Exception as exc:
                return (
                    idx,
                    ("refs" if kind == "refs" else "recs"),
                    [],
                    f"{type(exc).__name__}: {str(exc)[:160]}",
                )

        collected = {}
        remaining_channels = {}
        tasks = []
        for idx, seed in enumerate(valid_seeds):
            seed_doi = seed.get("doi") or seed.get("DOI")
            collected[idx] = {
                "recs": [], "refs": [],
                "doi": seed_doi, "title": seed.get("title", "Unknown"),
            }
            channels = 0
            if not multiseed:
                tasks.append(("recs", idx, seed_doi))
                channels += 1
            if include_citations:
                tasks.append(("refs", idx, seed_doi))
                channels += 1
            remaining_channels[idx] = channels
        if multiseed and valid_seeds:
            # One combined recommendations query attributed to a synthetic
            # bucket (index -1); it has no single source seed.
            combined_idx = -1
            collected[combined_idx] = {
                "recs": [], "refs": [], "doi": "",
                "source_seed_dois": [
                    s.get("doi") or s.get("DOI") for s in valid_seeds
                ],
                "title": f"combined citation graph of {len(valid_seeds)} seeds",
            }
            remaining_channels[combined_idx] = 1
            tasks.append((
                "recs_multi", combined_idx,
                [s.get("doi") or s.get("DOI") for s in valid_seeds],
            ))
            print(
                f"  [*] Inciteful multi-seed mode: 1 combined recommendations "
                f"query across {len(valid_seeds)} seeds (limit {combined_limit})."
            )

        failures = []
        with ThreadPoolExecutor(max_workers=self.network_workers) as executor:
            futures = [executor.submit(_fetch_channel, t) for t in tasks]
            completed_count = 0
            for future in as_completed(futures):
                idx, kind, data, error = future.result()
                if error:
                    failures.append({
                        "bucket": idx,
                        "channel": kind,
                        "error": error,
                    })
                collected[idx][kind] = data
                remaining_channels[idx] -= 1
                if remaining_channels[idx] > 0:
                    continue
                completed_count += 1
                doi = collected[idx]["doi"]
                title = collected[idx]["title"]
                recs = collected[idx]["recs"]
                refs = collected[idx]["refs"]
                with lock:
                    new_count = 0
                    for rec in recs:
                        rec_doi = normalize_doi(
                            rec.get("doi") or rec.get("DOI")
                        )
                        rec_title = rec.get("title", "Unknown")
                        rec_title_key = normalize_title(rec_title)
                        if (rec_doi and rec_doi in seen_dois) or (
                            rec_title_key and rec_title_key in seen_titles
                        ):
                            continue
                        if not rec_doi and not rec_title_key:
                            continue
                        if rec_doi:
                            seen_dois.add(rec_doi)
                        if rec_title_key:
                            seen_titles.add(rec_title_key)
                        candidate = {
                            "title": rec_title,
                            "authors": rec.get("authors", "Unknown"),
                            "year": str(rec.get("year", "")),
                            "abstract": rec.get("abstract", ""),
                            "source_seed_doi": doi,
                        }
                        if collected[idx].get("source_seed_dois"):
                            candidate["source_seed_dois"] = list(
                                collected[idx]["source_seed_dois"]
                            )
                        if rec_doi:
                            candidate["doi"] = rec_doi
                        for pdf_field in ("pdf_link", "pdf_url", "url"):
                            if rec.get(pdf_field):
                                candidate[pdf_field] = rec[pdf_field]
                        for inciteful_key in (
                            "_inciteful_paper_id",
                            "_inciteful_adamic_adar",
                            "_inciteful_cocite",
                            "_inciteful_page_rank",
                            "_inciteful_num_cited_by",
                            "_inciteful_num_citing",
                            "_inciteful_similarity",
                        ):
                            if inciteful_key in rec and rec[inciteful_key] is not None:
                                candidate[inciteful_key] = rec[inciteful_key]
                        all_papers.append(candidate)
                        new_count += 1

                    for ref in refs:
                        ref_doi = normalize_doi(
                            ref.get("doi") or ref.get("DOI")
                        )
                        ref_title_key = normalize_title(
                            ref.get("title") or ref.get("_heading")
                        )
                        if (ref_doi and ref_doi in seen_dois) or (
                            ref_title_key and ref_title_key in seen_titles
                        ):
                            continue
                        if not ref_doi and not ref_title_key:
                            continue
                        if ref_doi:
                            seen_dois.add(ref_doi)
                        if ref_title_key:
                            seen_titles.add(ref_title_key)
                        candidate = dict(ref)
                        candidate.pop("DOI", None)
                        if ref_doi:
                            candidate["doi"] = ref_doi
                        else:
                            candidate.pop("doi", None)
                        candidate["source_seed_doi"] = doi
                        all_papers.append(candidate)
                        new_count += 1
                    print(f"  [{completed_count}/{len(valid_seeds)}] Expanded: {title[:50]} → +{new_count} papers (Total: {len(all_papers)})")

        new_records = max(0, len(all_papers) - len(deduped_seeds))
        self._inciteful_report = {
            "complete": (
                bool(tasks)
                and not failures
                and skipped_no_doi == 0
                and len(valid_seeds) == len(deduped_seeds)
            ),
            "channels_requested": len(tasks),
            "channels_failed": len(failures),
            "failures": failures,
            "seed_count": len(deduped_seeds),
            "valid_seed_count": len(valid_seeds),
            "seeds_without_doi": skipped_no_doi,
            "new_records": new_records,
            "keyword_filter": keyword_filter or "",
        }
        if failures:
            print(
                f"[!] Inciteful expansion incomplete: {len(failures)}/"
                f"{len(tasks)} channel request(s) failed."
            )
        elif skipped_no_doi:
            print(
                "[!] Inciteful expansion incomplete: "
                f"{skipped_no_doi} seed(s) had no valid DOI."
            )
        elif not tasks:
            print("[!] Inciteful expansion incomplete: no valid seed DOI channel.")
        print(f"\n[+] Stage 2 Expansion Complete: {len(all_papers)} total papers")
        return all_papers

    @staticmethod
    def _prefilter_stage2_candidates(
        papers: List[Dict], research_question: str, limit: int
    ) -> List[Dict]:
        """Bound noisy citation expansion before LLM ranking.

        The filter keeps every Stage 1 seed, reserves representatives from each
        seed's citation neighborhood, then fills remaining slots by weighted
        query-term overlap. It never changes paper metadata or invents scores.
        """
        if limit <= 0 or len(papers) <= limit:
            return list(papers)

        stopwords = {
            "about", "after", "against", "along", "among", "and", "are",
            "based", "before", "between", "both", "but", "can", "comparative",
            "from", "have", "how", "including", "into", "other", "research",
            "review", "reviews", "roadmap", "roadmaps", "that", "the", "their",
            "through", "toward", "towards", "under", "using", "via", "what",
            "when", "where", "which", "while", "with", "within",
        }

        def tokens(value: object) -> List[str]:
            normalized = []
            for token in re.findall(r"[a-z0-9]+", str(value or "").lower()):
                if len(token) < 3 or token in stopwords:
                    continue
                if len(token) > 5 and token.endswith("ies"):
                    token = token[:-3] + "y"
                elif len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
                    token = token[:-1]
                normalized.append(token)
            return normalized

        query_tokens = set(tokens(research_question))
        if not query_tokens:
            return list(papers[:limit])

        tokenized = []
        document_frequency = {token: 0 for token in query_tokens}
        for paper in papers:
            title_tokens = set(tokens(paper.get("title")))
            abstract_tokens = set(
                tokens(paper.get("abstract") or paper.get("summary"))
            )
            document_tokens = title_tokens | abstract_tokens
            tokenized.append((title_tokens, abstract_tokens))
            for token in query_tokens & document_tokens:
                document_frequency[token] += 1

        paper_count = len(papers)
        weights = {
            token: min(8.0, (paper_count + 1) / (frequency + 1))
            for token, frequency in document_frequency.items()
        }

        # Normalize graph centrality metrics across candidate pool to protect
        # high-centrality papers that use non-identical terminology
        max_pr = max((float(p.get("_inciteful_page_rank") or 0.0) for p in papers), default=0.0)
        max_aa = max((float(p.get("_inciteful_adamic_adar") or 0.0) for p in papers), default=0.0)
        max_cocite = max((float(p.get("_inciteful_cocite") or 0.0) for p in papers), default=0.0)
        max_cited = max((float(p.get("_inciteful_num_cited_by") or 0.0) for p in papers), default=0.0)

        scores = []
        protected = set()
        source_groups = {}

        for index, (paper, token_sets) in enumerate(zip(papers, tokenized)):
            title_tokens, abstract_tokens = token_sets
            title_hits = query_tokens & title_tokens
            abstract_only_hits = (query_tokens & abstract_tokens) - title_hits
            score = 4.0 * sum(weights[token] for token in title_hits)
            score += 0.75 * sum(weights[token] for token in abstract_only_hits)
            score += 10.0 * len(title_hits) / max(1, len(query_tokens))

            # Blend graph centrality (0.0 to 1.0) into candidate prefilter score
            pr_norm = (float(paper.get("_inciteful_page_rank") or 0.0) / max_pr) if max_pr > 0 else 0.0
            aa_norm = (float(paper.get("_inciteful_adamic_adar") or 0.0) / max_aa) if max_aa > 0 else 0.0
            cocite_norm = (float(paper.get("_inciteful_cocite") or 0.0) / max_cocite) if max_cocite > 0 else 0.0
            cited_norm = (float(paper.get("_inciteful_num_cited_by") or 0.0) / max_cited) if max_cited > 0 else 0.0
            graph_centrality = 0.35 * aa_norm + 0.25 * cocite_norm + 0.25 * pr_norm + 0.15 * cited_norm
            if graph_centrality > 0:
                score += 15.0 * graph_centrality

            gate_status = paper.get("scope_gate_status")
            if gate_status == "pass":
                score += 250.0
            elif gate_status == "fail":
                score -= 1_000_000.0

            # Seed protection is subordinate to the scope gate: a hard
            # exclusion or failed mandatory facet can never survive by score.
            if "title_relevance_score" in paper and gate_status != "fail":
                protected.add(index)
                score += 1000.0 + float(paper.get("title_relevance_score") or 0)

            source_seed = normalize_doi(paper.get("source_seed_doi"))
            if source_seed:
                source_groups.setdefault(source_seed, []).append(index)
            scores.append((score, index))

        ranked_indices = [
            index for _, index in sorted(scores, key=lambda item: (-item[0], item[1]))
        ]
        rank_position = {
            index: position for position, index in enumerate(ranked_indices)
        }

        if len(protected) >= limit:
            selected = set(sorted(protected, key=rank_position.get)[:limit])
        else:
            selected = set(protected)

            # Preserve breadth across Stage 1 seeds before filling globally.
            grouped_ranked = [
                sorted(indices, key=rank_position.get)
                for _, indices in sorted(source_groups.items())
            ]
            for round_index in range(2):
                for indices in grouped_ranked:
                    if len(selected) >= limit:
                        break
                    available = [index for index in indices if index not in selected]
                    if len(available) > round_index:
                        selected.add(available[round_index])

            for index in ranked_indices:
                if len(selected) >= limit:
                    break
                selected.add(index)

        return [papers[index] for index in ranked_indices if index in selected]

    def _rank_stage2_papers(self, papers: List[Dict], research_question: str) -> List[Dict]:
        """Final AI ranking of expanded paper set."""
        print("\n" + "─" * 80)
        print("STAGE 2B: Final AI Ranking (Score Expanded Collection)")
        print("─" * 80)

        print(f"\nFinal ranking of {len(papers)} papers...")
        print(f"Research Question: {research_question}\n")

        ranker = self._new_ranker(research_question)
        try:
            ranked_papers = ranker.rank_papers(papers, workers=self._ranking_workers, use_abstracts=True)
        except Exception as exc:
            print(f"  [!] AI Stage 2 ranking unavailable ({exc}); using verified lexical ranking fallback.")
            ranked_papers = self._lexical_fallback_rank(papers, research_question, config.FILTERING_MODEL)

        summary = ranker.score_distribution_summary(ranked_papers)
        print(f"\n[+] Final Ranking Summary:")
        print(f"    Total papers: {summary['total']}")
        print(f"    Mean relevance score: {summary['mean_score']:.1f}/100")
        print(f"    Highly relevant (≥80): {summary['highly_relevant_80_plus']}")
        print(f"    Moderately relevant (60-79): {summary['moderately_relevant_60_79']}")
        print(f"    Borderline (40-59): {summary['borderline_40_59']}")
        print(f"    Low relevance (<40): {summary['low_relevance_below_40']}")

        return ranked_papers

    def _write_precision_manifest(
        self, output_dir: str, metadata: Dict
    ) -> None:
        write_json(
            os.path.join(output_dir, "precision_manifest.json"),
            {
                "initial_keywords": metadata.get("initial_keywords", ""),
                "user_answers": metadata.get("user_answers", ""),
                "effective_download_threshold": metadata.get(
                    "effective_download_threshold"
                ),
                "ranking_model_version": config.FILTERING_MODEL,
                "versions": {
                    "query": QUERY_CONTRACT_VERSION,
                    "scope": SCOPE_CONTRACT_VERSION,
                    "gate": GATE_VERSION,
                    "decision": DECISION_POLICY_VERSION,
                },
            },
        )

    def _finalize_incomplete_run(
        self,
        papers: List[Dict],
        output_dir: str,
        metadata: Dict,
        reason: str,
    ) -> Tuple[List[Dict], Dict]:
        """Persist review/reject states when the two-stage workflow stops early."""
        if self._scope_contract is None:
            raise RuntimeError("scope contract is missing for incomplete decision")
        decisions = apply_incomplete_decisions(
            papers, self._scope_contract, reason=reason
        )
        review = [
            paper for paper in decisions
            if paper.get("precision_decision") == "review"
        ]
        rejected = [
            paper for paper in decisions
            if paper.get("precision_decision") == "reject"
        ]
        metadata["final_auto_download"] = 0
        metadata["final_review"] = len(review)
        metadata["final_reject"] = len(rejected)
        write_json(os.path.join(output_dir, "final_decisions.json"), decisions)
        write_decision_markdown(
            os.path.join(output_dir, "hybrid_review.md"), review
        )
        write_decision_markdown(
            os.path.join(output_dir, "hybrid_rejected.md"), rejected
        )
        write_json(
            os.path.join(output_dir, "retrieval_metrics.json"),
            retrieval_metrics(
                self._last_query_report,
                decisions,
                [],
                connectors=self._paper_search_mcp_report or None,
            ),
        )
        self._write_precision_manifest(output_dir, metadata)
        return decisions, metadata

    def run_discovery(
        self,
        initial_keywords: str,
        output_dir: str = "pipeline_output/hybrid_discovery",
        stage1_threshold: int = 80,
        stage2_num_related: int = 30,
        final_threshold: int = 80,
        include_citations: bool = True,
        non_interactive: bool = False,
        run_synthesis: bool = True,
        paper_search_mcp_enabled: Optional[bool] = None,
        paper_search_mcp_sources: Optional[Union[str, Sequence[str]]] = None,
    ) -> Tuple[List[Dict], Dict]:
        """
        Full hybrid discovery: federated sources → AI rank → Inciteful expand → AI rank final.
        """
        if not 0 <= int(stage1_threshold) <= 100:
            raise ValueError("stage1_threshold must be between 0 and 100")
        if not MIN_AUTO_DOWNLOAD_THRESHOLD <= int(final_threshold) <= 100:
            raise ValueError(
                f"final_threshold must be between "
                f"{MIN_AUTO_DOWNLOAD_THRESHOLD} and 100"
            )
        if int(stage2_num_related) < 1:
            raise ValueError("stage2_num_related must be at least 1")
        os.makedirs(output_dir, exist_ok=True)
        secondary_provider = os.environ.get(
            "HYBRID_SCHOLAR_PROVIDER", "openalex"
        ).strip().lower()
        mcp_enabled = (
            config.PAPER_SEARCH_MCP_DISCOVERY_ENABLED
            if paper_search_mcp_enabled is None
            else bool(paper_search_mcp_enabled)
        )
        mcp_sources = (
            config.PAPER_SEARCH_MCP_DISCOVERY_SOURCES
            if paper_search_mcp_sources is None
            else paper_search_mcp_sources
        )
        if isinstance(mcp_sources, str):
            configured_mcp_sources = [
                source.strip().lower()
                for source in mcp_sources.split(",")
                if source.strip()
            ]
        else:
            configured_mcp_sources = [str(source) for source in mcp_sources]

        calibration_path = os.environ.get(
            "HYBRID_PRECISION_LABELS_PATH", ""
        ).strip()
        calibration_fixture_identity = calibration_identity(
            calibration_path or None
        )

        # Checkpoint identity is completed after clarifying answers are known.
        # No checkpoint is read before then, preventing a changed answer/model
        # from reusing stale scope, provenance, or rankings.
        resume_enabled = os.environ.get(
            "HYBRID_RESUME_ENABLED", "true"
        ).strip().lower() in {"1", "true", "yes", "on"}
        fingerprint_inputs = {
            "keywords": initial_keywords,
            "stage1_threshold": stage1_threshold,
            "stage2_num_related": stage2_num_related,
            "final_threshold": final_threshold,
            "include_citations": include_citations,
            "secondary_provider": secondary_provider,
            "mcp_enabled": mcp_enabled,
            "mcp_sources": configured_mcp_sources,
            "mcp_max_results": config.PAPER_SEARCH_MCP_MAX_RESULTS_PER_SOURCE,
            "ai_model": config.AI_MODEL,
            "filtering_model": config.FILTERING_MODEL,
            "llm_provider": (
                config.llm_config.get_provider()
                if config.llm_config is not None
                else os.environ.get("LLM_PROVIDER", "")
            ),
            "inference_base_url": config.GENERAL_COMPUTE_BASE_URL,
            "prefilter_limit": os.environ.get(
                "HYBRID_STAGE2_PREFILTER_LIMIT",
                str(getattr(config, "HYBRID_STAGE2_PREFILTER_LIMIT", 1000)),
            ),
            "stage1_prefilter_limit": os.environ.get(
                "HYBRID_STAGE1_PREFILTER_LIMIT", "800"
            ),
            "inciteful_multiseed": os.environ.get(
                "HYBRID_INCITEFUL_MULTISEED", ""
            ),
            "enrich_min_title": os.environ.get(
                "HYBRID_STAGE2_ENRICH_MIN_TITLE_SCORE", ""
            ),
            "shortlist_limit": os.environ.get(
                "HYBRID_STAGE2_SHORTLIST_LIMIT", ""
            ),
            "seed_limit": os.environ.get("HYBRID_STAGE1_SEED_LIMIT", ""),
            "max_queries": os.environ.get(
                "HYBRID_MAX_GENERATED_QUERIES", ""
            ),
            "query_contract_version": QUERY_CONTRACT_VERSION,
            "scope_contract_version": SCOPE_CONTRACT_VERSION,
            "facet_gate_version": GATE_VERSION,
            "decision_policy_version": DECISION_POLICY_VERSION,
            "inciteful_keyword_filter": True,
            "review_floor": os.environ.get("HYBRID_REVIEW_SCORE_FLOOR", ""),
            "calibration_identity": calibration_fixture_identity,
            "calibration_target_precision": os.environ.get(
                "HYBRID_TARGET_PRECISION", "0.95"
            ),
        }
        self._checkpoints = None
        self._score_cache = None

        metadata = {
            "initial_keywords": initial_keywords,
            "stage1_generated_queries": 0,
            "stage1_papers_from_s2": 0,
            "stage1_papers_from_gs": 0,
            "stage1_papers_from_secondary": 0,
            "stage1_secondary_provider": secondary_provider,
            "stage1_papers_from_mcp": 0,
            "stage1_mcp_enabled": mcp_enabled,
            "stage1_mcp_sources": configured_mcp_sources,
            "stage1_mcp_available": False,
            "stage1_mcp_source_results": {},
            "stage1_mcp_errors": {},
            "stage1_papers_found": 0,
            "stage1_prefilter_size": 0,
            "stage1_duplicates_removed": 0,
            "stage1_papers_ranked": 0,
            "stage1_scope_pass": 0,
            "stage1_scope_uncertain": 0,
            "stage1_scope_fail": 0,
            "stage1_seeds_selected": 0,
            "stage1_seed_doi_review": 0,
            "stage2_papers_after_expansion": 0,
            "stage2_prefilter_size": 0,
            "stage2_shortlist_size": 0,
            "stage2_papers_ranked": 0,
            "final_papers_above_threshold": 0,
            "final_auto_download": 0,
            "final_review": 0,
            "final_reject": 0,
            "configured_final_threshold": final_threshold,
            "effective_download_threshold": final_threshold,
            "precision_contract_versions": {
                "query": QUERY_CONTRACT_VERSION,
                "scope": SCOPE_CONTRACT_VERSION,
                "gate": GATE_VERSION,
                "decision": DECISION_POLICY_VERSION,
            },
            "ranking_model_version": config.FILTERING_MODEL,
        }

        print("\n" + "=" * 80)
        print("HYBRID DISCOVERY WORKFLOW")
        print("=" * 80)
        print(f"\nInitial Keywords: {initial_keywords}")

        user_answers_text = ""
        if not non_interactive:
            # ── Clarifying questions ────────────────────────────────────────
            print("\n" + "─" * 80)
            print("CLARIFYING YOUR RESEARCH INTENT")
            print("─" * 80)

            questions = self._ask_clarifying_questions(initial_keywords)
            print(f"\n{questions}")
            print("\n" + "─" * 80)
            print("Answer all questions at once (type your responses, then press Enter twice):")
            print("─" * 80)

            answers_lines = []
            while True:
                try:
                    line = input()
                    if line.strip() == "":
                        break
                    answers_lines.append(line)
                except (EOFError, KeyboardInterrupt):
                    break

            user_answers_text = "\n".join(answers_lines).strip() if answers_lines else ""
            if user_answers_text:
                print(f"\n[+] Got answers. Refining search based on your input...")
            else:
                print(f"\n[!] No answers provided. Proceeding with initial keywords only.")

        metadata["user_answers"] = user_answers_text
        fingerprint_inputs["user_answers"] = user_answers_text
        fingerprint = run_fingerprint(fingerprint_inputs)
        self._checkpoints = CheckpointStore(
            output_dir, fingerprint, enabled=resume_enabled
        )
        self._score_cache = RankingScoreCache(
            self._checkpoints.directory / "ranking_scores.json",
            enabled=resume_enabled,
        )
        if resume_enabled:
            resumed_stages = self._checkpoints.completed_stages(
                (
                    "research_question",
                    "scope_contract",
                    "queries",
                    "stage1_search",
                    "stage1_ranked",
                    "stage2_expanded",
                    "stage2_shortlist",
                    "stage2_enriched",
                    "stage2_ranked",
                )
            )
            if resumed_stages or len(self._score_cache):
                print(
                    f"\n[resume] Found {len(resumed_stages)} completed stage(s) "
                    f"and {len(self._score_cache)} cached ranking score(s)."
                )

        # Generate research question
        question_checkpoint = self._resume("research_question")
        if question_checkpoint:
            research_question = str(question_checkpoint.get("research_question", ""))
        else:
            research_question = self._generate_research_question(initial_keywords, user_answers_text)
            self._checkpoint(
                "research_question", {"research_question": research_question}
            )
        print(f"\nResearch Question: {research_question}")

        scope_checkpoint = self._resume("scope_contract")
        if scope_checkpoint:
            self._scope_contract = ResearchScopeContract.from_dict(
                scope_checkpoint.get("scope_contract", {})
            )
        else:
            self._scope_contract = self._generate_scope_contract(
                initial_keywords, research_question, user_answers_text
            )
            self._checkpoint(
                "scope_contract",
                {"scope_contract": self._scope_contract.to_dict()},
            )
        metadata["research_scope"] = self._scope_contract.to_dict()
        write_json(
            os.path.join(output_dir, "research_scope.json"),
            self._scope_contract.to_dict(),
        )
        print(
            f"[+] Validated research scope: "
            f"{len(self._scope_contract.mandatory_facets)} mandatory facet(s), "
            f"{len(self._scope_contract.exclusion_terms)} exclusion term(s)."
        )

        # ─────────────────────────────────────────────────────────────────────
        # STAGE 1: Semantic Scholar discovery + AI ranking
        # ─────────────────────────────────────────────────────────────────────

        # Generate queries (now informed by user answers)
        queries_checkpoint = self._resume("queries")
        if queries_checkpoint:
            queries = [str(query) for query in queries_checkpoint.get("queries", [])]
            queries_explanation = str(queries_checkpoint.get("explanation", ""))
            self._last_query_report = dict(
                queries_checkpoint.get("validation", self._last_query_report)
            )
        else:
            queries, queries_explanation = self._generate_queries(
                initial_keywords, user_answers_text, self._scope_contract
            )
            self._checkpoint(
                "queries",
                {
                    "queries": queries,
                    "query_records": [
                        {"id": f"q{index:02d}", "query": query}
                        for index, query in enumerate(queries, 1)
                    ],
                    "explanation": queries_explanation,
                    "validation": self._last_query_report,
                    "scope_contract_version": self._scope_contract.version,
                },
            )
        if not queries or not self._last_query_report.get("valid"):
            raise RuntimeError(
                "No validated search queries are available; refusing provider search."
            )
        metadata["stage1_generated_queries"] = len(queries)
        original_query_signature = tuple(queries)

        while True:
            print(f"\nGenerated {len(queries)} search queries:")
            for i, q in enumerate(queries, 1):
                print(f"  {i}. {q}")

            if queries_explanation:
                print(f"\n{queries_explanation}")

            if non_interactive:
                print("\n[+] Non-interactive mode: Auto-accepting queries.")
                break

            print("\nOptions:")
            print("  y  — Proceed with these queries")
            print("  a  — Add your own queries to the list")
            print("  r  — Regenerate all queries (new AI pass)")
            print("  e  — Expand (AI generates more, keeping current ones)")
            print("  q  — Quit")

            try:
                confirm = input("\nWhat would you like to do? (y/a/r/e/q): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                confirm = "y"

            if confirm == "y":
                break
            elif confirm == "q":
                print("Exiting. Re-run to try different keywords or answers.")
                return [], metadata
            elif confirm == "r":
                queries, queries_explanation = self._generate_queries(initial_keywords, user_answers_text)
                metadata["stage1_generated_queries"] = len(queries)
                continue
            elif confirm == "a":
                print("\nEnter search queries directly, OR give instructions for the AI to generate them.")
                print("Examples:")
                print("  Type a query   → wheat carotenoid biosynthesis QTL mapping")
                print("  Give instructions → add queries focusing on yellow pigment in durum wheat")
                print("(blank line to finish):")
                
                added = 0
                instruction = ""
                raw_user_queries = []
                while True:
                    try:
                        line = input()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if line.strip() == "":
                        break
                    ls = line.strip()
                    instruction_words = ["add ", "include ", "generate ", "also ", "queries about", "more on", "focus on"]
                    if any(ls.lower().startswith(w) for w in instruction_words) or len(ls.split()) > 10:
                        instruction += ls + "\n"
                    else:
                        raw_user_queries.append(ls)
                
                if instruction.strip():
                    from hybrid_precision import extract_json_object
                    scope_json = json.dumps(self._scope_contract.to_dict(), ensure_ascii=False) if self._scope_contract else "{}"
                    instr_prompt = f"""Generate 2-4 NEW precision search queries based on the user's instruction below, adhering strictly to the scope contract.

SCOPE CONTRACT:
{scope_json}

USER INSTRUCTION:
{instruction.strip()}

EXISTING QUERIES:
{json.dumps(queries, ensure_ascii=False)}

Return ONLY one JSON object with this exact schema:
{{
  "count": 2,
  "queries": [
    {{"id": "q01", "query": "search query text"}}
  ],
  "explanation": "brief explanation"
}}

Rules:
- Generate 2-4 distinct queries matching the instruction, each 1-12 words.
- Each query must contain terms for at least two mandatory facets from the scope contract.
- Return ONLY JSON."""
                    try:
                        resp = self._ai(instr_prompt)
                        payload = extract_json_object(resp)
                        for item in payload.get("queries", []):
                            if isinstance(item, Mapping) and item.get("query"):
                                qt = self._sanitize_query(str(item["query"]))
                                if qt and qt not in queries and len(queries) < 20:
                                    queries.append(qt)
                                    added += 1
                    except Exception as e:
                        logger.warning("Instruction query generation failed: %s", e)

                for raw_q in raw_user_queries:
                    qt = self._sanitize_query(raw_q)
                    if qt and qt not in queries and len(queries) < 20:
                        queries.append(qt)
                        added += 1

                if added:
                    queries_explanation = f"(+{added} queries, now {len(queries)} total)"
                    metadata["stage1_generated_queries"] = len(queries)
                    print(f"\n[+] Added {added} queries.")
                else:
                    print("\n[!] No new queries added (duplicates, empty, or limit reached).")
                continue
            elif confirm == "e":
                queries, queries_explanation = self._expand_queries(
                    queries,
                    initial_keywords,
                    user_answers_text,
                    scope_contract=self._scope_contract,
                    max_total=20,
                )
                metadata["stage1_generated_queries"] = len(queries)
                continue
            else:
                print("\n[!] Unrecognised option. Choose y, r, e, or q.")
                continue

        # Confirmation (--yes included) never bypasses deterministic query validation.
        from hybrid_precision import _normal_text, _term_present
        try:
            configured_query_max = max(
                1,
                min(
                    20,
                    int(os.environ.get("HYBRID_MAX_GENERATED_QUERIES", "12")),
                ),
            )
        except ValueError:
            configured_query_max = 12
        effective_query_max = max(configured_query_max, len(queries), 20)

        # Validate and prune any queries that do not satisfy mandatory scope facets
        scope = self._scope_contract or literal_scope_contract(initial_keywords, initial_keywords, user_answers_text)
        required_facets = [f for f in scope.mandatory_facets if f.required]
        min_per_q = min(2, len(required_facets))
        valid_confirmed_queries: List[str] = []
        for q in queries:
            q_norm = _normal_text(q)
            q_words = q_norm.split()
            if not (1 <= len(q_words) <= 12):
                continue
            facet_hits = sum(
                1 for f in required_facets
                if any(_term_present(q_norm, t) for t in f.terms)
            )
            if facet_hits >= min_per_q:
                valid_confirmed_queries.append(q)
            else:
                print(f"  [*] Omitting query '{q}' (does not cover required scope facets).")

        if not valid_confirmed_queries:
            print("  [!] None of the confirmed queries satisfied mandatory scope facets; using literal scope fallback.")
            fallback = safe_fallback_queries(initial_keywords, scope, max_queries=effective_query_max)
            valid_confirmed_queries = [record["query"] for record in fallback]

        queries = valid_confirmed_queries[:20]

        validation_payload = json.dumps(
            {
                "count": len(queries),
                "queries": [
                    {"id": f"q{index:02d}", "query": query}
                    for index, query in enumerate(queries, 1)
                ],
                "explanation": queries_explanation,
            }
        )
        try:
            validated_records, queries_explanation = validate_query_payload(
                validation_payload,
                self._scope_contract,
                max_queries=effective_query_max,
            )
        except ContractError as exc:
            logger.warning("Query validation notice (%s); using safe fallback queries.", exc)
            fallback = safe_fallback_queries(initial_keywords, scope, max_queries=effective_query_max)
            validated_records = fallback
            queries_explanation = "Safe fallback queries"
        queries = [record["query"] for record in validated_records]
        if (
            tuple(queries) != original_query_signature
            and self._checkpoints is not None
        ):
            self._checkpoints.remove(
                (
                    "stage1_search",
                    "stage1_ranked",
                    "stage2_expanded",
                    "stage2_shortlist",
                    "stage2_enriched",
                    "stage2_ranked",
                )
            )
        self._last_query_report.update(
            {
                "valid": True,
                "query_count": len(queries),
                "post_confirmation_validated": True,
            }
        )
        query_checkpoint_payload = {
            "queries": queries,
            "query_records": validated_records,
            "explanation": queries_explanation,
            "validation": self._last_query_report,
            "scope_contract_version": self._scope_contract.version,
        }
        self._checkpoint("queries", query_checkpoint_payload)
        write_json(
            os.path.join(output_dir, "queries.json"),
            query_checkpoint_payload,
        )

        # Search TinyFish/Semantic Scholar, the configured secondary index,
        # and complementary paper-search-mcp sources.
        search_checkpoint = self._resume("stage1_search")
        if search_checkpoint:
            stage1_papers = list(search_checkpoint.get("papers", []))
            for field, value in dict(search_checkpoint.get("metadata", {})).items():
                metadata[field] = value
            self._paper_search_mcp_report = dict(
                search_checkpoint.get("mcp_report", {})
            )
            if not stage1_papers:
                print("[!] No papers found in Stage 1. Exiting.")
                return [], metadata
            print(
                f"  [resume] Restored {len(stage1_papers)} Stage 1 papers "
                "without re-querying providers."
            )
        else:
            # Execute Stage 1 discovery providers (S2, secondary search, MCP) concurrently
            s2_papers: List[Dict] = []
            secondary_papers: List[Dict] = []
            mcp_papers: List[Dict] = []
            self._paper_search_mcp_report = {}

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=3, thread_name_prefix="Stage1Search"
            ) as executor:
                future_s2 = executor.submit(self._search_semantic_scholar, queries)
                future_sec = executor.submit(self._search_google_scholar, queries)
                future_mcp = (
                    executor.submit(self._search_paper_search_mcp, queries, mcp_sources)
                    if mcp_enabled
                    else None
                )

                s2_papers = future_s2.result()
                secondary_papers = future_sec.result()
                if future_mcp is not None:
                    mcp_papers = future_mcp.result()

            metadata["stage1_papers_from_s2"] = len(s2_papers)
            metadata["stage1_papers_from_secondary"] = len(secondary_papers)
            metadata["stage1_papers_from_mcp"] = len(mcp_papers)
            mcp_report = self._paper_search_mcp_report or {}
            metadata["stage1_mcp_available"] = bool(mcp_report.get("available"))
            metadata["stage1_mcp_source_results"] = dict(
                mcp_report.get("source_results", {})
            )
            metadata["stage1_mcp_errors"] = dict(mcp_report.get("errors", {}))
            if secondary_provider in {"serpapi", "google_scholar"}:
                metadata["stage1_papers_from_gs"] = len(secondary_papers)

            # Merge results and deduplicate. MCP records carry explicit source
            # tags, while source-less primary records retain the Semantic
            # Scholar default.
            primary_papers = s2_papers + mcp_papers
            stage1_papers = self._merge_and_dedup(
                primary_papers, secondary_papers
            )
            metadata["stage1_papers_found"] = len(stage1_papers)
            metadata["stage1_duplicates_removed"] = (
                len(s2_papers)
                + len(secondary_papers)
                + len(mcp_papers)
                - len(stage1_papers)
            )

            if not stage1_papers:
                print("[!] No papers found in Stage 1. Exiting.")
                return [], metadata

            self._checkpoint(
                "stage1_search",
                {
                    "papers": stage1_papers,
                    "mcp_report": self._paper_search_mcp_report or {},
                    "metadata": {
                        field: metadata[field]
                        for field in (
                            "stage1_papers_from_s2",
                            "stage1_papers_from_secondary",
                            "stage1_papers_from_mcp",
                            "stage1_papers_from_gs",
                            "stage1_mcp_available",
                            "stage1_mcp_source_results",
                            "stage1_mcp_errors",
                            "stage1_papers_found",
                            "stage1_duplicates_removed",
                        )
                    },
                },
            )

        # Deterministic scope gate runs before LLM ranking and seed selection.
        # Candidates with scope pass or uncertain title-only status proceed to
        # ranking; explicit facet/exclusion failures are recorded in the rejection report.
        gated_stage1 = gate_papers(stage1_papers, self._scope_contract)
        stage1_rejected = [
            paper for paper in gated_stage1
            if paper.get("scope_gate_status") == "fail"
        ]
        metadata["stage1_scope_pass"] = sum(
            1 for paper in gated_stage1
            if paper.get("scope_gate_status") == "pass"
        )
        metadata["stage1_scope_uncertain"] = sum(
            1 for paper in gated_stage1
            if paper.get("scope_gate_status") == "uncertain"
        )
        metadata["stage1_scope_fail"] = sum(
            1 for paper in gated_stage1
            if paper.get("scope_gate_status") == "fail"
        )
        write_json(
            os.path.join(output_dir, "stage1_rejected.json"),
            stage1_rejected,
        )
        stage1_papers = [
            paper for paper in gated_stage1
            if paper.get("scope_gate_status") in {"pass", "uncertain"}
        ]
        if not stage1_papers:
            print("[!] No Stage 1 records passed mandatory scope facets or uncertainty criteria. Exiting.")
            return self._finalize_incomplete_run(
                gated_stage1,
                output_dir,
                metadata,
                "Stage 1 produced no eligible candidates.",
            )

        # Rank Stage 1 papers
        rank_checkpoint = self._resume("stage1_ranked")
        if rank_checkpoint:
            ranked_stage1 = list(rank_checkpoint.get("papers", []))
        else:
            # Stage-1 lexical prefilter: bound very broad result sets before AI
            # ranking. Reuses the diversity-preserving lexical filter; at this
            # point papers carry no title score or source_seed_doi, so it
            # reduces to top-N by weighted query-term overlap. The default cap
            # is high so typical runs are untouched; set 0 to disable.
            try:
                stage1_prefilter_limit = max(
                    0, int(os.environ.get("HYBRID_STAGE1_PREFILTER_LIMIT", "800"))
                )
            except ValueError:
                stage1_prefilter_limit = 800
            if stage1_prefilter_limit and len(stage1_papers) > stage1_prefilter_limit:
                pre_count = len(stage1_papers)
                stage1_papers = self._prefilter_stage2_candidates(
                    stage1_papers, research_question, stage1_prefilter_limit
                )
                print(
                    f"[*] Stage-1 lexical prefilter reduced {pre_count} papers "
                    f"to {len(stage1_papers)} before AI ranking."
                )
            metadata["stage1_prefilter_size"] = len(stage1_papers)
            ranked_stage1 = self._rank_stage1_papers(stage1_papers, research_question)
            self._checkpoint("stage1_ranked", {"papers": ranked_stage1})
        metadata["stage1_papers_ranked"] = len(ranked_stage1)

        # Export Stage 1 results with scores in headings (already sorted descending by ranker)
        stage1_export = [{**p, "_heading": f"Score {int(p.get('title_relevance_score', 0))} — {p.get('title', 'Unknown')}"} for p in ranked_stage1]
        stage1_output = os.path.join(output_dir, "stage1_ranked_papers.md")
        paper_parser.write_papers_to_markdown(stage1_export, stage1_output)
        print(f"[+] Stage 1 papers exported: {stage1_output}")

        # Select seeds for Stage 2
        stage1_seeds = self._select_stage1_seeds(ranked_stage1, threshold=stage1_threshold)
        metadata["stage1_seeds_selected"] = len(stage1_seeds)
        metadata["stage1_seed_doi_review"] = len(self._stage1_doi_review)
        write_json(
            os.path.join(output_dir, "stage1_seed_report.json"),
            {
                "threshold": stage1_threshold,
                "selected": stage1_seeds,
                "doi_ineligible_review": self._stage1_doi_review,
                "rejected": [
                    paper for paper in ranked_stage1
                    if paper not in stage1_seeds
                ],
            },
        )

        if not stage1_seeds:
            print(f"[!] No papers above threshold ({stage1_threshold}) for Stage 2. Exiting.")
            return self._finalize_incomplete_run(
                ranked_stage1,
                output_dir,
                metadata,
                "Stage 2 citation expansion was not completed because no seed passed.",
            )

        # ─────────────────────────────────────────────────────────────────────
        # STAGE 2: Inciteful expansion + enrichment + final ranking
        # ─────────────────────────────────────────────────────────────────────

        # Expand via Inciteful
        expansion_checkpoint = self._resume("stage2_expanded")
        if expansion_checkpoint:
            stage2_papers = list(expansion_checkpoint.get("papers", []))
            self._inciteful_report = dict(
                expansion_checkpoint.get("inciteful_report", {})
            )
            # Migrate checkpoints written before DOI eligibility moved to the
            # Stage 1 boundary. All requested channels for the valid seeds did
            # complete; the old report was marked incomplete solely because an
            # ineligible no-DOI candidate was passed into the expander.
            old_doi_skips = int(
                self._inciteful_report.get("seeds_without_doi", 0) or 0
            )
            can_rehabilitate = (
                not self._inciteful_report.get("complete", False)
                and old_doi_skips > 0
                and old_doi_skips == len(self._stage1_doi_review)
                and int(self._inciteful_report.get("channels_failed", 0) or 0) == 0
                and not self._inciteful_report.get("failures")
                and int(self._inciteful_report.get("valid_seed_count", 0) or 0)
                == len(stage1_seeds)
            )
            if can_rehabilitate:
                self._inciteful_report.update({
                    "complete": True,
                    "seed_count": len(stage1_seeds),
                    "valid_seed_count": len(stage1_seeds),
                    "seeds_without_doi": 0,
                    "pre_expansion_doi_review": old_doi_skips,
                })
                self._checkpoint(
                    "stage2_expanded",
                    {
                        "papers": stage2_papers,
                        "inciteful_report": self._inciteful_report,
                    },
                )
                print(
                    f"  [resume] Reclassified {old_doi_skips} no-DOI "
                    "candidate(s) as pre-expansion review; valid-seed "
                    "Inciteful channels were complete."
                )
            if self._inciteful_report.get("complete", False):
                print(
                    f"  [resume] Restored {len(stage2_papers)} expanded Stage 2 "
                    "papers without re-querying Inciteful."
                )
            else:
                print(
                    "  [resume] Checkpoint recorded incomplete expansion; "
                    "re-running Inciteful expansion with valid seeds..."
                )
                self._inciteful_report = {
                    "complete": True,
                    "channels_requested": 0,
                    "channels_failed": 0,
                    "failures": [],
                }
                stage2_papers = self._expand_via_inciteful(
                    stage1_seeds, num_related=stage2_num_related,
                    include_citations=include_citations
                )
                self._inciteful_report["pre_expansion_doi_review"] = len(
                    self._stage1_doi_review
                )
                self._checkpoint(
                    "stage2_expanded",
                    {
                        "papers": stage2_papers,
                        "inciteful_report": self._inciteful_report,
                    },
                )
        else:
            self._inciteful_report = {
                "complete": True,
                "channels_requested": 0,
                "channels_failed": 0,
                "failures": [],
            }
            stage2_papers = self._expand_via_inciteful(
                stage1_seeds, num_related=stage2_num_related,
                include_citations=include_citations
            )
            self._inciteful_report["pre_expansion_doi_review"] = len(
                self._stage1_doi_review
            )
            self._checkpoint(
                "stage2_expanded",
                {
                    "papers": stage2_papers,
                    "inciteful_report": self._inciteful_report,
                },
            )
        metadata["stage2_papers_after_expansion"] = len(stage2_papers)
        metadata["inciteful_report"] = self._inciteful_report

        if not self._inciteful_report.get("complete", False):
            print("[!] Stage 2 expansion was incomplete; routing all records to review/reject.")
            return self._finalize_incomplete_run(
                stage2_papers,
                output_dir,
                metadata,
                "Inciteful citation expansion did not complete successfully.",
            )

        if len(stage2_papers) <= len(stage1_seeds):
            print("[!] Inciteful expansion found no new papers. Continuing with Stage 1 results.")
            stage2_papers = stage1_seeds

        gated_stage2 = gate_papers(stage2_papers, self._scope_contract)
        stage2_gate_rejected = [
            paper for paper in gated_stage2
            if paper.get("scope_gate_status") == "fail"
        ]
        # Uncertain title-only records may proceed to bounded enrichment, but
        # explicit exclusions and metadata-backed facet failures stop here.
        stage2_papers = [
            paper for paper in gated_stage2
            if paper.get("scope_gate_status") in {"pass", "uncertain"}
        ]
        write_json(
            os.path.join(output_dir, "stage2_gate_report.json"),
            {
                "before_enrichment": {
                    "total": len(gated_stage2),
                    "pass": sum(
                        1 for paper in gated_stage2
                        if paper.get("scope_gate_status") == "pass"
                    ),
                    "uncertain": sum(
                        1 for paper in gated_stage2
                        if paper.get("scope_gate_status") == "uncertain"
                    ),
                    "rejected": stage2_gate_rejected,
                }
            },
        )

        # Diversity-preserving lexical prefilter (on by default). It only
        # engages when citation expansion balloons past the cap, trimming the
        # lexically-weakest candidates BEFORE the LLM title ranking and
        # enrichment while unconditionally protecting Stage-1 seeds and
        # preserving per-seed breadth. 1000 sits well above the enrichment
        # shortlist (500), so it bounds worst-case ranking load with minimal
        # recall risk. Set HYBRID_STAGE2_PREFILTER_LIMIT=0 to disable.
        try:
            prefilter_limit = max(
                0,
                int(
                    os.environ.get(
                        "HYBRID_STAGE2_PREFILTER_LIMIT",
                        str(getattr(config, "HYBRID_STAGE2_PREFILTER_LIMIT", 1000)),
                    )
                ),
            )
        except ValueError:
            prefilter_limit = getattr(config, "HYBRID_STAGE2_PREFILTER_LIMIT", 1000)
        if prefilter_limit and len(stage2_papers) > prefilter_limit:
            expanded_count = len(stage2_papers)
            stage2_papers = self._prefilter_stage2_candidates(
                stage2_papers, research_question, prefilter_limit
            )
            print(
                f"[*] Diversity-preserving lexical prefilter reduced "
                f"{expanded_count} Stage 2 papers to {len(stage2_papers)} "
                "before AI title ranking."
            )
        metadata["stage2_prefilter_size"] = len(stage2_papers)

        try:
            shortlist_limit = max(
                1,
                int(
                    os.environ.get(
                        "HYBRID_STAGE2_SHORTLIST_LIMIT",
                        str(getattr(config, "HYBRID_STAGE2_SHORTLIST_LIMIT", 500)),
                    )
                ),
            )
        except ValueError:
            shortlist_limit = getattr(config, "HYBRID_STAGE2_SHORTLIST_LIMIT", 500)
        shortlist_checkpoint = self._resume("stage2_shortlist")
        if shortlist_checkpoint:
            stage2_papers = list(shortlist_checkpoint.get("papers", []))
        elif len(stage2_papers) > shortlist_limit:
            print(
                f"[*] Title pre-ranking {len(stage2_papers)} Stage 2 papers "
                f"to an enrichment shortlist of {shortlist_limit}..."
            )
            shortlist_ranker = self._new_ranker(research_question)
            try:
                stage2_papers = shortlist_ranker.rank_papers(
                    stage2_papers,
                    workers=self._ranking_workers,
                    use_abstracts=False,
                )[:shortlist_limit]
            except Exception as exc:
                print(f"  [!] AI Stage 2 pre-ranking unavailable ({exc}); using verified lexical ranking fallback.")
                stage2_papers = self._lexical_fallback_rank(stage2_papers, research_question, config.FILTERING_MODEL)[:shortlist_limit]
            self._checkpoint("stage2_shortlist", {"papers": stage2_papers})
        else:
            self._checkpoint("stage2_shortlist", {"papers": stage2_papers})

        # Optional enrichment gate (opt-in via HYBRID_STAGE2_ENRICH_MIN_TITLE_SCORE).
        # After title ranking, skip enriching papers whose title score is too
        # low to plausibly clear the final threshold once their abstract is
        # read — enrichment is the dominant Stage-2 network cost. This is a
        # deliberate recall/speed tradeoff, so it is OFF by default (0 =
        # enrich everything). Only papers that already carry a numeric
        # title_relevance_score are eligible to be dropped, so a small
        # expansion that was never title-ranked passes through untouched.
        try:
            enrich_min_title = max(
                0,
                int(os.environ.get("HYBRID_STAGE2_ENRICH_MIN_TITLE_SCORE", "0")),
            )
        except ValueError:
            enrich_min_title = 0
        if enrich_min_title > 0:
            def _passes_enrich_gate(paper: Dict) -> bool:
                if "title_relevance_score" not in paper:
                    return True  # never title-ranked → not eligible to drop
                try:
                    return float(paper["title_relevance_score"]) >= enrich_min_title
                except (TypeError, ValueError):
                    return True  # unparseable score → keep rather than lose
            before_gate = len(stage2_papers)
            stage2_papers = [p for p in stage2_papers if _passes_enrich_gate(p)]
            dropped = before_gate - len(stage2_papers)
            if dropped:
                print(
                    f"[*] Enrichment gate: skipped {dropped} paper(s) scoring "
                    f"below title relevance {enrich_min_title}; enriching "
                    f"{len(stage2_papers)}."
                )
        metadata["stage2_shortlist_size"] = len(stage2_papers)

        # Preserve internal provenance/gate fields across the Markdown-based
        # enrichment boundary; the downloader format intentionally serializes
        # only paper metadata.
        internal_fields = (
            "matched_query_ids", "matched_queries", "provider_ranks",
            "scope_gate_status", "mandatory_facets",
            "missing_mandatory_facets", "exclusion_hit",
            "exclusion_evidence", "facet_evidence", "scope_gate_reason",
            "scope_gate_version", "source_seed_doi", "source_seed_dois",
            "_inciteful_paper_id", "_inciteful_adamic_adar",
            "_inciteful_cocite", "_inciteful_page_rank",
            "_inciteful_num_cited_by",
        )
        internal_by_doi: Dict[str, Dict] = {}
        internal_by_title: Dict[str, Dict] = {}
        for paper in stage2_papers:
            internal = {
                field: paper[field] for field in internal_fields
                if field in paper
            }
            doi_key = normalize_doi(paper.get("doi") or paper.get("DOI"))
            title_key = normalize_title(paper.get("title") or paper.get("_heading"))
            if doi_key:
                internal_by_doi[doi_key] = internal
            if title_key:
                internal_by_title[title_key] = internal

        # Enrich only the bounded shortlist before final abstract-aware ranking.
        stage2_enriched_md = os.path.join(output_dir, "stage2_candidates_enriched.md")
        enrichment_checkpoint = self._resume("stage2_enriched")
        if enrichment_checkpoint:
            stage2_enriched = list(enrichment_checkpoint.get("papers", []))
            print(
                f"  [resume] Restored {len(stage2_enriched)} enriched Stage 2 "
                "papers without re-fetching metadata."
            )
        else:
            print("\n" + "─" * 80)
            print("STAGE 2 ENRICHMENT: Fetching Missing Abstracts")
            print("─" * 80)

            paper_parser.write_papers_to_markdown(stage2_papers, stage2_enriched_md)

            print(
                f"[*] Running enrichment on {len(stage2_papers)} papers "
                f"with {self.network_workers} network workers..."
            )
            enricher.run_enrichment(
                stage2_enriched_md,
                stage2_enriched_md,
                max_workers=self.network_workers,
                skip_abstract=False,
                overwrite=True,
                contact_email=self.contact_email,
            )

            # Re-read enriched papers, then deduplicate again because enrichment
            # can resolve two previously distinct title-only records to the same
            # DOI. The adapter helper merges equal DOIs but preserves equal-title
            # records whose valid DOIs conflict.
            stage2_enriched = paper_parser.parse_md_entries(stage2_enriched_md)
            for paper in stage2_enriched:
                doi_key = normalize_doi(paper.get("doi") or paper.get("DOI"))
                title_key = normalize_title(
                    paper.get("title") or paper.get("_heading")
                )
                internal = (
                    internal_by_doi.get(doi_key) if doi_key else None
                ) or (internal_by_title.get(title_key) if title_key else None)
                if internal:
                    paper.update(internal)
            from paper_search_mcp_adapter import deduplicate_papers
            deduplicated_stage2 = deduplicate_papers(stage2_enriched)
            post_enrichment_duplicates = len(stage2_enriched) - len(deduplicated_stage2)
            if post_enrichment_duplicates:
                stage2_enriched = deduplicated_stage2
                paper_parser.write_papers_to_markdown(
                    stage2_enriched, stage2_enriched_md
                )
                print(
                    f"[+] Post-enrichment deduplication removed "
                    f"{post_enrichment_duplicates} duplicate paper(s)."
                )
            self._checkpoint("stage2_enriched", {"papers": stage2_enriched})

        # Rank Stage 2 papers, then make a single shared precision decision.
        final_rank_checkpoint = self._resume("stage2_ranked")
        if final_rank_checkpoint:
            ranked_stage2 = list(final_rank_checkpoint.get("papers", []))
        else:
            ranked_stage2 = self._rank_stage2_papers(stage2_enriched, research_question)

        effective_download_threshold = final_threshold
        calibration_report: Dict[str, object] = {
            "mode": "configured_threshold",
            "default_threshold": final_threshold,
            "effective_threshold": final_threshold,
            "fixture_identity": calibration_fixture_identity,
        }
        if calibration_path:
            try:
                target_precision = float(
                    os.environ.get("HYBRID_TARGET_PRECISION", "0.95")
                )
            except ValueError:
                target_precision = 0.95
            effective_download_threshold, calibration_report = (
                calibrate_auto_download_threshold(
                    final_threshold,
                    load_calibration_labels(calibration_path),
                    target_precision=target_precision,
                )
            )
            calibration_report["fixture_identity"] = calibration_fixture_identity

        try:
            review_floor = int(
                os.environ.get(
                    "HYBRID_REVIEW_SCORE_FLOOR",
                    str(max(0, final_threshold - 20)),
                )
            )
        except ValueError:
            review_floor = max(0, final_threshold - 20)
        doi_review_titles = {
            normalize_title(paper.get("title") or paper.get("_heading"))
            for paper in self._stage1_doi_review
            if normalize_title(paper.get("title") or paper.get("_heading"))
        }
        # A migrated Stage 2 checkpoint may still contain the old no-DOI seed.
        # Remove that exact no-DOI identity before normal decisions so it can
        # never be promoted; it is appended below as an explicit review record.
        ranked_stage2 = [
            paper for paper in ranked_stage2
            if not (
                not normalize_doi(paper.get("doi") or paper.get("DOI"))
                and normalize_title(paper.get("title") or paper.get("_heading"))
                in doi_review_titles
            )
        ]
        ranked_stage2 = apply_final_decisions(
            ranked_stage2,
            self._scope_contract,
            auto_download_threshold=effective_download_threshold,
            review_floor=max(0, min(effective_download_threshold, review_floor)),
        )
        forced_doi_reviews = apply_final_decisions(
            self._stage1_doi_review,
            self._scope_contract,
            auto_download_threshold=101,
            review_floor=0,
        )
        for paper in forced_doi_reviews:
            paper["precision_decision"] = "review"
            paper["decision_reason"] = (
                "Not expanded or auto-downloaded because Inciteful requires "
                "a valid DOI"
            )
            paper["seed_eligibility_status"] = "review"
            paper["seed_eligibility_reason"] = (
                "Inciteful expansion requires a valid DOI"
            )
            paper["decision_evidence"]["expansion_eligible"] = False
        ranked_stage2.extend(forced_doi_reviews)
        self._checkpoint("stage2_ranked", {"papers": ranked_stage2})
        metadata["stage2_papers_ranked"] = len(ranked_stage2)

        auto_download_papers = [
            paper for paper in ranked_stage2
            if paper.get("precision_decision") == "auto-download"
        ]
        review_papers = [
            paper for paper in ranked_stage2
            if paper.get("precision_decision") == "review"
        ]
        rejected_papers = [
            paper for paper in ranked_stage2
            if paper.get("precision_decision") == "reject"
        ]
        assert_download_invariant(
            auto_download_papers,
            self._scope_contract,
            effective_download_threshold,
        )
        metadata["final_papers_above_threshold"] = sum(
            1 for paper in ranked_stage2
            if paper.get("title_relevance_score", 0) >= final_threshold
        )
        metadata["final_auto_download"] = len(auto_download_papers)
        metadata["final_review"] = len(review_papers)
        metadata["final_reject"] = len(rejected_papers)
        metadata["effective_download_threshold"] = effective_download_threshold
        metadata["calibration"] = calibration_report
        metadata["ranking_model_version"] = config.FILTERING_MODEL
        self._write_precision_manifest(output_dir, metadata)

        write_json(
            os.path.join(output_dir, "stage2_gate_report.json"),
            {
                "before_enrichment": {
                    "total": len(gated_stage2),
                    "pass": sum(
                        1 for paper in gated_stage2
                        if paper.get("scope_gate_status") == "pass"
                    ),
                    "uncertain": sum(
                        1 for paper in gated_stage2
                        if paper.get("scope_gate_status") == "uncertain"
                    ),
                    "rejected": stage2_gate_rejected,
                },
                "final": {
                    "total": len(ranked_stage2),
                    "auto_download": len(auto_download_papers),
                    "review": len(review_papers),
                    "reject": len(rejected_papers),
                },
            },
        )
        write_json(
            os.path.join(output_dir, "final_decisions.json"), ranked_stage2
        )
        write_decision_markdown(
            os.path.join(output_dir, "hybrid_review.md"), review_papers
        )
        write_decision_markdown(
            os.path.join(output_dir, "hybrid_rejected.md"), rejected_papers
        )
        metrics = retrieval_metrics(
            self._last_query_report,
            ranked_stage1,
            ranked_stage2,
            calibration=calibration_report,
            connectors=self._paper_search_mcp_report or None,
        )
        write_json(os.path.join(output_dir, "retrieval_metrics.json"), metrics)

        # Export Stage 2 results with evidence-bearing decisions.
        stage2_output = os.path.join(output_dir, "stage2_final_ranked_papers.md")
        paper_parser.write_papers_to_markdown(ranked_stage2, stage2_output)
        print(f"[+] Stage 2 papers exported: {stage2_output}")

        final_papers = auto_download_papers
        print(
            f"\n[+] Final decisions: {len(auto_download_papers)} auto-download, "
            f"{len(review_papers)} review, {len(rejected_papers)} reject "
            f"(auto-download threshold {effective_download_threshold})."
        )

        # ── ASTA & Feynman Synthesis Integration (Parallel) ──────────────
        print("\n" + "─" * 80)
        print("ASTA & FEYNMAN AGENTS: Parallel Literature Synthesis & Analysis")
        print("─" * 80)

        # Deep-copy papers for synthesis agents — ASTA ScholarQA's
        # rank_papers() mutates title_relevance_score in-place, which would
        # overwrite the Stage 2 scores and corrupt the download filter in main.py.
        import copy
        synthesis_papers = copy.deepcopy(final_papers)

        def _run_asta_table():
            try:
                import asta_adapter
                table_builder = asta_adapter.AstaTableBuilder()
                matrix_md = table_builder.build_comparison_table(synthesis_papers, research_question)
                matrix_file = os.path.join(output_dir, "asta_comparative_table.md")
                with open(matrix_file, "w", encoding="utf-8") as f:
                    f.write(matrix_md)
                return "  [+] Saved ASTA Comparative Table → " + matrix_file
            except Exception as e:
                return f"  [!] ASTA Table skipped/errored: {e}"

        def _run_asta_scholarqa():
            try:
                import asta_adapter
                scholarqa = asta_adapter.AstaScholarQASynthesizer()
                synthesis_md = scholarqa.synthesize(research_question, synthesis_papers)
                synthesis_file = os.path.join(output_dir, "asta_scholarqa_synthesis.md")
                with open(synthesis_file, "w", encoding="utf-8") as f:
                    f.write(synthesis_md)
                return "  [+] Saved ASTA ScholarQA Synthesis → " + synthesis_file
            except Exception as e:
                return f"  [!] ASTA ScholarQA skipped/errored: {e}"

        def _run_feynman_review():
            try:
                import feynman_adapter
                feynman_md = feynman_adapter.run_feynman_workflow(research_question, synthesis_papers)
                feynman_file = os.path.join(output_dir, "feynman_lit_analysis.md")
                with open(feynman_file, "w", encoding="utf-8") as f:
                    f.write(feynman_md)
                return "  [+] Saved Feynman Literature Analysis → " + feynman_file
            except Exception as e:
                return f"  [!] Feynman Analysis skipped/errored: {e}"

        if run_synthesis:
            with ThreadPoolExecutor(max_workers=3) as synth_executor:
                synth_futures = [
                    synth_executor.submit(_run_asta_table),
                    synth_executor.submit(_run_asta_scholarqa),
                    synth_executor.submit(_run_feynman_review),
                ]
                for sf in as_completed(synth_futures):
                    print(sf.result())
        else:
            print("  [*] Synthesis agents skipped (pass --synthesize to enable ASTA + Feynman analysis).")

        # ─────────────────────────────────────────────────────────────────────
        # SUMMARY
        # ─────────────────────────────────────────────────────────────────────

        print("\n" + "=" * 80)
        print("HYBRID DISCOVERY SUMMARY")
        print("=" * 80)

        print(f"\nSTAGE 1 (Dual Source → AI Rank):")
        print(f"  Generated queries: {metadata['stage1_generated_queries']}")
        print(f"  Papers from primary channel: {metadata['stage1_papers_from_s2']}")
        print(
            f"  Papers from secondary index "
            f"({metadata['stage1_secondary_provider']}): "
            f"{metadata['stage1_papers_from_secondary']}"
        )
        if metadata["stage1_mcp_enabled"]:
            print(
                "  Papers from paper-search-mcp: "
                f"{metadata['stage1_papers_from_mcp']}"
            )
        print(f"  Duplicates removed: {metadata['stage1_duplicates_removed']}")
        print(f"  Combined unique papers: {metadata['stage1_papers_found']}")
        print(f"  Papers after ranking: {metadata['stage1_papers_ranked']}")
        print(f"  Seeds selected (≥{stage1_threshold}): {metadata['stage1_seeds_selected']}")

        print(f"\nSTAGE 2 (Inciteful Expand → Enrich → AI Rank):")
        print(f"  Papers after expansion: {metadata['stage2_papers_after_expansion']}")
        print(f"  Papers shortlisted for enrichment: {metadata['stage2_shortlist_size']}")
        print(f"  Papers after final ranking: {metadata['stage2_papers_ranked']}")
        print(f"  Auto-download: {metadata['final_auto_download']}")
        print(f"  Review: {metadata['final_review']}")
        print(f"  Reject: {metadata['final_reject']}")

        return ranked_stage2, metadata

    def _generate_research_question(self, initial_keywords: str, user_answers: str = "") -> str:
        """Generate a research question from initial keywords."""
        if user_answers:
            prompt = f"""Initial research keywords: "{initial_keywords}"

Researcher's answers to clarifying questions:
{user_answers}

Based on the researcher's specific answers, generate a concise, focused research question (1 sentence) that captures their actual research direction.

Return ONLY the research question, nothing else."""
        else:
            prompt = f"""Given these research keywords: "{initial_keywords}"

Generate a concise, focused research question (1 sentence) that captures the main research direction.

Return ONLY the research question, nothing else."""

        try:
            raw = self._ai(prompt).strip()
            lines = [l.strip() for l in raw.split("\n") if l.strip()]
            for line in reversed(lines):
                if line.endswith("?") or len(line) > 20:
                    if not line.startswith("[") and not line.startswith("<") and not line.startswith("```") and not line.startswith("#"):
                        return line
            return lines[-1] if lines else raw
        except NetworkUnavailable:
            raise
        except Exception as exc:
            logger.warning("Could not generate AI research question: %s", exc)
            if user_answers:
                return f"{initial_keywords} focusing on {user_answers}".strip()
            return initial_keywords.strip()


def main():
    """Example usage of HybridDiscovery."""
    initial_keywords = "agriculture machine learning"

    print("\n" + "=" * 80)
    print("HYBRID DISCOVERY WORKFLOW")
    print("=" * 80)

    discovery = HybridDiscovery(max_workers=10)

    ranked_papers, metadata = discovery.run_discovery(
        initial_keywords,
        output_dir="pipeline_output/hybrid_discovery",
        stage1_threshold=80,
        stage2_num_related=30,
        final_threshold=80
    )

    print("\n" + "=" * 80)
    print(f"Discovery complete! Final collection: {len(ranked_papers)} papers")
    print("=" * 80)


if __name__ == "__main__":
    main()
