"""
AI-based title ranking and filtering for new Path A.

Workflow:
1. Analyze each paper's title for relevance
2. Score on 0-100 scale
3. Provide reasoning for each score
4. Filter by user-specified threshold
5. Optionally re-rank borderline papers (50-80) using abstracts
"""

import json
import os
import re
from typing import List, Dict
import concurrent.futures
from dotenv import load_dotenv

import config
from genai_client import LLMClientError, genai_client, model_config

try:
    load_dotenv()
except Exception:
    pass


class RankingBatchError(RuntimeError):
    """Raised when a ranking batch cannot be scored without data loss."""


class TitleRanker:
    """AI-based title-only ranking of papers for relevance."""

    def __init__(self, research_question: str, model: str = None, score_cache=None):
        """Initialize with the research question context and optional model override."""
        self.research_question = research_question
        self.model = model or config.FILTERING_MODEL
        # Optional checkpoint.RankingScoreCache. When present, papers scored by
        # an earlier interrupted attempt are reused instead of re-requested.
        self.score_cache = score_cache

    def _ai(self, prompt: str, system: str = None) -> str:
        """Call the LLM with deterministic, structured-output settings."""
        cfg = dict(model_config)
        if system:
            cfg["system_instruction"] = system
        cfg.update({
            "temperature": 0,
            "response_mime_type": "application/json",
            "max_output_tokens": 8192,
        })
        response = genai_client.models.generate_content(
            model=self.model, contents=prompt, config=cfg
        )
        return response.text.strip()

    @staticmethod
    def _extract_json(text: str) -> str:
        """Strip markdown code fences and extract the JSON body from LLM responses."""
        text = text.strip()
        # Remove ```json ... ``` or ``` ... ``` fences (even with text before/after)
        # Find the start of a JSON object or array
        start = text.find("{")
        if start == -1:
            start = text.find("[")
        if start != -1:
            text = text[start:]
            # Find the matching close
            if text[0] == "{":
                # Find the last }
                end = text.rfind("}")
                if end != -1:
                    text = text[:end + 1]
            elif text[0] == "[":
                end = text.rfind("]")
                if end != -1:
                    text = text[:end + 1]
        # Strip any trailing backticks
        text = text.strip()
        if text.endswith("```"):
            text = text[:-3].strip()
        # Clean trailing commas before closing braces/brackets (common LLM quirk)
        text = re.sub(r',\s*([\}\]])', r'\1', text)
        return text

    @staticmethod
    def _parse_results_list(response_text: str) -> List[Dict]:
        """Extract and parse JSON array or object with 'results' array from LLM output with fallback recovery."""
        if not response_text:
            return []
        cleaned = TitleRanker._extract_json(response_text)
        try:
            data = json.loads(cleaned)
            if isinstance(data, dict):
                if "results" in data and isinstance(data["results"], list):
                    return data["results"]
                elif "papers" in data and isinstance(data["papers"], list):
                    return data["papers"]
            elif isinstance(data, list):
                return data
        except Exception:
            pass

        # Fallback regex for truncated JSON output
        results = []
        pattern = r'\{\s*"(?:score|revised_score)"\s*:\s*(\d+)\s*,\s*"reason"\s*:\s*"([^"]+)"\s*\}'
        matches = re.findall(pattern, response_text)
        if matches:
            for score_str, reason in matches:
                results.append({"score": int(score_str), "reason": reason, "revised_score": int(score_str)})
            return results

        pattern_obj = r'\{[^{}]*"(?:score|revised_score)"[^{}]*\}'
        objs = re.findall(pattern_obj, response_text)
        for obj in objs:
            try:
                item = json.loads(obj)
                if isinstance(item, dict) and ("score" in item or "revised_score" in item):
                    results.append(item)
            except Exception:
                continue
        return results

    @staticmethod
    def _safe_score(value, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _ordered_results(results: List[Dict], expected: int, score_field: str) -> List[Dict]:
        """Return results in input order or raise rather than misassign scores."""
        if not isinstance(results, list) or len(results) != expected:
            raise RankingBatchError(
                f"expected {expected} ranking results, received "
                f"{len(results) if isinstance(results, list) else 0}"
            )

        has_ids = ["id" in item for item in results if isinstance(item, dict)]
        if len(has_ids) != expected:
            raise RankingBatchError("ranking response contained a non-object result")

        if any(has_ids):
            if not all(has_ids):
                raise RankingBatchError("ranking response mixed ID and positional results")
            by_id = {}
            for item in results:
                try:
                    item_id = int(item["id"])
                except (TypeError, ValueError, KeyError) as exc:
                    raise RankingBatchError("ranking response contained an invalid ID") from exc
                if item_id in by_id or not 0 <= item_id < expected:
                    raise RankingBatchError("ranking response contained duplicate/out-of-range IDs")
                by_id[item_id] = item
            if len(by_id) != expected:
                raise RankingBatchError("ranking response omitted one or more IDs")
            ordered = [by_id[i] for i in range(expected)]
        else:
            ordered = results

        for item in ordered:
            if score_field not in item and not (
                score_field == "score" and "revised_score" in item
            ):
                raise RankingBatchError(f"ranking result omitted {score_field!r}")
        return ordered

    def _request_complete_results(
        self,
        paper_lines: List[str],
        system_text: str,
        score_field: str,
        batch_label: str,
    ):
        """Request a complete batch, retrying only IDs omitted by the model."""
        expected = len(paper_lines)
        try:
            max_attempts = int(
                os.environ.get("PAPER_AGENT_RANKING_BATCH_ATTEMPTS", "3")
            )
        except ValueError:
            max_attempts = 3
        max_attempts = max(1, min(5, max_attempts))

        accumulated = {}
        pending = set(range(expected))
        last_error = RankingBatchError("ranking response was empty")

        for attempt in range(1, max_attempts + 1):
            requested_ids = sorted(pending) if accumulated else list(range(expected))
            if accumulated:
                instruction = (
                    f"The previous response omitted {len(requested_ids)} papers. "
                    "Rate only the papers below, preserve their original IDs, and "
                    "return every listed ID exactly once."
                )
            else:
                instruction = (
                    f"Rate all {expected} papers. Return every ID exactly once."
                )
            prompt = instruction + "\n\n" + "\n".join(
                paper_lines[item_id] for item_id in requested_ids
            )

            try:
                response_text = self._ai(prompt, system=system_text)
                parsed = self._parse_results_list(response_text)

                # ID-bearing partial responses are useful: retain their valid scores
                # and ask only for the omitted IDs on the next API call.
                subset = {}
                subset_error = None
                if not parsed:
                    subset_error = RankingBatchError("ranking response was empty")
                else:
                    for item in parsed:
                        if not isinstance(item, dict) or "id" not in item:
                            subset_error = RankingBatchError(
                                "ranking response contained a result without an ID"
                            )
                            break
                        try:
                            item_id = int(item["id"])
                        except (TypeError, ValueError, KeyError):
                            subset_error = RankingBatchError(
                                "ranking response contained an invalid ID"
                            )
                            break
                        if item_id not in pending or item_id in subset:
                            subset_error = RankingBatchError(
                                "ranking response contained a duplicate or unexpected ID"
                            )
                            break
                        if score_field not in item and not (
                            score_field == "score" and "revised_score" in item
                        ):
                            subset_error = RankingBatchError(
                                f"ranking result omitted {score_field!r}"
                            )
                            break
                        subset[item_id] = item

                if subset_error is None and subset:
                    accumulated.update(subset)
                    pending.difference_update(subset)
                    if not pending:
                        return [accumulated[item_id] for item_id in range(expected)], attempt
                    last_error = RankingBatchError(
                        f"expected {expected} ranking results, received "
                        f"{len(accumulated)}"
                    )
                elif not accumulated:
                    # Preserve support for complete legacy positional responses.
                    try:
                        ordered = self._ordered_results(
                            parsed, expected, score_field
                        )
                        return ordered, attempt
                    except Exception as exc:
                        last_error = exc
                else:
                    last_error = subset_error or RankingBatchError(
                        "ranking retry made no progress"
                    )
            except LLMClientError:
                # The transport layer already performed its bounded retries and
                # key rotation. Hand the typed failure to rank_papers so it can
                # reduce a payload-sensitive batch instead of repeating the
                # exact rejected request in this content-completeness loop.
                raise
            except Exception as exc:
                last_error = exc

            if attempt < max_attempts:
                print(
                    f"    [retry] {batch_label} incomplete after API call "
                    f"{attempt}/{max_attempts}: {last_error}"
                )

        raise RankingBatchError(str(last_error))

    def _rank_title_batch(self, batch: List[Dict], batch_num: int, total_batches: int) -> List[Dict]:
        """Score a batch by title without silently discarding failed papers."""
        rubric = (
            "Rate each paper by its title on a scale of 0-100:\n"
            "- 90-100: Highly directly relevant to the research question\n"
            "- 75-89: Clearly relevant, addresses core topics\n"
            "- 60-74: Moderately relevant, related to key aspects\n"
            "- 40-59: Somewhat relevant, tangentially related\n"
            "- 20-39: Loosely related, minor connection\n"
            "- 0-19: Not relevant, unrelated to research scope"
        )
        # Title-only pass drives seed/shortlist *selection*, which uses the
        # numeric score alone. Omitting the per-paper 'reason' roughly halves
        # output tokens for a 100-title batch — this both speeds the call and
        # avoids response truncation that would otherwise trip the omitted-ID
        # retry loop in _request_complete_results. The richer reasoning is
        # retained in the title+abstract pass that users actually read.
        system_text = (
            f'You are an expert scientific literature reviewer evaluating papers for a research project on: "{self.research_question}"\n\n'
            f"{rubric}\n\n"
            "Respond with ONLY a raw JSON object containing a 'results' array. "
            "Each result must contain the exact integer 'id' supplied and "
            "'score' (integer 0-100). Do not include any other fields."
        )
        paper_lines = []
        for i, paper in enumerate(batch):
            title = str(paper.get("title") or "Untitled").strip()
            paper_lines.append(
                f"ID {i}: Title: \"{title}\" | Year: {paper.get('year', '')}"
            )

        try:
            results, api_calls = self._request_complete_results(
                paper_lines,
                system_text,
                "score",
                f"title batch {batch_num}/{total_batches}",
            )
            normalized = []
            for result in results:
                raw_score = result.get("score", result.get("revised_score"))
                try:
                    score = max(0, min(100, int(raw_score)))
                except (TypeError, ValueError) as exc:
                    raise RankingBatchError(
                        "ranking response contained a non-integer score"
                    ) from exc
                normalized.append((score, str(result.get("reason", ""))))
            # Apply results only after the complete batch validates, so a bad
            # final item cannot leave a partially mutated parent batch.
            for paper, (score, reason) in zip(batch, normalized):
                paper["title_relevance_score"] = score
                paper["title_ranking_reason"] = reason
                paper["ranking_model_version"] = self.model
                paper["ranking_status"] = "ok"
                paper.pop("ranking_error", None)
        except Exception as exc:
            raise RankingBatchError(
                f"title batch {batch_num}/{total_batches} failed: {exc}"
            ) from exc

        print(
            f"    Batch {batch_num}/{total_batches}: {len(batch)} papers scored "
            f"in {api_calls} API call{'s' if api_calls != 1 else ''}"
        )
        return batch

    def _rank_title_abstract_batch(self, batch: List[Dict], batch_num: int, total_batches: int) -> List[Dict]:
        """Score a title+abstract batch without converting failures to irrelevance."""
        rubric = (
            "Rate each paper by its title AND abstract on a scale of 0-100:\n"
            "- 90-100: Highly directly relevant to the research question\n"
            "- 75-89: Clearly relevant, addresses core topics\n"
            "- 60-74: Moderately relevant, related to key aspects\n"
            "- 40-59: Somewhat relevant, tangentially related\n"
            "- 20-39: Loosely related, minor connection\n"
            "- 0-19: Not relevant, unrelated to research scope"
        )
        system_text = (
            f'You are an expert scientific literature reviewer evaluating papers for a research project on: "{self.research_question}"\n\n'
            f"{rubric}\n\n"
            "Respond with ONLY a raw JSON object containing a 'results' array. "
            "Each result must contain the exact integer 'id' supplied, 'score' "
            "(integer 0-100), and 'reason' (1-2 sentences)."
        )
        paper_lines = []
        for i, paper in enumerate(batch):
            title = str(paper.get("title") or "Untitled").strip()
            abstract = str(
                paper.get("abstract") or paper.get("summary") or "No abstract available"
            )[:1000]
            paper_lines.append(
                f"ID {i}: Title: \"{title}\" | Year: {paper.get('year', '')} | "
                f"Abstract: \"{abstract}\""
            )

        try:
            results, api_calls = self._request_complete_results(
                paper_lines,
                system_text,
                "score",
                f"title+abstract batch {batch_num}/{total_batches}",
            )
            normalized = []
            for result in results:
                raw_score = result.get("score", result.get("revised_score"))
                try:
                    score = max(0, min(100, int(raw_score)))
                except (TypeError, ValueError) as exc:
                    raise RankingBatchError(
                        "ranking response contained a non-integer score"
                    ) from exc
                normalized.append((score, str(result.get("reason", ""))))
            # Apply results only after the complete batch validates, so a bad
            # final item cannot leave a partially mutated parent batch.
            for paper, (score, reason) in zip(batch, normalized):
                paper["title_relevance_score"] = score
                paper["title_ranking_reason"] = reason
                paper["ranking_model_version"] = self.model
                paper["ranking_status"] = "ok"
                paper.pop("ranking_error", None)
        except Exception as exc:
            raise RankingBatchError(
                f"title+abstract batch {batch_num}/{total_batches} failed: {exc}"
            ) from exc

        print(
            f"    Batch {batch_num}/{total_batches}: {len(batch)} papers scored "
            f"(title+abstract) in {api_calls} API call"
            f"{'s' if api_calls != 1 else ''}"
        )
        return batch

    def rank_papers(
        self,
        papers: List[Dict],
        workers: int = 5,
        batch_size: int = 25,
        use_abstracts: bool = False,
    ) -> List[Dict]:
        """Rank papers with durable cache reuse and bounded failed-batch recovery.

        The LLM transport owns network retries. If a complete ranking batch is
        still rejected, payload/content failures are bisected synchronously in
        the caller thread. Each successful subset is flushed immediately and
        only unresolved leaves are marked failed; any unresolved paper still
        raises rather than receiving a fabricated score.
        """
        total = len(papers)
        if total == 0:
            return []

        try:
            configured_batch_limit = int(
                os.environ.get("PAPER_AGENT_TITLE_BATCH_SIZE", "0")
            )
        except ValueError:
            configured_batch_limit = 0
        if configured_batch_limit > 0:
            batch_size = min(batch_size, configured_batch_limit)

        if use_abstracts and batch_size > 25:
            batch_size = 25

        rank_fn = self._rank_title_abstract_batch if use_abstracts else self._rank_title_batch
        mode = "title+abstract" if use_abstracts else "title"
        cache_mode = "abstract" if use_abstracts else "title"

        # Reuse scores produced by an earlier interrupted attempt so a restart
        # only pays for papers that were never scored.
        pending: List[Dict] = []
        reused: List[Dict] = []
        for paper in papers:
            entry = (
                self.score_cache.get(cache_mode, paper)
                if self.score_cache is not None
                else None
            )
            # Cache files survive interrupted runs and model switches. Scores
            # are reusable only under the exact active ranking model; missing
            # or stale model identities are reranked rather than trusted.
            if entry and str(entry.get("model") or "").strip() != self.model:
                entry = None
            cached_score = None
            if entry and "score" in entry:
                raw_cached_score = entry.get("score")
                try:
                    parsed_cached_score = float(raw_cached_score)
                except (TypeError, ValueError):
                    parsed_cached_score = None
                if (
                    not isinstance(raw_cached_score, bool)
                    and parsed_cached_score is not None
                    and parsed_cached_score == parsed_cached_score
                    and parsed_cached_score not in {float("inf"), float("-inf")}
                    and parsed_cached_score.is_integer()
                    and 0 <= parsed_cached_score <= 100
                ):
                    cached_score = int(parsed_cached_score)
            if cached_score is not None:
                paper["title_relevance_score"] = cached_score
                paper["title_ranking_reason"] = str(entry.get("reason", ""))
                paper["ranking_model_version"] = str(entry.get("model") or self.model)
                paper["ranking_status"] = "ok"
                paper["ranking_source"] = "checkpoint_cache"
                paper.pop("ranking_error", None)
                reused.append(paper)
            else:
                # Malformed cache data is never converted into a synthetic zero;
                # submit the paper normally and overwrite the bad entry on success.
                pending.append(paper)

        if reused:
            print(
                f"\n[*] Reusing {len(reused)} cached {mode} score(s) from an "
                "earlier attempt."
            )

        if not pending:
            reused.sort(
                key=lambda paper: self._safe_score(paper.get("title_relevance_score")),
                reverse=True,
            )
            return reused

        batches = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
        total_batches = len(batches)

        print(
            f"\n[*] Ranking {len(pending)} papers by {mode} relevance "
            f"({batch_size}/batch → {total_batches} API calls, {workers} concurrent workers)"
        )

        scored_batches = [None] * total_batches
        failed_batches = []
        failures = []

        def persist_scores(scored: List[Dict]) -> None:
            """Durably persist one validated subset from the caller thread."""
            if self.score_cache is None:
                return
            for paper in scored:
                if paper.get("ranking_status") != "ok" or "title_relevance_score" not in paper:
                    raise RankingBatchError(
                        "refusing to cache an incomplete ranking result"
                    )
                self.score_cache.put(
                    cache_mode,
                    paper,
                    {
                        "score": paper.get("title_relevance_score"),
                        "reason": paper.get("title_ranking_reason", ""),
                        "model": paper.get("ranking_model_version", self.model),
                    },
                )
            # The main thread is the only writer here, avoiding concurrent
            # snapshot races while guaranteeing child progress survives a stop.
            self.score_cache.flush()

        def find_llm_error(exc: BaseException):
            """Return a typed transport cause without classifying by log text."""
            seen = set()
            current = exc
            while current is not None and id(current) not in seen:
                seen.add(id(current))
                if isinstance(current, LLMClientError):
                    return current
                current = current.__cause__ or current.__context__
            return None

        try:
            timeout_split_depth = int(
                os.environ.get("PAPER_AGENT_RANKING_TIMEOUT_SPLIT_DEPTH", "1")
            )
        except ValueError:
            timeout_split_depth = 1
        timeout_split_depth = max(0, min(3, timeout_split_depth))

        def can_split(exc: BaseException, depth: int) -> bool:
            llm_error = find_llm_error(exc)
            if llm_error is None:
                # Malformed/truncated/omitted-ID content often recovers with a
                # smaller requested result set.
                return isinstance(exc, RankingBatchError)
            if llm_error.status_code in {400, 413, 422}:
                return True
            if llm_error.category == "timeout":
                # A timeout can be payload-sensitive, but permit only a shallow
                # split so a provider outage cannot expand into a full tree.
                return depth < timeout_split_depth
            # Credentials, throttling, connectivity, and service outages do not
            # become healthier merely because the scientific payload is split.
            return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(rank_fn, batch, i + 1, total_batches): (i, batch)
                for i, batch in enumerate(batches)
            }
            for future in concurrent.futures.as_completed(futures):
                batch_index, batch = futures[future]
                try:
                    scored = future.result()
                except Exception as exc:
                    # Recovery is performed after the executor closes. This
                    # keeps bisection synchronous and prevents nested pools or
                    # concurrent cache flushes.
                    scored_batches[batch_index] = batch
                    failed_batches.append((batch_index, batch, exc))
                else:
                    scored_batches[batch_index] = scored
                    # Storage failures are not LLM failures and must propagate
                    # directly rather than entering payload bisection.
                    persist_scores(scored)

        for batch_index, batch, initial_error in sorted(failed_batches):
            # Excluding the already-failed parent, a complete binary split tree
            # contains at most 2*n-2 child evaluations.
            theoretical_budget = max(0, 2 * len(batch) - 2)
            try:
                configured_budget = int(
                    os.environ.get("PAPER_AGENT_RANKING_FALLBACK_CALLS", "0")
                )
            except ValueError:
                configured_budget = 0
            call_budget = (
                min(theoretical_budget, configured_budget)
                if configured_budget > 0
                else theoretical_budget
            )
            fallback_calls = 0

            def mark_unresolved(subset: List[Dict], message: str) -> None:
                failures.append(message)
                for paper in subset:
                    paper["ranking_status"] = "error"
                    paper["ranking_error"] = message

            def recover(
                subset: List[Dict],
                error: BaseException,
                path: str,
                depth: int,
            ) -> None:
                nonlocal fallback_calls
                if len(subset) <= 1 or not can_split(error, depth):
                    mark_unresolved(subset, str(error))
                    return
                if fallback_calls >= call_budget:
                    mark_unresolved(
                        subset,
                        f"ranking fallback call budget exhausted after {fallback_calls} calls",
                    )
                    return

                midpoint = len(subset) // 2
                children = (("L", subset[:midpoint]), ("R", subset[midpoint:]))
                print(
                    f"    [fallback] {mode} batch {batch_index + 1}/{total_batches}{path} "
                    f"failed for {len(subset)} papers; trying "
                    f"{len(children[0][1])}+{len(children[1][1])}"
                )
                for suffix, child in children:
                    if not child:
                        continue
                    if fallback_calls >= call_budget:
                        mark_unresolved(
                            child,
                            f"ranking fallback call budget exhausted after {fallback_calls} calls",
                        )
                        continue
                    fallback_calls += 1
                    child_label = f"{batch_index + 1}{path}{suffix}"
                    try:
                        scored_child = rank_fn(
                            child, child_label, total_batches
                        )
                    except Exception as child_error:
                        recover(child, child_error, path + suffix, depth + 1)
                    else:
                        # As above, persistence is deliberately outside the LLM
                        # exception handler so storage errors fail immediately.
                        persist_scores(scored_child)

            recover(batch, initial_error, "", 0)

        if self.score_cache is not None:
            self.score_cache.flush()

        if failures:
            raise RankingBatchError(
                f"ranking failed for {len(failures)} unresolved subset(s) "
                f"after adaptive recovery: " + "; ".join(failures)
            )

        scored_papers = reused + [
            paper for batch in scored_batches for paper in batch
        ]
        if len(scored_papers) != total or any(
            paper.get("ranking_status") != "ok" or "title_relevance_score" not in paper
            for paper in scored_papers
        ):
            raise RankingBatchError(
                "ranking completed with missing, duplicate, or unscored papers"
            )
        scored_papers.sort(
            key=lambda paper: self._safe_score(paper.get("title_relevance_score")),
            reverse=True,
        )
        return scored_papers

    def score_distribution_summary(self, papers: List[Dict]) -> Dict:
        """Generate summary statistics of title relevance scores."""
        if not papers:
            return {
                "total": 0, "mean_score": 0, "median_score": 0, "min_score": 0,
                "max_score": 0, "highly_relevant_80_plus": 0,
                "moderately_relevant_60_79": 0, "borderline_40_59": 0,
                "low_relevance_below_40": 0,
            }

        scores = [p.get("title_relevance_score", 0) for p in papers]

        return {
            "total": len(papers),
            "mean_score": round(sum(scores) / len(scores), 1),
            "median_score": sorted(scores)[len(scores) // 2],
            "min_score": min(scores),
            "max_score": max(scores),
            "highly_relevant_80_plus": len([s for s in scores if s >= 80]),
            "moderately_relevant_60_79": len([s for s in scores if 60 <= s < 80]),
            "borderline_40_59": len([s for s in scores if 40 <= s < 60]),
            "low_relevance_below_40": len([s for s in scores if s < 40]),
        }

    def filter_by_threshold(
        self, papers: List[Dict], threshold: int = 80
    ) -> tuple[List[Dict], List[Dict]]:
        """
        Split papers into kept (>= threshold) and borderline (40-79).

        Returns:
            Tuple of (kept_papers, borderline_papers)
        """
        kept = [p for p in papers if p.get("title_relevance_score", 0) >= threshold]
        borderline = [
            p for p in papers
            if 40 <= p.get("title_relevance_score", 0) < threshold
        ]

        return kept, borderline

    def _rerank_abstract_batch(self, batch: List[Dict], batch_num: int, total_batches: int) -> List[Dict]:
        """Re-score borderline papers, retaining title scores on any failure."""
        paper_entries = []
        for i, paper in enumerate(batch):
            abstract = str(paper.get("abstract") or paper.get("summary") or "")[:1000]
            paper_entries.append(
                f"ID {i}: Title: \"{paper.get('title', '')}\" | Title Score: "
                f"{paper.get('title_relevance_score', 0)}/100 | Abstract: \"{abstract}\""
            )

        system_text = (
            f'You are an expert scientific literature reviewer evaluating papers for research on: "{self.research_question}"\n\n'
            "For each paper, adjust the title-only score based on its abstract. "
            "Respond with ONLY a raw JSON object containing a 'results' array. "
            "Each result must contain the exact integer 'id' supplied, "
            "'revised_score' (integer 0-100), and 'reason' (1-2 sentences)."
        )
        try:
            response_text = self._ai("\n".join(paper_entries), system=system_text)
            results = self._ordered_results(
                self._parse_results_list(response_text), len(batch), "revised_score"
            )
            for paper, result in zip(batch, results):
                revised = max(0, min(100, int(result["revised_score"])))
                paper["abstract_relevance_score"] = revised
                paper["abstract_ranking_note"] = str(result.get("reason", ""))
                paper["final_score"] = revised
                paper["abstract_ranking_status"] = "ok"
        except Exception as exc:
            error = f"Abstract re-ranking failed; title score retained: {exc}"
            for paper in batch:
                paper["final_score"] = self._safe_score(
                    paper.get("title_relevance_score")
                )
                paper["abstract_ranking_note"] = error
                paper["abstract_ranking_status"] = "error"

        print(f"    Abstract batch {batch_num}/{total_batches}: {len(batch)} papers processed in 1 API call")
        return batch

    def rank_borderline_abstracts(
        self, papers: List[Dict], workers: int = 5, batch_size: int = 50
    ) -> List[Dict]:
        """Secondary ranking of borderline papers using abstracts in batched API calls.

        Papers are grouped into batches (default 10) — each batch is scored
        in a single API call. Batches are processed in parallel.

        Papers without abstracts keep their original title score.

        Returns:
            papers list with updated final_score and abstract_ranking_note
        """
        if not papers:
            return papers

        no_abstract = [p for p in papers if not (p.get("abstract") or p.get("summary"))]
        with_abstract = [p for p in papers if p.get("abstract") or p.get("summary")]

        for p in no_abstract:
            p["abstract_ranking_note"] = "No abstract available; title score retained"
            p["final_score"] = p.get("title_relevance_score", 0)

        if not with_abstract:
            return papers

        total = len(with_abstract)
        batches = [with_abstract[i:i + batch_size] for i in range(0, total, batch_size)]
        total_batches = len(batches)
        api_calls = total_batches * 1

        print(f"\n[*] Secondary ranking of {total} borderline papers using abstracts ({batch_size}/batch → {api_calls} API calls)")

        scored_batches = [None] * total_batches
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._rerank_abstract_batch, batch, i + 1, total_batches): (i, batch)
                for i, batch in enumerate(batches)
            }
            for future in concurrent.futures.as_completed(futures):
                batch_index, batch = futures[future]
                try:
                    scored_batches[batch_index] = future.result()
                except Exception as exc:
                    for paper in batch:
                        paper["final_score"] = self._safe_score(
                            paper.get("title_relevance_score")
                        )
                        paper["abstract_ranking_status"] = "error"
                        paper["abstract_ranking_note"] = (
                            f"Abstract re-ranking failed; title score retained: {exc}"
                        )
                    scored_batches[batch_index] = batch

        scored = [paper for batch in scored_batches for paper in batch]
        all_papers = scored + no_abstract
        all_papers.sort(
            key=lambda paper: self._safe_score(paper.get("final_score")),
            reverse=True,
        )
        return all_papers

    def export_ranked_markdown(
        self, papers: List[Dict], output_file: str
    ) -> None:
        """
        Export ranked papers to markdown with scores and reasoning.

        Format:
        ```
        # Title-Ranked Papers (Relevance Analysis)

        ## Summary
        Total: 150 papers
        Mean score: 72.3
        ...

        ## Papers by Relevance

        ### Highly Relevant (Score ≥ 80)
        1. [Title](DOI) — Score: 95 — [DOI]
           Reason: ...

        ### Moderately Relevant (60-79)
        ...
        ```
        """
        summary = self.score_distribution_summary(papers)

        with open(output_file, "w") as f:
            f.write("# Title-Ranked Papers (Relevance Analysis)\n\n")

            f.write("## Summary\n\n")
            f.write(f"- **Total papers**: {summary['total']}\n")
            f.write(f"- **Mean score**: {summary['mean_score']}\n")
            f.write(f"- **Median score**: {summary['median_score']}\n")
            f.write(f"- **Range**: {summary['min_score']}-{summary['max_score']}\n\n")

            f.write("### Distribution\n")
            f.write(
                f"- Highly relevant (≥80): {summary['highly_relevant_80_plus']} papers\n"
            )
            f.write(
                f"- Moderately relevant (60-79): {summary['moderately_relevant_60_79']} papers\n"
            )
            f.write(f"- Borderline (40-59): {summary['borderline_40_59']} papers\n")
            f.write(
                f"- Low relevance (<40): {summary['low_relevance_below_40']} papers\n\n"
            )

            # Group by score tiers
            for tier_name, min_score, max_score in [
                ("Highly Relevant (Score ≥ 80)", 80, 100),
                ("Moderately Relevant (60-79)", 60, 79),
                ("Borderline (40-59)", 40, 59),
                ("Low Relevance (< 40)", 0, 39),
            ]:
                tier_papers = [
                    p for p in papers
                    if min_score <= p.get("title_relevance_score", 0) <= max_score
                ]

                if not tier_papers:
                    continue

                f.write(f"\n## {tier_name}\n\n")

                for paper in tier_papers:
                    title = paper.get("title", "Untitled")
                    doi = paper.get("doi") or paper.get("DOI") or "No DOI"
                    score = paper.get("title_relevance_score", 0)
                    reason = paper.get("title_ranking_reason", "")
                    abstract_note = paper.get("abstract_ranking_note", "")

                    f.write(f"**Score: {score}/100**\n")
                    f.write(f"**Title**: {title}\n")
                    f.write(f"**DOI**: {doi}\n")
                    f.write(f"**Reasoning**: {reason}\n")

                    if abstract_note:
                        f.write(f"**Abstract Analysis**: {abstract_note}\n")

                    f.write("\n---\n\n")

        print(f"[+] Ranked papers exported to {output_file}")
