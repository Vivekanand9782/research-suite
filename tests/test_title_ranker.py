import pytest

from checkpoint import RankingScoreCache
from genai_client import LLMClientError
from title_ranker import RankingBatchError, TitleRanker


def test_id_based_primary_response_maps_to_correct_papers(monkeypatch):
    ranker = TitleRanker("test question", model="test-model")
    monkeypatch.setattr(
        ranker,
        "_ai",
        lambda *args, **kwargs: (
            '{"results": ['
            '{"id": 1, "score": 23, "reason": "second"},'
            '{"id": 0, "score": 91, "reason": "first"}'
            "]}"
        ),
    )
    papers = [{"title": "First"}, {"title": "Second"}]

    result = ranker._rank_title_batch(papers, 1, 1)

    assert [paper["title_relevance_score"] for paper in result] == [91, 23]
    assert [paper["title_ranking_reason"] for paper in result] == ["first", "second"]
    assert all(paper["ranking_status"] == "ok" for paper in result)


def test_partial_primary_response_raises_without_assigning_zero(monkeypatch):
    ranker = TitleRanker("test question")
    monkeypatch.setenv("PAPER_AGENT_RANKING_BATCH_ATTEMPTS", "2")
    monkeypatch.setattr(
        ranker,
        "_ai",
        lambda *args, **kwargs: (
            '{"results": [{"id": 0, "score": 88, "reason": "only one"}]}'
        ),
    )
    papers = [{"title": "First"}, {"title": "Second"}]

    with pytest.raises(RankingBatchError, match="title batch"):
        ranker._rank_title_batch(papers, 1, 1)

    assert all("title_relevance_score" not in paper for paper in papers)


def test_partial_primary_response_retries_only_missing_ids(monkeypatch):
    ranker = TitleRanker("test question")
    prompts = []
    responses = iter(
        [
            '{"results": [{"id": 0, "score": 88, "reason": "first"}]}',
            '{"results": [{"id": 1, "score": 67, "reason": "second"}]}',
        ]
    )

    def fake_ai(prompt, system=None):
        prompts.append(prompt)
        return next(responses)

    monkeypatch.setenv("PAPER_AGENT_RANKING_BATCH_ATTEMPTS", "3")
    monkeypatch.setattr(ranker, "_ai", fake_ai)
    papers = [{"title": "First"}, {"title": "Second"}]

    result = ranker._rank_title_batch(papers, 1, 1)

    assert [paper["title_relevance_score"] for paper in result] == [88, 67]
    assert len(prompts) == 2
    assert "ID 0:" in prompts[0] and "ID 1:" in prompts[0]
    assert "ID 0:" not in prompts[1] and "ID 1:" in prompts[1]


def test_rank_papers_marks_failed_batch_and_aborts(monkeypatch):
    ranker = TitleRanker("test question")
    monkeypatch.setattr(ranker, "_ai", lambda *args, **kwargs: "not json")
    papers = [{"title": "First"}, {"title": "Second"}]

    with pytest.raises(RankingBatchError, match="ranking failed"):
        ranker.rank_papers(papers, workers=1, batch_size=2)

    assert all(paper["ranking_status"] == "error" for paper in papers)
    assert all("title_relevance_score" not in paper for paper in papers)


def test_optional_abstract_failure_retains_original_title_score(monkeypatch):
    ranker = TitleRanker("test question")
    monkeypatch.setattr(ranker, "_ai", lambda *args, **kwargs: "malformed")
    papers = [
        {"title": "First", "abstract": "Useful abstract", "title_relevance_score": 72},
        {"title": "Second", "abstract": "Another abstract", "title_relevance_score": 61},
    ]

    result = ranker._rerank_abstract_batch(papers, 1, 1)

    assert [paper["final_score"] for paper in result] == [72.0, 61.0]
    assert all(paper["abstract_ranking_status"] == "error" for paper in result)
    assert all("title score retained" in paper["abstract_ranking_note"] for paper in result)


def test_title_batch_size_environment_cap(monkeypatch):
    ranker = TitleRanker("test question")
    calls = []

    def fake_ai(prompt, system=None):
        import re
        count = len(re.findall(r"ID \d+:", prompt))
        calls.append(count)
        results = [
            {"id": index, "score": 80 - index, "reason": "ok"}
            for index in range(count)
        ]
        import json
        return json.dumps({"results": results})

    monkeypatch.setenv("PAPER_AGENT_TITLE_BATCH_SIZE", "2")
    monkeypatch.setattr(ranker, "_ai", fake_ai)
    papers = [{"title": f"Paper {index}"} for index in range(5)]

    result = ranker.rank_papers(papers, workers=1, batch_size=100)

    assert calls == [2, 2, 1]
    assert len(result) == 5
    assert all(paper["ranking_status"] == "ok" for paper in result)



def _ranking_response_for_prompt(prompt, score=80):
    import json
    import re

    ids = [int(value) for value in re.findall(r"ID (\d+):", prompt)]
    return json.dumps(
        {
            "results": [
                {"id": item_id, "score": score, "reason": "ok"}
                for item_id in ids
            ]
        }
    )


def test_transport_error_leaves_content_retry_loop_immediately(monkeypatch):
    ranker = TitleRanker("test question")
    calls = []

    def reject(_prompt, system=None):
        calls.append(system)
        raise LLMClientError(
            "LLM request rejected with HTTP 400",
            status_code=400,
            category="request",
        )

    monkeypatch.setenv("PAPER_AGENT_RANKING_BATCH_ATTEMPTS", "5")
    monkeypatch.setattr(ranker, "_ai", reject)

    with pytest.raises(RankingBatchError, match="HTTP 400"):
        ranker._rank_title_batch([{"title": "One"}], 1, 1)

    assert len(calls) == 1


def test_http_400_batch_is_bisected_and_recovers(monkeypatch):
    ranker = TitleRanker("test question")
    call_sizes = []

    def reject_large(prompt, system=None):
        import re

        size = len(re.findall(r"ID \d+:", prompt))
        call_sizes.append(size)
        if size > 2:
            raise LLMClientError(
                "LLM request rejected with HTTP 400",
                status_code=400,
                category="request",
            )
        return _ranking_response_for_prompt(prompt)

    monkeypatch.setattr(ranker, "_ai", reject_large)
    papers = [{"doi": f"10.1000/{index}", "title": f"P{index}"} for index in range(4)]

    result = ranker.rank_papers(papers, workers=1, batch_size=4)

    assert call_sizes == [4, 2, 2]
    assert len(result) == 4
    assert all(paper["ranking_status"] == "ok" for paper in result)
    assert all(paper["title_relevance_score"] == 80 for paper in result)


def test_poison_record_does_not_discard_recovered_peer_scores(tmp_path, monkeypatch):
    cache_path = tmp_path / "scores.json"
    cache = RankingScoreCache(cache_path)
    ranker = TitleRanker("test question", model="test-model", score_cache=cache)
    papers = [
        {"doi": "10.1000/0", "title": "P0"},
        {"doi": "10.1000/1", "title": "P1"},
        {"doi": "10.1000/2", "title": "P2"},
        {"doi": "10.1000/poison", "title": "Poison"},
    ]

    def reject_poison(prompt, system=None):
        if "Poison" in prompt:
            raise LLMClientError(
                "LLM request rejected with HTTP 400",
                status_code=400,
                category="request",
            )
        return _ranking_response_for_prompt(prompt, score=77)

    monkeypatch.setattr(ranker, "_ai", reject_poison)

    with pytest.raises(RankingBatchError, match="adaptive recovery"):
        ranker.rank_papers(papers, workers=1, batch_size=4)

    reopened = RankingScoreCache(cache_path)
    assert reopened.get("title", papers[0]) is not None
    assert reopened.get("title", papers[1]) is not None
    assert reopened.get("title", papers[2]) is not None
    assert reopened.get("title", papers[3]) is None
    assert [paper["ranking_status"] for paper in papers] == [
        "ok",
        "ok",
        "ok",
        "error",
    ]


def test_invalid_late_score_does_not_partially_mutate_batch(monkeypatch):
    ranker = TitleRanker("test question")
    monkeypatch.setattr(
        ranker,
        "_ai",
        lambda *args, **kwargs: (
            '{"results": ['
            '{"id": 0, "score": 90, "reason": "valid"},'
            '{"id": 1, "score": "bad", "reason": "invalid"}'
            "]}"
        ),
    )
    papers = [{"title": "First"}, {"title": "Second"}]

    with pytest.raises(RankingBatchError, match="non-integer"):
        ranker._rank_title_batch(papers, 1, 1)

    assert all("title_relevance_score" not in paper for paper in papers)


def test_storage_failure_is_not_treated_as_llm_failure(monkeypatch):
    class BrokenCache:
        def get(self, mode, paper):
            return None

        def put(self, mode, paper, entry):
            raise OSError("disk unavailable")

        def flush(self):
            raise AssertionError("flush should not follow a failed put")

    ranker = TitleRanker("test question", score_cache=BrokenCache())
    calls = []

    def score(prompt, system=None):
        calls.append(prompt)
        return _ranking_response_for_prompt(prompt)

    monkeypatch.setattr(ranker, "_ai", score)

    with pytest.raises(OSError, match="disk unavailable"):
        ranker.rank_papers([{"title": "One"}], workers=1, batch_size=1)

    assert len(calls) == 1


def test_systemic_timeout_gets_only_one_split_level(monkeypatch):
    ranker = TitleRanker("test question")
    call_sizes = []

    def timeout(prompt, system=None):
        import re

        call_sizes.append(len(re.findall(r"ID \d+:", prompt)))
        raise LLMClientError(
            "LLM request failed after 6 attempts: ReadTimeout",
            category="timeout",
        )

    monkeypatch.setattr(ranker, "_ai", timeout)
    papers = [{"title": f"P{index}"} for index in range(4)]

    with pytest.raises(RankingBatchError, match="adaptive recovery"):
        ranker.rank_papers(papers, workers=1, batch_size=4)

    assert call_sizes == [4, 2, 2]
    assert all(paper["ranking_status"] == "error" for paper in papers)



def test_malformed_cached_score_is_reranked_not_converted_to_zero(tmp_path, monkeypatch):
    cache = RankingScoreCache(tmp_path / "scores.json")
    paper = {"doi": "10.1000/bad-cache", "title": "Needs reranking"}
    cache.put("title", paper, {"score": "not-a-score", "reason": "bad"})
    cache.flush()
    ranker = TitleRanker("test question", score_cache=cache)
    calls = []

    def score(prompt, system=None):
        calls.append(prompt)
        return _ranking_response_for_prompt(prompt, score=73)

    monkeypatch.setattr(ranker, "_ai", score)

    result = ranker.rank_papers([paper], workers=1, batch_size=1)

    assert len(calls) == 1
    assert result[0]["title_relevance_score"] == 73
    assert result[0]["ranking_status"] == "ok"
    assert result[0].get("ranking_source") != "checkpoint_cache"


def test_extract_json_cleans_trailing_commas():
    raw_llm = '```json\n{"results": [\n  {"id": 0, "score": 95, "reason": "great",},\n  {"id": 1, "score": 80, "reason": "good",},\n],\n}\n```'
    cleaned = TitleRanker._extract_json(raw_llm)
    parsed = TitleRanker._parse_results_list(cleaned)
    assert len(parsed) == 2
    assert parsed[0]["score"] == 95
    assert parsed[1]["score"] == 80
