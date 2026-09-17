import json

import pytest

from checkpoint import RankingScoreCache
from title_ranker import RankingBatchError, TitleRanker


def _response_for(prompt):
    import re

    ids = [int(value) for value in re.findall(r"ID (\d+):", prompt)]
    return json.dumps(
        {"results": [{"id": index, "score": 80, "reason": "ok"} for index in ids]}
    )


def test_cached_scores_skip_further_api_calls(tmp_path, monkeypatch):
    cache = RankingScoreCache(tmp_path / "scores.json")
    papers = [
        {"doi": "10.1000/a", "title": "First"},
        {"doi": "10.1000/b", "title": "Second"},
    ]
    cache.put(
        "title", papers[0],
        {"score": 95, "reason": "cached", "model": "test-model"},
    )

    ranker = TitleRanker("question", model="test-model", score_cache=cache)
    prompts = []

    def fake_ai(prompt, system=None):
        prompts.append(prompt)
        return _response_for(prompt)

    monkeypatch.setattr(ranker, "_ai", fake_ai)

    result = ranker.rank_papers(papers, workers=1, batch_size=50)

    assert len(prompts) == 1
    assert "Second" in prompts[0] and "First" not in prompts[0]
    scores = {paper["title"]: paper["title_relevance_score"] for paper in result}
    assert scores == {"First": 95, "Second": 80}


def test_completed_batches_are_persisted_before_a_failure(tmp_path, monkeypatch):
    cache = RankingScoreCache(tmp_path / "scores.json")
    ranker = TitleRanker("question", model="test-model", score_cache=cache)
    papers = [{"doi": f"10.1000/{index}", "title": f"P{index}"} for index in range(4)]

    def fake_ai(prompt, system=None):
        if "P2" in prompt or "P3" in prompt:
            raise RuntimeError("provider outage")
        return _response_for(prompt)

    monkeypatch.setattr(ranker, "_ai", fake_ai)

    with pytest.raises(RankingBatchError):
        ranker.rank_papers(papers, workers=1, batch_size=2)

    reopened = RankingScoreCache(tmp_path / "scores.json")

    assert reopened.get("title", papers[0]) is not None
    assert reopened.get("title", papers[1]) is not None
    assert reopened.get("title", papers[2]) is None


def test_cached_score_from_different_model_is_reranked(tmp_path, monkeypatch):
    cache = RankingScoreCache(tmp_path / "scores.json")
    paper = {"doi": "10.1000/model-switch", "title": "Model switch paper"}
    cache.put(
        "title", paper,
        {"score": 99, "reason": "stale", "model": "old-model"},
    )
    ranker = TitleRanker("question", model="current-model", score_cache=cache)
    calls = []

    def fake_ai(prompt, system=None):
        calls.append(prompt)
        return _response_for(prompt)

    monkeypatch.setattr(ranker, "_ai", fake_ai)
    result = ranker.rank_papers([paper], workers=1, batch_size=50)

    assert len(calls) == 1
    assert result[0]["title_relevance_score"] == 80
    assert result[0]["ranking_model_version"] == "current-model"
