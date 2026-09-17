import json

from checkpoint import CheckpointStore, RankingScoreCache, run_fingerprint


def test_checkpoint_round_trip_and_stage_listing(tmp_path):
    store = CheckpointStore(tmp_path, run_fingerprint({"query": "wheat"}))
    store.save("stage1_search", {"papers": [{"title": "One"}]})

    reopened = CheckpointStore(tmp_path, run_fingerprint({"query": "wheat"}))

    assert reopened.load("stage1_search") == {"papers": [{"title": "One"}]}
    assert reopened.load("stage2_ranked") is None
    assert reopened.completed_stages(["stage1_search", "stage2_ranked"]) == [
        "stage1_search"
    ]


def test_configuration_change_invalidates_checkpoints(tmp_path):
    original = CheckpointStore(tmp_path, run_fingerprint({"threshold": 75}))
    original.save("stage1_search", {"papers": [{"title": "One"}]})

    changed = CheckpointStore(tmp_path, run_fingerprint({"threshold": 90}))

    assert changed.load("stage1_search") is None




def test_selected_stage_removal_preserves_upstream_checkpoints(tmp_path):
    store = CheckpointStore(tmp_path, run_fingerprint({"query": "wheat"}))
    store.save("queries", {"queries": ["wheat dormancy"]})
    store.save("stage1_search", {"papers": [{"title": "One"}]})

    store.remove(["stage1_search", "stage2_ranked"])

    assert store.load("queries") == {"queries": ["wheat dormancy"]}
    assert store.load("stage1_search") is None
def test_disabled_store_never_resumes(tmp_path):
    enabled = CheckpointStore(tmp_path, "fp")
    enabled.save("stage1_search", {"papers": []})

    disabled = CheckpointStore(tmp_path, "fp", enabled=False)
    disabled.save("stage2_ranked", {"papers": []})

    assert disabled.load("stage1_search") is None
    assert not (tmp_path / ".checkpoints" / "stage2_ranked.json").exists()


def test_score_cache_reuses_entries_across_instances(tmp_path):
    path = tmp_path / "ranking_scores.json"
    cache = RankingScoreCache(path)
    paper = {"doi": "10.1000/ABC", "title": "A Study"}
    cache.put("title", paper, {"score": 91, "reason": "relevant"})
    cache.flush()

    reopened = RankingScoreCache(path)

    assert reopened.get("title", {"doi": "https://doi.org/10.1000/abc"}) == {
        "score": 91,
        "reason": "relevant",
    }
    # Title-only and title+abstract passes must not share cached scores.
    assert reopened.get("abstract", paper) is None
    assert json.loads(path.read_text(encoding="utf-8"))["entries"]
