import pytest

from research_retrieval import UnsupportedSQLiteVersion, require_passage_sqlite


@pytest.fixture
def requires_passage_sqlite():
    try:
        require_passage_sqlite()
    except UnsupportedSQLiteVersion as exc:
        pytest.skip(str(exc))
