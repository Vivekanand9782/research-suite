import tinyfish_adapter as adapter


def test_tinyfish_keys_rotate_round_robin(monkeypatch):
    monkeypatch.setenv("TINYFISH_API_KEYS", "one,two three, four")
    monkeypatch.delenv("TINYFISH_API_KEY", raising=False)
    monkeypatch.setattr(adapter, "_tf_key_index", 0)

    selected = [adapter._get_tinyfish_api_key() for _ in range(6)]

    assert selected == ["one", "two", "three", "four", "one", "two"]


def test_tinyfish_singular_key_remains_supported(monkeypatch):
    monkeypatch.delenv("TINYFISH_API_KEYS", raising=False)
    monkeypatch.setenv("TINYFISH_API_KEY", "legacy")
    monkeypatch.setattr(adapter, "_tf_key_index", 0)

    assert [adapter._get_tinyfish_api_key() for _ in range(2)] == ["legacy", "legacy"]
