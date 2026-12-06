from contextlib import nullcontext
import signal
from types import SimpleNamespace

import gemma_retrieval


def test_daemon_sigterm_during_worker_poll(tmp_path, monkeypatch):
    previous_handler = signal.getsignal(signal.SIGTERM)
    polled = False

    def poll():
        nonlocal polled
        assert not polled, "daemon did not stop after SIGTERM"
        assert signal.getsignal(signal.SIGTERM) is not previous_handler
        signal.raise_signal(signal.SIGTERM)
        polled = True
        return None

    worker = SimpleNamespace(process=SimpleNamespace(poll=poll))
    monkeypatch.setattr(gemma_retrieval, "GemmaWorker", lambda **_: nullcontext(worker))
    path = tmp_path / "worker.sock"
    gemma_retrieval._serve_worker_daemon(path)

    assert polled
    assert not path.exists()
