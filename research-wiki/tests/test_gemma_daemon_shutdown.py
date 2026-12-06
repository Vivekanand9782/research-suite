from contextlib import nullcontext
from pathlib import Path
import signal
import subprocess
import sys
import time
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


def test_daemon_sigterm_before_worker_ready(tmp_path):
    path = tmp_path / "worker.sock"
    started = tmp_path / "started"
    launcher = (
        "import gemma_retrieval as g, sys; "
        "worker = g.GemmaWorker; "
        "g.GemmaWorker = lambda **kw: worker([sys.executable, '-c', sys.argv[3], sys.argv[2]], **kw); "
        "g._serve_worker_daemon(sys.argv[1])"
    )
    helper = "from pathlib import Path; import sys; Path(sys.argv[1]).touch(); sys.stdin.read()"
    proc = subprocess.Popen(
        [sys.executable, "-c", launcher, str(path), str(started), helper],
        cwd=Path(__file__).resolve().parent.parent,
    )
    try:
        deadline = time.monotonic() + 10
        while not started.exists() and time.monotonic() < deadline:
            assert proc.poll() is None
            time.sleep(0.02)
        assert started.exists()
        assert path.exists()
        proc.terminate()
        assert proc.wait(timeout=3) == 0
        assert not path.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
