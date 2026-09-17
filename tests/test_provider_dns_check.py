from __future__ import annotations

import importlib.util
import io
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "check_provider_dns.py"
SPEC = importlib.util.spec_from_file_location("check_provider_dns", SCRIPT)
assert SPEC and SPEC.loader
check_provider_dns = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_provider_dns)


def test_optional_dns_failure_does_not_block_readiness():
    def resolver(host, _port, **_kwargs):
        if host == "optional.invalid":
            raise OSError("not found")
        return [(None, None, None, None, ("127.0.0.1", 443))]

    stdout = io.StringIO()
    stderr = io.StringIO()
    ready = check_provider_dns.wait_for_dns(
        ["required.test"],
        ["optional.invalid"],
        attempts=1,
        delay_seconds=0,
        resolver=resolver,
        stdout=stdout,
        stderr=stderr,
    )

    assert ready is True
    assert "required providers resolved" in stdout.getvalue()
    assert "optional providers unavailable" in stderr.getvalue()


def test_required_dns_recovers_within_attempt_budget():
    calls = {"required.test": 0}
    sleeps = []

    def resolver(host, _port, **_kwargs):
        calls[host] += 1
        if calls[host] == 1:
            raise OSError("temporary failure")
        return [(None, None, None, None, ("127.0.0.1", 443))]

    ready = check_provider_dns.wait_for_dns(
        ["required.test"],
        [],
        attempts=2,
        delay_seconds=0.25,
        resolver=resolver,
        sleep=sleeps.append,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )

    assert ready is True
    assert calls["required.test"] == 2
    assert sleeps == [0.25]


def test_required_dns_failure_blocks_production_launch():
    def resolver(_host, _port, **_kwargs):
        raise OSError("still unavailable")

    stderr = io.StringIO()
    ready = check_provider_dns.wait_for_dns(
        ["required.invalid"],
        [],
        attempts=2,
        delay_seconds=0,
        resolver=resolver,
        sleep=lambda _seconds: None,
        stdout=io.StringIO(),
        stderr=stderr,
    )

    assert ready is False
    assert "production launch blocked" in stderr.getvalue()
