#!/usr/bin/env python3
"""Bounded system-DNS readiness check for Paper Agent production runners."""

from __future__ import annotations

import argparse
import socket
import sys
import time
from collections.abc import Callable, Sequence

REQUIRED_HOSTS: tuple[str, ...] = (
    "api.generalcompute.com",
    "api.search.tinyfish.ai",
    "api.fetch.tinyfish.ai",
    "api.openalex.org",
    "api.crossref.org",
    "openlibrary.org",
    "graph.incitefulmed.com",
)

OPTIONAL_HOSTS: tuple[str, ...] = (
    "eutils.ncbi.nlm.nih.gov",
    "www.ebi.ac.uk",
    "api.core.ac.uk",
    "api.openaire.eu",
    "doaj.org",
    "zenodo.org",
    "api.archives-ouvertes.fr",
)

Resolver = Callable[..., object]


def _unique_hosts(hosts: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(host.strip() for host in hosts if host.strip()))


def unresolved_hosts(
    hosts: Sequence[str],
    *,
    resolver: Resolver = socket.getaddrinfo,
) -> list[str]:
    """Return hosts that the system resolver cannot currently resolve."""
    unresolved: list[str] = []
    for host in _unique_hosts(hosts):
        try:
            results = resolver(host, 443, type=socket.SOCK_STREAM)
            if not results:
                unresolved.append(host)
        except OSError:
            unresolved.append(host)
    return unresolved


def wait_for_dns(
    required_hosts: Sequence[str] = REQUIRED_HOSTS,
    optional_hosts: Sequence[str] = OPTIONAL_HOSTS,
    *,
    attempts: int = 18,
    delay_seconds: float = 10.0,
    resolver: Resolver = socket.getaddrinfo,
    sleep: Callable[[float], None] = time.sleep,
    stdout=sys.stdout,
    stderr=sys.stderr,
) -> bool:
    """Wait for required hosts; optional failures are warnings, not blockers."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    if delay_seconds < 0:
        raise ValueError("delay_seconds cannot be negative")

    required = _unique_hosts(required_hosts)
    optional = _unique_hosts(optional_hosts)
    missing: list[str] = []
    for attempt in range(1, attempts + 1):
        missing = unresolved_hosts(required, resolver=resolver)
        if not missing:
            break
        print(
            f"[dns readiness] attempt {attempt}/{attempts} failed for: "
            + ", ".join(missing),
            file=stderr,
            flush=True,
        )
        if attempt < attempts:
            sleep(delay_seconds)

    if missing:
        print(
            "[dns readiness] required provider DNS remained unavailable; "
            "production launch blocked.",
            file=stderr,
            flush=True,
        )
        return False

    optional_missing = unresolved_hosts(optional, resolver=resolver)
    print(
        f"[dns readiness] required providers resolved ({len(required)}/{len(required)}).",
        file=stdout,
        flush=True,
    )
    if optional_missing:
        print(
            "[dns readiness] optional providers unavailable (failure-isolated): "
            + ", ".join(optional_missing),
            file=stderr,
            flush=True,
        )
    else:
        print(
            f"[dns readiness] optional providers resolved ({len(optional)}/{len(optional)}).",
            file=stdout,
            flush=True,
        )
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wait for Paper Agent provider hostnames to resolve via system DNS."
    )
    parser.add_argument("--attempts", type=int, default=18)
    parser.add_argument("--delay-seconds", type=float, default=10.0)
    parser.add_argument(
        "--required-host",
        action="append",
        dest="required_hosts",
        help="Override defaults with one or more required hosts.",
    )
    parser.add_argument(
        "--optional-host",
        action="append",
        dest="optional_hosts",
        help="Override defaults with one or more optional hosts.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        ready = wait_for_dns(
            args.required_hosts or REQUIRED_HOSTS,
            args.optional_hosts or OPTIONAL_HOSTS,
            attempts=args.attempts,
            delay_seconds=args.delay_seconds,
        )
    except ValueError as exc:
        print(f"[dns readiness] invalid configuration: {exc}", file=sys.stderr)
        return 2
    return 0 if ready else 75


if __name__ == "__main__":
    raise SystemExit(main())
