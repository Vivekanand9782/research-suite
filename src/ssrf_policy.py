"""SSRF prevention and network safety policy for paper agent."""

from __future__ import annotations

import ipaddress
import socket
import urllib.parse
from typing import Any

from async_utils import (
    _OPERATION_TIMEOUT_SECONDS,
    _bounded_timeout,
    _download_state,
    _raise_if_cancelled,
    _session_local,
)
from network_failures import is_connection_failure

try:
    import requests as req_lib
except ImportError:
    req_lib = None

if req_lib is not None:
    class _DownloadSession(req_lib.Session):
        def send(self, request, **kwargs):
            failures = getattr(_download_state, "connection_failures", None)
            try:
                response = super().send(request, **kwargs)
            except req_lib.RequestException as exc:
                if failures is not None and is_connection_failure(exc):
                    failures.add(urllib.parse.urlsplit(request.url).hostname)
                raise
            if failures is not None:
                _download_state.resolver_responded = True
            return response

_MAX_REDIRECTS = 5


class UnsafeURLError(ValueError):
    """Raised when a downloader URL targets a non-public network address."""


def _validate_public_url(url: str) -> str:
    """Validate scheme, credentials, hostname, and every resolved IP."""
    if not isinstance(url, str) or not url.strip():
        raise UnsafeURLError("URL is empty")
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        raise UnsafeURLError("URL scheme must be http or https")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeURLError("URL credentials are not allowed")
    hostname = parsed.hostname
    if not hostname or hostname.lower() == "localhost" or hostname.lower().endswith(".localhost"):
        raise UnsafeURLError("URL hostname is not public")

    try:
        addresses = socket.getaddrinfo(
            hostname,
            parsed.port or (443 if parsed.scheme.lower() == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except OSError as exc:
        failures = getattr(_download_state, "connection_failures", None)
        if failures is not None and is_connection_failure(exc):
            failures.add(hostname)
        raise UnsafeURLError("URL hostname could not be resolved") from exc
    if not addresses:
        raise UnsafeURLError("URL hostname resolved to no addresses")
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address[4][0].split("%", 1)[0])
        except (ValueError, IndexError) as exc:
            raise UnsafeURLError("URL resolved to an invalid IP address") from exc
        if not ip.is_global:
            raise UnsafeURLError("URL resolves to a non-public IP address")
    return urllib.parse.urlunsplit(parsed)


def _response_peer_ip(response: Any) -> str | None:
    """Best-effort extraction of urllib3's connected socket peer."""
    raw = getattr(response, "raw", None)
    candidates = [
        getattr(getattr(raw, "_connection", None), "sock", None),
        getattr(getattr(raw, "connection", None), "sock", None),
    ]
    try:
        candidates.append(raw._fp.fp.raw._sock)
    except (AttributeError, TypeError):
        pass
    for sock in candidates:
        if sock is None:
            continue
        try:
            peer = sock.getpeername()
            return str(peer[0]).split("%", 1)[0]
        except (AttributeError, OSError, TypeError, IndexError):
            continue
    return None


def _validate_response_peer(response: Any) -> None:
    peer_text = _response_peer_ip(response)
    if not peer_text:
        raise UnsafeURLError("Could not verify the connected peer address")
    try:
        peer = ipaddress.ip_address(peer_text)
    except ValueError as exc:
        raise UnsafeURLError("Connected peer address is invalid") from exc
    if not peer.is_global:
        raise UnsafeURLError("Connected peer is not a public IP address")


def _browser_security_args(urls: list[str]) -> list[str]:
    """Pin allowed browser hosts to vetted IPv4 addresses and block all others."""
    mappings = []
    for raw_url in urls:
        safe_url = _validate_public_url(raw_url)
        parsed = urllib.parse.urlsplit(safe_url)
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        addresses = socket.getaddrinfo(
            parsed.hostname, port, type=socket.SOCK_STREAM
        )
        public_ipv4 = []
        for address in addresses:
            try:
                ip = ipaddress.ip_address(address[4][0].split("%", 1)[0])
            except (ValueError, IndexError):
                continue
            if ip.is_global and ip.version == 4:
                public_ipv4.append(str(ip))
        if not public_ipv4:
            raise UnsafeURLError(
                "Browser fallback requires a vetted public IPv4 address"
            )
        mapping = f"MAP {parsed.hostname} {public_ipv4[0]}"
        if mapping not in mappings:
            mappings.append(mapping)
    mappings.append("MAP * ~NOTFOUND")
    return ["--host-resolver-rules=" + ", ".join(mappings)]


def _install_safe_playwright_route(context: Any, urls: list[str]) -> None:
    allowed_hosts = {
        urllib.parse.urlsplit(_validate_public_url(url)).hostname.lower()
        for url in urls
    }

    def _route(route: Any) -> None:
        try:
            request_url = route.request.url
            parsed = urllib.parse.urlsplit(request_url)
            if parsed.scheme.lower() not in {"http", "https"}:
                route.abort()
                return
            if not parsed.hostname or parsed.hostname.lower() not in allowed_hosts:
                route.abort()
                return
            _validate_public_url(request_url)
            route.continue_()
        except Exception:
            route.abort()

    context.route("**/*", _route)


def is_safe_public_url(url: str) -> bool:
    """Return whether a URL is an HTTP(S) target resolving only to public IPs."""
    try:
        _validate_public_url(url)
        return True
    except UnsafeURLError:
        return False


def _get_session() -> Any:
    """Return a verified, connection-pooled requests session per thread."""
    if not req_lib:
        return None
    session = getattr(_session_local, "session", None)
    if session is None:
        from requests.adapters import HTTPAdapter

        session = _DownloadSession()
        session.trust_env = False
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=0)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        })
        _session_local.session = session
    return session


def _close_thread_session() -> None:
    session = getattr(_session_local, "session", None)
    if session is not None:
        try:
            session.close()
        except Exception:
            pass
        try:
            del _session_local.session
        except AttributeError:
            pass


def _safe_get(session: Any, url: str, *, max_redirects: int = _MAX_REDIRECTS, **kwargs: Any) -> Any:
    """GET a public URL, validating every redirect and connected peer."""
    current_url = _validate_public_url(url)
    request_kwargs = dict(kwargs)
    request_kwargs.pop("allow_redirects", None)
    request_kwargs.pop("verify", None)
    request_kwargs["timeout"] = _bounded_timeout(
        request_kwargs.get("timeout", _OPERATION_TIMEOUT_SECONDS)
    )
    # Force headers-only return so the peer is checked before any response body
    # is consumed. Callers may then use .text/.content/iter_content normally.
    request_kwargs.pop("stream", None)
    for redirect_count in range(max_redirects + 1):
        _raise_if_cancelled()
        response = session.get(
            current_url,
            allow_redirects=False,
            stream=True,
            **request_kwargs,
        )
        try:
            _validate_response_peer(response)
        except Exception:
            response.close()
            raise
        if response.status_code not in {301, 302, 303, 307, 308}:
            _validate_public_url(getattr(response, "url", None) or current_url)
            return response
        location = response.headers.get("Location")
        if not location:
            return response
        if redirect_count >= max_redirects:
            response.close()
            raise UnsafeURLError("Too many redirects")
        next_url = urllib.parse.urljoin(current_url, location)
        _validate_public_url(next_url)
        response.close()
        current_url = next_url
        request_kwargs.pop("params", None)
    raise UnsafeURLError("Too many redirects")
