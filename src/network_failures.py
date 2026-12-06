"""Identify failures that occur before a connection is established."""

import errno
import socket
from dataclasses import dataclass

from urllib3.exceptions import NewConnectionError


class DiscoveryError(RuntimeError):
    """No discovery provider could complete the search."""


class NetworkUnavailable(DiscoveryError):
    """A service could not be reached, as opposed to returning no results."""


@dataclass
class SearchReachability:
    responded: bool = False
    search_succeeded: bool = False
    unreachable_provider: str | None = None

    def require_success(self) -> None:
        if self.search_succeeded:
            return
        if not self.responded and self.unreachable_provider:
            raise NetworkUnavailable(
                f"Could not connect to {self.unreachable_provider}; "
                "check your network, DNS, or proxy settings."
            )
        raise DiscoveryError(
            "No discovery provider completed a successful search; "
            "check provider configuration or retry."
        )


def is_connection_failure(error: BaseException) -> bool:
    pending = [error]
    seen = set()
    while pending:
        exc = pending.pop()
        if id(exc) in seen:
            continue
        seen.add(id(exc))
        if isinstance(exc, (socket.gaierror, NewConnectionError)):
            return True
        if isinstance(exc, OSError) and exc.errno in {
            errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ECONNREFUSED,
        }:
            return True
        # requests/urllib3 and urllib.request wrap socket failures differently.
        pending.extend(
            part for part in (
                exc.__cause__, *exc.args, getattr(exc, "reason", None),
                getattr(exc, "original_error", None),
            )
            if isinstance(part, BaseException)
        )
    return False
