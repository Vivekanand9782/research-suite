"""Identify failures that occur before a connection is established."""

import errno
import socket
from urllib3.exceptions import NewConnectionError


class NetworkUnavailable(RuntimeError):
    """A service could not be reached, as opposed to returning no results."""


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
