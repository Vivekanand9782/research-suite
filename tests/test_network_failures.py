import socket

import pytest
import requests
from urllib3.exceptions import ConnectTimeoutError, MaxRetryError, NewConnectionError

from network_failures import is_connection_failure


@pytest.mark.parametrize("error", [
    ConnectTimeoutError("timed out"),
    requests.exceptions.ConnectTimeout(
        MaxRetryError(None, "/test", ConnectTimeoutError("timed out"))
    ),
    requests.exceptions.ReadTimeout("timed out"),
])
def test_timeouts_are_not_connection_failures(error):
    assert not is_connection_failure(error)


@pytest.mark.parametrize("error", [
    socket.gaierror(socket.EAI_AGAIN, "DNS unavailable"),
    requests.exceptions.ConnectionError(
        MaxRetryError(None, "/test", NewConnectionError(None, "no route"))
    ),
])
def test_unreachable_connections_are_classified(error):
    assert is_connection_failure(error)
