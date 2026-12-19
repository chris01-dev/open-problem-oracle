import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_AFTER = 120.0


class FetchError(RuntimeError):
    pass


class Fetcher:
    """HTTP client that spaces its requests and backs off on transient failures.

    One instance is meant to be shared by everything that talks to the same site, so the spacing holds
    across callers.
    """

    def __init__(
        self,
        user_agent: str,
        spacing: float = 1.0,
        retries: int = 5,
        timeout: float = 90.0,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client or httpx.Client(timeout=timeout, follow_redirects=True)
        self._client.headers["User-Agent"] = user_agent
        self._spacing = spacing
        self._retries = retries
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "Fetcher":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _wait_turn(self) -> None:
        if self._last is not None:
            remaining = self._spacing - (self._clock() - self._last)
            if remaining > 0:
                self._sleep(remaining)
        self._last = self._clock()

    def get(
        self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None
    ) -> httpx.Response:
        last_error = ""
        for attempt in range(self._retries + 1):
            self._wait_turn()
            try:
                res = self._client.get(url, params=params, headers=headers)
            except httpx.TransportError as e:
                last_error = f"{type(e).__name__}: {e}"
                delay = min(5.0 * (attempt + 1), 60.0)
            else:
                if res.status_code < 400:
                    return res
                if res.status_code not in RETRY_STATUS:
                    raise FetchError(f"GET {res.url} -> {res.status_code}")
                last_error = f"status {res.status_code}"
                delay = _retry_after(res, fallback=min(5.0 * (attempt + 1), 60.0))
            if attempt < self._retries:
                log.warning("GET %s failed (%s), retrying in %.0fs", url, last_error, delay)
                self._sleep(delay)
        raise FetchError(f"GET {url} failed after {self._retries + 1} attempts ({last_error})")

    def get_json(
        self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None
    ) -> Any:
        return self.get(url, params=params, headers=headers).json()


def _retry_after(res: httpx.Response, fallback: float) -> float:
    raw = res.headers.get("Retry-After", "")
    try:
        seconds = float(raw)
    except ValueError:
        return fallback
    if seconds > MAX_RETRY_AFTER:
        raise FetchError(f"GET {res.url} asked to wait {seconds:.0f}s; giving up")
    return max(seconds, 1.0)
