import httpx
import pytest

from opo.ingest.http import Fetcher, FetchError


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make(handler, clock: FakeClock, **kw) -> Fetcher:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return Fetcher("test/0", client=client, sleep=clock.sleep, clock=clock.clock, **kw)


def test_requests_are_spaced():
    clock = FakeClock()
    f = make(lambda r: httpx.Response(200, json={"ok": True}), clock, spacing=2.0)
    f.get("https://x.test/a")
    clock.now += 0.5
    f.get("https://x.test/b")
    assert clock.sleeps == [1.5]


def test_no_wait_when_enough_time_passed():
    clock = FakeClock()
    f = make(lambda r: httpx.Response(200, json={}), clock, spacing=1.0)
    f.get("https://x.test/a")
    clock.now += 5
    f.get("https://x.test/b")
    assert clock.sleeps == []


def test_retries_then_succeeds():
    clock = FakeClock()
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503) if len(calls) < 3 else httpx.Response(200, json={"n": len(calls)})

    f = make(handler, clock, spacing=0.0)
    assert f.get_json("https://x.test/a") == {"n": 3}
    assert len(calls) == 3


def test_retry_after_is_honoured():
    clock = FakeClock()
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return (
            httpx.Response(429, headers={"Retry-After": "7"})
            if len(calls) == 1
            else httpx.Response(200, json={})
        )

    f = make(handler, clock, spacing=0.0)
    f.get("https://x.test/a")
    assert 7.0 in clock.sleeps


def test_long_retry_after_gives_up():
    clock = FakeClock()
    f = make(lambda r: httpx.Response(429, headers={"Retry-After": "3600"}), clock, spacing=0.0)
    with pytest.raises(FetchError):
        f.get("https://x.test/a")


def test_client_errors_are_not_retried():
    clock = FakeClock()
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(404)

    f = make(handler, clock, spacing=0.0)
    with pytest.raises(FetchError):
        f.get("https://x.test/missing")
    assert len(calls) == 1


def test_gives_up_after_retries():
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    f = make(handler, clock, spacing=0.0, retries=2)
    with pytest.raises(FetchError, match="3 attempts"):
        f.get("https://x.test/a")
