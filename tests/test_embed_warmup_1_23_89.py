"""v1.23.89: the Ollama embedding model is loaded at start (warm_up)."""
import asyncio
from types import SimpleNamespace

from syne import embed_health as H


def _entry(monkeypatch, driver):
    async def e():
        return {"driver": driver, "model_id": "m"} if driver else {}
    monkeypatch.setattr(H, "active_embedding_entry", e)


class Prov:
    def __init__(self, fails=0):
        self.fails, self.calls, self.busy = fails, [], []

    async def embed_fast(self, text, timeout=10.0):
        self.calls.append(timeout)
        self.busy.append(H._bg_inflight)
        if self.fails:
            self.fails -= 1
            raise asyncio.TimeoutError()
        return SimpleNamespace(vector=[0.1])


async def _nosleep(_s):
    pass


def test_skips_when_not_ollama(monkeypatch):
    _entry(monkeypatch, "openai")
    p = Prov()
    assert asyncio.run(H.warm_up(lambda: p, sleep=_nosleep)) is False
    assert p.calls == []


def test_warms_with_long_timeout_as_background_embed(monkeypatch):
    _entry(monkeypatch, "ollama")
    p = Prov()
    assert asyncio.run(H.warm_up(lambda: p, sleep=_nosleep)) is True
    assert p.calls == [H.WARMUP_TIMEOUT] and p.busy == [1]
    assert H._bg_inflight == 0


def test_retries_and_never_marks_down(monkeypatch):
    _entry(monkeypatch, "ollama")
    called = []

    async def md(*a, **k):
        called.append(a)
    monkeypatch.setattr(H, "mark_down", md)
    p = Prov(fails=2)
    assert asyncio.run(H.warm_up(lambda: p, sleep=_nosleep)) is True
    assert len(p.calls) == 3 and not called
    p2 = Prov(fails=99)
    assert asyncio.run(H.warm_up(lambda: p2, sleep=_nosleep)) is False
    assert len(p2.calls) == H.WARMUP_TRIES and not called
