"""v1.23.89: the Ollama embedding entry's keep_alive is sent with every
embed request (default -1, keep the model loaded)."""
import asyncio

import pytest

from syne.llm import ollama as O


@pytest.mark.parametrize("raw,out", [
    (None, -1), ("", -1), (-1, -1), ("-1", -1), (0, 0), ("300", 300),
    ("24h", "24h"), ("30M", "30m"), ("1.5h", "1.5h"), ("forever", -1),
    ("1d", -1), (True, -1), (float("nan"), -1), (600.0, 600),
])
def test_normalize(raw, out):
    assert O.normalize_keep_alive(raw) == out


def test_describe():
    assert O.describe_keep_alive(None) == "forever (-1)"
    assert O.describe_keep_alive("24h") == "24h"


class _Resp:
    status_code = 200
    text = ""

    def json(self):
        return {"embeddings": [[0.1, 0.2]]}

    def raise_for_status(self):
        pass


def test_every_request_sends_keep_alive(monkeypatch):
    bodies = []

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None):
            bodies.append(json)
            return _Resp()
    monkeypatch.setattr(O.httpx, "AsyncClient", Client)
    p = O.OllamaProvider(embedding_model="m", keep_alive="24h")
    asyncio.run(p.embed("a"))
    asyncio.run(p.embed_fast("b"))
    asyncio.run(p.embed_batch(["c", "d"]))
    assert [b["keep_alive"] for b in bodies] == ["24h", "24h", "24h"]
    q = O.OllamaProvider(embedding_model="m")
    asyncio.run(q.embed_fast("x"))
    assert bodies[-1]["keep_alive"] == -1


def test_driver_passes_entry_value(monkeypatch):
    from syne.llm import drivers as D
    import inspect
    src = inspect.getsource(D)
    assert 'keep_alive=embed_entry.get("keep_alive")' in src
