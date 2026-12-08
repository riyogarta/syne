"""v1.24.01: /imagegen accepts any /models entry; nothing is pre-blocked."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from syne.abilities import image_gen as G


def _sse(*events):
    return "".join("event: x\ndata: " + json.dumps(e) + "\n\n" for e in events)


def test_parse_codex_sse_image():
    raw = _sse({"type": "response.output_text.delta", "delta": "ok"},
               {"type": "response.output_item.done",
                "item": {"type": "image_generation_call", "result": "QUJD"}})
    assert G.parse_codex_image_sse(raw) == ("QUJD", "ok", "")


def test_parse_codex_sse_error():
    raw = _sse({"type": "response.failed",
                "response": {"error": {"message": "tool not allowed"}}})
    assert G.parse_codex_image_sse(raw) == ("", "", "tool not allowed")


@pytest.mark.parametrize("driver,expect", [
    ("codex", "codex"), ("xai", "compat"), ("google_cca", "gemini"),
    ("others", "compat"), ("openai_compat", "compat"),
    ("anthropic", "chat"), ("ollama", "chat"),
])
def test_dispatch(monkeypatch, driver, expect):
    import syne.llm.drivers as drv
    prov = SimpleNamespace(base_url="https://api.x.ai/v1", access_token="t",
                           _refresh_token_sync=lambda: False)

    async def fake_create(e):
        return prov
    monkeypatch.setattr(drv, "create_provider", fake_create)

    def mk(name):
        async def f(self, *a, **kw):
            return {"via": name, "args": a}
        return f
    monkeypatch.setattr(G.ImageGenAbility, "_gen_codex", mk("codex"))
    monkeypatch.setattr(G.ImageGenAbility, "_gen_openai_compat", mk("compat"))
    monkeypatch.setattr(G.ImageGenAbility, "_gen_vertex_gemini", mk("gemini"))
    monkeypatch.setattr(G.ImageGenAbility, "_gen_chat", mk("chat"))

    entry = {"key": "k", "driver": driver, "model_id": "m",
             "base_url": "https://api.groq.com/openai/v1"}
    out = asyncio.run(G.ImageGenAbility()._gen_via_driver("cat", entry, "KEY"))
    assert out["via"] == expect
    if driver == "xai":
        assert out["args"][1] == "https://api.x.ai/v1" and out["args"][2] == "t"


def test_execute_no_preblock(monkeypatch):
    async def resolve(self, key):
        return {"key": "k", "label": "Claude", "driver": "anthropic", "model_id": "c"}, ""
    async def via(self, prompt, entry, api_key):
        return {"success": False, "error": "Claude returned no image: I cannot draw"}
    monkeypatch.setattr(G.ImageGenAbility, "_resolve_model_entry", resolve)
    monkeypatch.setattr(G.ImageGenAbility, "_gen_via_driver", via)
    out = asyncio.run(G.ImageGenAbility().execute({"prompt": "cat"}, {"config": {"model_key": "k"}}))
    assert out == {"success": False, "error": "Claude returned no image: I cannot draw"}
