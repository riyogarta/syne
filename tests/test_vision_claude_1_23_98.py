"""v1.23.98: /vision accepts a Claude (driver anthropic) entry, and a /vision
model equal to the chat model lets the chat model read images natively."""
import asyncio
from types import SimpleNamespace

from syne.abilities import image_analysis as ia
from syne.conversation import Conversation


def test_anthropic_entry_goes_through_chat_driver(monkeypatch):
    seen = {}

    class _P:
        async def chat(self, messages, model=None, **kw):
            seen["meta"] = messages[0].metadata
            seen["model"] = model
            seen["kw"] = kw
            return SimpleNamespace(content="a cat", stop_reason="end_turn")

    async def fake_create(entry):
        seen["entry"] = entry
        return _P()

    import syne.llm.drivers as drv
    monkeypatch.setattr(drv, "create_provider", fake_create)
    entry = {"key": "claude", "driver": "anthropic", "model_id": "claude-x"}

    async def resolve(self, key):
        return entry, ""
    monkeypatch.setattr(ia.ImageAnalysisAbility, "_resolve_model_entry", resolve)
    out = asyncio.run(ia.ImageAnalysisAbility().execute(
        {"image_base64": "QUJD", "mime_type": "image/png", "prompt": "what"},
        {"config": {"model_key": "claude"}}))
    assert out == {"success": True, "result": "a cat"}
    assert seen["meta"] == {"image": {"base64": "QUJD", "mime_type": "image/png"}}
    assert seen["model"] == "claude-x" and seen["kw"]["thinking_budget"] == 0


def test_anthropic_empty_answer_is_an_error(monkeypatch):
    class _P:
        async def chat(self, *a, **kw):
            return SimpleNamespace(content="", stop_reason="refusal")

    async def fake_create(entry):
        return _P()

    import syne.llm.drivers as drv
    monkeypatch.setattr(drv, "create_provider", fake_create)
    out = asyncio.run(ia.ImageAnalysisAbility()._call_anthropic(
        "QUJD", "image/png", "p", {"driver": "anthropic"}))
    assert out["success"] is False and "refusal" in out["error"]


def _conv(vision_key, chat_key, vision=True, enabled=True):
    c = Conversation.__new__(Conversation)
    reg = SimpleNamespace(enabled=enabled, config={"model_key": vision_key})
    c.abilities = SimpleNamespace(get=lambda n: reg if n == "image_analysis" else None)
    chat = SimpleNamespace(entry_key=chat_key, supports_vision=vision)
    c.provider = SimpleNamespace(_chat=chat, supports_vision=vision)
    return c


def test_vision_is_chat_model():
    assert _conv("claude", "claude")._vision_is_chat_model() is True
    assert _conv("claude", "gpt")._vision_is_chat_model() is False
    assert _conv("claude", "claude", vision=False)._vision_is_chat_model() is False
    assert _conv("claude", "claude", enabled=False)._vision_is_chat_model() is False
    assert _conv("", "")._vision_is_chat_model() is False
