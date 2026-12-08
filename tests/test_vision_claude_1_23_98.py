"""v1.23.98/99: /vision accepts any /models entry that reads images (Claude,
ChatGPT/Codex, Grok, Gemini, ...) through its own chat driver, and a /vision
model equal to the chat model lets the chat model read images natively."""
import asyncio
from types import SimpleNamespace

import pytest

from syne.abilities import image_analysis as ia
from syne.conversation import Conversation


def _patch(monkeypatch, provider, entry):
    import syne.llm.drivers as drv

    async def fake_create(e):
        return provider
    monkeypatch.setattr(drv, "create_provider", fake_create)

    async def resolve(self, key):
        return entry, ""
    monkeypatch.setattr(ia.ImageAnalysisAbility, "_resolve_model_entry", resolve)


@pytest.mark.parametrize("driver", ["anthropic", "codex", "xai", "google_cca"])
def test_any_driver_goes_through_chat_driver(monkeypatch, driver):
    seen = {}

    class _P:
        supports_vision = True

        async def chat(self, messages, model=None, **kw):
            seen["meta"] = messages[0].metadata
            seen["model"] = model
            seen["kw"] = kw
            return SimpleNamespace(content="a cat", stop_reason="end_turn")

    _patch(monkeypatch, _P(), {"key": "k", "driver": driver, "model_id": "m-x"})
    out = asyncio.run(ia.ImageAnalysisAbility().execute(
        {"image_base64": "QUJD", "mime_type": "image/png", "prompt": "what"},
        {"config": {"model_key": "k"}}))
    assert out == {"success": True, "result": "a cat"}
    assert seen["meta"] == {"image": {"base64": "QUJD", "mime_type": "image/png"}}
    assert seen["model"] == "m-x" and seen["kw"]["thinking_budget"] == 0


def test_model_flagged_without_vision_is_still_sent(monkeypatch):
    """v1.23.100: no pre-check; the model's own error is shown."""
    class _P:
        supports_vision = False

        async def chat(self, *a, **kw):
            raise RuntimeError("400 image input not supported")

    _patch(monkeypatch, _P(), {"key": "k", "label": "Txt", "driver": "together"})
    out = asyncio.run(ia.ImageAnalysisAbility().execute(
        {"image_base64": "QUJD", "prompt": "p"}, {"config": {"model_key": "k"}}))
    assert out["success"] is False
    assert "image input not supported" in out["error"]


def test_empty_answer_is_an_error(monkeypatch):
    class _P:
        supports_vision = True

        async def chat(self, *a, **kw):
            return SimpleNamespace(content="", stop_reason="refusal")

    _patch(monkeypatch, _P(), {"key": "k", "driver": "codex"})
    out = asyncio.run(ia.ImageAnalysisAbility()._call_via_driver(
        "QUJD", "image/png", "p", {"driver": "codex", "label": "GPT"}))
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
