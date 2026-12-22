"""1.23.54: an ability failure names the ability and its model, not the
chat model. A 503 from the vision provider (Together) used to reach the owner
as "[anthropic+ollama] RuntimeError: HTTP 503: Service unavailable"."""
import asyncio

import pytest

from syne.abilities.base import AbilityError
from syne.abilities import image_analysis as ia
from syne.communication.errors import GENERIC_ERROR_MESSAGE, classify_error
from syne.conversation import Conversation


def test_ability_error_tag_replaces_chat_model():
    e = AbilityError("image_analysis",
                     'HTTP 503: { "error": {"message": "Service unavailable"} }',
                     source="Vision API Together Qwen (together, Qwen/Qwen3.5-9B)")
    msg = classify_error(e, model="anthropic+ollama", access_level="owner", is_dm=True)
    assert msg == ("⚠️ [image_analysis: Vision API Together Qwen (together, Qwen/Qwen3.5-9B)] "
                   "HTTP 503: Service unavailable")
    assert "anthropic" not in msg


def test_ability_error_without_source():
    msg = classify_error(AbilityError("pdf", "boom"), model="x", access_level="owner", is_dm=True)
    assert msg == "⚠️ [pdf] boom"


def test_ability_error_hidden_for_public():
    e = AbilityError("image_analysis", "HTTP 503", source="s")
    assert classify_error(e, model="x", access_level="public", is_dm=True) == ""


def test_ability_error_is_runtime_error():
    assert issubclass(AbilityError, RuntimeError)


def test_plain_errors_keep_model_tag():
    msg = classify_error(RuntimeError("boom"), model="anthropic+ollama", access_level="owner", is_dm=True)
    assert msg == "⚠️ [anthropic+ollama] RuntimeError: boom"


def test_image_analysis_raises_ability_error_with_label(monkeypatch):
    async def fake_execute(self, params, context):
        return {"success": False, "error": "HTTP 503: Service unavailable"}

    async def fake_entry(self, key):
        return ({"label": "Vision API Together Qwen", "model_id": "Qwen/Qwen3.5-9B",
                 "driver": "openai_compat", "base_url": "https://api.together.xyz/v1"}, "k")

    monkeypatch.setattr(ia.ImageAnalysisAbility, "execute", fake_execute)
    monkeypatch.setattr(ia.ImageAnalysisAbility, "_resolve_model_entry", fake_entry)
    ab = ia.ImageAnalysisAbility()
    with pytest.raises(AbilityError) as ei:
        asyncio.run(ab.pre_process("image", {"base64": "AA"}, "", config={"model_key": "m"}))
    assert ei.value.ability == "image_analysis"
    assert ei.value.source == "Vision API Together Qwen (together, Qwen/Qwen3.5-9B)"
    with pytest.raises(AbilityError) as ei2:
        asyncio.run(ab.pre_process("images", [{"base64": "AA"}], "", config={"model_key": "m"}))
    assert "HTTP 503" in str(ei2.value)
    assert "Qwen/Qwen3.5-9B" in ei2.value.source


class _Inst:
    priority = True

    def __init__(self, exc):
        self._exc = exc

    def handles_input_type(self, t):
        return t == "image"

    async def ensure_dependencies(self):
        return True, ""

    async def pre_process(self, *a, **k):
        raise self._exc


class _Reg:
    def __init__(self, inst):
        self.name = "custom_vision"
        self.instance = inst
        self.config = {}
        self.deps_ensured = True


class _Abil:
    def __init__(self, reg):
        self._reg = reg

    def list_enabled(self, level):
        return [self._reg]


class _Conv:
    def __init__(self, exc):
        self.abilities = _Abil(_Reg(_Inst(exc)))
        self._cached_input_data = {}
        self._message_metadata = None

    def _vision_is_chat_model(self):
        return False


def test_preprocess_wraps_any_ability_exception():
    conv = _Conv(ValueError("bad pixels"))
    with pytest.raises(AbilityError) as ei:
        asyncio.run(Conversation._ability_first_preprocess(
            conv, "x", {"image": {"base64": "AA", "mime_type": "image/jpeg"}}))
    assert ei.value.ability == "custom_vision"
    assert str(ei.value) == "ValueError: bad pixels"
    assert isinstance(ei.value.__cause__, ValueError)
