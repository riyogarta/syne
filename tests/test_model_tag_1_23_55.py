"""1.23.55: every user-facing error names the model that actually failed:
registry label + provider + model id, e.g.
"[API Claude 5.5 (anthropic, claude-opus-5-5)]" for the chat model and
"[image_analysis: Vision API Together Qwen (together, Qwen/Qwen3.5-9B)]" for
an ability. The old tag was the hybrid provider name "anthropic+ollama",
which named the embedding provider too and never the model."""
import asyncio
import pathlib
from types import SimpleNamespace as NS

from syne.communication.errors import classify_error, format_model_tag, model_tag
from syne.llm import drivers
from syne.llm.drivers import provider_for_entry, provider_from_base_url
from syne.llm.hybrid import HybridProvider
from syne.llm.unavailable import UnavailableProvider

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _chat():
    return NS(name="anthropic", chat_model="claude-opus-5-5", entry_label="API Claude 5.5")


def test_model_tag_unwraps_hybrid():
    hp = HybridProvider(chat_provider=_chat(), embed_provider=NS(name="ollama"))
    assert hp.name == "anthropic+ollama"
    assert model_tag(hp) == "API Claude 5.5 (anthropic, claude-opus-5-5)"


def test_model_tag_plain_provider_without_label():
    assert model_tag(NS(name="together", chat_model="moonshotai/Kimi-K3")) == "together, moonshotai/Kimi-K3"


def test_model_tag_unavailable_provider():
    p = UnavailableProvider(RuntimeError("x"), label="m-abc")
    assert model_tag(p) == "m-abc (failed to load)"


def test_model_tag_never_raises():
    class Bad:
        @property
        def name(self):
            raise RuntimeError("boom")
    assert model_tag(Bad()) == ""
    assert model_tag(None) == ""


def test_format_model_tag():
    assert format_model_tag("L", "p", "m") == "L (p, m)"
    assert format_model_tag("", "p", "m") == "p, m"
    assert format_model_tag("L", "", "") == "L"


def test_classify_error_with_model_tag():
    hp = HybridProvider(chat_provider=_chat(), embed_provider=NS(name="ollama"))
    msg = classify_error(RuntimeError("boom"), model=model_tag(hp), access_level="owner", is_dm=True)
    assert msg == "⚠️ [API Claude 5.5 (anthropic, claude-opus-5-5)] RuntimeError: boom"


def test_provider_for_entry():
    assert provider_for_entry({"driver": "anthropic"}) == "anthropic"
    assert provider_for_entry({"driver": "codex"}) == "codex"
    assert provider_for_entry({"driver": "vertex"}) == "vertex"
    assert provider_for_entry({"driver": "google_cca"}) == "google"
    assert provider_for_entry({"driver": "ollama"}) == "ollama"
    assert provider_for_entry({"driver": "openai_compat",
                               "base_url": "https://api.together.xyz/v1"}) == "together"
    assert provider_for_entry({"driver": "openai_compat"}) == "openai"
    assert provider_for_entry({"driver": "others", "provider_name": "deepseek"}) == "deepseek"
    assert provider_from_base_url("https://api.groq.com/openai/v1") == "groq"
    assert provider_from_base_url("https://openrouter.ai/api/v1") == "openrouter"


def test_create_provider_records_entry_label(monkeypatch):
    async def raw(entry):
        return NS(name="anthropic", chat_model=entry["model_id"])
    monkeypatch.setattr(drivers, "_create_provider_raw", raw)
    p = asyncio.run(drivers.create_provider(
        {"key": "m-1", "label": "API Claude 5.5", "driver": "anthropic", "model_id": "claude-opus-5-5"}))
    assert p.entry_label == "API Claude 5.5"
    assert p.entry_key == "m-1"
    assert model_tag(p) == "API Claude 5.5 (anthropic, claude-opus-5-5)"


def test_channels_no_longer_tag_with_hybrid_name():
    for f in ("telegram.py", "whatsapp.py", "discord.py"):
        src = (ROOT / "syne" / "communication" / f).read_text()
        assert "or _conv.provider.name" not in src, f
        assert "model_tag(_conv.provider)" in src, f
