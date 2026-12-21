"""/models Ollama pull: streamed with progress, stall timeout only (1.24.94)."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from syne import embed_health as eh
from syne.communication.telegram import TelegramChannel


class _TagsClient:
    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, url):
        return SimpleNamespace(status_code=200, json=lambda: {"models": [{"name": "bge-m3:latest"}]})


def _bot():
    msg = SimpleNamespace(edit_text=AsyncMock())
    return SimpleNamespace(send_message=AsyncMock(return_value=msg)), msg


async def test_missing_model_uses_streamed_pull_with_progress(monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", _TagsClient)

    async def fake_pull(base, model, say):
        await say("⬇️ Pulling qwen3:4b: pulling abc 40%")
        await say("⬇️ Pulling qwen3:4b: pulling abc 40%")
        return ""
    monkeypatch.setattr(eh, "_pull", fake_pull)
    bot, msg = _bot()
    ch = TelegramChannel.__new__(TelegramChannel)
    ok, err = await ch._ollama_ensure_model(bot, 1, "http://localhost:11434/", "qwen3:4b")
    assert ok and err == ""
    msg.edit_text.assert_awaited_once_with("⬇️ Pulling qwen3:4b: pulling abc 40%")


async def test_pull_error_is_reported(monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", _TagsClient)
    monkeypatch.setattr(eh, "_pull", AsyncMock(return_value="no download progress from Ollama for 600s"))
    bot, _ = _bot()
    ch = TelegramChannel.__new__(TelegramChannel)
    ok, err = await ch._ollama_ensure_model(bot, 1, "http://localhost:11434", "qwen3:4b")
    assert not ok and "no download progress" in err


async def test_present_model_does_not_pull(monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", _TagsClient)
    pull = AsyncMock(return_value="")
    monkeypatch.setattr(eh, "_pull", pull)
    bot, _ = _bot()
    ch = TelegramChannel.__new__(TelegramChannel)
    ok, _ = await ch._ollama_ensure_model(bot, 1, "http://localhost:11434", "bge-m3")
    assert ok
    pull.assert_not_called()
    bot.send_message.assert_not_called()


class _StallClient:
    def __init__(self, *a, **k):
        self.timeout = k.get("timeout")

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def stream(self, *a, **k):
        raise httpx.ReadTimeout("stalled")


async def test_pull_stall_message_and_no_total_cap(monkeypatch):
    seen = {}

    class C(_StallClient):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["timeout"] = self.timeout
    monkeypatch.setattr(httpx, "AsyncClient", C)
    out = await eh._pull("http://x", "m", AsyncMock())
    assert out == "no download progress from Ollama for 600s"
    assert seen["timeout"].read == eh.PULL_STALL_S
