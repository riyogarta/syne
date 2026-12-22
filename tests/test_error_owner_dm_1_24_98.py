"""1.24.98: error text and reply warnings only in the owner's DM."""
import asyncio
from types import SimpleNamespace

import syne.communication.telegram as TG
from syne.communication.errors import classify_error, shows_errors


def test_shows_errors():
    assert shows_errors("owner", True)
    assert not shows_errors("owner", False)
    assert not shows_errors("family", True)
    assert not shows_errors("public", True)
    assert not shows_errors(None, True)


def test_classify_error_owner_dm_only():
    e = RuntimeError("boom")
    assert "boom" in classify_error(e, model="m", access_level="owner", is_dm=True)
    assert classify_error(e, model="m", access_level="owner", is_dm=False) == ""
    assert classify_error(e, model="m", access_level="family", is_dm=True) == ""
    assert classify_error(e, model="m", access_level="public", is_dm=True) == ""
    assert classify_error(e, model="m", access_level="owner") == ""


def test_embedding_error_hidden_outside_owner_dm():
    from syne.llm.provider import EmbeddingUnavailableError
    e = EmbeddingUnavailableError("down")
    assert classify_error(e, access_level="public", is_dm=True) == ""
    assert classify_error(e, access_level="owner", is_dm=True)


def _msg(chat_type):
    sent = []

    async def reply_text(t):
        sent.append(t)
    return SimpleNamespace(chat=SimpleNamespace(type=chat_type), reply_text=reply_text), sent


def test_telegram_send_error(monkeypatch):
    async def owner(_u):
        return "owner"
    monkeypatch.setattr(TG, "_sender_access_level", owner)
    m, sent = _msg("private")
    asyncio.run(TG._send_error(m, RuntimeError("boom"), model="x"))
    assert sent and "boom" in sent[0]
    m, sent = _msg("group")
    asyncio.run(TG._send_error(m, RuntimeError("boom"), model="x"))
    assert sent == []

    async def family(_u):
        return "family"
    monkeypatch.setattr(TG, "_sender_access_level", family)
    m, sent = _msg("private")
    asyncio.run(TG._send_error(m, RuntimeError("boom")))
    assert sent == []
