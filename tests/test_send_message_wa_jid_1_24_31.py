"""v1.24.31: a WhatsApp JID is sent via WhatsApp even without platform=."""
from unittest.mock import AsyncMock, MagicMock

import pytest

import syne.tools.send_message as sm


@pytest.fixture
def wa(monkeypatch):
    ch = MagicMock()
    ch.send_to_chat = AsyncMock(return_value=True)
    import syne.communication.registry as reg
    monkeypatch.setattr(reg, "get_channel", lambda p: ch if p == "whatsapp" else None)
    tg = MagicMock()
    tg._send_response_with_media = AsyncMock()
    monkeypatch.setattr(sm, "_telegram_channel", tg)
    return ch, tg


@pytest.mark.parametrize("jid,scheduled", [
    ("628111681524@s.whatsapp.net", False),
    ("120363000000@g.us", True),
    ("176295656874158@lid", False),
])
async def test_jid_goes_to_whatsapp_without_platform(wa, jid, scheduled):
    ch, tg = wa
    out = await sm.send_message_handler(chat_id=jid, message="Halo",
                                        _scheduled=scheduled, _access_level="owner")
    assert out.startswith("Message sent to whatsapp chat")
    ch.send_to_chat.assert_awaited_once_with(jid, "Halo")
    tg._send_response_with_media.assert_not_called()


async def test_group_jid_still_needs_schedule(wa):
    out = await sm.send_message_handler(chat_id="1203@g.us", message="x",
                                        _access_level="owner")
    assert "Cannot send to groups" in out


async def test_plain_id_stays_telegram(wa):
    ch, tg = wa
    tg._send_response_with_media.return_value = MagicMock(message_id=1)
    await sm.send_message_handler(chat_id="3478983", message="x", _access_level="owner")
    ch.send_to_chat.assert_not_called()
