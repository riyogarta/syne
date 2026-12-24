"""WA proxy waits while the other side is typing (Riyo, 24 Dec 2026)."""

import asyncio

from syne.communication import wa_proxy as wp


def _clock(monkeypatch, start=100.0):
    now = [start]
    monkeypatch.setattr(wp, "_now", lambda: now[0])
    return now


def test_note_typing_paused_and_stale(monkeypatch):
    now = _clock(monkeypatch)
    wp.note_typing(7, True)
    assert wp.is_typing(7)
    wp.note_typing(7, False)
    assert not wp.is_typing(7)
    wp.note_typing(7, True)
    now[0] += wp.TYPING_STALE_S + 1
    assert not wp.is_typing(7)


def test_wait_ends_when_typing_stops(monkeypatch):
    _clock(monkeypatch)
    sleeps = []

    async def sleep(s):
        sleeps.append(s)
        if len(sleeps) == 3:
            wp.note_typing(8, False)

    monkeypatch.setattr(wp.asyncio, "sleep", sleep)
    wp.note_typing(8, True)
    assert asyncio.run(wp.wait_while_typing(8)) is True
    assert len(sleeps) == 3


def test_wait_is_capped(monkeypatch):
    _clock(monkeypatch)
    sleeps = []

    async def sleep(s):
        sleeps.append(s)
        wp.note_typing(9, True)  # keeps typing forever

    monkeypatch.setattr(wp.asyncio, "sleep", sleep)
    wp.note_typing(9, True)
    assert asyncio.run(wp.wait_while_typing(9)) is True
    assert sum(sleeps) == wp.TYPING_WAIT_MAX_S
    wp.note_typing(9, False)


def test_newer_bubble_stops_the_wait(monkeypatch):
    _clock(monkeypatch)
    wp._ticks[10] = 1

    async def sleep(s):
        wp._ticks[10] = 2

    monkeypatch.setattr(wp.asyncio, "sleep", sleep)
    wp.note_typing(10, True)
    assert asyncio.run(wp.wait_while_typing(10, tick=1)) is False
    wp.note_typing(10, False)


def test_not_typing_no_wait(monkeypatch):
    sleeps = []

    async def sleep(s):
        sleeps.append(s)

    monkeypatch.setattr(wp.asyncio, "sleep", sleep)
    assert asyncio.run(wp.wait_while_typing(11)) is True
    assert sleeps == []


def test_whatsapp_presence_marks_task(monkeypatch):
    from neonize.events import ChatPresenceEv
    from syne.communication.whatsapp import WhatsAppChannel

    ch = WhatsAppChannel.__new__(WhatsAppChannel)
    ch.number = {"id": 1}

    async def no_lid(_):
        return ""

    ch._resolve_lid_pn = no_lid

    async def find_task(chat_jid, alt_pn="", number_id=None):
        return {"id": 12} if chat_jid == "628111@s.whatsapp.net" else None

    monkeypatch.setattr(wp, "find_task", find_task)
    _clock(monkeypatch)

    ev = ChatPresenceEv()
    ev.MessageSource.Chat.User = "628111"
    ev.MessageSource.Chat.Server = "s.whatsapp.net"
    ev.State = ChatPresenceEv.COMPOSING
    asyncio.run(ch._handle_chat_presence(ev))
    assert wp.is_typing(12)

    ev.State = ChatPresenceEv.PAUSED
    asyncio.run(ch._handle_chat_presence(ev))
    assert not wp.is_typing(12)

    grp = ChatPresenceEv()
    grp.MessageSource.Chat.User = "628111"
    grp.MessageSource.Chat.Server = "s.whatsapp.net"
    grp.MessageSource.IsGroup = True
    grp.State = ChatPresenceEv.COMPOSING
    asyncio.run(ch._handle_chat_presence(grp))
    assert not wp.is_typing(12)
