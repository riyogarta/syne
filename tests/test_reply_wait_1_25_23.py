"""5 s reply pause shared by every channel (Riyo, 24 Dec 2026)."""

import asyncio

import pytest

from syne.communication import reply_wait as rw
from syne.communication import wa_proxy as wp


def test_command_skips_the_pause():
    assert rw.is_command("/status")
    assert rw.is_command("  /new")
    assert not rw.is_command("halo /status")


def test_single_message_answered_after_pause():
    async def run():
        w = rw.ReplyWait(pause_s=0.05)
        return await w.collect("c", 1, "halo")
    assert asyncio.run(run()) == [(1, "halo")]


def test_newer_message_takes_over_and_joins():
    async def run():
        w = rw.ReplyWait(pause_s=0.05)
        first = asyncio.create_task(w.collect("c", 1, "satu"))
        await asyncio.sleep(0.02)
        second = asyncio.create_task(w.collect("c", 2, "dua"))
        return await first, await second
    first, second = asyncio.run(run())
    assert first is None
    assert second == [(1, "satu"), (2, "dua")]
    assert rw.join_texts(second) == "satu\n\ndua"


def test_edit_replaces_its_earlier_version():
    async def run():
        w = rw.ReplyWait(pause_s=0.05)
        first = asyncio.create_task(w.collect("c", 1, "lama"))
        await asyncio.sleep(0.02)
        second = asyncio.create_task(w.collect("c", 1, "baru"))
        return await first, await second
    first, second = asyncio.run(run())
    assert first is None
    assert second == [(1, "baru")]


def test_new_message_cancels_the_draft():
    async def run():
        w = rw.ReplyWait(pause_s=0.02)

        async def turn(mid, text):
            held = await w.collect("c", mid, text)
            if held is None:
                return None
            await asyncio.sleep(0.2)  # drafting
            w.answered("c", [m for m, _ in held])
            return held

        t1 = asyncio.create_task(turn(1, "satu"))
        await asyncio.sleep(0.05)  # t1 is drafting now
        t2 = asyncio.create_task(turn(2, "dua"))
        r2 = await t2
        with pytest.raises(asyncio.CancelledError):
            await t1
        return r2, w._held
    r2, held = asyncio.run(run())
    assert r2 == [(1, "satu"), (2, "dua")]
    assert held == {}


def test_answered_keeps_messages_not_yet_answered():
    w = rw.ReplyWait()
    w._held["c"] = [(1, "a"), (2, "b")]
    w.answered("c", [1])
    assert w._held["c"] == [(2, "b")]


def test_chats_do_not_share_a_pause():
    async def run():
        w = rw.ReplyWait(pause_s=0.03)
        a = asyncio.create_task(w.collect("a", 1, "x"))
        b = asyncio.create_task(w.collect("b", 1, "y"))
        return await a, await b
    assert asyncio.run(run()) == ([(1, "x")], [(1, "y")])


def test_wa_proxy_uses_the_shared_pause():
    assert wp.DEBOUNCE_S == rw.PAUSE_S == 5.0
    assert not hasattr(wp, "wait_while_typing")
    assert not hasattr(wp, "note_typing")


def test_wa_proxy_new_bubble_cancels_the_draft():
    async def run():
        async def drafting():
            await asyncio.sleep(1)
        t = asyncio.create_task(drafting())
        await asyncio.sleep(0)
        wp._drafts[41] = t
        assert wp.cancel_draft(41) is True
        with pytest.raises(asyncio.CancelledError):
            await t
        assert 41 not in wp._drafts
    asyncio.run(run())


def test_wa_proxy_answer_going_out_is_not_cancelled():
    async def run():
        async def sending():
            await asyncio.sleep(0.05)
            return "sent"
        t = asyncio.create_task(sending())
        wp._drafts[42] = t
        wp._sending[42] = t
        try:
            assert wp.cancel_draft(42) is False
            assert await t == "sent"
        finally:
            wp._drafts.pop(42, None)
            wp._sending.pop(42, None)
    asyncio.run(run())


def test_wa_proxy_writing_pause_shows_typing(monkeypatch):
    calls = []

    class Ind:
        def __init__(self, ch, jid):
            calls.append(("init", jid))

        async def start(self):
            calls.append("start")

        async def stop(self):
            calls.append("stop")

    import syne.communication.whatsapp as wa
    monkeypatch.setattr(wa, "_ChatPresenceIndicator", Ind)
    monkeypatch.setattr(wp, "reply_delay", lambda text: 0.01)

    class Sender:
        client = object()

    asyncio.run(wp._writing_pause(Sender(), "628x@s.whatsapp.net", "halo"))
    assert calls == [("init", "628x@s.whatsapp.net"), "start", "stop"]
