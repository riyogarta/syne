"""WA proxy: answers to the other side wait like a person (Riyo, 20 Dec 2026)."""

import asyncio

from syne.communication import wa_proxy as wp


class _Chan:
    def __init__(self):
        self.sent = []
        self.notes = []

    async def send_plain(self, jid, text):
        self.sent.append((jid, text))
        return True


def _setup(monkeypatch, answer, hist_after=None, status_after="active"):
    state = {"status": "active", "msgs": [], "sleeps": [], "calls": 0}
    ch = _Chan()

    async def get_task(tid):
        status = state["status"] if not state["sleeps"] else status_after
        return {"id": tid, "phone": "628111", "chat_jid": "628111@s.whatsapp.net",
                "goal": "g", "prior_chat": "", "status": status}

    async def history(tid):
        if state["sleeps"] and hist_after is not None:
            return hist_after
        return [{"role": "them", "content": "halo"}]

    async def add_message(tid, role, content):
        state["msgs"].append((role, content))

    async def set_status(tid, status, summary=None):
        state["status"] = status

    async def ask(channel, system, user):
        return answer

    async def sleep(s):
        state["sleeps"].append(s)

    monkeypatch.setattr(wp, "get_task", get_task)
    monkeypatch.setattr(wp, "history", history)
    monkeypatch.setattr(wp, "add_message", add_message)
    monkeypatch.setattr(wp, "set_status", set_status)
    monkeypatch.setattr(wp, "_ask", ask)
    monkeypatch.setattr(wp, "_sender", lambda channel, task: ch)
    monkeypatch.setattr(wp.asyncio, "sleep", sleep)
    return state, ch


def test_reply_delay_bounds():
    for _ in range(200):
        d = wp.reply_delay("x" * 80)
        assert wp.REPLY_DELAY_MIN_S + 12 <= d <= wp.REPLY_DELAY_MAX_S + 12
    assert wp.reply_delay("x" * 5000) == wp.REPLY_DELAY_CAP_S


def test_humanized_turn_waits_then_sends(monkeypatch):
    st, ch = _setup(monkeypatch, "REPLY: masih ada pak?")
    res = asyncio.run(wp.run_turn(None, 1, humanize=True))
    assert res["outcome"] == "sent"
    assert len(st["sleeps"]) == 1 and st["sleeps"][0] >= wp.REPLY_DELAY_MIN_S
    assert ch.sent == [("628111@s.whatsapp.net", "masih ada pak?")]


def test_owner_turn_sends_at_once(monkeypatch):
    st, ch = _setup(monkeypatch, "REPLY: halo pak")
    res = asyncio.run(wp.run_turn(None, 1))
    assert res["outcome"] == "sent" and st["sleeps"] == []


def test_new_message_during_wait_drops_stale_reply(monkeypatch):
    newer = [{"role": "them", "content": "halo"}, {"role": "them", "content": "pak?"}]
    st, ch = _setup(monkeypatch, "REPLY: masih ada pak?", hist_after=newer)
    res = asyncio.run(wp.run_turn(None, 1, humanize=True))
    assert res["outcome"] == "superseded"
    assert ch.sent == [] and st["msgs"] == []


def test_paused_during_wait_sends_nothing(monkeypatch):
    st, ch = _setup(monkeypatch, "REPLY: masih ada pak?", status_after="paused")
    res = asyncio.run(wp.run_turn(None, 1, humanize=True))
    assert res["outcome"] == "inactive" and ch.sent == []


def test_prompt_style_rules():
    p = wp.SYSTEM_PROMPT
    assert "satu pertanyaan per pesan" in p
    assert "terima kasih cukup sekali" in p
    assert "jangan di setiap pesan" in p
