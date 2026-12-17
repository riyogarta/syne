"""WA proxy (investigation) - Riyo, 17 Dec 2026."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from syne.communication import wa_proxy as wp
from syne.security import TOOL_PERMISSIONS, get_permission_digit, required_flag


def test_normalize_phone():
    assert wp.normalize_phone("0898-0500-114") == "628980500114"
    assert wp.normalize_phone("+62 812 3456 789") == "628123456789"
    assert wp.normalize_phone("8123456789") == "628123456789"


def test_parse_reply_and_done():
    d = wp.parse_decision("REPLY: Siap kak, makasih ya\nDONE: - harga 2 juta\n- bisa COD")
    assert d["reply"] == "Siap kak, makasih ya"
    assert d["done"] == "- harga 2 juta\n- bisa COD"


def test_parse_multiline_reply():
    assert wp.parse_decision("REPLY: pagi kak\nmasih ada?")["reply"] == "pagi kak\nmasih ada?"


def test_escalate_drops_reply():
    d = wp.parse_decision("REPLY: hai\nESCALATE: minta alamat lengkap")
    assert "reply" not in d
    assert d["escalate"] == "minta alamat lengkap"


def test_untagged_output_is_empty():
    assert wp.parse_decision("halo kak, harganya berapa?") == {}


def test_prompt_carries_goal_prior_and_rules():
    task = {"goal": "cari harga kursi kantor", "prior_chat": "Lawan bicara: pagi pak",
            "investigator_name": "Agha"}
    hist = [{"role": "them", "content": "ada yang bisa dibantu?"},
            {"role": "owner", "content": "tanya garansi"}]
    system, user = wp.build_prompt(task, hist)
    assert "cari harga kursi kantor" in system
    assert "sebagai Agha" in system
    assert "Park Serpong" not in system and "Riyo" not in system
    assert "usulan jawaban" in system
    assert "Lawan bicara: pagi pak" in user
    assert "Lawan bicara: ada yang bisa dibantu?" in user
    assert "Arahan Agha" in user


def test_permission_owner_and_family():
    perm = TOOL_PERMISSIONS["wa_proxy"]
    assert perm == 0o660
    assert get_permission_digit(perm, "family") == 6
    assert get_permission_digit(perm, "public") == 0
    assert required_flag("wa_proxy", {"action": "start"}) == "w"
    assert required_flag("wa_proxy", {"action": "status"}) == "r"


def test_migration_and_schema():
    from syne.db.migrations import CURRENT_SCHEMA_VERSION
    assert CURRENT_SCHEMA_VERSION >= 78
    sql = Path(__file__).resolve().parents[1].joinpath("syne/db/schema.sql").read_text()
    assert "CREATE TABLE IF NOT EXISTS wa_proxy_tasks" in sql
    assert "CREATE TABLE IF NOT EXISTS wa_proxy_messages" in sql


class _Chan:
    def __init__(self, ok=True):
        self.sent, self.notes, self.ok = [], [], ok

    async def send_plain(self, jid, text):
        self.sent.append((jid, text))
        return self.ok

    async def _notify_owner(self, text):
        self.notes.append(text)


def _fake_store(monkeypatch, answer):
    state = {"status": "active", "msgs": [], "summary": None}

    async def get_task(tid):
        return {"id": tid, "phone": "628111", "chat_jid": "628111@s.whatsapp.net",
                "goal": "g", "prior_chat": "", "status": state["status"]}

    async def history(tid):
        return []

    async def set_status(tid, status, summary=None):
        state["status"] = status
        state["summary"] = summary

    async def add_message(tid, role, content):
        state["msgs"].append((role, content))

    async def ask(channel, system, user):
        return answer

    monkeypatch.setattr(wp, "get_task", get_task)
    monkeypatch.setattr(wp, "history", history)
    monkeypatch.setattr(wp, "set_status", set_status)
    monkeypatch.setattr(wp, "add_message", add_message)
    monkeypatch.setattr(wp, "_ask", ask)
    return state


def test_turn_sends_reply(monkeypatch):
    st = _fake_store(monkeypatch, "REPLY: pagi kak, kursinya masih ada?")
    ch = _Chan()
    res = asyncio.run(wp.run_turn(ch, 1))
    assert res["outcome"] == "sent"
    assert ch.sent == [("628111@s.whatsapp.net", "pagi kak, kursinya masih ada?")]
    assert st["msgs"] == [("me", "pagi kak, kursinya masih ada?")]
    assert st["status"] == "active"


def test_turn_escalation_sends_nothing_and_pauses(monkeypatch):
    st = _fake_store(monkeypatch, "REPLY: di jalan x\nESCALATE: minta alamat lengkap")
    ch = _Chan()
    res = asyncio.run(wp.run_turn(ch, 1))
    assert res["outcome"] == "escalated"
    assert ch.sent == []
    assert st["status"] == "paused"
    assert "minta alamat lengkap" in ch.notes[0]


def test_untagged_output_escalates(monkeypatch):
    st = _fake_store(monkeypatch, "halo kak")
    ch = _Chan()
    assert asyncio.run(wp.run_turn(ch, 1))["outcome"] == "escalated"
    assert ch.sent == [] and st["status"] == "paused"


def test_done_reports_summary(monkeypatch):
    st = _fake_store(monkeypatch, "REPLY: oke makasih kak\nDONE: - harga 2 juta")
    ch = _Chan()
    res = asyncio.run(wp.run_turn(ch, 1))
    assert res["outcome"] == "done"
    assert st["status"] == "done" and st["summary"] == "- harga 2 juta"
    assert "- harga 2 juta" in ch.notes[0]


def test_paused_task_does_not_run(monkeypatch):
    st = _fake_store(monkeypatch, "REPLY: x")
    st["status"] = "paused"
    ch = _Chan()
    assert asyncio.run(wp.run_turn(ch, 1))["outcome"] == "inactive"
    assert ch.sent == []


def test_send_plain_has_no_marker_and_is_not_a_bot_message():
    pytest.importorskip("neonize")
    from syne.communication.whatsapp import WhatsAppChannel

    class Client:
        def __init__(self):
            self.texts = []

        async def send_message(self, target, text):
            self.texts.append(text)
            return SimpleNamespace(ID="X1")

    ch = WhatsAppChannel.__new__(WhatsAppChannel)
    ch.client = Client()
    ch._echo, ch._seen, ch._seen_order = {}, set(), []
    ch._sent_ids, ch._sent_order = set(), []
    assert asyncio.run(ch.send_plain("628111@s.whatsapp.net", "halo kak")) is True
    assert ch.client.texts == ["halo kak"]
    assert "X1" in ch._seen           # its echo is dropped
    assert "X1" not in ch._sent_ids   # a later quote-reply is not a reply to the bot
