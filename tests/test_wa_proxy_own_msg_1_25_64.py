"""v1.25.64: the owner's own WA messages reach the proxy transcript (Riyo, 30 Dec 2026)."""

import asyncio

from syne.communication import wa_proxy as wp

OWNER = "628111681624"
OTHER = "6285165072758"


def test_own_message_uses_chat_number():
    assert wp.lookup_pn(True, OWNER, OTHER) == OTHER


def test_own_message_never_uses_sender_alt():
    assert wp.lookup_pn(True, OWNER, "") == ""


def test_inbound_keeps_sender_alt():
    assert wp.lookup_pn(False, OTHER, "") == OTHER


def test_inbound_prefers_chat_number():
    assert wp.lookup_pn(False, "", OTHER) == OTHER


def test_find_task_for_own_message_in_lid_chat(monkeypatch):
    async def fake_open(pn, number_id):
        return {"id": 13, "phone": pn}

    monkeypatch.setattr(wp, "_open_phones", {OTHER})
    monkeypatch.setattr(wp, "open_task_for", fake_open)
    pn = wp.lookup_pn(True, OWNER, OTHER)
    task = asyncio.run(wp.find_task("160087020699677@lid", pn, 1))
    assert task == {"id": 13, "phone": OTHER}
