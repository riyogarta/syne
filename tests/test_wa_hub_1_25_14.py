"""Backup answer when the sender's own Syne number never receives its group
message (v1.25.14, Riyo 23 Dec 2026)."""

import asyncio
from collections import OrderedDict
from types import SimpleNamespace

import pytest

pytest.importorskip("neonize")

from syne.communication.wa_hub import WhatsAppHub  # noqa: E402
from syne.communication.whatsapp import WhatsAppChannel  # noqa: E402

G = "g@g.us"


def _hub():
    hub = WhatsAppHub.__new__(WhatsAppHub)
    hub.__dict__.update(_channels={}, _pending=set(), _claims=OrderedDict(),
                        _owner_user_id=1, _last_speaker={}, _group_seen={},
                        _handoffs=OrderedDict(), _handled=OrderedDict(), _bg=set())
    owner = SimpleNamespace(number={"id": 1, "user_id": 1, "is_primary": True}, _online=True)
    agha = SimpleNamespace(number={"id": 2, "user_id": 3, "is_primary": True}, _online=True)
    yuli = SimpleNamespace(number={"id": 3, "user_id": 2, "is_primary": True}, _online=True)
    hub._channels = {"62811": owner, "62818": agha, "62815": yuli}
    return hub, owner, agha, yuli


def test_first_other_number_is_the_backup():
    hub, owner, agha, yuli = _hub()
    assert hub.admit(owner, G, "Q", "62815", False, True) is False
    assert hub.handoff(owner, G, "Q", "62815") is True
    assert hub.handoff(agha, G, "Q", "62815") is False
    assert hub.handoff(owner, G, "Q", "62815") is True


def test_backup_answers_when_sender_never_got_it():
    hub, owner, agha, yuli = _hub()
    assert hub.handoff(owner, G, "Q", "62815") is True
    assert hub.take_handoff(owner, G, "Q") is True
    # a late copy on the sender's number is dropped, no double answer
    assert hub.mark_handled(yuli, G, "Q") is False


def test_no_backup_when_sender_handled_it():
    hub, owner, agha, yuli = _hub()
    assert hub.handoff(owner, G, "Q", "62815") is True
    assert hub.mark_handled(yuli, G, "Q") is True
    assert hub.take_handoff(owner, G, "Q") is False
    assert hub.handoff(agha, G, "Q", "62815") is False


def test_same_channel_marks_twice():
    hub, owner, agha, yuli = _hub()
    assert hub.mark_handled(yuli, G, "Q") is True
    assert hub.mark_handled(yuli, G, "Q") is True


def test_no_handoff_for_outsider_self_or_offline_sender():
    hub, owner, agha, yuli = _hub()
    assert hub.handoff(owner, G, "Q", "62899") is False
    assert hub.handoff(yuli, G, "Q", "62815") is False
    yuli._online = False
    assert hub.handoff(owner, G, "Q", "62815") is False


def test_backup_after_runs_handler_once():
    hub, owner, agha, yuli = _hub()
    hub.handoff_wait_s = 0
    ch = WhatsAppChannel.__new__(WhatsAppChannel)
    ch._hub = hub
    hub._channels["62811"] = ch
    calls = []

    async def fake(ev, _backup=False):
        calls.append((ev, _backup))

    ch._handle_message = fake
    assert hub.handoff(ch, G, "Q", "62815") is True
    asyncio.run(ch._backup_after("EV", G, "Q"))
    asyncio.run(ch._backup_after("EV", G, "Q"))
    assert calls == [("EV", True)]


def test_backup_after_skips_when_sender_handled():
    hub, owner, agha, yuli = _hub()
    hub.handoff_wait_s = 0
    ch = WhatsAppChannel.__new__(WhatsAppChannel)
    ch._hub = hub
    hub._channels["62811"] = ch
    calls = []

    async def fake(ev, _backup=False):
        calls.append(ev)

    ch._handle_message = fake
    assert hub.handoff(ch, G, "Q", "62815") is True
    hub.mark_handled(yuli, G, "Q")
    asyncio.run(ch._backup_after("EV", G, "Q"))
    assert calls == []
