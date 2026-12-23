"""Offline WhatsApp numbers do not swallow group turns (v1.25.13, Riyo 23 Dec 2026)."""

from collections import OrderedDict
from types import SimpleNamespace

import pytest

pytest.importorskip("neonize")

from syne.communication import wa_numbers as wn  # noqa: E402
from syne.communication.wa_hub import WhatsAppHub  # noqa: E402


def _hub(yuli_online=False):
    hub = WhatsAppHub.__new__(WhatsAppHub)
    hub.__dict__.update(_channels={}, _pending=set(), _claims=OrderedDict(),
                        _owner_user_id=1, _last_speaker={}, _group_seen={})
    owner = SimpleNamespace(number={"id": 1, "user_id": 1, "is_primary": True}, _online=True)
    yuli = SimpleNamespace(number={"id": 3, "user_id": 2, "is_primary": True},
                           _online=yuli_online)
    hub._channels = {"62811": owner, "62815": yuli}
    return hub, owner, yuli


def test_is_online():
    hub, owner, yuli = _hub()
    assert hub.is_online(owner) is True
    assert hub.is_online(yuli) is False
    assert hub.is_online(None) is False
    assert hub.is_online(SimpleNamespace()) is True


def test_group_message_from_offline_number_goes_to_owner():
    hub, owner, yuli = _hub()
    hub.admit(owner, "g@g.us", "A", "62899", False, True)
    assert hub.admit(owner, "g@g.us", "Q", "62815", False, True) is True


def test_group_message_from_online_number_stays_with_it():
    hub, owner, yuli = _hub(yuli_online=True)
    assert hub.admit(owner, "g@g.us", "Q", "62815", False, True) is False
    assert hub.admit(yuli, "g@g.us", "Q", "62815", True, True) is True


def test_offline_last_speaker_falls_back():
    hub, owner, yuli = _hub()
    hub.admit(owner, "g@g.us", "Q", "62815", False, True)
    assert hub._last_speaker["g@g.us"] == "62815"
    assert hub.admit(owner, "g@g.us", "R", "62877", False, True) is True
    assert hub.route("g@g.us")[0] is owner


def test_quote_of_offline_number_falls_back():
    hub, owner, yuli = _hub()
    yuli._sent_ids = {"X1"}
    assert hub.admit(owner, "g@g.us", "R", "62877", False, True, "X1") is True


def test_dm_from_offline_number_unchanged():
    hub, owner, yuli = _hub()
    assert hub.admit(owner, "62815@s.whatsapp.net", "D", "62815", False) is False


def test_wapair_menu_shows_offline_as_not_connected():
    hub, owner, yuli = _hub()
    numbers = [{"id": 1, "phone": "62811", "is_primary": True, "status": "active"},
               {"id": 3, "phone": "62815", "is_primary": True, "status": "active"}]
    live = {n["id"] for n in numbers
            if (c := hub.channel_for_number(n["id"])) is not None and getattr(c, "_online", True)}
    text, _ = wn.wapair_menu(numbers, live)
    assert "+62811 \u2b50 primary (connected)" in text
    assert "+62815 \u2b50 primary (not connected)" in text
