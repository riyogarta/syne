"""Multi-number WhatsApp routing (v1.24.79, Riyo 17 Dec 2026)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("neonize")

from syne.communication.wa_hub import WhatsAppHub, split_session_chat  # noqa: E402
from syne.communication.whatsapp import WhatsAppChannel  # noqa: E402


def _hub():
    hub = WhatsAppHub.__new__(WhatsAppHub)
    hub.__dict__.update(_channels={}, _pending=set(), _claims={}, _owner_user_id=1,
                        _last_speaker={}, _group_seen={})
    from collections import OrderedDict
    hub._claims = OrderedDict()
    owner = SimpleNamespace(number={"id": 1, "user_id": 1, "is_primary": True}, name="owner")
    agha = SimpleNamespace(number={"id": 2, "user_id": 12, "is_primary": True}, name="agha")
    hub._channels = {"62811": owner, "62822": agha}
    return hub, owner, agha


def test_split_session_chat():
    assert split_session_chat("x@s.whatsapp.net~62822") == ("x@s.whatsapp.net", "62822")
    assert split_session_chat("x@g.us") == ("x@g.us", "")


def test_default_is_owner_primary():
    hub, owner, agha = _hub()
    assert hub.default() is owner
    assert hub.is_default(owner) and not hub.is_default(agha)


def test_route_by_suffix():
    hub, owner, agha = _hub()
    assert hub.route("x@s.whatsapp.net~62822") == (agha, "x@s.whatsapp.net")
    assert hub.route("x@s.whatsapp.net") == (owner, "x@s.whatsapp.net")
    assert hub.route("x@s.whatsapp.net~6299")[0] is None


def test_message_from_another_syne_number_is_not_ours():
    hub, owner, agha = _hub()
    # Agha typing in a group both numbers are in: owner's channel sees it
    # as an inbound message from 62822 and must leave it to Agha's channel.
    assert hub.admit(owner, "g@g.us", "M1", "62822", False) is False
    assert hub.admit(agha, "g@g.us", "M1", "62822", True) is True


def test_one_handler_per_message():
    hub, owner, agha = _hub()
    assert hub.admit(owner, "g@g.us", "M2", "62899", False) is True
    assert hub.admit(agha, "g@g.us", "M2", "62899", False) is False
    assert hub.admit(owner, "g@g.us", "M2", "62899", False) is True


def test_delegates_unknown_attributes_to_default():
    hub, owner, agha = _hub()
    assert hub.name == "owner"


def _chan(hub, pn):
    ch = WhatsAppChannel.__new__(WhatsAppChannel)
    ch._hub, ch._own_pn = hub, pn
    return ch


def test_session_suffix_only_on_other_numbers():
    hub, owner, agha = _hub()
    real = _chan(hub, "62822")
    hub._channels["62822"] = real
    real.number = agha.number
    assert real._restricted() is True
    assert real._session_chat("x@s.whatsapp.net") == "x@s.whatsapp.net~62822"
    solo = _chan(None, "62811")
    assert solo._restricted() is False
    assert solo._session_chat("x@s.whatsapp.net") == "x@s.whatsapp.net"


def test_known_number_resumes_its_own_device():
    ch = WhatsAppChannel.__new__(WhatsAppChannel)
    ch.store, ch.new_device = "/tmp/none.sqlite3", False
    ch.number = {"device_jid": "628111681624:54@s.whatsapp.net"}
    c = ch._make_client()
    assert c.jid is not None and c.jid.User == "628111681624" and c.jid.Device == 54
    assert c.new_device is False


def test_pairing_asks_for_a_new_device():
    ch = WhatsAppChannel.__new__(WhatsAppChannel)
    ch.store, ch.new_device, ch.number = "/tmp/none.sqlite3", True, None
    c = ch._make_client()
    assert c.jid is None and c.new_device is True
    assert c.uuid.startswith(b"syne-pair-")


def test_tg_target():
    ch = WhatsAppChannel.__new__(WhatsAppChannel)
    ch.pair_user = None
    ch.number = {"user_platform": "telegram", "user_platform_id": "41005565"}
    assert ch._tg_target() == {"chat_id": 41005565}
    ch.number = {"user_platform": "whatsapp", "user_platform_id": "628"}
    assert ch._tg_target() == {}


def test_group_last_syne_speaker_answers():
    # Riyo, Budi, Yuli(=agha here), Rahmat: molt ... -> the last Syne number answers.
    hub, owner, agha = _hub()
    for c in (owner, agha):
        hub.admit(c, "g@g.us", "A", "62811", c is owner, True)      # Riyo
        hub.admit(c, "g@g.us", "B", "62899", False, True)           # Budi
        hub.admit(c, "g@g.us", "C", "62822", c is agha, True)       # Yuli/Agha
    assert hub.admit(owner, "g@g.us", "D", "62877", False, True) is False
    assert hub.admit(agha, "g@g.us", "D", "62877", False, True) is True


def test_group_reply_to_molt_goes_to_sender_number():
    hub, owner, agha = _hub()
    agha._sent_ids = {"X1"}
    hub.admit(owner, "g@g.us", "A", "62811", True, True)            # owner spoke last
    assert hub.admit(agha, "g@g.us", "R", "62877", False, True, "X1") is True
    assert hub.admit(owner, "g@g.us", "R", "62877", False, True, "X1") is False


def test_group_unknown_prefers_owner_primary_when_present():
    hub, owner, agha = _hub()
    hub.admit(owner, "g@g.us", "A", "62899", False, True)
    hub.admit(agha, "g@g.us", "A", "62899", False, True)
    assert hub.admit(agha, "g@g.us", "B", "62877", False, True) is False
    assert hub.admit(owner, "g@g.us", "B", "62877", False, True) is True


def test_group_without_owner_first_claim_answers():
    hub, owner, agha = _hub()
    assert hub.admit(agha, "h@g.us", "B", "62877", False, True) is True


def test_family_number_answers_anyone_in_dm():
    hub, owner, agha = _hub()
    assert hub.admit(agha, "friend@s.whatsapp.net", "M", "62877", False) is True
