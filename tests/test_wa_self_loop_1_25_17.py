"""v1.25.17: a Molt reply in a group never triggers another Syne number
(loop in Soeriodinotos Fam, 23 Dec 2026 15:14-15:18 WIB)."""
import asyncio
import inspect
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
    owner = SimpleNamespace(number={"id": 1}, _online=True, _sent_ids=set())
    yuli = SimpleNamespace(number={"id": 3}, _online=True, _sent_ids={"R1"})
    hub._channels = {"62811": owner, "62815": yuli}
    return hub, owner, yuli


def test_no_backup_for_a_molt_reply():
    hub, owner, yuli = _hub()
    assert hub.is_own_send("R1") and not hub.is_own_send("Q") and not hub.is_own_send("")
    assert hub.handoff(owner, G, "R1", "62815") is False
    assert hub.handoff(owner, G, "Q", "62815") is True      # a person's message still is


def _ch(hub, marker="🦀🦀🦀"):
    ch = WhatsAppChannel.__new__(WhatsAppChannel)
    ch._hub = hub
    ch._sent_ids = set()

    async def _m():
        return marker

    ch._reply_marker = _m
    return ch


def test_is_syne_reply():
    hub, owner, yuli = _hub()
    ch = _ch(hub)
    run = asyncio.run
    assert run(ch._is_syne_reply("R1", "Hehe, Molt ini AI")) is True       # other number's send
    assert run(ch._is_syne_reply("X", "🦀🦀🦀\n\nSiap, Molt diam")) is True  # marker line
    assert run(ch._is_syne_reply("X", "molt cuaca hari ini?")) is False
    assert run(ch._is_syne_reply("X", "🦀🦀🦀 molt halo")) is False          # not a marker line
    assert run(_ch(hub, "")._is_syne_reply("X", "🦀🦀🦀\n\nx")) is False


def test_handler_drops_syne_reply_in_groups():
    src = inspect.getsource(WhatsAppChannel._handle_message)
    i = src.index("await self._is_syne_reply(msg_id, text or caption)")
    assert src.index("self._is_duplicate(msg_id)") < i < src.index("trigger = await self._get_trigger_name()")
