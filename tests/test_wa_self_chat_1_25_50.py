"""v1.25.50 (Riyo, 29 Dec 2026): the WhatsApp self-chat of any paired number
needs no trigger word; Molt's own messages there are dropped first."""
import inspect
import re

import pytest

pytest.importorskip("neonize")

import syne.communication.whatsapp as W  # noqa: E402
from syne.communication.whatsapp import WhatsAppChannel  # noqa: E402


def _src():
    return inspect.getsource(WhatsAppChannel._handle_message)


def test_self_chat_text_needs_no_trigger():
    src = _src()
    assert re.search(r"if \(not is_self_chat and not reply_to_bot\s+and not self\._has_trigger_word\(text, trigger\)\)", src)
    assert "            if is_self_chat:\n                # Self-chat media needs no trigger" in src


def test_own_messages_dropped_before_the_trigger_check():
    src = _src()
    drop = src.index("if is_self_chat and await self._is_syne_reply(msg_id, text or caption)")
    assert src.index("owner_in_dm = not is_self_chat") < drop < src.index("trigger = await self._get_trigger_name()")
    assert "is_self_chat = False" in src          # a DM from someone else is never a self-chat


def test_self_chat_brake_is_higher():
    ch = WhatsAppChannel.__new__(WhatsAppChannel)
    ch._from_me_hits = {}
    assert not any(ch._from_me_braked("me", W._SELF_CHAT_MAX) for _ in range(W._SELF_CHAT_MAX))
    assert ch._from_me_braked("me", W._SELF_CHAT_MAX)
    assert not any(ch._from_me_braked("g", W._FROM_ME_MAX) for _ in range(W._FROM_ME_MAX))
    assert ch._from_me_braked("g")
    assert "_SELF_CHAT_MAX if is_self_chat else _FROM_ME_MAX" in _src()
