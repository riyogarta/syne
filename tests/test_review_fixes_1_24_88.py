"""v1.24.88: fixes from the review of v1.24.67-87."""
import asyncio
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest

from syne.gateway.relay import run_relay

ROOT = Path(__file__).resolve().parent.parent
CONV = (ROOT / "syne/conversation.py").read_text()
WA = (ROOT / "syne/communication/whatsapp.py").read_text()


# ── 1. relay runs only the approved action ──────────────────────────

class _Reg:
    def __init__(self, inst):
        self.instance, self.config = inst, {}


class _Agent:
    def __init__(self, inst):
        self.abilities = type("R", (), {"get": lambda _s, n: _Reg(inst)})()


class _Writing:
    def __init__(self):
        self.ran = []

    async def execute(self, params, context):
        self.ran.append(params.get("action"))
        return {"success": True, "result": "ok"}

    async def _compose(self, params, context, last):
        self.ran.append("compose")
        return {"success": True, "text": "t"}


def test_relay_refuses_other_writing_action():
    w = _Writing()
    agent = _Agent(w)
    ctx = {"ability": "writing", "context": {}, "action": "guide_list"}
    r = asyncio.run(run_relay(agent, ctx, "writing", {"action": "guide_delete", "guide": "x"}))
    assert not r["success"] and "guide_delete" in r["error"]
    assert asyncio.run(run_relay(agent, ctx, "writing", {"action": "guide_list"}))["success"]
    # compose is the 'write' action only
    assert not asyncio.run(run_relay(agent, ctx, "writing_compose", {"params": {}}))["success"]
    ctx_w = {"ability": "writing", "context": {}, "action": ""}
    assert asyncio.run(run_relay(agent, ctx_w, "writing_compose", {"params": {}}))["success"]
    assert w.ran == ["guide_list", "compose"]


def test_relay_maps_action_checked():
    class Maps:
        async def execute(self, params, context):
            return {"success": True, "result": params.get("action", "search")}
    agent = _Agent(Maps())
    ctx = {"ability": "maps", "context": {}, "action": "search"}
    assert asyncio.run(run_relay(agent, ctx, "maps", {}))["success"]
    assert not asyncio.run(run_relay(agent, ctx, "maps", {"action": "directions"}))["success"]


def test_relay_ctx_carries_action():
    assert '"action": str((params or {}).get("action") or "").strip()' in CONV


# ── 2/4/5. WhatsApp hub ─────────────────────────────────────────────

def _hub():
    pytest.importorskip("neonize")
    from syne.communication.wa_hub import WhatsAppHub
    hub = WhatsAppHub.__new__(WhatsAppHub)
    hub.__dict__.update(_channels={}, _pending=set(), _claims=OrderedDict(), _owner_user_id=1,
                        _last_speaker={}, _group_seen={})
    owner = SimpleNamespace(number={"id": 1, "user_id": 1, "is_primary": True}, name="owner")
    agha = SimpleNamespace(number={"id": 2, "user_id": 12, "is_primary": True}, name="agha")
    hub._channels = {"62811": owner, "62822": agha}
    return hub, owner, agha


def test_group_first_message_answered_once_after_restart():
    hub, owner, agha = _hub()
    # family number sees it first, the owner's number second
    assert hub.admit(agha, "g@g.us", "M1", "62899", False, True) is True
    assert hub.admit(owner, "g@g.us", "M1", "62899", False, True) is False
    # the next message goes to the owner's primary (both have seen the group)
    assert hub.admit(agha, "g@g.us", "M2", "62899", False, True) is False
    assert hub.admit(owner, "g@g.us", "M2", "62899", False, True) is True


def test_family_number_never_takes_owner_sessions():
    hub, owner, agha = _hub()
    del hub._channels["62811"]          # owner's number down
    assert hub.default() is agha        # still the delegate for attributes
    assert not hub.is_owner_primary(agha)
    # a bare DM session is the owner's: not sent from Agha's number
    assert hub.route("x@s.whatsapp.net")[0] is None


def test_restricted_uses_number_identity():
    assert "not hub.is_owner_primary(self)" in WA


def test_group_routed_to_number_in_group():
    hub, owner, agha = _hub()
    hub.admit(agha, "g@g.us", "M1", "62899", False, True)
    assert hub.route("g@g.us")[0] is agha      # owner's number never seen there
    hub.admit(owner, "g@g.us", "M2", "62899", False, True)
    assert hub.route("g@g.us")[0] is owner
    hub.admit(agha, "g@g.us", "M3", "62822", True, True)  # Agha spoke last
    assert hub.route("g@g.us")[0] is agha


def test_dm_inbound_chat_id_is_session_id():
    assert WA.count("chat_id=chat_jid if is_group else self._session_chat(chat_jid)") == 2


def test_send_message_knows_suffixed_jid():
    from syne.tools.send_message import _is_whatsapp_jid
    assert _is_whatsapp_jid("628x@s.whatsapp.net~62822")
    assert not _is_whatsapp_jid("12345")


# ── 6. wa_proxy after unpair ────────────────────────────────────────

def test_proxy_task_without_number_does_not_use_owner_number():
    from syne.communication import wa_proxy as wp
    hub = SimpleNamespace(channel_for_number=lambda nid: None, _owner_user_id=1)
    assert wp._sender(hub, {"number_id": None, "investigator_user_id": 12}) is None
    assert wp._sender(hub, {"number_id": None, "investigator_user_id": 1}) is hub
    assert wp._sender(hub, {"number_id": None}) is hub


# ── 7. own typing goes into the transcript ─────────────────────────

def test_own_message_in_proxy_chat_is_stored():
    assert 'await wa_proxy.add_message(proxy_task["id"], "me", said)' in WA


# ── 8. scripted line saved with the continuation ───────────────────

def test_scripted_prefix_saved():
    assert "self._scripted_prefix = _scripted" in CONV
    assert "_saved_text = merge_scripted_continuation(_prefix, _saved_text)" in CONV


# ── 9. consent bypass routes abilities to the node ─────────────────

def test_consent_bypass_uses_node_routing():
    i = CONV.index('elif pending_kind == "ability"')
    assert "_execute_ability_for_node(" in CONV[i:i + 1500]


# ── 10. a made file overwrites a file of the same name (user policy:
# editing must keep the name, e.g. program.py; backup only on request) ──

def test_office_pdf_overwrite_same_name():
    assert "def output_path" not in (ROOT / "syne/abilities/base.py").read_text()
    for f in ("office.py", "pdf.py"):
        src = (ROOT / "syne/abilities" / f).read_text()
        assert "self.output_path(" not in src


# ── 11. image type from the fetched bytes ──────────────────────────

def test_sniff_image_mime():
    from syne.conversation import _sniff_image_mime
    assert _sniff_image_mime(b"\xff\xd8\xff\xe0rest") == "image/jpeg"
    assert _sniff_image_mime(b"\x89PNG\r\n\x1a\nrest") == "image/png"
    assert _sniff_image_mime(b"RIFF\x00\x00\x00\x00WEBPVP8") == "image/webp"
    assert _sniff_image_mime(b"hello") == ""


# ── files the server sends to the node overwrite too (user policy) ──

def _client(tmp_path):
    from syne.node.client import NodeClient
    c = NodeClient.__new__(NodeClient)
    c._cwd = str(tmp_path)
    return c


def test_node_save_file_overwrites(tmp_path):
    import base64
    import os
    c = _client(tmp_path)
    old = tmp_path / "Kontrak.docx"
    old.write_bytes(b"old")
    os.chmod(old, 0o750)
    path, err = c._save_file({"name": "Kontrak.docx", "data": base64.b64encode(b"new").decode()})
    assert err == "" and path == str(old)
    assert old.read_bytes() == b"new"
    assert os.stat(old).st_mode & 0o777 == 0o750
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Kontrak.docx"]


def test_node_save_file_new_and_folder(tmp_path):
    import base64
    c = _client(tmp_path)
    path, err = c._save_file({"name": "../a.txt", "data": base64.b64encode(b"x").decode()})
    assert err == "" and path == str(tmp_path / "a.txt")
    (tmp_path / "d").mkdir()
    path, err = c._save_file({"name": "d", "data": base64.b64encode(b"x").decode()})
    assert path == "" and "folder" in err
