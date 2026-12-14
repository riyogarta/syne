"""v1.24.30: node token works like an API key (plain, shown again,
several machines per token); revoked nodes stay listed; delete is total."""
import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from syne.gateway.server import Gateway, NodeConnection
from syne.gateway.conversation_remote import _make_chat_id

ROOT = Path(__file__).resolve().parents[1]


def _node(nid="lap-1", host="a"):
    ws = AsyncMock()
    return NodeConnection(ws=ws, node_id=nid, display_name="lap", host=host)


def test_two_machines_one_token_both_tracked():
    gw = Gateway(MagicMock())
    a, b = _node(host="a"), _node(host="b")
    gw._conns["lap-1"] = [a, b]
    assert gw.get_node("lap-1") is b          # most recent machine
    assert gw.connections("lap-1") == [a, b]
    assert asyncio.run(gw.disconnect_node("lap-1")) == 2
    a.ws.close.assert_awaited()
    b.ws.close.assert_awaited()


def test_connect_by_token_only(monkeypatch):
    from syne.gateway import auth
    gw = Gateway(MagicMock())
    gw._send_meta = AsyncMock()

    async def verify(token, platform=""):
        return {"node_id": "lap-1", "display_name": "lap"} if token == "tok" else None
    monkeypatch.setattr(auth, "verify_node_token", verify)

    class WS:
        def __init__(self):
            self.sent = []
        async def recv(self):
            return json.dumps({"type": "connect", "token": "tok", "host": "e14"})
        async def send(self, m):
            self.sent.append(json.loads(m))
        def __aiter__(self):
            return self
        async def __anext__(self):
            # still connected while we look, then close
            assert gw.connections("lap-1")[0].host == "e14"
            raise StopAsyncIteration

    ws = WS()
    asyncio.run(gw._handle_connection(ws))
    assert ws.sent[0]["type"] == "connected" and ws.sent[0]["node_id"] == "lap-1"
    assert gw.connections("lap-1") == []      # removed on disconnect


def test_old_pair_message_gets_clear_error():
    gw = Gateway(MagicMock())

    class WS:
        sent = []
        async def recv(self):
            return json.dumps({"type": "pair", "token": "x"})
        async def send(self, m):
            self.sent.append(json.loads(m))
    ws = WS()
    asyncio.run(gw._handle_connection(ws))
    assert ws.sent[0]["code"] == "pair_removed"


def test_chat_id_separates_machines_keeps_old_ids():
    assert _make_chat_id("n", "/home/u") == _make_chat_id("n", "/home/u", "")
    assert _make_chat_id("n", "/home/u", "a") != _make_chat_id("n", "/home/u", "b")


def test_setup_saves_only_when_accepted(monkeypatch, tmp_path):
    import syne.node.client as C
    cfg = tmp_path / "node.json"
    monkeypatch.setattr(C, "NODE_CONFIG_PATH", str(cfg))

    class WS:
        def __init__(self, reply):
            self.reply = reply
        async def __aenter__(self):
            return self
        async def __aexit__(self, *a):
            return False
        async def send(self, m):
            pass
        async def recv(self):
            return json.dumps(self.reply)

    monkeypatch.setattr(C.websockets, "connect", lambda *a, **k: WS({"type": "error", "message": "bad"}))
    try:
        asyncio.run(C.setup_with_token("wss://x", "bad"))
        assert False
    except ConnectionError as e:
        assert str(e).startswith("Token rejected:")
    assert not cfg.exists()

    monkeypatch.setattr(C.websockets, "connect", lambda *a, **k: WS(
        {"type": "connected", "node_id": "lap-1", "display_name": "lap"}))
    conf = asyncio.run(C.setup_with_token("wss://x", "tok"))
    assert json.loads(cfg.read_text()) == conf
    assert conf == {"node_id": "lap-1", "token": "tok", "gateway": "wss://x", "display_name": "lap"}


def test_nodes_menu_lists_revoked_and_token_actions():
    tg = (ROOT / "syne/communication/telegram.py").read_text()
    assert 'nodes = [n for n in nodes if n["active"]]' not in tg
    for a in ('"nodes:token_show:', '"nodes:regen_confirm:', '"nodes:activate:',
              '"nodes:delete_confirm:', 'action == "delete"', 'action == "regen"'):
        assert a in tg
    assert "generate_pairing_token" not in tg


def test_schema_drops_pairing_tokens():
    sql = (ROOT / "syne/db/schema.sql").read_text()
    assert "DROP TABLE IF EXISTS pairing_tokens;" in sql
    assert "CREATE TABLE IF NOT EXISTS pairing_tokens" not in sql
