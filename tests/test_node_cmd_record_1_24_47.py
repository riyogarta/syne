"""v1.24.47: node CLI commands (/update, /help, ...) are saved in the
folder's conversation and shown in the history like any message."""
import asyncio
import contextlib
import inspect
import json
import re

from syne.channels import cli_channel as C
from syne.gateway import server as S
from syne.gateway.conversation_remote import _make_chat_id
from syne.gateway.server import Gateway, NodeConnection
from syne.node.client import NodeClient


class _WS:
    def __init__(self):
        self.sent = []

    async def send(self, raw):
        self.sent.append(json.loads(raw) if isinstance(raw, str) else raw)


def _fake_db(monkeypatch, sid=7):
    calls = []

    class _Conn:
        async def fetchval(self, sql, *a):
            calls.append(("fetchval", sql, a))
            return sid

        async def execute(self, sql, *a):
            calls.append(("execute", sql, a))

    @contextlib.asynccontextmanager
    async def fake_conn():
        yield _Conn()

    import syne.db.connection as dbc
    monkeypatch.setattr(dbc, "get_connection", fake_conn)
    return calls


def test_server_saves_command_outside_model_context(monkeypatch):
    calls = _fake_db(monkeypatch)
    gw = Gateway.__new__(Gateway)
    node = NodeConnection(ws=_WS(), node_id="E14-riyo-1", display_name="E14-riyo", host="laptop")
    asyncio.run(gw._handle_node_message(node, {
        "type": "record", "cwd": "/w", "command": "/update", "output": "✓ Updated to v9, restarting..."}))
    sel = calls[0]
    assert sel[2] == (_make_chat_id("E14-riyo-1", "/w", "laptop"),)
    ins = calls[-1]
    assert "'command', $2, $3::jsonb, 'command'" in ins[1]
    assert ins[2][0] == 7 and ins[2][1] == "✓ Updated to v9, restarting..."
    assert json.loads(ins[2][2]) == {"command": "/update"}
    assert node.ws.sent == []   # fire and forget


def test_server_ignores_non_command(monkeypatch):
    calls = _fake_db(monkeypatch)
    gw = Gateway.__new__(Gateway)
    node = NodeConnection(ws=_WS(), node_id="n", display_name="n")
    asyncio.run(gw._record_command(node, {"command": "hello", "output": "x"}))
    assert calls == []


def test_command_rows_stay_out_of_model_and_memory():
    # the model loads status='active' rows; memory, embeddings and
    # history search read role user/assistant only
    import syne.conversation as conv
    import syne.tools.history as hist
    assert "status = 'active'" in inspect.getsource(conv.Conversation.load_history)
    assert "role IN ('user', 'assistant')" in hist._CONVO_FILTER
    src = inspect.getsource(Gateway._send_history)
    assert "m.role = 'command'" in src


def test_client_record_and_old_server_silent():
    shown = []

    async def run():
        c = NodeClient({"token": "t", "gateway": "ws://x", "node_id": "n"})
        c._ws = _WS()
        c._on_response = lambda text, done: shown.append(text)
        await c.record_command("/help", "Node CLI commands", "/w")
        await c._dispatch({"type": "error", "message": "Unknown message type: record", "code": "unknown_type"})
        return c._ws.sent
    sent = asyncio.run(run())
    assert sent == [{"type": "record", "cwd": "/w", "command": "/help", "output": "Node CLI commands"}]
    assert shown == []


def test_recorded_text_strips_codes():
    parts = ["\x1b[2K  \x1b[2mChecking for updates...\x1b[0m\n",
             "\x1b[2K  \x1b[2;32m✓\x1b[0m Already up to date (v1)\n", "\n"]
    assert C._recorded_text(parts) == "Checking for updates...\n✓ Already up to date (v1)"


def test_out_records_only_while_recording(monkeypatch):
    monkeypatch.setattr(C, "_write", lambda s: None)
    C._cmd_rec = None
    C._out("a")
    assert C._cmd_rec is None
    C._cmd_rec = []
    C._out("b")
    assert C._cmd_rec == ["b"]
    C._cmd_rec = None


def test_record_command_sends_and_resets():
    got = []

    class _NC:
        async def record_command(self, cmd, out, cwd):
            got.append((cmd, out, cwd))
    C._cmd_rec = ["  ✓ Done\n"]
    asyncio.run(C._record_command(_NC(), "/update", "/w"))
    assert got == [("/update", "✓ Done", "/w")] and C._cmd_rec is None


def test_render_history_shows_command(monkeypatch):
    out, hist = [], []
    monkeypatch.setattr(C, "_write", out.append)
    C._render_history([
        {"role": "user", "content": "halo"},
        {"role": "command", "command": "/update", "content": "Checking for updates...\n✓ Already up to date (v1)"},
    ], 2, hist)
    text = re.sub(r"\x1b\[[0-9;]*m", "", "".join(out))
    assert "> /update" in text and "  ✓ Already up to date (v1)" in text
    assert hist == ["halo", "/update"]


def test_token_never_recorded():
    # typed input (the token) is read, never written with _out
    src = inspect.getsource(C._node_cli_token)
    assert "_out(token" not in src and "{token}" not in src


def test_update_recorded_before_restart():
    src = inspect.getsource(C.run_cli)
    i = src.index("restarting = await _node_cli_update()")
    assert src.index("await _record_command(node_client, user_input, cwd)", i) < src.index("restart_cli = True", i)
