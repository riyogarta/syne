"""v1.24.45: the node CLI shows the conversation it resumes (from the server)."""
import asyncio
import contextlib
import inspect
import json
import re

from syne.channels import cli_channel as C
from syne.gateway.conversation_remote import _make_chat_id
from syne.gateway.server import Gateway, NodeConnection
from syne.node.client import NodeClient


class _WS:
    def __init__(self):
        self.sent = []

    async def send(self, raw):
        self.sent.append(json.loads(raw) if isinstance(raw, str) else raw)


def _fake_history_db(monkeypatch, rows_newest_first, total):
    seen = {}

    class _Conn:
        async def fetchval(self, sql, chat_id):
            seen["count_sql"], seen["chat_id"] = sql, chat_id
            return total

        async def fetch(self, sql, chat_id, limit, max_chars):
            seen["sql"], seen["limit"], seen["max_chars"] = sql, limit, max_chars
            return rows_newest_first[:limit]

    @contextlib.asynccontextmanager
    async def fake_conn():
        yield _Conn()

    import syne.db.connection as dbc
    monkeypatch.setattr(dbc, "get_connection", fake_conn)
    return seen


def test_server_sends_folder_history(monkeypatch):
    # the database returns newest first, LIMIT applied there
    rows = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}",
             "full_len": len(f"m{i}"), "command": None} for i in reversed(range(30))]
    seen = _fake_history_db(monkeypatch, rows, 30)
    gw = Gateway.__new__(Gateway)
    ws = _WS()
    node = NodeConnection(ws=ws, node_id="E14-riyo-1", display_name="E14-riyo", host="laptop")
    asyncio.run(gw._handle_node_message(node, {"type": "history", "cwd": "/home/riyo/x", "limit": 20}))

    assert seen["chat_id"] == _make_chat_id("E14-riyo-1", "/home/riyo/x", "laptop")
    assert "platform = 'node'" in seen["sql"] and "status = 'active'" in seen["sql"]
    assert "LIMIT $2" in seen["sql"] and "DESC" in seen["sql"] and seen["limit"] == 20
    assert seen["count_sql"].startswith("SELECT count(*)")
    out = ws.sent[-1]
    assert out["type"] == "history" and out["total"] == 30
    assert [m["content"] for m in out["messages"]] == [f"m{i}" for i in range(10, 30)]


def test_server_marks_cut_messages(monkeypatch):
    rows = [{"role": "assistant", "content": "x" * 8000, "full_len": 8500, "command": None}]
    _fake_history_db(monkeypatch, rows, 1)
    gw = Gateway.__new__(Gateway)
    ws = _WS()
    node = NodeConnection(ws=ws, node_id="n", display_name="n")
    asyncio.run(gw._send_history(node, {"cwd": "/a"}))
    content = ws.sent[-1]["messages"][0]["content"]
    assert content.startswith("x" * 8000)
    assert content.endswith("… (500 more characters not shown)")


def _client():
    c = NodeClient({"token": "t", "gateway": "ws://x", "node_id": "n"})
    c._ws = _WS()
    return c


def test_client_fetch_history():
    async def run():
        c = _client()
        task = asyncio.create_task(c.fetch_history(cwd="/a"))
        await asyncio.sleep(0)
        assert c._ws.sent[-1] == {"type": "history", "cwd": "/a", "limit": 20}
        await c._dispatch({"type": "history", "messages": [{"role": "user", "content": "hi"}], "total": 1})
        return await task
    assert asyncio.run(run()) == {"messages": [{"role": "user", "content": "hi"}], "total": 1}


def test_client_old_server_no_error_shown():
    shown = []

    async def run():
        c = _client()
        c._on_response = lambda text, done: shown.append(text)
        task = asyncio.create_task(c.fetch_history(cwd="/a"))
        await asyncio.sleep(0)
        await c._dispatch({"type": "error", "message": "Unknown message type: history", "code": "unknown_type"})
        return await task
    assert asyncio.run(run()) is None
    assert shown == []


def test_render_history(monkeypatch):
    out, hist = [], []
    monkeypatch.setattr(C, "_write", out.append)
    C._render_history([
        {"role": "user", "content": "apa kabar?"},
        {"role": "assistant", "content": "Baik.\n\n- satu\n- dua"},
        {"role": "user", "content": "/new"},
        {"role": "assistant", "content": "   "},
    ], 25, hist)
    text = re.sub(r"\x1b\[[0-9;]*m", "", "".join(out))
    assert "conversation resumed" in text and "22 earlier messages" in text
    assert "> apa kabar?" in text
    assert "● Baik." in text and "satu" in text and "end of history" in text
    assert hist == ["apa kabar?"]


def test_render_history_empty_writes_nothing(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    C._render_history([], 0, [])
    assert out == []


def test_run_cli_remote_asks_server_unless_fresh():
    src = inspect.getsource(C.run_cli)
    i = src.index("if remote_mode:\n            # The laptop has no database")
    block = src[i:i + 400]
    assert "if not fresh:" in block and "node_client.fetch_history(cwd=cwd)" in block
