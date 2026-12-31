"""v1.24.68: a node CLI session streams only its own chat, and gets files."""
import asyncio
import base64
import inspect
import os
from pathlib import Path
from unittest.mock import MagicMock

from syne.conversation import ConversationManager
from syne.gateway import conversation_remote as cr
from syne.node.client import NodeClient

ROOT = Path(__file__).resolve().parents[1]


def _mgr():
    return ConversationManager(provider=MagicMock(), memory=MagicMock(), tools=MagicMock(),
                               abilities=None, context_mgr=MagicMock(), subagents=None)


def test_node_callbacks_reach_only_their_chat():
    m = _mgr()
    s, t, d = object(), object(), object()
    m.set_session_callbacks("node", "node:a:1", stream=s, tool=t, tool_detail=d)
    assert m._callbacks_for("node", "node:a:1") == (s, t, d)
    for plat, cid in [("whatsapp", "2178@lid"), ("telegram", "3478983"),
                      ("telegram", "-100118"), ("node", "node:a:2"), ("cli", "x")]:
        assert m._callbacks_for(plat, cid) == (None, None, None), (plat, cid)
    m.clear_session_callbacks("node", "node:a:1")
    assert m._callbacks_for("node", "node:a:1") == (None, None, None)


def test_manager_wide_slots_only_for_local_cli():
    m = _mgr()
    s, t, d = object(), object(), object()
    m.set_stream_callbacks(s)
    m.set_tool_callback(t)
    m.set_tool_detail_callback(d)
    assert m._callbacks_for("cli", "riyo:abcd") == (s, t, d)
    assert m._callbacks_for("whatsapp", "x@lid") == (None, None, None)
    assert m._callbacks_for("node", "node:a:1") == (None, None, None)


def test_tool_display_read_from_the_turn_not_the_manager():
    src = (ROOT / "syne/conversation.py").read_text()
    assert "_mgr._tool_callback" not in src and "_mgr._tool_detail_callback" not in src
    assert "self._callbacks_for(platform, chat_id)" in src


def test_remote_never_sets_manager_wide_slots():
    src = inspect.getsource(cr)
    assert "set_stream_callbacks(" not in src and "set_tool_callback(" not in src
    assert "clear_session_callbacks(\"node\", chat_id)" in src


class _Node:
    node_id = "n"

    def __init__(self):
        self.sent = []

    async def send(self, msg):
        self.sent.append(msg)


def test_send_file_to_node(tmp_path):
    ws = tmp_path / "workspace"
    (ws / "outputs").mkdir(parents=True)
    f = ws / "outputs" / "a_cek_naskah.md"
    f.write_text("# laporan\n")
    node = _Node()
    assert asyncio.run(cr.send_file_to_node(node, str(f), str(ws)))
    msg = node.sent[0]
    assert msg.type == "file" and msg.name == "a_cek_naskah.md"
    assert base64.b64decode(msg.data) == b"# laporan\n" and msg.size == 10


def test_send_file_refuses_outside_workspace(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    other = tmp_path / "secret.txt"
    other.write_text("x")
    node = _Node()
    assert not asyncio.run(cr.send_file_to_node(node, str(other), str(ws)))
    assert not asyncio.run(cr.send_file_to_node(node, str(other), ""))
    assert node.sent == []


def test_send_file_too_large(tmp_path, monkeypatch):
    ws = tmp_path / "w"
    ws.mkdir()
    f = ws / "big.pdf"
    f.write_bytes(b"x" * 100)
    monkeypatch.setattr(cr, "SEND_FILE_MAX", 10)
    node = _Node()
    assert not asyncio.run(cr.send_file_to_node(node, str(f), str(ws)))
    assert node.sent[0].type == "response_chunk" and "not sent" in node.sent[0].text


def _client(cwd):
    c = NodeClient.__new__(NodeClient)
    c._cwd = str(cwd)
    c.timed_out = False   # set in __init__ (v1.25.61), which __new__ skips
    got = []
    c._on_file = lambda p, n, e: got.append((p, n, e))
    return c, got


def test_client_saves_file_in_cli_folder(tmp_path):
    c, got = _client(tmp_path)
    b64 = base64.b64encode(b"isi").decode()
    asyncio.run(c._dispatch({"type": "file", "name": "lap.md", "data": b64}))
    b64b = base64.b64encode(b"baru").decode()
    asyncio.run(c._dispatch({"type": "file", "name": "lap.md", "data": b64b}))
    assert got[0] == (str(tmp_path / "lap.md"), "lap.md", "")
    # v1.24.88: the same name is overwritten (user policy), no "lap (1).md"
    assert got[1][0] == str(tmp_path / "lap.md")
    assert (tmp_path / "lap.md").read_bytes() == b"baru"
    assert not (tmp_path / "lap (1).md").exists()


def test_client_strips_path_from_name(tmp_path):
    c, got = _client(tmp_path / "sub")
    os.mkdir(tmp_path / "sub")
    b64 = base64.b64encode(b"x").decode()
    asyncio.run(c._dispatch({"type": "file", "name": "../../evil.md", "data": b64}))
    assert got[0][0] == str(tmp_path / "sub" / "evil.md")
    assert not (tmp_path / "evil.md").exists()


def test_client_bad_data(tmp_path):
    c, got = _client(tmp_path)
    asyncio.run(c._dispatch({"type": "file", "name": "a.md", "data": "@@@"}))
    assert got[0][0] == "" and got[0][2].startswith("bad data")
