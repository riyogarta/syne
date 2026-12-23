"""v1.25.16: syne cli /server mode (like ssh) and "@" = one file."""
import asyncio
import inspect
import os

from syne.channels import cli_channel as C
from syne.gateway import protocol as P
from syne.gateway.server import Gateway, NodeConnection


def _gw(tmp_path):
    gw = Gateway.__new__(Gateway)
    gw.agent = type("A", (), {"workspace_uploads": str(tmp_path)})()
    return gw


def test_server_command_listed():
    assert "/server" in C._REMOTE_SLASH_COMMANDS and "/server" in C._COMMAND_HINTS
    src = inspect.getsource(C.run_cli)
    assert 'elif cmd_word == "/server":' in src
    assert 'node_client.server_meta.get("server_mode")' in src
    assert 'globals()["_server_mode"] = False' in src      # /exit in server mode
    assert "/server  — Work on the server" in src


def test_prompt_mark(monkeypatch):
    monkeypatch.setattr(C, "_server_mode", False)
    assert C._prompt() == "> " and C._pw() == 2 and C._pad() == "  "
    monkeypatch.setattr(C, "_server_mode", True)
    assert "[server]" in C._prompt() and C._pw() == len("[server] > ")


def test_upload_mode_sends_any_file(tmp_path):
    (tmp_path / "a.py").write_text("print(1)\n")
    (tmp_path / "d").mkdir()
    blocks, notes, files = C._file_attachments("@a.py @d", str(tmp_path), P.MAX_FILE_BYTES, upload=True)
    assert blocks == ""
    assert [(f["name"], f["kind"]) for f in files] == [("a.py", "file")]
    assert files[0]["data"] == b"print(1)\n"
    assert notes[0].startswith("@a.py: uploaded") and notes[1].startswith("@d: folder, not attached")


def test_drag_takes_files_only(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_remote_cli", True)
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "d").mkdir()
    out = C._uris_to_mentions(f"file://{tmp_path}/a.txt\nfile://{tmp_path}/d\n")
    assert "a.txt" in out and out.count("@") == 1


def test_client_sends_mode():
    from syne.node.client import NodeClient
    src = inspect.getsource(NodeClient.send_message)
    assert 'payload["mode"] = "server"' in src
    assert P.ChatMsg(text="x").mode == "" and P.MetaMsg().server_mode is False


def test_server_mode_saves_every_file(tmp_path):
    node = NodeConnection(ws=None, node_id="n", display_name="n")
    node.can_run_abilities = True
    node._uploads = {"1" * 32: b"PNG", "2" * 32: b"code", "3" * 32: b"%PDF", "4" * 32: b"%PDF2"}
    meta, notes = _gw(tmp_path)._attachment_metadata(node, [
        {"id": "1" * 32, "name": "s.png", "mime": "image/png", "kind": "image", "path": "/h/s.png"},
        {"id": "2" * 32, "name": "a.py", "mime": "text/x-python", "kind": "file", "path": "/h/a.py"},
        {"id": "3" * 32, "name": "a.pdf", "mime": "application/pdf", "kind": "document", "path": "/h/a.pdf"},
        {"id": "4" * 32, "name": "b.pdf", "mime": "application/pdf", "kind": "document", "path": "/h/b.pdf"},
    ], server_mode=True)
    assert os.path.isfile(meta["image"]["path"])
    assert meta["document"]["filename"] == "a.pdf"
    assert len(notes) == 4 and all("saved at: " in n for n in notes)


def test_chat_refuses_server_mode_for_non_owner(tmp_path):
    gw = _gw(tmp_path)
    sent = []
    node = NodeConnection(ws=None, node_id="n", display_name="n")

    async def _send(m):
        sent.append(m)

    async def _lvl(n):
        return "family"

    node.send = _send
    gw._node_level = _lvl
    asyncio.run(gw._handle_chat(node, {"text": "halo", "cwd": "/w", "mode": "server"}))
    assert len(sent) == 1 and sent[0].code == "forbidden"


def test_remote_message_server_mode_registers_no_node():
    from syne.gateway import conversation_remote as cr
    src = inspect.getsource(cr.handle_remote_message)
    assert "server_mode: bool = False" in src
    assert "if not server_mode:\n        agent.conversations._node_connections[chat_id] = node" in src
    assert "_conv0._clear_pending_consent()" in src
    assert "conv._node_server_mode = server_mode" in src


def test_note_lines_strip_server_mode():
    t = "[Server mode: x]\n[Attachment: a (b), saved at: /p]\n\nhalo"
    assert C._NOTE_LINES_RE.sub("", t) == "halo"
