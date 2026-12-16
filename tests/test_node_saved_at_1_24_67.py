"""v1.24.67: the note of a node attachment gives the server path."""
import os
import re

from syne.channels.cli_channel import _NOTE_LINES_RE
from syne.gateway.server import Gateway, NodeConnection


def _gw(tmp_path):
    gw = Gateway.__new__(Gateway)
    gw.agent = type("A", (), {"workspace_uploads": str(tmp_path)})()
    return gw


def test_document_note_has_server_path(tmp_path):
    node = NodeConnection(ws=None, node_id="n", display_name="n")
    node._uploads = {"2" * 32: b"PK-docx"}
    meta, notes = _gw(tmp_path)._attachment_metadata(node, [
        {"id": "2" * 32, "name": "a.docx", "kind": "document", "path": "/home/yuli/a.docx",
         "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}])
    saved = meta["document"]["path"]
    assert os.path.isfile(saved) and saved.startswith(str(tmp_path))
    assert "on the user's machine at /home/yuli/a.docx" in notes[0]
    assert notes[0].endswith(f", saved at: {saved}]")
    # the same form the writing ability reads from Telegram uploads
    assert re.search(r"saved at: ([^\]\n]+)\]", notes[0]).group(1) == saved


def test_clipboard_image_note_has_server_path(tmp_path):
    node = NodeConnection(ws=None, node_id="n", display_name="n")
    node._uploads = {"1" * 32: b"PNG"}
    meta, notes = _gw(tmp_path)._attachment_metadata(node, [
        {"id": "1" * 32, "name": "ss.png", "mime": "image/png", "kind": "image", "path": ""}])
    assert notes[0] == f"[Attachment: ss.png (image/png, 1 KB), pasted from the clipboard, saved at: {meta['image']['path']}]"


def test_no_saved_part_when_not_saved():
    gw = Gateway.__new__(Gateway)
    gw.agent = type("A", (), {"workspace_uploads": ""})()
    node = NodeConnection(ws=None, node_id="n", display_name="n")
    node._uploads = {"1" * 32: b"PNG"}
    _, notes = gw._attachment_metadata(node, [
        {"id": "1" * 32, "name": "ss.png", "mime": "image/png", "kind": "image", "path": ""}])
    assert "saved at" not in notes[0]


def test_cli_history_still_hides_the_note():
    stored = "[Attachment: a.docx (x, 5.0 MB), on the user's machine at /h/a.docx, saved at: /w/uploads/node_1_a.docx]\n\ncek ini"
    assert _NOTE_LINES_RE.sub("", stored) == "cek ini"
