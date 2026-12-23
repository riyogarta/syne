"""v1.24.49: images and PDF/Office files from the node CLI (Ctrl+V, dragged
files, @mentions), sent as binary WebSocket frames, no base64."""
import asyncio
import base64
import inspect
import io
import json
import os

import pytest

from syne.channels import cli_channel as C
from syne.gateway import protocol as P
from syne.gateway.server import Gateway, NodeConnection
from syne.node.client import NodeClient


class _WS:
    def __init__(self):
        self.sent = []

    async def send(self, raw):
        self.sent.append(raw)


def _frame(file_id, data):
    return P.FILE_FRAME_MAGIC + file_id.encode() + data


# ── protocol / server ──

def test_limits_and_meta():
    assert P.MAX_FILE_BYTES == 20 * 1024 * 1024
    assert P.WS_MAX_SIZE > P.MAX_FILE_BYTES
    assert "max_file_size" in P.MetaMsg.__dataclass_fields__
    assert "attachments" in P.ChatMsg.__dataclass_fields__
    src = inspect.getsource(Gateway.start) if hasattr(Gateway, "start") else inspect.getsource(Gateway)
    assert "max_size=AUTH_MAX_SIZE" in inspect.getsource(Gateway.start)
    assert "proto.max_message_size = WS_MAX_SIZE" in inspect.getsource(Gateway)
    assert "max_file_size=MAX_FILE_BYTES" in inspect.getsource(Gateway._send_meta)


def test_store_upload():
    node = NodeConnection(ws=None, node_id="n", display_name="n")
    fid = "a" * 32
    assert node.store_upload(_frame(fid, b"hello"))
    assert node._uploads[fid] == b"hello"
    assert not node.store_upload(P.FILE_FRAME_MAGIC + b"short")
    for i in range(10):
        node.store_upload(_frame(f"{i:032d}", b"x"))
    assert len(node._uploads) == 8


def test_message_loop_takes_binary_frames():
    src = inspect.getsource(Gateway._handle_connection)
    assert "isinstance(raw_msg, bytes) and raw_msg.startswith(FILE_FRAME_MAGIC)" in src
    assert "node.store_upload(raw_msg)" in src


def _gw(tmp_path):
    gw = Gateway.__new__(Gateway)
    gw.agent = type("A", (), {"workspace_uploads": str(tmp_path)})()
    return gw


def test_attachment_metadata_image_and_document(tmp_path):
    gw = _gw(tmp_path)
    node = NodeConnection(ws=None, node_id="n", display_name="n")
    node._uploads = {"1" * 32: b"PNGDATA", "2" * 32: b"%PDF-1.4", "3" * 32: b"%PDF-2"}
    meta, notes = gw._attachment_metadata(node, [
        {"id": "1" * 32, "name": "ss.png", "mime": "image/png", "kind": "image", "path": ""},
        {"id": "2" * 32, "name": "lap.pdf", "mime": "application/pdf", "kind": "document",
         "path": "/home/riyo/lap.pdf"},
        {"id": "3" * 32, "name": "b.pdf", "mime": "application/pdf", "kind": "document", "path": "/x/b.pdf"},
        {"id": "9" * 32, "name": "lost.png", "mime": "image/png", "kind": "image", "path": ""},
    ])
    assert base64.b64decode(meta["image"]["base64"]) == b"PNGDATA"
    assert meta["image"]["mime_type"] == "image/png" and os.path.isfile(meta["image"]["path"])
    doc = meta["document"]
    assert doc["filename"] == "lap.pdf" and base64.b64decode(doc["base64"]) == b"%PDF-1.4"
    assert open(doc["path"], "rb").read() == b"%PDF-1.4"
    assert notes[0].startswith("[Attachment: ss.png (image/png, 1 KB), pasted from the clipboard, saved at: ")
    assert "on the user's machine at /home/riyo/lap.pdf" in notes[1]
    assert notes[2].startswith("[Attachment: b.pdf (application/pdf, 1 KB), on the user's machine at /x/b.pdf")
    assert notes[3] == "[Attachment missing: lost.png did not arrive]"
    assert node._uploads == {}


def test_attachment_metadata_several_images(tmp_path):
    gw = _gw(tmp_path)
    node = NodeConnection(ws=None, node_id="n", display_name="n")
    node._uploads = {"1" * 32: b"a", "2" * 32: b"b"}
    meta, _ = gw._attachment_metadata(node, [
        {"id": "1" * 32, "name": "a.png", "mime": "image/png", "kind": "image"},
        {"id": "2" * 32, "name": "b.png", "mime": "image/png", "kind": "image"}])
    assert "image" not in meta and len(meta["images"]) == 2


def test_chat_passes_metadata_and_notes():
    src = inspect.getsource(Gateway._handle_chat)
    assert 'self._attachment_metadata(node, msg.get("attachments") or [],' in src
    assert "extra_metadata=extra_meta" in src
    from syne.gateway import conversation_remote as cr
    assert "**(extra_metadata or {})" in inspect.getsource(cr.handle_remote_message)


# ── client ──

def test_client_sends_frames_then_message():
    async def run():
        c = NodeClient({"token": "t", "gateway": "ws://x", "node_id": "n"})
        c._ws = _WS()
        c._response_done.set = c._response_done.set   # unchanged
        task = asyncio.create_task(c.send_message("lihat [Image #1]", cwd="/w", attachments=[
            {"name": "a.png", "mime": "image/png", "kind": "image", "path": "", "data": b"IMG"}]))
        await asyncio.sleep(0)
        c._response_done.set()
        await task
        return c._ws.sent
    sent = asyncio.run(run())
    assert isinstance(sent[0], bytes) and sent[0].startswith(P.FILE_FRAME_MAGIC) and sent[0].endswith(b"IMG")
    msg = json.loads(sent[1])
    ref = msg["attachments"][0]
    assert sent[0][len(P.FILE_FRAME_MAGIC):len(P.FILE_FRAME_MAGIC) + 32].decode() == ref["id"]
    assert ref["kind"] == "image" and ref["size"] == 3 and msg["text"] == "lihat [Image #1]"


def test_client_max_file_size():
    c = NodeClient({"token": "t", "gateway": "ws://x", "node_id": "n"})
    assert c.max_file_size == 0
    c.server_meta = {"max_file_size": P.MAX_FILE_BYTES}
    assert c.max_file_size == P.MAX_FILE_BYTES


def test_real_websocket_carries_20mb_frame():
    """The websockets library with our limits takes a full 20 MB file."""
    import websockets
    got = {}

    async def handler(ws):
        raw = await ws.recv()
        got["n"] = len(raw)
        await ws.send("ok")

    async def run():
        async with websockets.serve(handler, "127.0.0.1", 0, max_size=P.WS_MAX_SIZE) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}", max_size=P.WS_MAX_SIZE) as ws:
                await ws.send(_frame("f" * 32, b"\0" * P.MAX_FILE_BYTES))
                return await ws.recv()
    assert asyncio.run(run()) == "ok"
    assert got["n"] == len(P.FILE_FRAME_MAGIC) + 32 + P.MAX_FILE_BYTES


# ── CLI ──

PIL = pytest.importorskip("PIL")


def _png(w, h, noise=False):
    from PIL import Image
    im = Image.frombytes("RGB", (w, h), os.urandom(w * h * 3)) if noise else Image.new("RGB", (w, h), "white")
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def test_prepare_image_small_unchanged():
    data = _png(100, 50)
    out, mime, note = C._prepare_image(data, "image/png")
    assert out == data and mime == "image/png" and note == ""


def test_prepare_image_too_many_pixels():
    out, mime, note = C._prepare_image(_png(8100, 20), "image/png")
    from PIL import Image
    assert Image.open(io.BytesIO(out)).size[0] == 8000 and "8100x20 → 8000x19" in note


def test_prepare_image_over_7_5_mb():
    data = _png(1800, 1800, noise=True)      # ~9.7 MB of noise, does not compress
    assert len(data) > C._IMAGE_SEND_MAX
    out, mime, note = C._prepare_image(data, "image/png")
    assert 0 < len(out) <= C._IMAGE_SEND_MAX and note.startswith("made smaller: 1800x1800 →")


def test_file_attachments_images_and_documents(tmp_path, monkeypatch):
    (tmp_path / "ss.png").write_bytes(_png(10, 10))
    (tmp_path / "lap.pdf").write_bytes(b"%PDF-1.4 x")
    (tmp_path / "b.docx").write_bytes(b"PK docx")
    (tmp_path / "my shot.png").write_bytes(_png(5, 5))
    monkeypatch.setattr(C, "_pasted_images", [(_png(3, 3), "image/png")])
    text = 'cek [Image #1] dan @ss.png @lap.pdf @b.docx @"my shot.png"'
    blocks, notes, files = C._file_attachments(text, str(tmp_path), P.MAX_FILE_BYTES)
    assert blocks == ""
    kinds = [(f["name"], f["kind"]) for f in files]
    assert kinds == [("pasted-image-1.png", "image"), ("ss.png", "image"), ("lap.pdf", "document"),
                     ("b.docx", "document"), ("my shot.png", "image")]
    assert files[2]["path"] == str(tmp_path / "lap.pdf") and files[2]["mime"] == "application/pdf"
    assert len(files) == 5   # v1.25.16: no one-document limit


def test_file_attachments_old_server_and_too_large(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF" + b"x" * 100)
    _, notes, files = C._file_attachments("@a.pdf", str(tmp_path), 0)
    assert files == [] and "server is too old for files" in notes[0]
    _, notes, files = C._file_attachments("@a.pdf", str(tmp_path), 50)
    assert files == [] and "too large" in notes[0]


def test_clipboard_paste_image_and_files(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "_remote_cli", True)
    monkeypatch.setattr(C, "_pasted_images", [])
    monkeypatch.setattr(C, "_clipboard_types", lambda: (["TARGETS", "image/png"], "xclip"))
    monkeypatch.setattr(C, "_clipboard_get", lambda tool, mime: b"PNG")
    assert C._clipboard_paste() == "[Image #1]"
    assert C._clipboard_paste() == "[Image #2]"
    assert C._pasted_images == [(b"PNG", "image/png"), (b"PNG", "image/png")]
    f = tmp_path / "doc one.pdf"
    f.write_bytes(b"%PDF")
    monkeypatch.setattr(C, "_clipboard_types", lambda: (["text/uri-list"], "xclip"))
    monkeypatch.setattr(C, "_clipboard_get", lambda tool, mime: f"file://{str(f).replace(' ', '%20')}\n".encode())
    assert C._clipboard_paste() == f'@"{C._short_path(str(f))}"'


def test_clipboard_paste_text_outside_node(monkeypatch):
    monkeypatch.setattr(C, "_remote_cli", False)
    monkeypatch.setattr(C, "_clipboard_text", lambda: "halo")
    assert C._clipboard_paste() == "halo"


def test_dragged_path_becomes_mention(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "_remote_cli", True)
    f = tmp_path / "Screenshot 1.png"
    f.write_bytes(b"x")
    short = C._short_path(str(f))
    assert C._paste_paths_as_mentions(f"'{f}'") == f'@"{short}" '
    assert C._paste_paths_as_mentions(str(f).replace(" ", "\\ ")) == f'@"{short}" '
    assert C._paste_paths_as_mentions(f"file://{str(f).replace(' ', '%20')}") == f'@"{short}"'
    assert C._paste_paths_as_mentions("teks biasa") == "teks biasa"
    monkeypatch.setattr(C, "_remote_cli", False)
    assert C._paste_paths_as_mentions(str(f)) == str(f)


def test_history_hides_server_notes():
    stored = "[Attachment: ss.png (image/png, 1 KB), pasted from the clipboard]\n\nlihat [Image #1]"
    assert C._strip_attachments(stored) == "lihat [Image #1]"


def test_send_uses_files_and_resets_images():
    src = inspect.getsource(C.run_cli)
    assert "_file_attachments(user_input, cwd, node_client.max_file_size," in src
    assert "_pasted_images.clear()" in src
    assert "attachments=files" in src
