"""v1.25.53 (Riyo, 29 Dec 2026): WhatsApp images carry width/height.

Without them WhatsApp drew a default landscape bubble and cropped the chess
board. _send_file now builds the image message itself and fills the size.
"""

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("neonize")
from PIL import Image

import syne.communication.whatsapp as W


def test_image_size(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (720, 500)).save(p)
    assert W._image_size(str(p)) == (720, 500)
    assert W._image_size(str(tmp_path / "missing.png")) is None


def test_send_file_sets_size(tmp_path):
    p = tmp_path / "b.png"
    Image.new("RGB", (720, 720)).save(p)
    sent = {}

    class Client:
        async def build_image_message(self, file, caption=None):
            return SimpleNamespace(imageMessage=SimpleNamespace(width=0, height=0))

        async def send_message(self, to, msg):
            sent["msg"] = msg
            return SimpleNamespace(ID="X1")

    ch = W.WhatsAppChannel.__new__(W.WhatsAppChannel)
    ch.client = Client()
    ch._mark_sent = lambda resp: None
    rid = asyncio.run(ch._send_file("jid", str(p), "cap"))
    assert rid == "X1"
    im = sent["msg"].imageMessage
    assert (im.width, im.height) == (720, 720)
