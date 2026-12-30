"""v1.25.63: WA proxy reads photos from the other side (Riyo, 30 Dec 2026)."""

import asyncio
from types import SimpleNamespace

from syne.abilities.base import AbilityError
from syne.communication import wa_proxy as wp


class _Vision:
    def __init__(self, out=None, exc=None):
        self.out, self.exc, self.calls = out, exc, []

    async def pre_process(self, input_type, input_data, user_prompt, config=None):
        self.calls.append((input_type, input_data, user_prompt, config))
        if self.exc:
            raise self.exc
        return self.out


def _channel(vision, enabled=True):
    reg = SimpleNamespace(instance=vision, enabled=enabled, config={"model_key": "m"})
    abilities = SimpleNamespace(get=lambda name: reg if name == "image_analysis" else None)
    return SimpleNamespace(agent=SimpleNamespace(abilities=abilities))


IMG = {"mime_type": "image/png", "base64": "QUJD"}


def test_describe_reads_image():
    v = _Vision(out="Poster emas Antam\n10 gram Rp 22.150.000")
    out = asyncio.run(wp.describe_image(_channel(v), IMG, "promo"))
    assert out == "isi gambar: Poster emas Antam 10 gram Rp 22.150.000"
    t, data, prompt, cfg = v.calls[0]
    assert t == "image" and data == {"base64": "QUJD", "mime_type": "image/png"}
    assert prompt == "promo" and cfg == {"model_key": "m"}


def test_describe_never_raises():
    v = _Vision(exc=AbilityError("image_analysis", "boom"))
    assert asyncio.run(wp.describe_image(_channel(v), IMG)) == "gagal dibaca: AbilityError"
    assert asyncio.run(wp.describe_image(_channel(_Vision(out="")), IMG)) == "gagal dibaca: hasil kosong"
    assert "tidak aktif" in asyncio.run(wp.describe_image(_channel(_Vision(out="x"), enabled=False), IMG))
    assert "tidak aktif" in asyncio.run(wp.describe_image(SimpleNamespace(), IMG))
    assert asyncio.run(wp.describe_image(_channel(_Vision(out="x")), {"error": "gagal diunduh"})) \
        == "gagal dibaca: gagal diunduh"
    assert asyncio.run(wp.describe_image(_channel(_Vision(out="x")), None)) == "gagal dibaca: tidak terunduh"


def test_describe_is_capped():
    out = asyncio.run(wp.describe_image(_channel(_Vision(out="a" * 5000)), IMG))
    assert len(out) == len("isi gambar: ") + wp.IMAGE_NOTE_MAX + 1


def _stored(monkeypatch):
    stored = []

    async def add_message(tid, role, content):
        stored.append((tid, role, content))

    monkeypatch.setattr(wp, "add_message", add_message)
    return stored


def test_inbound_stores_image_content(monkeypatch):
    stored = _stored(monkeypatch)
    task = {"id": 13, "status": "paused"}
    asyncio.run(wp.handle_inbound(_channel(_Vision(out="Poster emas")), task, "x@s.whatsapp.net",
                                  "", "minat?", "image", image=IMG))
    assert stored == [(13, "them", "[mengirim image, isi gambar: Poster emas] minat?")]


def test_inbound_without_image_keeps_old_note(monkeypatch):
    stored = _stored(monkeypatch)
    task = {"id": 13, "status": "paused"}
    asyncio.run(wp.handle_inbound(SimpleNamespace(), task, "x", "", "", "video"))
    assert stored == [(13, "them", "[mengirim video]")]
