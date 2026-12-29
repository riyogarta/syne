"""v1.25.51 (Riyo, 29 Dec 2026): chess picture wider on WhatsApp.

WhatsApp showed the square picture in a landscape bubble and cut off the top
and bottom. Platforms in _WIDE_PLATFORMS get a canvas WIDE_RATIO x its height;
Telegram and the rest keep the square.
"""

import pytest

chess = pytest.importorskip("chess")
pytest.importorskip("PIL")
from PIL import Image

import syne.abilities.chess as C


def _size(tmp_path, platform):
    tok = C._platform.set(platform)
    try:
        path = C.render_board(chess.Board(), str(tmp_path / "b.png"))
    finally:
        C._platform.reset(tok)
    return Image.open(path).size


def test_telegram_stays_square(tmp_path):
    w, h = _size(tmp_path, "telegram")
    assert w == h


def test_unknown_platform_square(tmp_path):
    w, h = _size(tmp_path, "")
    assert w == h


def test_whatsapp_square_since_1_25_53(tmp_path):
    w, h = _size(tmp_path, "whatsapp")
    assert w == h


def test_wide_on_request(tmp_path):
    from PIL import Image
    path = C.render_board(chess.Board(), str(tmp_path / "w.png"), wide=True)
    w, h = Image.open(path).size
    assert w == round(h * C.WIDE_RATIO)


def test_platform_of():
    class Inb:
        platform = "WhatsApp"

    class Conv:
        def _inb(self):
            return Inb()

    assert C._platform_of(Conv()) == "whatsapp"
    assert C._platform_of(None) == ""
