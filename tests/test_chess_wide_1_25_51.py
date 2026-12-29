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


def test_same_layout_everywhere_since_1_25_56(tmp_path):
    sizes = {p: _size(tmp_path, p) for p in ("telegram", "whatsapp", "", "discord")}
    assert len(set(sizes.values())) == 1
    w, h = sizes["telegram"]
    assert w >= round(h * C.WIDE_RATIO)


def test_whatsapp_landscape_since_1_25_55(tmp_path):
    # a square was still cropped top and bottom on WhatsApp: landscape layout
    # with the panel at the right, the board at full height
    w, h = _size(tmp_path, "whatsapp")
    assert w >= round(h * C.WIDE_RATIO) and h < 620


def test_side_panel_with_analysis(tmp_path):
    b = chess.Board()
    for m in "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5".split():
        b.push_uci(m)
    marks = {"eval": -30, "history": [30, 25, -30], "trend": ("x", (200, 0, 0))}
    path = C.render_board(b, str(tmp_path / "s.png"), marks=marks, wide=True)
    w, h = Image.open(path).size
    sq_path = C.render_board(b, str(tmp_path / "q.png"), marks=marks, wide=False)
    sw, sh = Image.open(sq_path).size
    assert sw == sh and h < sh and w / h >= C.WIDE_RATIO   # panels moved to the side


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


def test_flat_graph_before_two_evaluations(tmp_path):
    # v1.25.57: the graph box and a straight line at 0 from the first picture
    path = C.render_board(chess.Board(), str(tmp_path / "f.png"))
    im = Image.open(path).convert("RGB")
    w, h = im.size
    column = [im.getpixel((w - 150, y)) for y in range(100, h - 80)]
    assert (38, 36, 33) in column                         # the box
    assert sum(1 for c in column if min(c) > 200) >= 1    # the straight line across it


def test_no_eval_bar_and_trend_under_the_graph(tmp_path):
    # v1.25.58: the landscape picture has no bar; same size with or without eval
    b = chess.Board()
    plain = Image.open(C.render_board(b, str(tmp_path / "p.png"))).size
    with_eval = Image.open(C.render_board(b, str(tmp_path / "e.png"), marks={"eval": 250})).size
    assert plain == with_eval
    # the square layout keeps the bar
    sq = Image.open(C.render_board(b, str(tmp_path / "s.png"), marks={"eval": 250}, wide=False))
    sq0 = Image.open(C.render_board(b, str(tmp_path / "s0.png"), wide=False))
    assert sq.size == sq0.size   # padded to a square either way


def test_flat_trend_has_no_equals_sign():
    # v1.25.59: an unchanged evaluation shows just the number, in grey
    game = {"human_color": "white", "evals": [[2, 40], [4, 42]]}
    txt, col = C.trend(game)[1]
    assert txt == "+0.42" and col == (180, 180, 180)


def test_trend_arrow_has_a_space():
    up = C.trend({"human_color": "white", "evals": [[2, 0], [4, 70]]})[1][0]
    down = C.trend({"human_color": "white", "evals": [[2, 70], [4, 0]]})[1][0]
    assert up == "▲ 0.70  +0.70" and down == "▼ 0.70  +0.00"
