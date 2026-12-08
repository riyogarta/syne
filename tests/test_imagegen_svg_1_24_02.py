"""v1.24.02: chat-only models (Claude, ...) draw SVG, rendered to PNG."""
import asyncio
from types import SimpleNamespace

import pytest

from syne.abilities import image_gen as G

SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50">'
       '<rect width="100" height="50" fill="#2a7"/></svg>')


def test_extract_svg_from_fenced_answer():
    text = "Here you go:\n```svg\n" + SVG + "\n```\nEnjoy"
    assert G.extract_svg(text) == SVG


def test_extract_svg_none():
    assert G.extract_svg("I cannot draw images.") == ""
    assert G.extract_svg("<svg viewBox='0 0 1 1'>unterminated") == ""


def _provider(answer):
    async def chat(messages, **kw):
        chat.prompt = messages[0].content
        return SimpleNamespace(content=answer)
    return SimpleNamespace(chat=chat), chat


def test_gen_chat_text_is_error():
    prov, _ = _provider("Sorry, I can only write text.")
    out = asyncio.run(G.ImageGenAbility()._gen_chat("cat", prov, "m", "Claude"))
    assert out == {"success": False, "error": "Claude returned no image: Sorry, I can only write text."}


def test_gen_chat_svg_rendered(monkeypatch):
    seen = {}
    async def fake_render(svg, width=G.SVG_RENDER_WIDTH):
        seen["svg"] = svg
        return b"PNG"
    monkeypatch.setattr(G, "render_svg_png", fake_render)
    prov, chat = _provider("```\n" + SVG + "\n```")
    out = asyncio.run(G.ImageGenAbility()._gen_chat("a cat", prov, "m", "Claude"))
    assert out == b"PNG" and seen["svg"] == SVG
    assert "a cat" in chat.prompt and "SVG" in chat.prompt


def test_gen_chat_render_error(monkeypatch):
    async def boom(svg, width=G.SVG_RENDER_WIDTH):
        raise ValueError("SVG has no visible size")
    monkeypatch.setattr(G, "render_svg_png", boom)
    prov, _ = _provider(SVG)
    out = asyncio.run(G.ImageGenAbility()._gen_chat("cat", prov, "m", "Claude"))
    assert out["success"] is False and "rendering failed" in out["error"]


def test_render_real_chromium():
    pytest.importorskip("playwright")
    try:
        png = asyncio.run(G.render_svg_png(SVG))
    except Exception as e:  # no Chromium on this machine
        pytest.skip(f"chromium unavailable: {e}")
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    from io import BytesIO
    from PIL import Image
    img = Image.open(BytesIO(png))
    assert img.size == (1024, 512)
    assert img.getpixel((10, 10))[:3] == (0x22, 0xaa, 0x77)
