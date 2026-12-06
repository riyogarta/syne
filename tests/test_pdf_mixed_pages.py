import asyncio
import base64

import fitz

from syne.abilities import image_analysis as ia_mod
from syne.abilities import pdf as pdf_mod
from syne.abilities.pdf import PdfAbility

TEXT = "Halaman ini berisi teks biasa yang cukup panjang untuk lapisan teks."


def _pdf_b64(image_rect=None) -> str:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 60), TEXT)
    if image_rect is not None:
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 60), False)
        pix.clear_with(200)
        page.insert_image(fitz.Rect(*image_rect), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return base64.b64encode(data).decode()


def _ability(monkeypatch, tmp_path, response, seen):
    async def fake_execute(self, params, context):
        seen.append(params["prompt"])
        return response

    monkeypatch.setattr(ia_mod.ImageAnalysisAbility, "execute", fake_execute)
    monkeypatch.setattr(pdf_mod, "_get_workspace_root", lambda: str(tmp_path))
    ab = PdfAbility()
    ab._VISION_RETRY_DELAY = 0
    return ab


def _upload(ab, b64):
    return asyncio.run(ab.pre_process(
        "document",
        {"base64": b64, "filename": "a.pdf", "mime_type": "application/pdf"},
        "",
    ))


def test_text_page_with_large_image_goes_to_vision(monkeypatch, tmp_path):
    seen = []
    ab = _ability(monkeypatch, tmp_path, {"success": True, "result": "ISI TABEL SCAN"}, seen)
    out = _upload(ab, _pdf_b64((50, 100, 550, 700)))
    assert len(seen) == 1
    assert TEXT in out
    assert "ISI TABEL SCAN" in out
    assert "text+image" in out


def test_small_logo_stays_text_only(monkeypatch, tmp_path):
    seen = []
    ab = _ability(monkeypatch, tmp_path, {"success": True, "result": "x"}, seen)
    out = _upload(ab, _pdf_b64((500, 20, 560, 80)))
    assert seen == []
    assert TEXT in out


def test_plain_text_page_no_vision(monkeypatch, tmp_path):
    seen = []
    ab = _ability(monkeypatch, tmp_path, {"success": True, "result": "x"}, seen)
    out = _upload(ab, _pdf_b64())
    assert seen == []
    assert TEXT in out


def test_mixed_page_vision_failure_keeps_text(monkeypatch, tmp_path):
    seen = []
    ab = _ability(monkeypatch, tmp_path, {"success": False, "error": "HTTP 503: x"}, seen)
    out = _upload(ab, _pdf_b64((50, 100, 550, 700)))
    assert TEXT in out
    assert "Vision failed after retries" in out
