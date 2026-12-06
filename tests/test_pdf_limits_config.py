import asyncio
import base64

import fitz

from syne.abilities import image_analysis as ia_mod
from syne.abilities import pdf as pdf_mod
from syne.abilities.pdf import PdfAbility


def _blank_pdf_b64(pages=2) -> str:
    doc = fitz.open()
    for _ in range(pages):
        doc.new_page()
    data = doc.tobytes()
    doc.close()
    return base64.b64encode(data).decode()


def _ability(monkeypatch, tmp_path, fake):
    monkeypatch.setattr(ia_mod.ImageAnalysisAbility, "execute", fake)
    monkeypatch.setattr(pdf_mod, "_get_workspace_root", lambda: str(tmp_path))
    ab = PdfAbility()
    ab._VISION_RETRY_DELAY = 0
    return ab


def _read(ab, context=None, pages=2):
    return asyncio.run(ab.execute(
        {"action": "read_from_base64", "pdf_base64": _blank_pdf_b64(pages), "filename": "s.pdf"},
        context or {},
    ))


def test_slow_page_times_out_alone(monkeypatch, tmp_path):
    calls = []

    async def fake(self, params, context):
        calls.append(1)
        if len(calls) == 1:
            await asyncio.sleep(5)
        return {"success": True, "result": "HALAMAN OK"}

    ab = _ability(monkeypatch, tmp_path, fake)
    ab._VISION_PAGE_TIMEOUT = 0.3
    out = _read(ab)
    assert out["success"]
    text = out["result"]["text"]
    assert "HALAMAN OK" in text
    assert "timed out after 0.3s" in text


def test_config_limits_vision_pages(monkeypatch, tmp_path):
    calls = []

    async def fake(self, params, context):
        calls.append(1)
        return {"success": True, "result": "x"}

    ab = _ability(monkeypatch, tmp_path, fake)
    out = _read(ab, {"config": {"vision_max_pages": 1}})
    assert len(calls) == 1
    assert "1 skipped (vision limit 1)" in out["result"]["text"]


def test_config_clamped_and_reset():
    ab = PdfAbility()
    ab._apply_config({"vision_dpi": 5000, "max_pdf_mb": 2, "vision_retries": "abc"})
    assert ab._VISION_DPI == 300
    assert ab._MAX_PDF_BYTES == 2 * 1024 * 1024
    assert ab._VISION_RETRIES == PdfAbility._VISION_RETRIES
    ab._apply_config({})
    assert ab._VISION_DPI == PdfAbility._VISION_DPI
    assert ab._MAX_PDF_BYTES == PdfAbility._MAX_PDF_BYTES


def test_pre_process_uses_registry_config(monkeypatch, tmp_path):
    calls = []

    async def fake(self, params, context):
        calls.append(1)
        return {"success": True, "result": "x"}

    ab = _ability(monkeypatch, tmp_path, fake)
    asyncio.run(ab.pre_process(
        "document",
        {"base64": _blank_pdf_b64(3), "filename": "a.pdf", "mime_type": "application/pdf"},
        "",
        config={"vision_max_pages": 2},
    ))
    assert len(calls) == 2
