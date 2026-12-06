import asyncio
import base64

import fitz
import pytest

from syne.abilities import image_analysis as ia_mod
from syne.abilities import pdf as pdf_mod
from syne.abilities.pdf import PdfAbility


def _blank_pdf_b64() -> str:
    doc = fitz.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return base64.b64encode(data).decode()


def _ability(monkeypatch, tmp_path, responses, seen):
    it = iter(responses)

    async def fake_execute(self, params, context):
        seen.append(params["prompt"])
        return next(it)

    monkeypatch.setattr(ia_mod.ImageAnalysisAbility, "execute", fake_execute)
    monkeypatch.setattr(pdf_mod, "_get_workspace_root", lambda: str(tmp_path))
    ab = PdfAbility()
    ab._VISION_RETRY_DELAY = 0
    return ab


def _read(ab, prompt=""):
    return asyncio.run(ab.execute(
        {"action": "read_from_base64", "pdf_base64": _blank_pdf_b64(),
         "filename": "scan.pdf", "prompt": prompt},
        {},
    ))


def test_scanned_page_goes_to_vision(monkeypatch, tmp_path):
    seen = []
    ab = _ability(monkeypatch, tmp_path, [{"success": True, "result": "TEKS HASIL OCR"}], seen)
    out = _read(ab)
    assert out["success"]
    assert "TEKS HASIL OCR" in out["result"]["text"]
    assert out["result"]["page_count"] == 1


def test_transient_error_is_retried(monkeypatch, tmp_path):
    seen = []
    ab = _ability(monkeypatch, tmp_path, [
        {"success": False, "error": "HTTP 503: Service unavailable"},
        {"success": True, "result": "ISI HALAMAN"},
    ], seen)
    out = _read(ab)
    assert len(seen) == 2
    assert "ISI HALAMAN" in out["result"]["text"]


def test_failed_page_returns_partial_with_saved_image(monkeypatch, tmp_path):
    seen = []
    ab = _ability(monkeypatch, tmp_path, [{"success": False, "error": "HTTP 503: x"}] * 3, seen)
    out = _read(ab)
    assert out["success"]
    text = out["result"]["text"]
    assert len(seen) == 3
    assert "Vision failed after retries" in text
    saved = list(tmp_path.glob("temp/pdfpages_*/page1.png"))
    assert saved and str(saved[0]) in text


def test_permanent_error_not_retried(monkeypatch, tmp_path):
    seen = []
    ab = _ability(monkeypatch, tmp_path, [{"success": False, "error": "Vision model not set."}], seen)
    out = _read(ab)
    assert len(seen) == 1
    assert "Vision failed" in out["result"]["text"]


def test_user_question_reaches_vision_prompt(monkeypatch, tmp_path):
    seen = []
    ab = _ability(monkeypatch, tmp_path, [{"success": True, "result": "x"}], seen)
    _read(ab, prompt="spesifikasi atap")
    assert "spesifikasi atap" in seen[0]
    assert "Do NOT summarize" in seen[0]


def test_upload_path_still_raises_on_failure(monkeypatch, tmp_path):
    seen = []
    ab = _ability(monkeypatch, tmp_path, [{"success": False, "error": "HTTP 503: x"}] * 3, seen)
    with pytest.raises(RuntimeError):
        asyncio.run(ab.pre_process(
            "document",
            {"base64": _blank_pdf_b64(), "filename": "a.pdf", "mime_type": "application/pdf"},
            "",
        ))
