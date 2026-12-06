import asyncio
import base64

import fitz

from syne.abilities.pdf import PdfAbility


def _blank_pdf_b64() -> str:
    doc = fitz.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return base64.b64encode(data).decode()


def test_read_from_base64_sends_scanned_page_to_vision(monkeypatch):
    ab = PdfAbility()
    calls = []

    async def fake_vision(doc, jobs):
        calls.append(jobs)
        return {0: "TEKS HASIL OCR"}

    monkeypatch.setattr(ab, "_describe_pages_via_vision", fake_vision)
    out = asyncio.run(ab.execute(
        {"action": "read_from_base64", "pdf_base64": _blank_pdf_b64(), "filename": "scan.pdf"},
        {},
    ))
    assert out["success"]
    assert calls == [[(0, "image")]]
    assert "TEKS HASIL OCR" in out["result"]["text"]
    assert out["result"]["page_count"] == 1
