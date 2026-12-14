"""v1.24.19: stricter reply marker, no identity-emoji sign-off (Riyo, 14 Dec 2026)."""
import pytest

from syne.communication.outbound import strip_trailing_emoji

CRAB = "\U0001F980"


@pytest.mark.parametrize("text,expected", [
    (f"Masuk, Pak Riyo. {CRAB}", "Masuk, Pak Riyo."),
    (f"Oke {CRAB}{CRAB}\n", "Oke"),
    (f"Baris satu\n\n{CRAB}", "Baris satu"),
    (CRAB, CRAB),                      # emoji-only answer is kept
    (f"{CRAB} di depan tetap", f"{CRAB} di depan tetap"),
    ("tanpa emoji", "tanpa emoji"),
    ("", ""),
])
def test_strip_trailing_emoji(text, expected):
    assert strip_trailing_emoji(text, CRAB) == expected


def test_strip_trailing_emoji_no_identity():
    assert strip_trailing_emoji(f"x {CRAB}", "") == f"x {CRAB}"


def _wa():
    return pytest.importorskip("syne.communication.whatsapp").WhatsAppChannel


M3 = CRAB * 3


@pytest.mark.parametrize("text,expected", [
    (f"{M3}\n\nisi balasan", True),
    (M3, True),
    (f"{CRAB}\n\nisi lama", False),          # old single marker: DB path
    (f"{CRAB} lucu banget", False),
    (f"{M3} lucu banget", False),
    (f"{M3}\nlangsung isi", False),
    ("pesan biasa", False),
    ("", False),
])
def test_starts_with_marker(text, expected):
    assert _wa()._starts_with_marker(text, M3) is expected


@pytest.mark.parametrize("text,expected", [
    (f"{M3}\n\nisi", "isi"),
    (f"{CRAB}\n\nisi lama", "isi lama"),
    (f"{CRAB} bukan marker", f"{CRAB} bukan marker"),
    ("biasa", "biasa"),
])
def test_strip_marker_line(text, expected):
    assert _wa()._strip_marker_line(text, CRAB) == expected


async def test_reply_marker_is_tripled(monkeypatch):
    W = _wa()
    ch = W.__new__(W)

    async def prefix():
        return CRAB
    monkeypatch.setattr(ch, "_reply_prefix", prefix)
    assert await ch._reply_marker() == M3


async def test_reply_to_bot_falls_back_to_db(monkeypatch):
    W = _wa()
    from syne import sent_ids
    ch = W.__new__(W)
    ch._sent_ids = set()

    async def marker():
        return M3
    monkeypatch.setattr(ch, "_reply_marker", marker)

    async def found(platform, chat, mid):
        return "isi" if mid == "OLD1" else None
    monkeypatch.setattr(sent_ids, "lookup_sent_preview", found)

    assert await ch._is_reply_to_bot("OLD1", f"{CRAB}\n\nisi", "x@g.us") is True
    assert await ch._is_reply_to_bot("NOPE", f"{CRAB} halo", "x@g.us") is False
