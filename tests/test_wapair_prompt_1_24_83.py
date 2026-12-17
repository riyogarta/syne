"""v1.24.83: /wapair in English; Pair (code) asks for the number (Riyo 18 Dec 2026)."""
import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

from syne.communication import wa_numbers as wn

SRC = (Path(__file__).resolve().parent.parent
       / "syne/communication/telegram.py").read_text()


def test_looks_like_phone():
    for ok in ("081234567890", "0812-3456-7890", "+62 812 3456 7890",
               " 6281234567890 ", "(0812) 3456 7890"):
        assert wn.looks_like_phone(ok), ok
    for bad in ("", "halo", "0812", "kirim ke 081234567890",
                "081234567890 ya", "1234567890123456789"):
        assert not wn.looks_like_phone(bad), bad


def test_menu_english():
    text, rows = wn.wapair_menu(
        [{"id": 1, "phone": "62811", "is_primary": False, "status": "active"}])
    labels = [t for row in rows for t, _ in row]
    assert "➕ Pair (QR)" in labels and "🔢 Pair (code)" in labels
    assert "⭐ Set primary 62811" in labels and "🗑 Unpair 62811" in labels
    assert "(not connected)" in text


def test_access_messages_english():
    assert "owner and family" in wn.wapair_check("public", "private")
    assert "private chat" in wn.wapair_check("owner", "group")


def test_code_button_waits_for_number():
    assert '"type": "wapair_phone"' in SRC
    assert 'auth_type == "wapair_phone"' in SRC
    assert "/wapair kode" not in SRC
    assert 'in ("kode", "code")' not in SRC


def test_no_indonesian_left_in_wapair_flow():
    start = SRC.index("# ── /wapair: WhatsApp numbers per user")
    end = SRC.index("async def _cmd_wamembers")
    block = SRC[start:end]
    for word in ("Nomor", "Pasang", "Kode", "lepas", "Batal", "Menyiapkan", "Kirim"):
        assert word not in block, word


def test_process_wapair_phone():
    import syne.communication.telegram as tg
    cls = next(c for c in vars(tg).values()
               if isinstance(c, type) and hasattr(c, "_process_wapair_phone"))
    obj = cls.__new__(cls)
    sent, started = [], []

    class Bot:
        async def send_message(self, chat_id, text, **kw):
            sent.append(text)

    async def fake_start(chat_id, db_user, phone=""):
        started.append(phone)

    obj.__dict__.update(app=SimpleNamespace(bot=Bot()), _auth_state={},
                        _wapair_start=fake_start)

    live = {"type": "wapair_phone", "db_user": {"id": 1},
            "expires": time.monotonic() + 60}
    obj._auth_state[7] = dict(live)
    assert asyncio.run(obj._process_wapair_phone(7, 9, "0812-3456-7890", dict(live))) is True
    assert started == ["0812-3456-7890"] and 7 not in obj._auth_state

    assert asyncio.run(obj._process_wapair_phone(7, 9, "halo", dict(live))) is False
    assert "cancelled" in sent[-1] and len(started) == 1

    old = {**live, "expires": time.monotonic() - 1}
    n = len(sent)
    assert asyncio.run(obj._process_wapair_phone(7, 9, "081234567890", old)) is False
    assert len(sent) == n and len(started) == 1
