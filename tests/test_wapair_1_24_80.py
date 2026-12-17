"""/wapair: WhatsApp numbers per user (v1.24.80, Riyo 17 Dec 2026)."""

import asyncio
from types import SimpleNamespace

import pytest

from syne.communication import wa_numbers as wn


def test_access_owner_and_family_in_dm_only():
    assert wn.wapair_check("owner", "private") == ""
    assert wn.wapair_check("family", "private") == ""
    assert wn.wapair_check("public", "private")
    assert wn.wapair_check(None, "private")
    assert wn.wapair_check("owner", "group")
    assert wn.wapair_check("family", "supergroup")


def test_menu_lists_numbers_and_buttons():
    nums = [{"id": 1, "phone": "62811", "is_primary": True, "status": "active"},
            {"id": 2, "phone": "62822", "is_primary": False, "status": "disabled"}]
    text, rows = wn.wapair_menu(nums, {1})
    assert "+62811 ⭐ utama (tersambung)" in text
    assert "+62822 (tidak aktif" in text
    data = [d for row in rows for _, d in row]
    assert "wapair:qr" in data and "wapair:code" in data
    assert "wapair:primary:2" in data and "wapair:primary:1" not in data
    assert "wapair:del:1" in data and "wapair:del:2" in data
    assert all(len(d) <= 64 for d in data)   # Telegram callback_data limit


def test_menu_empty():
    text, rows = wn.wapair_menu([])
    assert "Belum ada" in text and rows == [[("➕ Pasang (QR)", "wapair:qr"), ("🔢 Pasang (kode)", "wapair:code")]]


def test_request_code_retries_until_socket_ready():
    pytest.importorskip("neonize")
    from syne.communication.wa_hub import WhatsAppHub

    class Client:
        n = 0

        async def PairPhone(self, phone, show_push_notification):
            Client.n += 1
            if Client.n < 2:
                raise RuntimeError("websocket not connected")
            return "ABCD-EFGH"

    hub = WhatsAppHub.__new__(WhatsAppHub)
    hub.__dict__["_channels"] = {}
    ch = SimpleNamespace(client=Client())
    code, err = asyncio.run(hub.request_code(ch, "628", wait_s=5))
    assert code == "ABCD-EFGH" and err == ""


def test_pending_for():
    pytest.importorskip("neonize")
    from syne.communication.wa_hub import WhatsAppHub
    hub = WhatsAppHub.__new__(WhatsAppHub)
    hub.__dict__.update(_channels={}, _pending=[SimpleNamespace(pair_user={"id": 12})])
    assert hub.pending_for(12) is True
    assert hub.pending_for(1) is False
