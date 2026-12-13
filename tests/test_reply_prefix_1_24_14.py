"""v1.24.14: whatsapp.reply_prefix dropped, marker is identity.emoji (Riyo, 13 Dec 2026)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHELL = "\U0001F41A"


def test_no_reply_prefix_key_left():
    for rel in ("syne/communication/whatsapp.py", "syne/config_guide.py",
                "syne/db/schema.sql", "README.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "whatsapp.reply_prefix" not in text, rel


def test_migration_77_registered():
    from syne.db import migrations as M

    assert (77, M._m77_drop_whatsapp_reply_prefix, "transactional") in M.MIGRATIONS
    assert M.CURRENT_SCHEMA_VERSION == 77


async def test_migration_77_drops_the_key():
    from syne.db import migrations as M

    calls = []

    class Conn:
        async def execute(self, sql, *args):
            calls.append((sql, args))

    await M._m77_drop_whatsapp_reply_prefix(Conn())
    assert calls == [("DELETE FROM config WHERE key = 'whatsapp.reply_prefix'", ())]


def _channel(monkeypatch, identity):
    wa = pytest.importorskip("syne.communication.whatsapp")
    from syne.db import models

    async def no_config(key, default=None):
        raise AssertionError(f"_reply_prefix must not read config ({key})")

    async def fake_get_identity():
        if isinstance(identity, Exception):
            raise identity
        return identity

    monkeypatch.setattr(wa, "get_config", no_config)
    monkeypatch.setattr(models, "get_identity", fake_get_identity)
    return wa.WhatsAppChannel.__new__(wa.WhatsAppChannel)


@pytest.mark.parametrize(
    "identity, expected",
    [
        ({"emoji": SHELL}, SHELL),
        ({"emoji": " " + SHELL + " "}, SHELL),
        ({}, ""),
        ({"emoji": None}, ""),
        ({"emoji": ""}, ""),
        (RuntimeError("db down"), ""),
    ],
)
async def test_reply_prefix(monkeypatch, identity, expected):
    ch = _channel(monkeypatch, identity)
    assert await ch._reply_prefix() == expected
