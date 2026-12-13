"""v1.24.13: WhatsApp reply marker follows identity.emoji (Riyo, 13 Dec 2026)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SNAKE = "\U0001F40D"
SHELL = "\U0001F41A"
_MISSING = object()


def test_channel_has_no_hardcoded_marker():
    src = (ROOT / "syne" / "communication" / "whatsapp.py").read_text(encoding="utf-8")
    assert SNAKE not in src
    assert "\\U0001F40D" not in src
    assert "_DEFAULT_REPLY_PREFIX" not in src


def test_schema_does_not_seed_reply_prefix():
    sql = (ROOT / "syne" / "db" / "schema.sql").read_text(encoding="utf-8")
    assert "'whatsapp.reply_prefix'" not in sql


def test_migration_76_registered():
    from syne.db import migrations as M

    assert (76, M._m76_reply_prefix_follows_identity, "transactional") in M.MIGRATIONS
    assert M.CURRENT_SCHEMA_VERSION == 76


async def test_migration_76_removes_only_the_old_seed():
    from syne.db import migrations as M

    calls = []

    class Conn:
        async def execute(self, sql, *args):
            calls.append((sql, args))

    await M._m76_reply_prefix_follows_identity(Conn())
    assert len(calls) == 1
    sql, args = calls[0]
    assert "DELETE FROM config" in sql
    assert "whatsapp.reply_prefix" in sql
    assert args == ('"' + SNAKE + '"',)


def _channel(monkeypatch, config_value, identity):
    wa = pytest.importorskip("syne.communication.whatsapp")
    from syne.db import models

    async def fake_get_config(key, default=None):
        assert key == "whatsapp.reply_prefix"
        return default if config_value is _MISSING else config_value

    async def fake_get_identity():
        if isinstance(identity, Exception):
            raise identity
        return identity

    monkeypatch.setattr(wa, "get_config", fake_get_config)
    monkeypatch.setattr(models, "get_identity", fake_get_identity)
    return wa.WhatsAppChannel.__new__(wa.WhatsAppChannel)


@pytest.mark.parametrize(
    "config_value, identity, expected",
    [
        (_MISSING, {"emoji": SHELL}, SHELL),
        (None, {"emoji": " " + SHELL + " "}, SHELL),
        ("", {"emoji": SHELL}, ""),
        ("\u2b50", {"emoji": SHELL}, "\u2b50"),
        (_MISSING, {}, ""),
        (_MISSING, {"emoji": None}, ""),
        (_MISSING, RuntimeError("db down"), ""),
    ],
)
async def test_reply_prefix(monkeypatch, config_value, identity, expected):
    ch = _channel(monkeypatch, config_value, identity)
    assert await ch._reply_prefix() == expected
