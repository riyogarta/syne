"""v1.24.13: WhatsApp reply marker follows identity.emoji (Riyo, 13 Dec 2026).

The marker behaviour itself is tested in test_reply_prefix_1_24_14.py, since
v1.24.14 dropped the whatsapp.reply_prefix key.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAKE = "\U0001F40D"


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
