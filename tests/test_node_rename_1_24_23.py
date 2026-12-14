"""v1.24.23: renaming a node also renames its users row."""
import asyncio
from contextlib import asynccontextmanager


class _Conn:
    def __init__(self, first_result):
        self.calls = []
        self.first_result = first_result

    def transaction(self):
        @asynccontextmanager
        async def _tx():
            yield
        return _tx()

    async def execute(self, sql, *args):
        self.calls.append((sql, args))
        return self.first_result if len(self.calls) == 1 else "UPDATE 1"


def _patch(monkeypatch, conn):
    from syne.gateway import auth

    @asynccontextmanager
    async def fake_conn():
        yield conn

    monkeypatch.setattr(auth, "get_connection", fake_conn)
    return auth


def test_rename_updates_users_row(monkeypatch):
    conn = _Conn("UPDATE 1")
    auth = _patch(monkeypatch, conn)
    assert asyncio.run(auth.update_node_display_name("lap-1a2b", "kantor"))
    assert len(conn.calls) == 2
    sql, args = conn.calls[1]
    assert "UPDATE users" in sql and "platform = 'node'" in sql
    assert args == ("kantor", "node:lap-1a2b")


def test_rename_unknown_node_touches_nothing_else(monkeypatch):
    conn = _Conn("UPDATE 0")
    auth = _patch(monkeypatch, conn)
    assert not asyncio.run(auth.update_node_display_name("missing", "x"))
    assert len(conn.calls) == 1
