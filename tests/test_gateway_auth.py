"""Tests for syne.gateway.auth — node tokens work like API keys (v1.24.30)."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from unittest.mock import AsyncMock, patch


def _mock(mock_get_conn, conn):
    mock_get_conn.return_value.__aenter__ = AsyncMock(return_value=conn)
    mock_get_conn.return_value.__aexit__ = AsyncMock(return_value=False)


class TestCreateNode:
    @pytest.mark.asyncio
    @patch("syne.gateway.auth.get_connection")
    async def test_stores_plain_token(self, mock_get_conn):
        conn = AsyncMock()
        conn.fetchrow.return_value = None
        _mock(mock_get_conn, conn)
        from syne.gateway.auth import create_node
        rec = await create_node("laptop")
        assert rec["display_name"] == "laptop"
        assert rec["node_id"].startswith("laptop-")
        assert len(rec["token"]) > 20
        sql, *args = conn.execute.call_args[0]
        assert "INSERT INTO paired_nodes" in sql and "token" in sql
        assert rec["token"] in args  # stored as is, no hash

    @pytest.mark.asyncio
    @patch("syne.gateway.auth.get_connection")
    async def test_name_taken(self, mock_get_conn):
        conn = AsyncMock()
        conn.fetchrow.return_value = {"id": 1}
        _mock(mock_get_conn, conn)
        from syne.gateway.auth import create_node
        with pytest.raises(ValueError, match="already in use"):
            await create_node("laptop")

    @pytest.mark.asyncio
    async def test_empty_name(self):
        from syne.gateway.auth import create_node
        with pytest.raises(ValueError):
            await create_node("  ")

    def test_node_id_short_enough_for_buttons(self):
        from syne.gateway.auth import _make_node_id
        nid = _make_node_id("x" * 80)
        assert len(f"nodes:regen_confirm:{nid}".encode()) <= 64


class TestVerifyNodeToken:
    @pytest.mark.asyncio
    @patch("syne.gateway.auth.get_connection")
    async def test_valid(self, mock_get_conn):
        conn = AsyncMock()
        conn.fetchrow.return_value = {"node_id": "lap-1", "display_name": "lap"}
        _mock(mock_get_conn, conn)
        from syne.gateway.auth import verify_node_token
        rec = await verify_node_token("tok", "linux")
        assert rec == {"node_id": "lap-1", "display_name": "lap"}
        sql = conn.fetchrow.call_args[0][0]
        assert "token = $1" in sql and "active = true" in sql

    @pytest.mark.asyncio
    @patch("syne.gateway.auth.get_connection")
    async def test_invalid_or_revoked(self, mock_get_conn):
        conn = AsyncMock()
        conn.fetchrow.return_value = None
        _mock(mock_get_conn, conn)
        from syne.gateway.auth import verify_node_token
        assert await verify_node_token("bad") is None

    @pytest.mark.asyncio
    async def test_empty_token(self):
        from syne.gateway.auth import verify_node_token
        assert await verify_node_token("") is None


class TestTokenShowAndRegenerate:
    @pytest.mark.asyncio
    @patch("syne.gateway.auth.get_connection")
    async def test_show(self, mock_get_conn):
        conn = AsyncMock()
        conn.fetchval.return_value = "tok"
        _mock(mock_get_conn, conn)
        from syne.gateway.auth import get_node_token
        assert await get_node_token("lap-1") == "tok"

    @pytest.mark.asyncio
    @patch("syne.gateway.auth.get_connection")
    async def test_regenerate(self, mock_get_conn):
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 1"
        _mock(mock_get_conn, conn)
        from syne.gateway.auth import regenerate_node_token
        tok = await regenerate_node_token("lap-1")
        assert tok and tok in conn.execute.call_args[0]

    @pytest.mark.asyncio
    @patch("syne.gateway.auth.get_connection")
    async def test_regenerate_unknown(self, mock_get_conn):
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 0"
        _mock(mock_get_conn, conn)
        from syne.gateway.auth import regenerate_node_token
        assert await regenerate_node_token("nope") is None


class TestRevokeActivate:
    @pytest.mark.asyncio
    @patch("syne.gateway.auth.get_connection")
    async def test_revoke_is_soft(self, mock_get_conn):
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 1"
        _mock(mock_get_conn, conn)
        from syne.gateway.auth import revoke_node
        assert await revoke_node("lap-1") is True
        assert "active = false" in conn.execute.call_args[0][0]

    @pytest.mark.asyncio
    @patch("syne.gateway.auth.get_connection")
    async def test_revoke_not_found(self, mock_get_conn):
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 0"
        _mock(mock_get_conn, conn)
        from syne.gateway.auth import revoke_node
        assert await revoke_node("nope") is False

    @pytest.mark.asyncio
    @patch("syne.gateway.auth.get_connection")
    async def test_activate(self, mock_get_conn):
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 1"
        _mock(mock_get_conn, conn)
        from syne.gateway.auth import activate_node
        assert await activate_node("lap-1") is True
        assert "active = true" in conn.execute.call_args[0][0]


class _DelConn:
    """Records SQL; users/sessions lookups return a node user with 2 sessions."""

    def __init__(self, uid=60, delete_result="DELETE 1"):
        self.calls = []
        self.uid = uid
        self.delete_result = delete_result

    def transaction(self):
        @asynccontextmanager
        async def _tx():
            yield
        return _tx()

    async def fetchval(self, sql, *a):
        self.calls.append(sql)
        return self.uid

    async def fetch(self, sql, *a):
        self.calls.append(sql)
        return [{"id": 1}, {"id": 2}]

    async def execute(self, sql, *a):
        self.calls.append(sql)
        return self.delete_result if "paired_nodes" in sql else "DELETE 1"


def _patch_conn(monkeypatch, conn):
    from syne.gateway import auth

    @asynccontextmanager
    async def fake():
        yield conn
    monkeypatch.setattr(auth, "get_connection", fake)
    return auth


def test_delete_removes_user_sessions_memory(monkeypatch):
    conn = _DelConn()
    auth = _patch_conn(monkeypatch, conn)
    assert asyncio.run(auth.delete_node("lap-1")) is True
    joined = "\n".join(conn.calls)
    for part in ("DELETE FROM subagent_runs", "DELETE FROM sessions", "DELETE FROM memory",
                 "DELETE FROM users", "DELETE FROM paired_nodes"):
        assert part in joined
    # children before the users row
    assert joined.index("DELETE FROM sessions") < joined.index("DELETE FROM users")
    assert joined.index("DELETE FROM memory") < joined.index("DELETE FROM users")


def test_delete_node_without_user(monkeypatch):
    conn = _DelConn(uid=None, delete_result="DELETE 0")
    auth = _patch_conn(monkeypatch, conn)
    assert asyncio.run(auth.delete_node("nope")) is False
    assert not any("DELETE FROM users" in c for c in conn.calls)


def test_no_hash_and_no_pairing_tokens():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "syne/gateway/auth.py").read_text()
    assert "hashlib" not in src and "_hash_token" not in src
    assert "DROP TABLE IF EXISTS pairing_tokens" in src
