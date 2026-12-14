"""Authentication for Syne Gateway remote nodes.

v1.24.30: a node token works like an API key. It is stored as is (no hash),
can be shown again in /nodes, never expires and may be used on several
machines at once. Revoking the node cuts every machine that uses it; a
revoked node can be activated again with the same token. The one-time
pairing step (pairing_tokens, 5 minutes) is gone.
"""

from __future__ import annotations

import logging
import re
import secrets
import uuid
from typing import Optional

from syne.db.connection import get_connection

logger = logging.getLogger("syne.gateway.auth")


async def ensure_paired_nodes_table():
    """Create / migrate the paired_nodes table."""
    async with get_connection() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS paired_nodes (
                id SERIAL PRIMARY KEY,
                node_id VARCHAR(100) UNIQUE NOT NULL,
                display_name VARCHAR(100) NOT NULL,
                token TEXT,
                platform VARCHAR(30) DEFAULT 'linux',
                model VARCHAR(100) DEFAULT '',
                active BOOLEAN DEFAULT true,
                last_seen TIMESTAMPTZ,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                updated_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        for ddl in (
            "ALTER TABLE paired_nodes ADD COLUMN model VARCHAR(100) DEFAULT ''",
            "ALTER TABLE paired_nodes ADD COLUMN token TEXT",
        ):
            await conn.execute(f"""
                DO $$ BEGIN
                    {ddl};
                EXCEPTION WHEN duplicate_column THEN NULL;
                END $$;
            """)
        # v1.24.30: the hashed token is no longer written. A node paired
        # before has no plain token and must get a new one in /nodes.
        await conn.execute("""
            DO $$ BEGIN
                ALTER TABLE paired_nodes ALTER COLUMN token_hash DROP NOT NULL;
            EXCEPTION WHEN undefined_column THEN NULL;
            END $$;
        """)
        await conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS paired_nodes_token_uniq "
            "ON paired_nodes (token) WHERE token IS NOT NULL"
        )
        await conn.execute("DROP TABLE IF EXISTS pairing_tokens")


def _make_node_id(display_name: str) -> str:
    """Short id: it goes into Telegram button data (64 bytes max, v1.24.22)."""
    base = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(display_name)).strip("-")[:24] or "node"
    return f"{base}-{uuid.uuid4().hex[:8]}"


async def create_node(display_name: str) -> dict:
    """Create a node and its token. Returns {node_id, display_name, token}.

    Raises ValueError when the name is empty or already used by a node
    (active or revoked: revoked nodes stay listed and can be activated).
    """
    display_name = (display_name or "").strip()
    if not display_name:
        raise ValueError("Node name is required.")
    token = secrets.token_urlsafe(32)
    node_id = _make_node_id(display_name)
    async with get_connection() as conn:
        taken = await conn.fetchrow(
            "SELECT id FROM paired_nodes WHERE display_name = $1", display_name,
        )
        if taken:
            raise ValueError(f"Node name '{display_name}' is already in use. Choose a different name.")
        await conn.execute(
            "INSERT INTO paired_nodes (node_id, display_name, token, active) VALUES ($1, $2, $3, true)",
            node_id, display_name, token,
        )
    logger.info(f"Node created: {node_id} ({display_name})")
    return {"node_id": node_id, "display_name": display_name, "token": token}


async def verify_node_token(token: str, platform: str = "") -> Optional[dict]:
    """Find the active node that owns this token and mark it seen.

    Returns {node_id, display_name} or None. The token alone identifies the
    node, so the same token works on any number of machines.
    """
    if not token:
        return None
    async with get_connection() as conn:
        row = await conn.fetchrow(
            """
            UPDATE paired_nodes
            SET last_seen = NOW(),
                platform = COALESCE(NULLIF($2, ''), platform)
            WHERE token = $1 AND active = true
            RETURNING node_id, display_name
            """,
            token, platform,
        )
        return dict(row) if row else None


async def get_node_token(node_id: str) -> Optional[str]:
    """The node's token, to show it again in /nodes."""
    async with get_connection() as conn:
        return await conn.fetchval("SELECT token FROM paired_nodes WHERE node_id = $1", node_id)


async def regenerate_node_token(node_id: str) -> Optional[str]:
    """Replace the token. Every machine using the old one stops connecting."""
    token = secrets.token_urlsafe(32)
    async with get_connection() as conn:
        result = await conn.execute(
            "UPDATE paired_nodes SET token = $1, updated_at = NOW() WHERE node_id = $2",
            token, node_id,
        )
    return token if result != "UPDATE 0" else None


async def list_nodes() -> list[dict]:
    """List all nodes, active and revoked."""
    async with get_connection() as conn:
        rows = await conn.fetch(
            """
            SELECT node_id, display_name, platform, active, last_seen, created_at,
                   COALESCE(model, '') as model, (token IS NOT NULL) as has_token
            FROM paired_nodes
            ORDER BY created_at
            """
        )
        return [dict(r) for r in rows]


async def revoke_node(node_id: str) -> bool:
    """Revoke a node (active=false). It stays listed and can be activated again."""
    async with get_connection() as conn:
        result = await conn.execute(
            "UPDATE paired_nodes SET active = false, updated_at = NOW() WHERE node_id = $1",
            node_id,
        )
        return result != "UPDATE 0"


async def activate_node(node_id: str) -> bool:
    """Activate a revoked node again; its token works again."""
    async with get_connection() as conn:
        result = await conn.execute(
            "UPDATE paired_nodes SET active = true, updated_at = NOW() WHERE node_id = $1",
            node_id,
        )
        return result != "UPDATE 0"


async def delete_node(node_id: str) -> bool:
    """Delete a node for good, with its user row, sessions, messages and memories."""
    async with get_connection() as conn:
        async with conn.transaction():
            uid = await conn.fetchval(
                "SELECT id FROM users WHERE platform = 'node' AND platform_id = $1",
                f"node:{node_id}",
            )
            if uid is not None:
                sids = [r["id"] for r in await conn.fetch(
                    "SELECT id FROM sessions WHERE user_id = $1", uid)]
                if sids:
                    await conn.execute(
                        "DELETE FROM subagent_runs WHERE parent_session_id = ANY($1::int[])", sids)
                    # messages go with their session (ON DELETE CASCADE)
                    await conn.execute("DELETE FROM sessions WHERE id = ANY($1::int[])", sids)
                await conn.execute("DELETE FROM memory WHERE user_id = $1", uid)
                await conn.execute("DELETE FROM users WHERE id = $1", uid)
            result = await conn.execute("DELETE FROM paired_nodes WHERE node_id = $1", node_id)
        return result != "DELETE 0"


async def update_node_display_name(node_id: str, new_name: str) -> bool:
    """Update a node's display name (alias).

    The node's own users row (platform "node", v1.24.21) is renamed in the
    same transaction (v1.24.23), so the conversation shows the new name.
    """
    async with get_connection() as conn:
        async with conn.transaction():
            result = await conn.execute(
                "UPDATE paired_nodes SET display_name = $1, updated_at = NOW() WHERE node_id = $2",
                new_name, node_id,
            )
            if result == "UPDATE 0":
                return False
            await conn.execute(
                "UPDATE users SET name = $1, display_name = $1 "
                "WHERE platform = 'node' AND platform_id = $2",
                new_name, f"node:{node_id}",
            )
        return True


async def get_node(node_id: str) -> Optional[dict]:
    """Get a single node by node_id."""
    async with get_connection() as conn:
        row = await conn.fetchrow(
            "SELECT node_id, display_name, platform, active, last_seen, created_at, "
            "COALESCE(model, '') as model, (token IS NOT NULL) as has_token "
            "FROM paired_nodes WHERE node_id = $1",
            node_id,
        )
        return dict(row) if row else None


async def update_node_model(node_id: str, model_key: str) -> bool:
    """Update a node's model override. Empty string = use default."""
    async with get_connection() as conn:
        result = await conn.execute(
            "UPDATE paired_nodes SET model = $1, updated_at = NOW() WHERE node_id = $2",
            model_key, node_id,
        )
        return result != "UPDATE 0"
