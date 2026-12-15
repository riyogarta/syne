"""Remote conversation handler — bridges node messages to the Syne conversation system.

This module does NOT modify conversation.py. Instead, it:
1. Creates a user/session for the node (platform='node')
2. Injects a tool execution interceptor that routes node-side tools over WebSocket
3. Wires streaming callbacks so LLM output is sent to the node in real time
4. Uses the existing ConversationManager.handle_message() for everything else
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import TYPE_CHECKING, Optional

from ..db.models import create_user, get_user
from .auth import get_node
from ..communication.inbound import InboundContext
from ..llm.provider import StreamCallbacks
from .protocol import NODE_TOOLS, ResponseChunkMsg, StatusMsg, ThinkingChunkMsg, ToolActivityMsg

if TYPE_CHECKING:
    from ..agent import SyneAgent
    from .server import NodeConnection

# Expose _make_chat_id for imports
__all__ = ["handle_remote_message", "handle_remote_message_for_telegram", "_make_chat_id", "_make_tg_chat_id"]

logger = logging.getLogger("syne.gateway.remote")


def _make_chat_id(node_id: str, cwd: str, host: str = "") -> str:
    """Build a per-directory chat ID for node sessions.

    Format: node:<node_id>:<hash_8chars>
    Different directories = different sessions (like syne cli). Since
    v1.24.30 several machines may share one node token, so the machine's
    hostname is part of the hash: the same path on two machines stays two
    sessions. An empty host keeps the old id.
    """
    key = f"{host}\n{cwd}" if host else cwd
    cwd_hash = hashlib.sha256(key.encode()).hexdigest()[:8]
    return f"node:{node_id}:{cwd_hash}"


async def _get_node_user(node_id: str, display_name: str) -> dict:
    """Get or create the user record for a remote node.

    A node is its own user, like a WhatsApp or Discord account (v1.24.21).
    A new node starts as public; the owner sets its level from /nodes. The
    level is read from the database on every message and never forced.
    get_or_create_user is not used: its first-owner heuristics must not
    promote a node.
    """
    platform_id = f"node:{node_id}"
    user = await get_user("node", platform_id)
    if user:
        return user
    return await create_user(
        name=display_name,
        platform="node",
        platform_id=platform_id,
        display_name=display_name,
        access_level="public",
    )


async def handle_remote_message(
    agent: SyneAgent,
    node: "NodeConnection",
    message: str,
    cwd: str,
    extra_metadata: Optional[dict] = None,
) -> str:
    """Handle a chat message from a remote node.

    This is the main entry point from gateway/server.py.
    Routes the message through the standard conversation system,
    with node-side tool execution intercepted via the node's WebSocket.

    Args:
        agent: The SyneAgent instance.
        node: The connected NodeConnection.
        message: User's message text.
        cwd: Current working directory on the node.

    Returns:
        Agent response string.
    """
    if not agent.conversations:
        return "Agent not ready — conversation manager not initialized."

    user = await _get_node_user(node.node_id, node.display_name)
    if user.get("access_level") == "blocked":
        await node.send(ResponseChunkMsg(text="⛔ This node is blocked.", done=False))
        return None
    chat_id = _make_chat_id(node.node_id, cwd, getattr(node, "host", ""))

    # Look up per-node model override
    node_record = await get_node(node.node_id)
    node_model = (node_record or {}).get("model", "") if node_record else ""

    # Build inbound context
    inbound = InboundContext(
        channel="node",
        platform="node",
        chat_type="direct",
        conversation_label=node.display_name,
        chat_id=chat_id,
    )

    # Set up the node tool interceptor on the conversation manager.
    # This tells _execute_single_tool to route NODE_TOOLS to the node.
    # We store it on the manager keyed by chat_id so concurrent nodes don't clash.
    agent.conversations._node_connections[chat_id] = node

    # --- Wire streaming callbacks so LLM output reaches the node in real time ---
    loop = asyncio.get_running_loop()

    def _on_text(delta: str) -> None:
        """Sync callback — schedule async send on the running loop."""
        loop.call_soon_threadsafe(
            loop.create_task,
            node.send(ResponseChunkMsg(text=delta, done=False)),
        )

    def _on_thinking(delta: str) -> None:
        loop.call_soon_threadsafe(
            loop.create_task,
            node.send(ThinkingChunkMsg(text=delta)),
        )

    async def _on_tool_detail(name: str, args: dict, result_preview: str) -> None:
        await node.send(ToolActivityMsg(name=name, args=args, result_preview=result_preview))

    async def _on_tool_start(name: str) -> None:
        """Notify node that a tool is about to run (shows spinner)."""
        await node.send(StatusMsg(message=f"Running {name}..."))

    stream_cbs = StreamCallbacks(on_text=_on_text, on_thinking=_on_thinking)

    # Save previous callbacks so we can restore them after (manager is shared)
    prev_stream = agent.conversations._stream_callbacks
    prev_tool_detail = agent.conversations._tool_detail_callback
    prev_tool = agent.conversations._tool_callback

    agent.conversations.set_stream_callbacks(stream_cbs)
    agent.conversations.set_tool_detail_callback(_on_tool_detail)
    agent.conversations.set_tool_callback(_on_tool_start)

    try:
        response = await agent.conversations.handle_message(
            platform="node",
            chat_id=chat_id,
            user=user,
            message=message,
            message_metadata={
                **(extra_metadata or {}),   # attached image(s) / document (v1.24.49)
                "cwd": cwd,
                "inbound": inbound,
                **({"node_model_override": node_model} if node_model else {}),
            },
        )
        # The first draft was streamed via callbacks. When the checks
        # rewrote or tagged it, send the reply that was actually kept.
        conv = agent.conversations._active.get(f"node:{chat_id}")
        if response and getattr(conv, "_last_reply_revised", False):
            await node.send(ResponseChunkMsg(
                text=f"\n\n[Revised reply (after checks)]\n{response}"))
        return None
    finally:
        # Restore previous callbacks and clean up node connection
        agent.conversations.set_stream_callbacks(prev_stream)
        agent.conversations.set_tool_detail_callback(prev_tool_detail)
        agent.conversations.set_tool_callback(prev_tool)
        agent.conversations._node_connections.pop(chat_id, None)


def _make_tg_chat_id(node_id: str) -> str:
    """Build a chat ID for Telegram remote sessions (no per-directory split)."""
    return f"tgremote:{node_id}"


async def handle_remote_message_for_telegram(
    agent: "SyneAgent",
    node: "NodeConnection",
    message: str,
    cwd: str,
) -> str | None:
    """Handle a remote message initiated from Telegram.

    Like handle_remote_message() but collects the response text instead of
    streaming via WebSocket. Tools still execute on the remote node.
    Uses a separate chat_id (tgremote:) so it never clashes with CLI sessions.

    Returns:
        The agent's response text, or None if empty.
    """
    if not agent.conversations:
        return "Agent not ready — conversation manager not initialized."

    user = await _get_node_user(node.node_id, node.display_name)
    if user.get("access_level") == "blocked":
        return "⛔ This node is blocked."
    chat_id = _make_tg_chat_id(node.node_id)

    # Per-node model override
    node_record = await get_node(node.node_id)
    node_model = (node_record or {}).get("model", "") if node_record else ""

    inbound = InboundContext(
        channel="node",
        platform="node",
        chat_type="direct",
        conversation_label=node.display_name,
        chat_id=chat_id,
    )

    # Set up node tool interceptor (tools route to remote node)
    agent.conversations._node_connections[chat_id] = node

    # No streaming callbacks needed — Telegram sends the full response at once
    prev_stream = agent.conversations._stream_callbacks
    prev_tool_detail = agent.conversations._tool_detail_callback
    prev_tool = agent.conversations._tool_callback

    agent.conversations.set_stream_callbacks(None)
    agent.conversations.set_tool_detail_callback(None)
    agent.conversations.set_tool_callback(None)

    try:
        response = await agent.conversations.handle_message(
            platform="node",
            chat_id=chat_id,
            user=user,
            message=message,
            message_metadata={
                "cwd": cwd,
                "inbound": inbound,
                **({"node_model_override": node_model} if node_model else {}),
            },
        )
        return response
    finally:
        agent.conversations.set_stream_callbacks(prev_stream)
        agent.conversations.set_tool_detail_callback(prev_tool_detail)
        agent.conversations.set_tool_callback(prev_tool)
        agent.conversations._node_connections.pop(chat_id, None)
