"""Remote conversation handler — bridges node messages to the Syne conversation system.

This module does NOT modify conversation.py. Instead, it:
1. Creates a user/session for the node (platform='node')
2. Injects a tool execution interceptor that routes node-side tools over WebSocket
3. Wires streaming callbacks so LLM output is sent to the node in real time
4. Uses the existing ConversationManager.handle_message() for everything else
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import os
from typing import TYPE_CHECKING, Optional

from ..db.models import create_user, get_user
from .auth import get_node
from ..communication.inbound import InboundContext
from ..communication.outbound import extract_all_media
from ..llm.provider import StreamCallbacks
from .protocol import (NODE_TOOLS, FileMsg, ResponseChunkMsg, StatusMsg, ThinkingChunkMsg,
                       ToolActivityMsg)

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


# Largest file sent to a node (v1.24.68): its base64 must fit the node's
# WS_MAX_SIZE (20 MB + 256 KB).
SEND_FILE_MAX = 15 * 1024 * 1024


async def send_file_to_node(node, path: str, workspace: str) -> bool:
    """Send one file of this turn to the node (v1.24.68). Only files inside
    the server workspace go; anything else is refused."""
    name = os.path.basename(path) or "file"
    root = os.path.realpath(workspace) if workspace else ""
    real = os.path.realpath(path)
    if not root or not real.startswith(root + os.sep):
        logger.warning(f"Not sending {path} to node {node.node_id}: outside the workspace")
        return False
    try:
        size = os.path.getsize(real)
        if size > SEND_FILE_MAX:
            await node.send(ResponseChunkMsg(
                text=f"\n\n[File {name} not sent: {size / 1048576:.1f} MB, "
                     f"limit {SEND_FILE_MAX // 1048576} MB]"))
            return False
        with open(real, "rb") as f:
            data = f.read()
    except OSError as e:
        logger.warning(f"Reading {path} for node {node.node_id} failed: {e}")
        await node.send(ResponseChunkMsg(text=f"\n\n[File {name} not sent: {e}]"))
        return False
    await node.send(FileMsg(name=name, size=len(data),
                            data=base64.b64encode(data).decode("ascii")))
    logger.info(f"Sent file to node {node.node_id}: {real} ({len(data)} bytes)")
    return True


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
    server_mode: bool = False,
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
    # /server (v1.25.16): no node is registered, so every tool and ability
    # runs on the server, as from Telegram. A consent held in the other
    # mode is dropped, so a "ya" never runs it in the wrong place.
    _conv0 = agent.conversations._active.get(f"node:{chat_id}")
    if _conv0 is not None and bool(getattr(_conv0, "_node_server_mode", False)) != server_mode:
        try:
            _conv0._clear_pending_consent()
        except Exception:
            pass
    if _conv0 is not None:
        # Recorded before the turn (review 28 Dec 2026): a turn that fails or
        # is cancelled left the old mode, so the next change was missed.
        _conv0._node_server_mode = server_mode
    if not server_mode:
        agent.conversations._node_connections[chat_id] = node
    else:
        agent.conversations._node_connections.pop(chat_id, None)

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

    # Only this chat's turns stream to the node (v1.24.68). The manager-wide
    # slots used before reached every chat handled meanwhile.
    agent.conversations.set_session_callbacks(
        "node", chat_id, stream=stream_cbs, tool=_on_tool_start, tool_detail=_on_tool_detail)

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
        # The turn's files (MEDIA: trailers) never stream: send them to the
        # node, which saves them in its folder (v1.24.68).
        text, media = extract_all_media(response or "")
        conv = agent.conversations._active.get(f"node:{chat_id}")
        if conv is not None:
            conv._node_server_mode = server_mode  # a conversation made by this turn
        if text and getattr(conv, "_last_reply_revised", False):
            await node.send(ResponseChunkMsg(
                text=f"\n\n[Revised reply (after checks)]\n{text}"))
        for path in media:
            sent = await send_file_to_node(node, path, getattr(agent, "workspace", ""))
            # v1.24.69: the user's copy is on the node; none stays here
            if sent and getattr(node, "can_run_abilities", False) and not server_mode:
                try:
                    os.remove(path)
                except OSError as e:
                    logger.warning(f"Removing {path} after sending it failed: {e}")
        return None
    finally:
        agent.conversations.clear_session_callbacks("node", chat_id)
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
    # (nothing registered for this chat: no streaming, v1.24.68)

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
        agent.conversations._node_connections.pop(chat_id, None)
