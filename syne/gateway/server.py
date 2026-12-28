"""Syne Gateway — WebSocket server for remote node connections.

Embeds into the main Syne process as an asyncio task.
Handles node authentication, message routing, and tool execution bridging.

v1.24.30: a node authenticates with its token alone (API-key style). The
same token may be used on several machines at once, so one node can have
several live connections.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import ssl
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import websockets
from websockets.asyncio.server import ServerConnection

from . import auth
from .protocol import (
    NODE_TOOLS,
    PROTOCOL_VERSION,
    FILE_FRAME_MAGIC,
    FILE_ID_LEN,
    AUTH_MAX_SIZE,
    MAX_FILE_BYTES,
    WS_MAX_SIZE,
    ConnectedMsg,
    ErrorMsg,
    HistoryMsg,
    MetaMsg,
    ResponseChunkMsg,
    ToolRequestMsg,
    decode,
    encode,
)

if TYPE_CHECKING:
    from ..agent import SyneAgent

logger = logging.getLogger("syne.gateway")

# Default port — 8443 is Cloudflare-compatible for proxied WSS
DEFAULT_PORT = 8443


# Longest message text sent with the node CLI history (the rest is marked).
_HISTORY_MAX_CHARS = 8000


# Ids for node chat messages held by reply_wait (nodes send none).
_NODE_MSG_SEQ = __import__("itertools").count(1)


@dataclass
class NodeConnection:
    """Represents a connected remote node."""

    ws: ServerConnection
    node_id: str
    display_name: str
    platform: str = "linux"
    cwd: str = ""
    host: str = ""  # machine hostname (several machines may share a node token)
    can_run_abilities: bool = False  # the node runs abilities itself (v1.24.69)
    can_relay: bool = False  # it asks the server for model/API calls (v1.24.71)
    relay_ctx: object = None  # the ability it runs for us now: what it may ask
    connected_at: float = field(default_factory=lambda: __import__("time").time())
    ip: str = ""  # where the machine connects from (shown in /nodes)
    # Short id of this connection (v1.24.34): tells two machines with the
    # same hostname apart and is what Telegram buttons carry.
    cid: str = field(default_factory=lambda: uuid.uuid4().hex[:6])
    # Pending tool requests: request_id → Future
    _pending_tools: dict[str, asyncio.Future] = field(default_factory=dict)
    # Files received as binary frames, waiting for their message (v1.24.49)
    _uploads: dict[str, bytes] = field(default_factory=dict)

    def store_upload(self, frame: bytes) -> bool:
        """Keep a file frame until the message that names it arrives. At
        most 8 wait at once (the oldest goes)."""
        head = len(FILE_FRAME_MAGIC)
        file_id = frame[head:head + FILE_ID_LEN].decode("ascii", errors="replace")
        data = frame[head + FILE_ID_LEN:]
        if len(file_id) != FILE_ID_LEN or len(data) > MAX_FILE_BYTES:
            return False
        while len(self._uploads) >= 8:
            self._uploads.pop(next(iter(self._uploads)))
        self._uploads[file_id] = data
        return True

    async def send(self, msg) -> None:
        """Send a protocol message to the node."""
        await self.ws.send(encode(msg))

    async def request_tool(self, tool_name: str, args: dict, timeout: float = 120) -> dict:
        """Send a tool execution request to node and wait for result.

        Args:
            tool_name: Name of the tool to execute on node.
            args: Tool arguments.
            timeout: Max seconds to wait for result.

        Returns:
            dict with 'result' (str) and 'success' (bool).

        Raises:
            asyncio.TimeoutError: If node doesn't respond in time.
            ConnectionError: If node disconnects.
        """
        request_id = str(uuid.uuid4())
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending_tools[request_id] = future

        try:
            await self.send(ToolRequestMsg(
                request_id=request_id,
                tool=tool_name,
                args=args,
            ))
            result = await asyncio.wait_for(future, timeout=timeout)
            return result
        except asyncio.TimeoutError:
            logger.warning(f"Tool request timeout: {tool_name} on node {self.node_id}")
            raise
        finally:
            self._pending_tools.pop(request_id, None)

    def resolve_tool(self, request_id: str, result: str, success: bool) -> None:
        """Resolve a pending tool request future."""
        future = self._pending_tools.get(request_id)
        if future and not future.done():
            future.set_result({"result": result, "success": success})


class Gateway:
    """WebSocket gateway server for remote node connections."""

    def __init__(self, agent: SyneAgent, host: str = "0.0.0.0", port: int = DEFAULT_PORT):
        self.agent = agent
        self.host = host
        self.port = port
        self._server = None
        # node_id → live connections, oldest first (one token, many machines)
        self._conns: dict[str, list[NodeConnection]] = {}
        # 5 s reply pause shared by every channel (Riyo, 24 Dec 2026)
        from ..communication.reply_wait import ReplyWait
        self._reply_wait = ReplyWait()

    @property
    def _nodes(self) -> dict[str, NodeConnection]:
        """node_id → most recent live connection (what callers target)."""
        return {nid: lst[-1] for nid, lst in self._conns.items() if lst}

    def connections(self, node_id: str) -> list[NodeConnection]:
        """Every live connection of a node."""
        return list(self._conns.get(node_id, []))

    async def disconnect_node(self, node_id: str) -> int:
        """Close every live connection of a node (revoke / new token)."""
        conns = self.connections(node_id)
        for c in conns:
            try:
                await c.ws.close()
            except Exception:
                pass
        return len(conns)

    async def start(self) -> None:
        """Start the WebSocket server (with TLS if certs are available)."""
        await auth.ensure_paired_nodes_table()

        ssl_context = self._load_ssl_context()
        self._server = await websockets.serve(
            self._handle_connection,
            self.host,
            self.port,
            ssl=ssl_context,
            ping_interval=20,
            ping_timeout=10,
            # Before the node token is checked a message may be at most
            # AUTH_MAX_SIZE (v1.24.61); _allow_large_frames raises it to
            # WS_MAX_SIZE for an authenticated node, whose files come as
            # binary frames up to MAX_FILE_BYTES (v1.24.49).
            max_size=AUTH_MAX_SIZE,
        )
        proto = "wss" if ssl_context else "ws"
        logger.info(f"Gateway WebSocket server started on {proto}://{self.host}:{self.port}")

    @staticmethod
    def _load_ssl_context() -> Optional[ssl.SSLContext]:
        """Load TLS certificates if available. Returns None for plain WS."""
        # Check common cert locations
        cert_paths = [
            ("/etc/ssl/cf-origin.pem", "/etc/ssl/cf-origin-key.pem"),
            (os.path.expanduser("~/.syne/gateway-cert.pem"), os.path.expanduser("~/.syne/gateway-key.pem")),
        ]
        for cert_file, key_file in cert_paths:
            if os.path.exists(cert_file) and os.path.exists(key_file):
                try:
                    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                    ctx.load_cert_chain(cert_file, key_file)
                    logger.info(f"TLS enabled: {cert_file}")
                    return ctx
                except Exception as e:
                    logger.warning(f"Failed to load TLS cert {cert_file}: {e}")
        return None

    async def stop(self) -> None:
        """Stop the WebSocket server."""
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            logger.info("Gateway WebSocket server stopped")

    def _find_node_id(self, name: str) -> Optional[str]:
        """node_id of a connected node given its id or display name."""
        if name in self._conns and self._conns[name]:
            return name
        low = name.lower()
        for nid, lst in self._conns.items():
            if lst and lst[-1].display_name.lower() == low:
                return nid
        return None

    @staticmethod
    def _allow_large_frames(ws) -> None:
        """Raise this connection's message limit from AUTH_MAX_SIZE to
        WS_MAX_SIZE once the node token is valid (v1.24.61). The websockets
        reader reads the limit again for every frame, so it applies to the
        next message."""
        proto = getattr(ws, "protocol", None)
        if proto is not None and hasattr(proto, "max_message_size"):
            proto.max_message_size = WS_MAX_SIZE   # websockets>=16 (pyproject, v1.24.66)
        elif hasattr(ws, "max_size"):   # legacy websockets implementation
            ws.max_size = WS_MAX_SIZE

    @staticmethod
    def _peer_ip(ws) -> str:
        """The machine's address for /nodes. Behind a Cloudflare Tunnel or a
        proxy the socket peer is local, so the forwarded header is used;
        it is display only, never trusted for access."""
        try:
            h = ws.request.headers
            for name in ("CF-Connecting-IP", "X-Forwarded-For", "X-Real-IP"):
                v = h.get(name)
                if v:
                    return v.split(",")[0].strip()[:64]
        except Exception:
            pass
        try:
            return str(ws.remote_address[0])
        except Exception:
            return ""

    def machine_label(self, conn: "NodeConnection") -> str:
        """name@host, how a machine of a node is named (v1.24.32); with
        #<cid> added when another machine of the node has the same
        hostname (v1.24.34)."""
        host = conn.host or "?"
        same = [c for c in self.connections(conn.node_id)
                if (c.host or "?").lower() == host.lower()]
        tag = f"#{conn.cid}" if len(same) > 1 else ""
        return f"{conn.display_name}@{host}{tag}"

    def resolve_node(self, spec: str, prefer: Optional["NodeConnection"] = None
                     ) -> tuple[Optional["NodeConnection"], str]:
        """Pick the machine a call goes to. (connection, "") or (None, error).

        spec is "name", "node_id", "name@host" or "node_id@host" (v1.24.32),
        or "...@host#cid" / "...@#cid" for one exact connection (v1.24.34).
        Several machines may share one node token, so without a host:
          - prefer (the caller's own machine) wins when it belongs to the node;
          - one connected machine is used;
          - several: refused with the list, so a command never lands on a
            machine nobody chose.
        """
        name, _, rest = (spec or "").strip().partition("@")
        host, _, cid = rest.partition("#")
        nid = self._find_node_id(name)
        if not nid:
            return None, (f"Node '{name}' is not connected. Use node_status to see "
                          "connected nodes and machines.")
        conns = self.connections(nid)
        listing = ", ".join(self.machine_label(c) for c in conns)
        if cid:
            match = [c for c in conns if c.cid == cid
                     and (not host or (c.host or "").lower() == host.lower())]
            if match:
                return match[0], ""
            return None, (f"Machine '{rest}' of node '{name}' is no longer connected. "
                          f"Connected: {listing}.")
        if host:
            match = [c for c in conns if (c.host or "").lower() == host.lower()]
            if len(match) == 1:
                return match[0], ""
            if match:
                return None, (f"Node '{name}' has {len(match)} machines named '{host}': "
                              + ", ".join(self.machine_label(c) for c in match)
                              + ". Use the full name with #.")
            return None, (f"Node '{name}' has no machine '{host}' connected. Connected: {listing}.")
        if prefer is not None and prefer in conns:
            return prefer, ""
        if len(conns) == 1:
            return conns[0], ""
        return None, (f"Node '{name}' is connected from {len(conns)} machines: "
                      + ", ".join(self.machine_label(c) for c in conns)
                      + ". Name the machine: node=\"<name>@<host>\".")

    def get_node(self, name_or_id: str) -> Optional[NodeConnection]:
        """Get a connected node by ID or display_name alias."""
        nodes = self._nodes
        # Try exact node_id first
        node = nodes.get(name_or_id)
        if node:
            return node
        # Try alias (display_name)
        for conn in nodes.values():
            if conn.display_name == name_or_id:
                return conn
        return None

    async def _node_level(self, node: NodeConnection) -> str:
        """The node's access level, from its own users row (v1.24.21)."""
        try:
            from ..db.models import get_user as _get_user
            row = await _get_user("node", f"node:{node.node_id}")
            return (row or {}).get("access_level", "public")
        except Exception:
            return "public"

    async def _send_meta(self, node: NodeConnection) -> None:
        """Send server metadata to a node (for CLI header display)."""
        try:
            from ..db.models import get_identity, get_config
            identity = await get_identity()
            models = await get_config("provider.models", [])
            active_key = await get_config("provider.active_model", "")
            tool_count = len(self.agent.tools.list_tools("owner")) if self.agent.tools else 0

            # Check for per-node model override
            node_record = await auth.get_node(node.node_id)
            node_model_key = (node_record or {}).get("model", "")
            effective_key = node_model_key or active_key
            active_entry = next((m for m in models if m.get("key") == effective_key), {})
            model_id = active_entry.get("model_id", effective_key)
            reasoning_visible = active_entry.get("reasoning_visible", False)

            await node.send(MetaMsg(
                agent_name=identity.get("name", "Syne"),
                motto=identity.get("motto", ""),
                model=model_id,
                tool_count=tool_count,
                reasoning_visible=reasoning_visible,
                version=__import__("syne").__version__,
                max_file_size=MAX_FILE_BYTES,
                abilities_on_node=True,
                server_mode=(await self._node_level(node)) == "owner",
            ))
        except Exception as e:
            logger.warning(f"Failed to send meta to {node.node_id}: {e}")

    async def _handle_connection(self, ws: ServerConnection) -> None:
        """Handle a new WebSocket connection."""
        node: Optional[NodeConnection] = None

        try:
            # First message must be 'connect' with the node token
            raw = await asyncio.wait_for(ws.recv(), timeout=30)
            msg = decode(raw)

            if msg.get("type") == "pair":
                # One-time pairing was removed in v1.24.30.
                await ws.send(encode(ErrorMsg(
                    message="Pairing tokens are no longer used: update Syne on this machine "
                            "(syne update) and connect with the node token from /nodes",
                    code="pair_removed",
                )))
                return

            if msg.get("type") != "connect":
                await ws.send(encode(ErrorMsg(message="Expected 'connect' message", code="auth_required")))
                return

            token = msg.get("token", "")
            if not token:
                await ws.send(encode(ErrorMsg(message="Missing token", code="auth_invalid")))
                return

            rec = await auth.verify_node_token(token, msg.get("platform", ""))
            if not rec:
                await ws.send(encode(ErrorMsg(message="Invalid or revoked token", code="auth_failed")))
                return
            node_id = rec["node_id"]
            # Authenticated: from now on files up to MAX_FILE_BYTES may come.
            self._allow_large_frames(ws)

            # Check protocol version
            client_version = msg.get("protocol_version", 0)
            if client_version != PROTOCOL_VERSION:
                logger.warning(
                    f"Protocol version mismatch: server={PROTOCOL_VERSION}, "
                    f"node={client_version} ({node_id}). Node may need updating."
                )

            # Authenticated — register connection. The name comes from the
            # server record (renames in /nodes win over the machine's copy).
            node = NodeConnection(
                ws=ws,
                node_id=node_id,
                display_name=rec["display_name"],
                platform=msg.get("platform", "linux"),
                cwd=msg.get("cwd", ""),
                host=msg.get("host", ""),
                ip=self._peer_ip(ws),
                can_run_abilities=bool(msg.get("can_run_abilities")),
                can_relay=bool(msg.get("can_relay")),
            )
            self._conns.setdefault(node_id, []).append(node)
            logger.info(f"Node connected: {node_id} ({node.display_name}) host={node.host or '?'}")

            # Send connected acknowledgement
            await node.send(ConnectedMsg(session_id=0, display_name=node.display_name, node_id=node_id))

            # Send server metadata for CLI header
            await self._send_meta(node)

            # Message loop
            async for raw_msg in ws:
                if isinstance(raw_msg, bytes) and raw_msg.startswith(FILE_FRAME_MAGIC):
                    if not node.store_upload(raw_msg):
                        logger.warning(f"Node {node_id}: file frame refused (bad id or too large)")
                    continue
                try:
                    msg = decode(raw_msg)
                    await self._handle_node_message(node, msg)
                except json.JSONDecodeError:
                    await node.send(ErrorMsg(message="Invalid JSON", code="parse_error"))
                except Exception as e:
                    logger.error(f"Error handling message from {node_id}: {e}", exc_info=True)
                    await node.send(ErrorMsg(message=str(e), code="internal_error"))

        except asyncio.TimeoutError:
            try:
                await ws.send(encode(ErrorMsg(message="Auth timeout", code="timeout")))
            except Exception:
                pass
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception as e:
            logger.error(f"Connection error: {e}", exc_info=True)
        finally:
            if node:
                lst = self._conns.get(node.node_id, [])
                if node in lst:
                    lst.remove(node)
                if not lst:
                    self._conns.pop(node.node_id, None)
                # Cancel pending tool requests
                for fut in list(node._pending_tools.values()):
                    if not fut.done():
                        fut.set_exception(ConnectionError("Node disconnected"))
                logger.info(f"Node disconnected: {node.node_id} host={node.host or '?'}")

    async def _handle_node_message(self, node: NodeConnection, msg: dict) -> None:
        """Route an incoming message from a connected node.

        IMPORTANT: 'message' (chat) is dispatched as a background task so the
        message loop stays free to receive 'tool_result' messages.  Without
        this, chat processing that invokes node-side tools would deadlock:
        the server awaits the tool result, but the result can't be received
        because the message loop is blocked waiting for chat to finish.
        """
        msg_type = msg.get("type", "")

        if msg_type == "disconnect":
            logger.info(f"Node {node.node_id} sent graceful disconnect")
            await node.ws.close()
        elif msg_type == "message":
            # Run in background so message loop can still receive tool_result
            asyncio.create_task(self._handle_chat(node, msg))
        elif msg_type == "history":
            await self._send_history(node, msg)
        elif msg_type == "record":
            await self._record_command(node, msg)
        elif msg_type == "relay":
            # v1.24.71: a model/API call of the ability running on the node
            asyncio.create_task(self._handle_relay(node, msg))
        elif msg_type == "tool_result":
            node.resolve_tool(
                msg.get("request_id", ""),
                msg.get("result", ""),
                msg.get("success", True),
            )
        else:
            await node.send(ErrorMsg(message=f"Unknown message type: {msg_type}", code="unknown_type"))

    async def _handle_relay(self, node: NodeConnection, msg: dict) -> None:
        from .relay import run_relay
        request_id = str(msg.get("request_id", ""))
        try:
            result = await run_relay(self.agent, node.relay_ctx, str(msg.get("op", "")),
                                     msg.get("args") or {})
        except Exception as e:
            logger.error(f"Relay {msg.get('op')} for {node.node_id} failed: {e}", exc_info=True)
            result = {"success": False, "error": f"{type(e).__name__}: {e}"}
        try:
            await node.ws.send(json.dumps({"type": "relay_result", "request_id": request_id,
                                           "result": result}, default=str))
        except Exception as e:
            logger.warning(f"Relay answer to {node.node_id} not sent: {e}")

    def _attachment_metadata(self, node: NodeConnection, attachments: list,
                             server_mode: bool = False) -> tuple[dict, list[str]]:
        """Files of a node message (v1.24.49) in the form Telegram gives
        them: images as metadata image/images (the model sees them), the
        first PDF/Office file as metadata document (its text is read by the
        pdf/office ability). Each is saved under workspace/uploads like a
        Telegram upload. Returns (metadata, one note line per file); the
        note tells the model the name and where the file is on the node."""
        import base64
        uploads_dir = getattr(self.agent, "workspace_uploads", "") or ""
        images, document, notes = [], None, []
        for att in attachments[:8]:
            if not isinstance(att, dict):
                continue
            name = os.path.basename(str(att.get("name") or "file"))[:120] or "file"
            mime = str(att.get("mime") or "application/octet-stream")[:100]
            kind = att.get("kind")
            where = str(att.get("path") or "")[:300]
            data = node._uploads.pop(str(att.get("id", "")), None)
            if data is None:
                notes.append(f"[Attachment missing: {name} did not arrive]")
                continue
            saved = ""
            # v1.24.69: a node that runs abilities keeps its files; an image
            # only passes through to the model and is not saved here.
            if uploads_dir and (server_mode or not (kind == "image" and node.can_run_abilities)):
                try:
                    os.makedirs(uploads_dir, exist_ok=True)
                    safe = name.replace("/", "_").replace("..", "_")
                    saved = os.path.join(uploads_dir, f"node_{uuid.uuid4().hex[:8]}_{safe}")
                    with open(saved, "wb") as f:
                        f.write(data)
                except OSError as e:
                    logger.warning(f"Saving attachment {name} failed: {e}")
                    saved = ""
            size = f"{len(data) / 1048576:.1f} MB" if len(data) >= 1048576 else f"{max(1, len(data) // 1024)} KB"
            origin = f"on the user's machine at {where}" if where else "pasted from the clipboard"
            if kind == "image":
                images.append({"mime_type": mime, "base64": base64.b64encode(data).decode("ascii"),
                               "path": saved, "filename": name})
            elif kind == "document" and document is None:
                document = {"path": saved, "filename": name, "mime_type": mime, "size": len(data),
                            "base64": base64.b64encode(data).decode("ascii")}
            # v1.25.16: further documents and other files get their note only
            # Where the server keeps it (v1.24.67), written as Telegram and
            # WhatsApp write it: tools such as idealis need a path inside
            # workspace/, not the path on the user's machine.
            if saved:
                origin += f", saved at: {saved}"
            notes.append(f"[Attachment: {name} ({mime}, {size}), {origin}]")
        meta: dict = {}
        if len(images) == 1:
            meta["image"] = images[0]
        elif images:
            meta["images"] = images
        if document:
            meta["document"] = document
        return meta, notes

    async def _send_history(self, node: NodeConnection, msg: dict) -> None:
        """Send the last messages of this folder's session (v1.24.45), so
        the node CLI shows the conversation it resumes, like syne cli."""
        from .conversation_remote import _make_chat_id
        cwd = msg.get("cwd", node.cwd) or ""
        try:
            limit = max(1, min(100, int(msg.get("limit", 20))))
        except (TypeError, ValueError):
            limit = 20
        chat_id = _make_chat_id(node.node_id, cwd, node.host)
        messages, total = [], 0
        try:
            from ..db.connection import get_connection
            # Only the last `limit` rows are read; the total is counted
            # apart (a long session is not loaded whole, v1.24.49).
            where = """
                    FROM messages m
                    JOIN sessions s ON m.session_id = s.id
                    WHERE s.platform = 'node' AND s.platform_chat_id = $1 AND s.status = 'active'
                      AND (m.role = 'command'
                           OR (m.role IN ('user', 'assistant')
                               AND COALESCE(btrim(m.content), '') <> ''))"""
            async with get_connection() as conn:
                total = await conn.fetchval("SELECT count(*)" + where, chat_id) or 0
                rows = await conn.fetch(
                    "SELECT m.role, left(m.content, $3) AS content, length(m.content) AS full_len,"
                    " m.metadata->>'command' AS command" + where
                    + " ORDER BY m.created_at DESC, m.id DESC LIMIT $2",
                    chat_id, limit, _HISTORY_MAX_CHARS)
            messages = []
            for r in reversed(rows):
                content = r["content"] or ""
                cut = (r["full_len"] or 0) - len(content)
                if cut > 0:
                    content += f"\n\n… ({cut} more characters not shown)"
                item = {"role": r["role"], "content": content}
                if r["role"] == "command":
                    item["command"] = r["command"] or ""
                messages.append(item)
        except Exception as e:
            logger.warning(f"History for node {node.node_id} failed: {e}")
        await node.send(HistoryMsg(messages=messages, total=total))

    async def _record_command(self, node: NodeConnection, msg: dict) -> None:
        """Save a node CLI command (/update, /help, ...) and its output in the
        folder's session (v1.24.47), so it shows in the history like any
        message. Stored as role and status 'command': the model's context
        (status 'active'), memory extraction, embeddings and history search
        (role user/assistant) never read it."""
        from .conversation_remote import _make_chat_id, _get_node_user
        cwd = msg.get("cwd", node.cwd) or ""
        command = str(msg.get("command", ""))[:200]
        output = str(msg.get("output", "")).replace("\x00", "")[:8000]
        if not command.startswith(("/", "!")):
            return
        chat_id = _make_chat_id(node.node_id, cwd, node.host)
        try:
            from ..db.connection import get_connection
            async with get_connection() as conn:
                sid = await conn.fetchval("""
                    SELECT id FROM sessions
                    WHERE platform = 'node' AND platform_chat_id = $1 AND status = 'active'
                    ORDER BY updated_at DESC LIMIT 1
                """, chat_id)
                if sid is None:
                    user = await _get_node_user(node.node_id, node.display_name)
                    sid = await conn.fetchval("""
                        INSERT INTO sessions (user_id, platform, platform_chat_id)
                        VALUES ($1, 'node', $2) RETURNING id
                    """, user.get("id"), chat_id)
                await conn.execute("""
                    INSERT INTO messages (session_id, role, content, metadata, status)
                    VALUES ($1, 'command', $2, $3::jsonb, 'command')
                """, sid, output, json.dumps({"command": command}))
        except Exception as e:
            logger.warning(f"Recording a command for node {node.node_id} failed: {e}")

    async def _handle_chat(self, node: NodeConnection, msg: dict) -> None:
        """Handle a chat message from the node — forward to conversation system."""
        text = msg.get("text", "").strip()
        if not text:
            return

        cwd = msg.get("cwd", node.cwd) or ""
        node.cwd = cwd

        # Handle slash commands server-side (same as local CLI)
        if text.startswith("/"):
            handled = await self._handle_slash_command(node, text, cwd)
            if handled:
                return

        # /server (v1.25.16): owner only, checked on every message
        server_mode = msg.get("mode") == "server"
        if server_mode and await self._node_level(node) != "owner":
            await node.send(ErrorMsg(message="Server mode is for the owner only.", code="forbidden"))
            return
        extra_meta, notes = self._attachment_metadata(node, msg.get("attachments") or [],
                                                      server_mode=server_mode)
        if server_mode:
            notes.insert(0, "[Server mode: the user typed /server; tools and abilities run on the "
                            "server, not on the user's machine. The working directory named in "
                            "the system prompt is on the user's machine and does not exist "
                            "here: do not cd into it. Uploaded files: see saved at.]")
        if notes:
            text = "\n".join(notes) + "\n\n" + text
        # Reply pause (reply_wait): wait 5 s; a newer message starts the
        # wait again; one answer for all held messages. A turn taken over
        # by a newer message still closes its request on the node.
        from ..communication.reply_wait import join_texts
        # The mode and the machine are part of the key (v1.25.26): a laptop
        # message and a /server message are never joined into one turn that
        # runs where the newest one says; two machines on one node token are
        # never joined either. Attachments of every held message are kept.
        _wait_key = (node.node_id, node.host or "", cwd, server_mode)
        _held = await self._reply_wait.collect(_wait_key, next(_NODE_MSG_SEQ), text,
                                               extra=extra_meta or None)
        if _held is None:
            await node.send(ResponseChunkMsg(text="", done=True))
            return
        text = join_texts(_held)
        extra_meta = self._reply_wait.media(_wait_key, _held)
        _me = asyncio.current_task()
        try:
            from .conversation_remote import handle_remote_message
            await handle_remote_message(
                agent=self.agent,
                node=node,
                message=text,
                cwd=cwd,
                extra_metadata=extra_meta,
                server_mode=server_mode,
            )

            # Content was already streamed via callbacks; send completion signal
            await node.send(ResponseChunkMsg(text="", done=True))
        except Exception as e:
            logger.error(f"Chat error for node {node.node_id}: {e}", exc_info=True)
            from ..communication.errors import classify_error
            # The node's own users row decides its level (v1.24.21).
            _lvl = "public"
            try:
                from ..db.models import get_user as _get_user
                _row = await _get_user("node", f"node:{node.node_id}")
                _lvl = (_row or {}).get("access_level", "public")
            except Exception:
                pass
            _err = classify_error(e, access_level=_lvl, is_dm=True)
            if _err:
                await node.send(ErrorMsg(message=_err, code="chat_error"))
            else:
                await node.send(ResponseChunkMsg(text="", done=True))
        finally:
            # Answered or failed: the held messages are done either way, so a
            # failed message is not replayed in front of the next one.
            self._reply_wait.finish(_wait_key, _held, _me)

    async def _handle_slash_command(self, node: NodeConnection, cmd: str, cwd: str) -> bool:
        """Handle slash commands from the node. Returns True if handled."""
        from .conversation_remote import _make_chat_id

        cmd_name = cmd.split()[0].lower()
        chat_id = _make_chat_id(node.node_id, cwd, node.host)
        session_key = f"node:{chat_id}"

        if cmd_name == "/new":
            # Close session in DB + clear cache (same as local CLI fresh start)
            from ..db.connection import get_connection
            conv = self.agent.conversations._active.pop(session_key, None)
            async with get_connection() as conn:
                result = await conn.fetch("""
                    UPDATE sessions SET status = 'closed'
                    WHERE platform = 'node' AND platform_chat_id = $1 AND status = 'active'
                    RETURNING id
                """, chat_id)
                if result:
                    session_ids = [r["id"] for r in result]
                    await conn.execute("DELETE FROM messages WHERE session_id = ANY($1::int[])", session_ids)
            await node.send(ResponseChunkMsg(text="", done=True))
            return True

        return False
