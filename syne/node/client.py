"""Syne Node — WebSocket client for connecting to Syne gateway.

v1.24.30: the node token works like an API key. `syne node init` asks for
the gateway address and the token (shown in Telegram /nodes), checks them
with one connect, and saves both to ~/.syne/node.json. The same token may
be used on several machines.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import platform
import time
import uuid
from typing import Callable, Optional

import websockets

from ..gateway.protocol import FILE_FRAME_MAGIC, WS_MAX_SIZE

logger = logging.getLogger("syne.node")

# Node config file location
NODE_CONFIG_PATH = os.path.expanduser("~/.syne/node.json")

# v1.25.61 (Yuli, 29 Dec 2026): send_message gives up only after this long
# WITHOUT any message from the server. It used to stop after 5 minutes in
# total while a long turn was still running; the late answer was then
# drawn over the prompt line and nothing said the turn had ended.
RESPONSE_IDLE_TIMEOUT = 1800


def load_node_config() -> Optional[dict]:
    """Load node configuration from ~/.syne/node.json."""
    if not os.path.exists(NODE_CONFIG_PATH):
        return None
    with open(NODE_CONFIG_PATH, "r") as f:
        return json.load(f)


def save_node_config(config: dict) -> None:
    """Save node configuration to ~/.syne/node.json."""
    os.makedirs(os.path.dirname(NODE_CONFIG_PATH), exist_ok=True)
    with open(NODE_CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
    # Restrict permissions (token inside)
    os.chmod(NODE_CONFIG_PATH, 0o600)


def is_node_mode() -> bool:
    """Check if this machine is configured as a remote node."""
    return os.path.exists(NODE_CONFIG_PATH)


def _connect_payload(token: str) -> str:
    from ..gateway.protocol import PROTOCOL_VERSION
    return json.dumps({
        "type": "connect",
        "token": token,
        "platform": platform.system().lower(),
        "host": platform.node(),
        "cwd": os.getcwd(),
        "protocol_version": PROTOCOL_VERSION,
        "can_run_abilities": True,  # v1.24.69
        "can_relay": True,  # v1.24.71
    })


async def setup_with_token(gateway_url: str, token: str) -> dict:
    """Check the gateway address and node token with one connect, then save
    them. The config is written only when the server accepts the token, so a
    wrong token or address leaves an existing setup working.

    Returns the saved config (node_id, token, gateway, display_name).
    Raises ConnectionError when the server rejects the token.
    """
    async with websockets.connect(gateway_url, open_timeout=30) as ws:
        await ws.send(_connect_payload(token))
        raw = await asyncio.wait_for(ws.recv(), timeout=15)
        msg = json.loads(raw)
        if msg.get("type") == "error":
            raise ConnectionError(f"Token rejected: {msg.get('message', 'Unknown error')}")
        if msg.get("type") != "connected":
            raise ConnectionError(f"Unexpected response: {msg.get('type')}")
        try:
            await ws.send(json.dumps({"type": "disconnect"}))
        except Exception:
            pass

    config = {
        "node_id": msg.get("node_id", ""),
        "token": token,
        "gateway": gateway_url,
        "display_name": msg.get("display_name", ""),
    }
    save_node_config(config)
    return config


class NodeClient:
    """WebSocket client that connects to the Syne gateway."""

    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_node_config()
        if not self.config:
            raise RuntimeError("Node not configured. Run 'syne node init' first.")

        self.token = self.config["token"]
        self.gateway_url = self.config["gateway"]
        self.node_id = self.config.get("node_id", "")
        self.display_name = self.config.get("display_name") or self.node_id or "node"
        self._ws = None
        self._on_response: Optional[Callable] = None  # callback(text, done)
        self._on_tool_request: Optional[Callable] = None  # callback(request_id, tool, args) -> (result, success)
        self._on_thinking: Optional[Callable] = None  # callback(text)
        self._on_tool_activity: Optional[Callable] = None  # callback(name, args, result_preview)
        self._on_status: Optional[Callable] = None  # callback(message)
        self._on_meta: Optional[Callable] = None  # callback(info_dict)
        self._on_file: Optional[Callable] = None  # callback(saved_path, name, error) (v1.24.68)
        self._cwd = ""  # folder of the last message: where received files go
        self._connected = asyncio.Event()
        self._response_done = asyncio.Event()
        self._last_response = ""
        self._last_activity = 0.0
        self.timed_out = False   # the last send_message gave up waiting
        self.server_meta: dict = {}  # stores meta info from server
        self.server_mode_refused = False  # last error was "forbidden" (server mode)
        self._pending_msg: Optional[dict] = None  # message consumed during connect()
        self._history_future: Optional[asyncio.Future] = None
        self._relay_futures: dict[str, asyncio.Future] = {}  # v1.24.71
        self._tasks: set = set()  # tool requests running in the background

    async def connect(self) -> None:
        """Connect to the gateway and authenticate with the node token."""
        self._ws = await websockets.connect(
            self.gateway_url,
            open_timeout=30,
            ping_interval=20,
            ping_timeout=10,
            max_size=WS_MAX_SIZE,
        )

        await self._ws.send(_connect_payload(self.token))

        # Wait for connected ack
        raw = await asyncio.wait_for(self._ws.recv(), timeout=15)
        msg = json.loads(raw)

        if msg.get("type") == "error":
            raise ConnectionError(f"Auth failed: {msg.get('message')}")

        if msg.get("type") != "connected":
            raise ConnectionError(f"Unexpected response: {msg.get('type')}")

        # The server is the source of truth for id and name (renames in /nodes)
        self.node_id = msg.get("node_id") or self.node_id
        self.display_name = msg.get("display_name") or self.display_name

        self._connected.set()
        logger.info(f"Connected to gateway as {self.display_name}")
        from ..abilities import _relay
        _relay.set_client(self)  # v1.24.71

        # Check if server sent a meta message right after connect ack
        # (non-blocking — the listen loop will catch it if it arrives later)
        try:
            raw_meta = await asyncio.wait_for(self._ws.recv(), timeout=1)
            meta_msg = json.loads(raw_meta)
            if meta_msg.get("type") == "meta":
                self.server_meta = meta_msg
                if self._on_meta:
                    self._on_meta(meta_msg)
            else:
                # Not a meta message — put it back by storing for listen()
                self._pending_msg = meta_msg
        except asyncio.TimeoutError:
            pass

    async def disconnect(self) -> None:
        """Gracefully disconnect from the gateway."""
        if self._ws:
            try:
                await self._ws.send(json.dumps({"type": "disconnect"}))
            except Exception:
                pass
            await self._ws.close()
            self._ws = None
            self._connected.clear()

    @property
    def max_file_size(self) -> int:
        """Largest attachment the server takes; 0 = it takes none (older)."""
        try:
            return int(self.server_meta.get("max_file_size") or 0)
        except (TypeError, ValueError):
            return 0

    async def send_message(self, text: str, cwd: str = "", attachments: Optional[list] = None,
                           server: bool = False) -> str:
        """Send a chat message and wait for the complete response.

        Args:
            text: Message text
            cwd: Current working directory
            attachments: files to send with it (v1.24.49), each a dict with
                name, mime, kind ("image" | "document"), path and data
                (bytes). Each goes first as one binary frame, no base64.

        Returns:
            Complete response text
        """
        if not self._ws:
            raise ConnectionError("Not connected")

        self._last_response = ""
        self._response_done.clear()
        self.timed_out = False
        self._last_activity = time.monotonic()

        refs = []
        for att in attachments or []:
            file_id = uuid.uuid4().hex
            await self._ws.send(FILE_FRAME_MAGIC + file_id.encode("ascii") + att["data"])
            refs.append({"id": file_id, "name": att.get("name", "file"), "mime": att.get("mime", ""),
                         "kind": att.get("kind", ""), "size": len(att["data"]),
                         "path": att.get("path", "")})

        self._cwd = cwd or os.getcwd()
        payload = {"type": "message", "text": text, "cwd": self._cwd}
        if server:
            payload["mode"] = "server"   # /server (v1.25.16)
        if refs:
            payload["attachments"] = refs
        await self._ws.send(json.dumps(payload))

        # Wait until the answer is done. Every message from the server (text,
        # thinking, tool activity, status) is a sign of life; only a silence
        # of RESPONSE_IDLE_TIMEOUT ends the wait.
        while True:
            left = RESPONSE_IDLE_TIMEOUT - (time.monotonic() - self._last_activity)
            if left <= 0:
                self.timed_out = True
                minutes = max(1, RESPONSE_IDLE_TIMEOUT // 60)
                return self._last_response or f"Error: no answer from the server for {minutes} minutes"
            try:
                await asyncio.wait_for(self._response_done.wait(), timeout=left)
                return self._last_response
            except asyncio.TimeoutError:
                continue

    async def fetch_history(self, cwd: str = "", limit: int = 20, timeout: float = 8) -> Optional[dict]:
        """Ask the server for this folder's recent messages (v1.24.45).
        Needs listen() running. Returns {"messages": [...], "total": n}, or
        None when the server is older (it answers unknown_type) or slow."""
        if not self._ws:
            return None
        fut = asyncio.get_running_loop().create_future()
        self._history_future = fut
        try:
            await self._ws.send(json.dumps({
                "type": "history", "cwd": cwd or os.getcwd(), "limit": limit,
            }))
            return await asyncio.wait_for(fut, timeout=timeout)
        except Exception:
            return None
        finally:
            self._history_future = None

    async def record_command(self, command: str, output: str, cwd: str = "") -> None:
        """Save a CLI command and its output in the folder's conversation
        (v1.24.47). Fire and forget: no answer is awaited."""
        if not self._ws:
            return
        await self._ws.send(json.dumps({
            "type": "record", "cwd": cwd or os.getcwd(),
            "command": command, "output": output,
        }))

    async def request_relay(self, op: str, args: dict, timeout: float = 3600) -> dict:
        """Ask the server for a model/API call of the ability running here
        (v1.24.71). The answer comes as relay_result."""
        if not self._ws:
            return {"success": False, "error": "not connected to the server"}
        request_id = uuid.uuid4().hex
        fut = asyncio.get_running_loop().create_future()
        self._relay_futures[request_id] = fut
        try:
            await self._ws.send(json.dumps({"type": "relay", "request_id": request_id,
                                            "op": op, "args": args}))
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._relay_futures.pop(request_id, None)

    def _fail_relays(self, error: str) -> None:
        for fut in list(self._relay_futures.values()):
            if not fut.done():
                fut.set_result({"success": False, "error": error})

    async def _dispatch(self, msg: dict) -> None:
        """Dispatch a single incoming message by type."""
        msg_type = msg.get("type", "")
        self._last_activity = time.monotonic()
        # v1.25.61: once send_message gave up waiting, late output of that
        # turn is not drawn (it landed in the prompt line); the CLI shows
        # the answer from the history with the next message instead.
        quiet = self.timed_out

        if msg_type == "response_chunk":
            text = msg.get("text", "")
            done = msg.get("done", False)
            self._last_response += text
            if self._on_response and not quiet:
                self._on_response(text, done)
            if done:
                self._response_done.set()

        elif msg_type == "tool_request":
            # Execute tool locally and send result back
            request_id = msg.get("request_id", "")
            tool = msg.get("tool", "")
            args = msg.get("args", {})

            if self._on_tool_request:
                try:
                    result, success = await self._on_tool_request(request_id, tool, args)
                except Exception as e:
                    result = f"Error executing {tool}: {e}"
                    success = False
            else:
                result = f"No tool executor registered for '{tool}'"
                success = False

            await self._ws.send(json.dumps({
                "type": "tool_result",
                "request_id": request_id,
                "result": str(result),
                "success": success,
            }))

        elif msg_type == "relay_result":
            fut = self._relay_futures.get(str(msg.get("request_id", "")))
            if fut and not fut.done():
                res = msg.get("result")
                fut.set_result(res if isinstance(res, dict) else {"success": False, "error": "empty answer"})

        elif msg_type == "thinking_chunk":
            if self._on_thinking and not quiet:
                self._on_thinking(msg.get("text", ""))

        elif msg_type == "tool_activity":
            if self._on_tool_activity and not quiet:
                self._on_tool_activity(
                    msg.get("name", ""),
                    msg.get("args", {}),
                    msg.get("result_preview", ""),
                )

        elif msg_type == "status":
            if self._on_status and not quiet:
                self._on_status(msg.get("message", ""))

        elif msg_type == "file":
            path, err = self._save_file(msg)
            if self._on_file:
                self._on_file(path, str(msg.get("name") or ""), err)

        elif msg_type == "meta":
            self.server_meta = msg
            if self._on_meta:
                self._on_meta(msg)

        elif msg_type == "history":
            fut = self._history_future
            if fut and not fut.done():
                fut.set_result({"messages": msg.get("messages") or [],
                                "total": msg.get("total", 0)})

        elif (msg_type == "error" and msg.get("code") == "unknown_type"
              and msg.get("message", "").endswith(": relay")):
            self._fail_relays("the server is older and cannot make model calls for this machine: "
                              "update the server")

        elif (msg_type == "error" and msg.get("code") == "unknown_type"
              and self._history_future and not self._history_future.done()):
            # An older server does not know "history": no history, no error.
            self._history_future.set_result(None)

        elif (msg_type == "error" and msg.get("code") == "unknown_type"
              and msg.get("message", "").endswith(": record")):
            # An older server cannot save commands: nothing to show.
            pass

        elif msg_type == "error":
            error_msg = msg.get("message", "Unknown error")
            logger.error(f"Gateway error: {error_msg}")
            # The server refused server mode (owner only): the CLI leaves it
            # instead of every next message being refused (review 28 Dec 2026).
            self.server_mode_refused = msg.get("code") == "forbidden"
            if self.server_mode_refused:
                self.server_meta["server_mode"] = False
            self._last_response += f"\nError: {error_msg}\n"
            if self._on_response and not quiet:
                self._on_response(f"\nError: {error_msg}\n", True)
            self._response_done.set()

    def _save_file(self, msg: dict) -> tuple[str, str]:
        """Save a file the server sent (v1.24.68) in the folder of the last
        message. A file of the same name is overwritten (user policy: a
        backup only when asked, Riyo 21 Dec 2026); written to a temporary
        file first, so a failed save leaves the old one intact.
        Returns (path, "") or ("", error)."""
        import tempfile
        name = os.path.basename(str(msg.get("name") or "").replace("\\", "/")).strip()
        if name in ("", ".", ".."):
            name = "file"
        try:
            data = base64.b64decode(msg.get("data") or "", validate=True)
        except (binascii.Error, ValueError) as e:
            return "", f"bad data: {e}"
        folder = self._cwd or os.getcwd()
        path = os.path.join(folder, name)
        if os.path.isdir(path):
            return "", f"{name} is a folder"
        tmp = ""
        try:
            fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".part", dir=folder)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            # mkstemp makes it 0600: keep the old file's mode (a script stays
            # executable), else the usual mode for a new file
            try:
                mode = os.stat(path).st_mode & 0o7777
            except OSError:
                umask = os.umask(0)
                os.umask(umask)
                mode = 0o666 & ~umask
            os.chmod(tmp, mode)
            os.replace(tmp, path)
        except OSError as e:
            if tmp:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            return "", str(e)
        return path, ""

    async def listen(self) -> None:
        """Listen for messages from the gateway. Runs until disconnected.

        Handles:
        - response_chunk: Streaming text from LLM
        - tool_request: Tool execution request from server
        - thinking_chunk: Reasoning/thinking text from LLM
        - tool_activity: Tool invocation updates (name, args, result preview)
        - status: Status messages from server
        - meta: Server metadata
        - error: Error messages
        """
        if not self._ws:
            return

        try:
            # Process any message that was consumed during connect()
            if self._pending_msg:
                pending = self._pending_msg
                self._pending_msg = None
                await self._dispatch(pending)

            async for raw in self._ws:
                msg = json.loads(raw)
                if msg.get("type") == "tool_request":
                    # v1.24.71: in the background, so the answer to a relay
                    # call of the running ability can still arrive
                    task = asyncio.create_task(self._dispatch(msg))
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)
                else:
                    await self._dispatch(msg)

        except websockets.exceptions.ConnectionClosed:
            logger.info("Disconnected from gateway")
            self._connected.clear()
            self._response_done.set()  # Unblock any waiting send_message
            self._fail_relays("disconnected from the server")
