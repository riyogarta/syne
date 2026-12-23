"""WebSocket protocol message definitions for Syne Gateway ↔ Node communication."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

# File attachments (v1.24.49): the node sends each file as one binary
# WebSocket frame, FILE_FRAME_MAGIC + 32-char hex id + the file's bytes (no
# base64), then the "message" that lists the ids under "attachments". A
# server that can take them says so with MetaMsg.max_file_size.
MAX_FILE_BYTES = 20 * 1024 * 1024
WS_MAX_SIZE = MAX_FILE_BYTES + 256 * 1024     # one frame: header + file
# Before the node token is checked (v1.24.61): the connect message is a few
# hundred bytes, so a client without a valid token cannot send megabytes.
AUTH_MAX_SIZE = 64 * 1024
FILE_FRAME_MAGIC = b"SYNEFILE"
FILE_ID_LEN = 32

# Protocol version — increment when breaking changes are made
# 3 (v1.24.30): token-only auth (API-key style), no pairing step.
PROTOCOL_VERSION = 3


# --- Node → Gateway messages ---

@dataclass
class ConnectMsg:
    """Node sends this to authenticate on connection. The token alone
    identifies the node; host tells machines sharing a token apart."""
    token: str
    display_name: str = ""
    platform: str = "linux"
    cwd: str = ""
    host: str = ""
    protocol_version: int = PROTOCOL_VERSION
    type: str = field(default="connect", init=False)


@dataclass
class ChatMsg:
    """User typed a message in the node CLI. attachments (v1.24.49): files
    sent just before as binary frames, [{"id", "name", "mime", "kind"
    ("image" | "document"), "size", "path"}]."""
    text: str
    cwd: str = ""
    attachments: list = field(default_factory=list)
    mode: str = ""  # "server": tools/abilities run on the server, files uploaded (v1.25.16)
    type: str = field(default="message", init=False)


@dataclass
class ToolResultMsg:
    """Node finished executing a tool locally."""
    request_id: str
    result: str
    success: bool = True
    type: str = field(default="tool_result", init=False)


# --- Gateway → Node messages ---

@dataclass
class ConnectedMsg:
    """Acknowledge successful connection."""
    session_id: int
    display_name: str = ""
    node_id: str = ""
    protocol_version: int = PROTOCOL_VERSION
    type: str = field(default="connected", init=False)


@dataclass
class ResponseChunkMsg:
    """Streaming text chunk from LLM."""
    text: str
    done: bool = False
    type: str = field(default="response_chunk", init=False)


@dataclass
class ToolRequestMsg:
    """Gateway asks node to execute a tool locally."""
    request_id: str
    tool: str
    args: dict = field(default_factory=dict)
    type: str = field(default="tool_request", init=False)


@dataclass
class ErrorMsg:
    """Error message."""
    message: str
    code: str = ""
    type: str = field(default="error", init=False)

@dataclass
class ThinkingChunkMsg:
    """Streaming thinking/reasoning text from LLM."""
    text: str
    type: str = field(default="thinking_chunk", init=False)


@dataclass
class ToolActivityMsg:
    """Tool execution detail (name, args, result preview)."""
    name: str
    args: dict = field(default_factory=dict)
    result_preview: str = ""
    type: str = field(default="tool_activity", init=False)


@dataclass
class StatusMsg:
    """Status update (e.g. 'Searching memories...')."""
    message: str
    type: str = field(default="status", init=False)


@dataclass
class FileMsg:
    """A file for the user (v1.24.68): a tool's output (MEDIA:) sent to the
    node, which saves it in the folder the CLI runs in. data is base64.
    An older node ignores the type."""
    name: str
    size: int = 0
    data: str = ""
    type: str = field(default="file", init=False)


@dataclass
class MetaMsg:
    """Server metadata sent on connection (agent name, model, etc.)."""
    agent_name: str = ""
    motto: str = ""
    model: str = ""
    tool_count: int = 0
    reasoning_visible: bool = False
    version: str = ""  # server's Syne version (v1.24.42; shown in the CLI header)
    max_file_size: int = 0  # >0: the server takes file attachments up to this size (v1.24.49)
    abilities_on_node: bool = False  # abilities run on the node: documents stay there (v1.24.69)
    server_mode: bool = False  # this node may use /server: owner only (v1.25.16)
    type: str = field(default="meta", init=False)


@dataclass
class HistoryMsg:
    """Answer to a node's {"type": "history", "cwd": ...} request (v1.24.45):
    the last user/assistant messages of that folder's session, oldest
    first, so the CLI can show the conversation it resumes. total counts
    all of them."""
    messages: list = field(default_factory=list)  # [{"role": ..., "content": ...}]
    total: int = 0
    type: str = field(default="history", init=False)


# --- Serialization helpers ---

def encode(msg) -> str:
    """Serialize a protocol message to JSON string."""
    return json.dumps(asdict(msg))


def decode(raw: str | bytes) -> dict[str, Any]:
    """Parse a JSON message from WebSocket. Returns raw dict."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw)


# Node-side tool names — these execute on the node, not the server.
# Include BOTH "shell" (canonical) and "exec" (deprecated alias) so a rename
# on the server side doesn't silently drop node routing: a call the LLM
# issues as `shell(command=..., node=X)` must still hit the node instead of
# falling through to local server execution (with the `node` kwarg leaking
# into _tool_exec and crashing on TypeError).
NODE_TOOLS = frozenset({"shell", "exec", "file_read", "file_write", "read_source"})
