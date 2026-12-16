"""Model and API calls of an ability that runs on a node (v1.24.71).

In a node CLI session abilities run on the user's machine, but the models,
API keys, writing guides and chat history stay on the server. While an
ability runs there (ACTIVE), an ability that needs one of them asks the
server through the node's connection: the server makes the call with its
own key and answers with the result only. Never set on the server.
"""

from __future__ import annotations

import asyncio
import contextvars

ACTIVE: contextvars.ContextVar[bool] = contextvars.ContextVar("syne_node_relay", default=False)
_client = None  # the NodeClient of this machine, set when it connects


def set_client(client) -> None:
    global _client
    _client = client


def available() -> bool:
    return _client is not None and bool(ACTIVE.get())


async def call(op: str, args: dict, timeout: float = 3600.0) -> dict:
    """Ask the server to run ``op``; returns its result dict."""
    c = _client
    if c is None or not ACTIVE.get():
        return {"success": False, "error": "no server connection for this call"}
    try:
        r = await c.request_relay(op, args, timeout)
    except asyncio.TimeoutError:
        return {"success": False, "error": f"the server did not answer '{op}' in time"}
    except Exception as e:
        return {"success": False, "error": f"the server call '{op}' failed: {e}"}
    return r if isinstance(r, dict) else {"success": False, "error": "bad answer from the server"}
