"""v1.25.61: the node client waits while the server shows signs of life,
gives up only after a silence, and does not draw output that comes late."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from syne.node.client import NodeClient


def _client():
    c = NodeClient(config={"node_id": "n1", "token": "t", "gateway": "ws://h:8443"})
    c._ws = AsyncMock()
    return c


@pytest.mark.asyncio
async def test_activity_keeps_waiting_past_the_idle_limit():
    c = _client()

    async def server():
        for _ in range(4):
            await asyncio.sleep(0.15)
            await c._dispatch({"type": "status", "message": "working"})
        await c._dispatch({"type": "response_chunk", "text": "done", "done": True})

    with patch("syne.node.client.RESPONSE_IDLE_TIMEOUT", 0.3):
        task = asyncio.create_task(server())
        result = await c.send_message("hi")
        await task
    assert result == "done"
    assert c.timed_out is False


@pytest.mark.asyncio
async def test_silence_times_out():
    c = _client()
    with patch("syne.node.client.RESPONSE_IDLE_TIMEOUT", 0.1):
        result = await c.send_message("hi")
    assert c.timed_out is True
    assert "no answer" in result.lower()


@pytest.mark.asyncio
async def test_late_output_is_not_drawn():
    c = _client()
    c.timed_out = True   # send_message gave up waiting
    seen = []
    c._on_response = lambda t, d: seen.append(t)
    c._on_status = lambda m: seen.append(m)
    c._on_thinking = lambda t: seen.append(t)
    c._on_tool_activity = lambda n, a, r: seen.append(n)
    await c._dispatch({"type": "response_chunk", "text": "late", "done": False})
    await c._dispatch({"type": "status", "message": "late"})
    await c._dispatch({"type": "thinking_chunk", "text": "late"})
    await c._dispatch({"type": "tool_activity", "name": "x", "args": {}, "result_preview": ""})
    await c._dispatch({"type": "error", "message": "late"})
    assert seen == []


@pytest.mark.asyncio
async def test_output_drawn_while_waiting():
    c = _client()
    seen = []
    c._on_response = lambda t, d: seen.append(t)

    async def server():
        await asyncio.sleep(0.05)
        await c._dispatch({"type": "response_chunk", "text": "hi", "done": True})

    task = asyncio.create_task(server())
    await c.send_message("x")
    await task
    assert seen == ["hi"]
