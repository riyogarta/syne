"""v1.24.61: the gateway takes large frames only after the node token is
checked; before that one message may be at most AUTH_MAX_SIZE."""
import asyncio
import inspect
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
import websockets

from syne.gateway import auth
from syne.gateway import protocol as P
from syne.gateway.server import Gateway


def _gw(monkeypatch):
    gw = Gateway(MagicMock())
    gw._send_meta = AsyncMock()

    async def verify(token, platform=""):
        return {"node_id": "lap-1", "display_name": "lap"} if token == "tok" else None
    monkeypatch.setattr(auth, "verify_node_token", verify)
    return gw


def test_limits():
    assert 1024 <= P.AUTH_MAX_SIZE < 2 ** 20 < P.WS_MAX_SIZE
    assert "max_size=AUTH_MAX_SIZE" in inspect.getsource(Gateway.start)


def test_large_message_before_auth_refused(monkeypatch):
    gw = _gw(monkeypatch)

    async def run():
        async with websockets.serve(gw._handle_connection, "127.0.0.1", 0,
                                    max_size=P.AUTH_MAX_SIZE) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}",
                                          max_size=P.WS_MAX_SIZE) as ws:
                await ws.send(b"x" * (P.AUTH_MAX_SIZE + 1))
                with pytest.raises(websockets.exceptions.ConnectionClosed) as e:
                    await ws.recv()
                return e.value.rcvd.code if e.value.rcvd else None
    assert asyncio.run(run()) == 1009          # message too big
    assert gw.connections("lap-1") == []


def test_wrong_token_keeps_small_limit(monkeypatch):
    gw = _gw(monkeypatch)
    calls = []
    monkeypatch.setattr(Gateway, "_allow_large_frames", staticmethod(lambda ws: calls.append(ws)))

    async def run():
        async with websockets.serve(gw._handle_connection, "127.0.0.1", 0,
                                    max_size=P.AUTH_MAX_SIZE) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"type": "connect", "token": "bad"}))
                return json.loads(await ws.recv())
    assert asyncio.run(run())["code"] == "auth_failed"
    assert calls == []


def test_20mb_file_after_auth_taken(monkeypatch):
    gw = _gw(monkeypatch)
    fid = "f" * P.FILE_ID_LEN

    async def run():
        async with websockets.serve(gw._handle_connection, "127.0.0.1", 0,
                                    max_size=P.AUTH_MAX_SIZE) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}",
                                          max_size=P.WS_MAX_SIZE) as ws:
                await ws.send(json.dumps({"type": "connect", "token": "tok", "host": "e14",
                                          "protocol_version": P.PROTOCOL_VERSION}))
                assert json.loads(await ws.recv())["type"] == "connected"
                await ws.send(P.FILE_FRAME_MAGIC + fid.encode() + b"\0" * P.MAX_FILE_BYTES)
                await ws.send(json.dumps({"type": "nope"}))
                reply = json.loads(await ws.recv())
                node = gw.connections("lap-1")[0]
                return reply, len(node._uploads.get(fid, b""))
    reply, n = asyncio.run(run())
    assert reply["code"] == "unknown_type"
    assert n == P.MAX_FILE_BYTES



def test_websockets_16_required():
    # v1.24.66: max_message_size, used after auth, exists from websockets 16
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    assert '"websockets>=16.0"' in (root / "pyproject.toml").read_text()
