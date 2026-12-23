"""v1.25.20: syne cli survives a dropped connection."""
import asyncio
import inspect

from syne.channels import cli_channel as cli


def test_missed_answer_found():
    rows = [{"role": "user", "content": "[Server mode: ...]\n\nhalo"},
            {"role": "assistant", "content": "jawaban"}]
    assert cli._missed_answer(rows, "halo") == (True, "jawaban")


def test_missed_answer_not_finished():
    rows = [{"role": "assistant", "content": "lama"}, {"role": "user", "content": "halo"}]
    assert cli._missed_answer(rows, "halo") == (True, "")


def test_missed_answer_not_arrived():
    rows = [{"role": "user", "content": "lain"}, {"role": "assistant", "content": "x"}]
    assert cli._missed_answer(rows, "halo") == (False, "")


class _Client:
    def __init__(self, hist):
        self.hist = hist

    async def fetch_history(self, cwd="", limit=20, timeout=8):
        return self.hist


def _run(monkeypatch, hist, sent="halo"):
    out = []
    monkeypatch.setattr(cli, "_write", lambda t: out.append(t))
    monkeypatch.setattr(cli, "_mark_answer_block", lambda: None)
    monkeypatch.setattr(cli, "_missed_turn", sent)
    asyncio.run(cli._show_missed(_Client(hist), "/x"))
    return "".join(out)


def test_show_missed_answer(monkeypatch):
    out = _run(monkeypatch, {"messages": [{"role": "user", "content": "halo"},
                                          {"role": "assistant", "content": "jawaban"}]})
    assert "missed while disconnected" in out
    assert cli._missed_turn == ""
    assert cli._last_answer == "jawaban"


def test_show_missed_keeps_unfinished(monkeypatch):
    out = _run(monkeypatch, {"messages": [{"role": "user", "content": "halo"}]})
    assert "still working" in out
    assert cli._missed_turn == "halo"


def test_show_missed_not_arrived(monkeypatch):
    out = _run(monkeypatch, {"messages": []})
    assert "did not reach" in out
    assert cli._missed_turn == ""


def test_show_missed_no_reply_keeps(monkeypatch):
    _run(monkeypatch, None)
    assert cli._missed_turn == "halo"


def test_conn_errors():
    errs = cli._conn_errors()
    assert issubclass(ConnectionError, errs) and issubclass(OSError, errs)
    import websockets
    assert issubclass(websockets.exceptions.ConnectionClosed, errs)


def test_send_failure_does_not_close_cli():
    src = inspect.getsource(cli)
    i = src.index("Not sent, the server cannot be reached")
    assert src.rindex("if not isinstance(e, _conn_errors()):", 0, i) > src.index("# ── Local mode message handling ──") - 3000
    assert "node_client._connected.clear()" in src[i - 600:i]
    assert src.index("listen_task.cancel()   # the dead socket's loop") < src.index("await _show_missed(node_client, cwd)")
