"""v1.24.38: pasting in syne cli / syne node cli."""
import os

from syne.channels import cli_channel as C


def _keys(data: bytes):
    # Write end stays open, like a terminal: no EOF, reads time out.
    r, w = os.pipe()
    os.write(w, data)
    try:
        return C._read_key(r)
    finally:
        os.close(r)
        os.close(w)


def test_bracketed_paste_keeps_newlines():
    key, text = _keys(b"\x1b[200~ls -la\r\necho dua\rtiga \xc3\xa9\x1b[201~")
    assert key == "paste"
    assert text == "ls -la\necho dua\ntiga é"


def test_ctrl_v_reads_clipboard(monkeypatch):
    monkeypatch.setattr(C, "_clipboard_text", lambda: "dari clipboard")
    assert _keys(b"\x16") == ("paste", "dari clipboard")


def test_plain_keys_unchanged():
    assert _keys(b"\x1b[A") == ("up", "")
    assert _keys(b"a") == ("char", "a")
    assert _keys(b"\r") == ("enter", "")


def test_bracketed_paste_enabled_while_reading():
    import inspect
    src = inspect.getsource(C._blocking_read_line)
    assert "\\033[?2004h" in src and "\\033[?2004l" in src


def test_node_cli_commands():
    import inspect
    assert C._REMOTE_SLASH_COMMANDS == ["/help", "/new", "/update", "/token", "/cost", "/exit"]
    src = inspect.getsource(C.run_cli)
    assert "_SLASH_COMMANDS[:] = _REMOTE_SLASH_COMMANDS" in src
    assert "Unknown command {cmd_word}" in src
    assert "/new     — Start a new session" in src


def _fake_update(monkeypatch, installed):
    import asyncio
    calls = []

    class _Out:
        def __init__(self):
            self.lines = [b"\x1b[32mUpdated\x1b[0m\n", b"Downloading 10%\rDownloading 100%\n"]

        async def readline(self):
            return self.lines.pop(0) if self.lines else b""

    class P:
        returncode = 0

        def __init__(self):
            self.stdout = _Out()

        async def wait(self):
            return 0

    async def fake_exec(*args, **kw):
        calls.append(args)
        return P()

    async def no_sleep(*a):
        return None
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    monkeypatch.setattr(C, "_installed_version", lambda: installed)
    busy = []
    monkeypatch.setattr(C, "_start_busy", lambda label="": busy.append(label))
    monkeypatch.setattr(C, "_stop_busy", lambda redraw=True: busy.append("stop"))
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    restart = asyncio.run(C._node_cli_update())
    assert busy == ["Updating…", "stop"]
    return calls, "".join(out), restart


def test_node_cli_update_new_version_restarts(monkeypatch):
    calls, text, restart = _fake_update(monkeypatch, "99.0.0")
    assert calls[0][1] == "update"
    assert restart is True and "Restarting the CLI" in text and "\x1b[32m" not in text
    assert "Downloading 100%" in text and "Downloading 10%" not in text


def test_node_cli_update_same_version_stays(monkeypatch):
    from syne import __version__
    _, text, restart = _fake_update(monkeypatch, __version__)
    assert restart is False and "Already up to date" in text


def test_restart_execs_node_cli():
    import inspect
    src = inspect.getsource(C.run_cli)
    assert 'os.execv(_bin, [_bin, "node", "cli"]' in src
    assert src.index("await node_client.disconnect()") < src.index("os.execv(")


def test_installed_version_reads_disk():
    from syne import __version__
    assert C._installed_version() == __version__


def test_node_cli_token_rejected_keeps_connection(monkeypatch):
    import asyncio
    import syne.node.client as NC
    answers = iter(["", "BADTOKEN"])
    monkeypatch.setattr(C, "_blocking_read_line", lambda h: next(answers))
    monkeypatch.setattr(C, "_move_to_input", lambda *a: None)
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(NC, "load_node_config", lambda: {"gateway": "wss://syne.surelden.com"})
    seen = {}

    async def bad(url, token):
        seen["url"] = url
        raise ConnectionError("Token rejected: Invalid or revoked token")
    monkeypatch.setattr(NC, "setup_with_token", bad)

    class Client:
        gateway_url = "wss://syne.surelden.com"
        token = "OLD"

    async def go():
        loop = asyncio.get_running_loop()
        return await C._node_cli_token(Client(), "LISTEN", loop)
    assert asyncio.run(go()) == "LISTEN"
    assert seen["url"] == "wss://syne.surelden.com"
    assert "Token not changed" in "".join(out)


def test_command_hints(monkeypatch):
    monkeypatch.setattr(C, "_SLASH_COMMANDS", list(C._REMOTE_SLASH_COMMANDS))
    assert C._command_hints("/") == C._REMOTE_SLASH_COMMANDS
    assert C._command_hints("/t") == ["/token"]
    assert C._command_hints("/UP") == ["/update"]
    assert C._command_hints("/new hello") == []      # a word typed after it: hidden
    assert C._command_hints("halo") == []
    assert all(c in C._COMMAND_HINTS for c in C._REMOTE_SLASH_COMMANDS + [
        "/status", "/models", "/memory", "/clear", "/context"])


def test_hints_drawn_above_input(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_SLASH_COMMANDS", list(C._REMOTE_SLASH_COMMANDS))
    monkeypatch.setattr(C, "_term_rows", 30)
    monkeypatch.setattr(C, "_term_cols", 80)
    monkeypatch.setattr(C, "_sr_end", 28)
    monkeypatch.setattr(C, "_sep_row", 29)
    monkeypatch.setattr(C, "_input_row", 30)
    C._redraw_input("/", 1)
    text = "".join(out)
    assert "Replace this machine's node token" in text
    assert C._input_row == 30 and C._sep_row == 23      # 6 hint rows between
    out.clear()
    C._redraw_input("halo", 4)                           # hints gone, rows cleared
    assert C._sep_row == 29 and "\033[24;1H\033[2K" in "".join(out)
