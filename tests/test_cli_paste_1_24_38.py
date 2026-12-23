"""v1.24.38: pasting in syne cli / syne node cli."""
import os
import re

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
    assert C._REMOTE_SLASH_COMMANDS == ["/help", "/new", "/cd", "/copy", "/update", "/token", "/server",
                                       "/cost", "/exit"]
    src = inspect.getsource(C.run_cli)
    assert "_SLASH_COMMANDS[:] = _REMOTE_SLASH_COMMANDS" in src
    assert "Unknown command {cmd_word}" in src
    assert "/new     — Start a new session" in src


def _fake_update(monkeypatch, remote, pull_ok=True):
    import asyncio
    import subprocess
    from syne import __version__ as current
    steps = []

    async def fake_step(label, *cmd, cwd=None, timeout=600):
        steps.append(cmd[:2] if cmd[0] == "git" else ("pip",))
        if cmd[:2] == ("git", "show"):
            return True, f'__version__ = "{remote or current}"'
        if cmd[:2] == ("git", "log"):
            return True, "v9.0.0: fitur baru\nv8.9.9: perbaikan"
        if cmd[:2] == ("git", "pull"):
            return pull_ok, "" if pull_ok else "error: local changes would be overwritten"
        return True, ""

    async def no_sleep(*a):
        return None
    monkeypatch.setattr(C, "_run_step", fake_step)
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    monkeypatch.setattr(C, "_installed_version", lambda: remote)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", ""))
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    restart = asyncio.run(C._node_cli_update())
    return steps, re.sub(r"\x1b\[[0-9;]*m", "", "".join(out)), restart


def test_node_cli_update_new_version_restarts(monkeypatch):
    from syne import __version__ as current
    steps, text, restart = _fake_update(monkeypatch, "9.0.0")
    assert restart is True
    # Telegram-like: three short lines, no commit list
    assert "Checking for updates..." in text
    assert f"Updating v{current} → v9.0.0..." in text
    assert "✓ Updated to v9.0.0, restarting..." in text
    assert "fitur baru" not in text
    assert ("git", "pull") in steps and ("pip",) in steps
    assert ("git", "log") not in steps


def test_node_cli_update_same_version_stays(monkeypatch):
    from syne import __version__ as current
    steps, text, restart = _fake_update(monkeypatch, current)
    assert restart is False and f"✓ Already up to date (v{current})" in text
    assert ("git", "pull") not in steps


def test_node_cli_update_pull_failure(monkeypatch):
    steps, text, restart = _fake_update(monkeypatch, "9.0.0", pull_ok=False)
    assert restart is False and "✗ Git pull failed" in text and "local changes" in text
    assert ("pip",) not in steps


def test_node_cli_update_lines_clear_leftovers(monkeypatch):
    # every line clears the row first, so old text never shows through
    import asyncio, subprocess
    out = []

    async def fake_step(label, *cmd, cwd=None, timeout=600):
        assert label == "Working…"   # the separator does not repeat the text
        return True, '__version__ = "9.0.0"' if cmd[:2] == ("git", "show") else ""

    async def no_sleep(*a):
        return None
    monkeypatch.setattr(C, "_run_step", fake_step)
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    monkeypatch.setattr(C, "_installed_version", lambda: "9.0.0")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", ""))
    monkeypatch.setattr(C, "_write", out.append)
    asyncio.run(C._node_cli_update())
    lines = [w for w in out if w.strip()]
    assert lines and all(w.startswith("\r\033[2K") for w in lines)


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
    assert C._input_row == 30 and C._sep_row == 20      # 9 hint rows between (/server, v1.25.16)
    out.clear()
    C._redraw_input("halo", 4)                           # hints gone: the text moves back down
    assert C._sep_row == 29 and "\033[1;1H\033[9L" in "".join(out)
