"""v1.24.51: the node install brings a clipboard tool; Ctrl+V without one
says what to install instead of doing nothing."""
import re
from pathlib import Path

from syne.channels import cli_channel as C

ROOT = Path(__file__).resolve().parent.parent


def test_installer_adds_clipboard_tool_for_nodes():
    s = (ROOT / "install.sh").read_text()
    i = s.index("# ── 4b. Clipboard tool for the node CLI")
    block = s[i:s.index("# ── 5. Create venv")]
    assert '[ "$INSTALL_MODE" = "node" ]' in block
    assert 'CLIP_PKG="wl-clipboard"' in block and 'CLIP_PKG="xclip"' in block
    assert "WAYLAND_DISPLAY" in block and "DISPLAY" in block
    assert "Could not install" in block          # not fatal under set -e


def test_pillow_is_a_dependency():
    assert '"Pillow>=10.0"' in (ROOT / "pyproject.toml").read_text()


def test_tool_missing(monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "which", lambda n: None)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert C._clipboard_tool_missing() == "xclip"
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert C._clipboard_tool_missing() == "wl-clipboard"
    monkeypatch.setattr(shutil, "which", lambda n: "/usr/bin/xclip" if n == "xclip" else None)
    assert C._clipboard_tool_missing() == ""


def test_ctrl_v_without_tool_says_so_once(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C.termios, "tcgetattr", lambda fd: [])
    monkeypatch.setattr(C.termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(C.tty, "setraw", lambda fd: None)
    monkeypatch.setattr(C.sys.stdin, "fileno", lambda: 0, raising=False)
    monkeypatch.setattr(C, "_term_rows", 30)
    monkeypatch.setattr(C, "_term_cols", 100)
    monkeypatch.setattr(C, "_sr_end", 28)
    monkeypatch.setattr(C, "_sep_row", 29)
    monkeypatch.setattr(C, "_input_row", 30)
    monkeypatch.setattr(C, "_clip_hint_shown", False)
    monkeypatch.setattr(C, "_clipboard_tool_missing", lambda: "xclip")
    keys = iter([("paste", ""), ("paste", ""), ("char", "a"), ("enter", "")])
    monkeypatch.setattr(C, "_read_key", lambda fd: next(keys))
    assert C._blocking_read_line([]) == "a"
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", "".join(out))
    assert text.count("Ctrl+V needs a clipboard tool: sudo apt install xclip") == 1
