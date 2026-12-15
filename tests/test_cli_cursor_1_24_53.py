"""v1.24.53: the cursor shows only while the user types; /update lines
always start at the first column."""
import inspect

from syne.channels import cli_channel as C


def _editor(monkeypatch, keys):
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
    seq = iter(keys)
    monkeypatch.setattr(C, "_read_key", lambda fd: next(seq))
    return out


def test_cursor_shown_while_typing_hidden_after_enter(monkeypatch):
    out = _editor(monkeypatch, [("char", "a"), ("enter", "")])
    assert C._blocking_read_line([]) == "a"
    text = "".join(out)
    assert text.index("\033[?25h") < text.rindex("\033[?25l")


def test_cursor_back_on_exit_and_input_prompts():
    src = inspect.getsource(C.run_cli)
    assert '_write("\\033[?25h\\033[r")' in src
    assert "(y/a/n): \\033[?25h" in src


def test_update_lines_start_at_column_one():
    src = inspect.getsource(C._node_cli_update)
    assert '_out(f"\\r\\033[2K  {text}\\n")' in src


import pytest


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    for d in ("kuliah", "kuliah/cnn", "kuliah/kopi", "kode", "my docs", "__pycache__"):
        (tmp_path / d).mkdir()
    (tmp_path / "kuliah" / "file.txt").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(C, "_remote_cli", True)
    monkeypatch.setattr(C, "_hint_sel", 0)
    monkeypatch.setattr(C, "_hint_last", [])
    monkeypatch.setattr(C, "_hint_moved", False)
    return tmp_path


def test_cd_choices_folders_only(dirs):
    assert C._cd_choices("/cd k", 5) == ["kode/", "kuliah/"]
    assert C._cd_choices("/cd kuliah/", 11) == ["kuliah/cnn/", "kuliah/kopi/"]
    assert "__pycache__/" not in C._cd_choices("/cd ", 4)
    assert C._cd_choices("/cd k", 2) == []           # cursor not at the end
    assert C._cd_choices("/copy k", 7) == []


def test_insert_cd():
    assert C._insert_cd("kuliah/") == "/cd kuliah/"
    assert C._insert_cd("my docs/") == '/cd "my docs/"'


def _chars(t):
    return [("char", c) for c in t]


def test_cd_enter_fills_then_runs(dirs, monkeypatch):
    out = _editor(monkeypatch, [*_chars("/cd kul"), ("enter", ""), ("down", ""),
                                ("enter", ""), ("enter", "")])
    monkeypatch.setattr(C, "_hint_moved", False)
    got = C._blocking_read_line([])
    assert got == "/cd kuliah/kopi/"


def test_cd_enter_runs_existing_folder(dirs, monkeypatch):
    _editor(monkeypatch, [*_chars("/cd kode"), ("enter", "")])
    assert C._blocking_read_line([]) == "/cd kode"


def test_cd_tab_fills(dirs, monkeypatch):
    _editor(monkeypatch, [*_chars("/cd ku"), ("tab", ""), ("ctrl-u", ""), *_chars("x"), ("enter", "")])
    assert C._blocking_read_line([]) == "x"


import asyncio
import inspect as _inspect


def test_version_tuple_compares_numbers():
    assert C._version_tuple("1.24.10") > C._version_tuple("1.24.9")
    assert C._version_tuple("1.25.00") > C._version_tuple("1.24.99")


def _fake_git(monkeypatch, remote, fetch_ok=True):
    calls = []

    class P:
        def __init__(self, args):
            self.args = args
            self.returncode = 0 if (fetch_ok or "fetch" not in args) else 1

        async def communicate(self):
            if "show" in self.args:
                return f'__version__ = "{remote}"\n'.encode(), b""
            return b"", b""

    async def fake_exec(*args, **kw):
        calls.append(args)
        return P(args)
    monkeypatch.setattr(C.asyncio, "create_subprocess_exec", fake_exec)
    return calls


def test_check_reports_newer(monkeypatch):
    import syne
    monkeypatch.setattr(syne, "__version__", "1.24.53")
    _fake_git(monkeypatch, "1.24.54")
    assert asyncio.run(C._check_node_update()) == "1.24.54"


def test_check_quiet_when_same_older_or_offline(monkeypatch):
    import syne
    monkeypatch.setattr(syne, "__version__", "1.24.53")
    _fake_git(monkeypatch, "1.24.53")
    assert asyncio.run(C._check_node_update()) == ""
    _fake_git(monkeypatch, "1.24.40")
    assert asyncio.run(C._check_node_update()) == ""
    _fake_git(monkeypatch, "1.24.60", fetch_ok=False)
    assert asyncio.run(C._check_node_update()) == ""


def test_notice_line(monkeypatch):
    import syne
    monkeypatch.setattr(syne, "__version__", "1.24.53")
    line = C._update_notice_line("1.24.54")
    assert "Update available: v1.24.53 → v1.24.54" in line and "/update" in line


def test_cli_starts_check_in_node_mode():
    src = _inspect.getsource(C.run_cli)
    assert "_update_check = asyncio.create_task(_no_update() if restarted else _check_node_update())" in src
    assert src.index("_update_check = asyncio.create_task") < src.index("node_client.fetch_history(cwd=cwd)")


def _tool_box(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_term_width", lambda: 60)
    monkeypatch.setattr(C, "_last_tool_key", "")
    C._format_tool_activity("shell", {"command": "ls"}, "a b")
    return out


def test_first_tool_box_after_message_has_no_extra_gap(monkeypatch):
    # v1.24.54: the echo already leaves a blank line
    monkeypatch.setattr(C, "_after_echo", True)
    out = _tool_box(monkeypatch)
    assert not out[0].startswith("\n")
    assert C._after_echo is False


def test_later_tool_boxes_keep_their_gap(monkeypatch):
    monkeypatch.setattr(C, "_after_echo", False)
    assert _tool_box(monkeypatch)[0].startswith("\n")


def test_text_before_tool_clears_flag(monkeypatch):
    monkeypatch.setattr(C, "_after_echo", True)
    C._lead(C._BASE_INDENT)
    assert C._after_echo is False


def test_echo_sets_flag():
    src = _inspect.getsource(C.run_cli)
    assert 'globals()["_after_echo"] = True' in src
    assert '_clear_echo_gap(); _write(f"  {_DIM_ITALIC}Thinking...' in src
