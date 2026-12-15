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
