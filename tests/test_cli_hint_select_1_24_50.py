"""v1.24.50: the /command list is chosen with Up/Down; Enter runs the
chosen command (/cd is filled in to finish), Tab puts it in the input."""
import re

import pytest

from syne.channels import cli_channel as C


@pytest.fixture
def editor(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C.termios, "tcgetattr", lambda fd: [])
    monkeypatch.setattr(C.termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(C.tty, "setraw", lambda fd: None)
    monkeypatch.setattr(C.sys.stdin, "fileno", lambda: 0, raising=False)
    monkeypatch.setattr(C, "_SLASH_COMMANDS", list(C._REMOTE_SLASH_COMMANDS))
    monkeypatch.setattr(C, "_term_rows", 30)
    monkeypatch.setattr(C, "_term_cols", 100)
    monkeypatch.setattr(C, "_sr_end", 28)
    monkeypatch.setattr(C, "_sep_row", 29)
    monkeypatch.setattr(C, "_input_row", 30)
    monkeypatch.setattr(C, "_hint_sel", 0)
    monkeypatch.setattr(C, "_hint_last", [])

    def run(*keys):
        seq = iter(keys)
        monkeypatch.setattr(C, "_read_key", lambda fd: next(seq))
        return C._blocking_read_line([])
    run.out = out
    return run


def _chars(text):
    return [("char", ch) for ch in text]


def test_enter_runs_chosen_command(editor):
    # "/" then Down twice: /help -> /new -> /cd ... list order of _REMOTE_SLASH_COMMANDS
    got = editor(*_chars("/"), ("down", ""), ("down", ""), ("down", ""), ("enter", ""))
    assert got == C._REMOTE_SLASH_COMMANDS[3]          # /copy


def test_up_wraps_to_last(editor):
    got = editor(*_chars("/"), ("up", ""), ("enter", ""))
    assert got == C._REMOTE_SLASH_COMMANDS[-1]         # /exit


def test_enter_without_arrows_takes_first_match(editor):
    assert editor(*_chars("/up"), ("enter", "")) == "/update"


def test_cd_is_filled_in_not_run(editor):
    got = editor(*_chars("/c"), ("enter", ""), *_chars("~/x"), ("enter", ""))
    assert got == "/cd ~/x"


def test_exact_command_runs_as_typed(editor):
    assert editor(*_chars("/cost"), ("enter", "")) == "/cost"
    assert editor(*_chars("/cd"), ("enter", "")) == "/cd"


def test_tab_puts_chosen_in_input(editor):
    got = editor(*_chars("/"), ("down", ""), ("tab", ""), ("enter", ""))
    assert got == "/new"


def test_unknown_command_unchanged(editor):
    assert editor(*_chars("/zzz"), ("enter", "")) == "/zzz"


def test_arrows_still_walk_history_without_list(editor, monkeypatch):
    seq = iter([("up", ""), ("enter", "")])
    monkeypatch.setattr(C, "_read_key", lambda fd: next(seq))
    assert C._blocking_read_line(["halo"]) == "halo"


def test_chosen_row_is_marked(editor):
    editor(*_chars("/"), ("down", ""), ("enter", ""))
    marked = [w for w in editor.out if C._HINT_SEL in w]
    assert not any("\033[7m" in w for w in editor.out)   # no white inverted bar
    assert marked and "› /new" in re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", marked[-1])
