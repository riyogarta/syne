"""v1.24.56: blank lines in streamed answers are held back until text
follows: whitespace between tool calls and blank lines at the start or end
of an answer no longer leave big empty stretches."""
import inspect

import pytest

from syne.channels import cli_channel as C


@pytest.fixture
def out(monkeypatch):
    o = []
    monkeypatch.setattr(C, "_write", o.append)
    monkeypatch.setattr(C, "_term_cols", 80)
    return o


def _text(o):
    return "".join(o)


def test_whitespace_only_between_tools_writes_nothing(out, monkeypatch):
    monkeypatch.setattr(C, "_answer_mark_pending", True)
    md = C._MarkdownStream()
    md.feed("\n\n\n")
    md.end_line()
    assert _text(out) == ""


def test_runs_of_blank_lines_become_one(out, monkeypatch):
    monkeypatch.setattr(C, "_answer_mark_pending", True)
    md = C._MarkdownStream()
    md.feed("\n\nSatu\n\n\n\nDua\n")
    t = _text(out)
    assert t.count("\n") == 3          # Satu \n, one blank, Dua \n
    assert t.index("Satu") < t.index("Dua")


def test_trailing_blank_dropped_before_tool(out, monkeypatch):
    monkeypatch.setattr(C, "_answer_mark_pending", True)
    md = C._MarkdownStream()
    md.feed("Saya cek.\n\n")
    md.end_line()
    assert _text(out).endswith("Saya cek.\n")


def test_partial_line_ended_before_tool(out, monkeypatch):
    monkeypatch.setattr(C, "_answer_mark_pending", True)
    md = C._MarkdownStream()
    md.feed("Sebentar")
    md.end_line()
    assert _text(out).endswith("Sebentar\n")


def test_code_block_keeps_blank_lines(out, monkeypatch):
    monkeypatch.setattr(C, "_answer_mark_pending", True)
    md = C._MarkdownStream()
    md.feed("```\na\n\n\nb\n```\n")
    assert _text(out).count("\n") >= 5


def test_remote_tool_activity_ends_line_once():
    src = inspect.getsource(C.run_cli)
    assert "_r_md.end_line()" in src


def test_inline_code_is_light_cyan():
    md = C._MarkdownStream()
    assert C._CODE in md._style_inline("pakai `master`")
    assert C._DIM_CYAN not in md._style_inline("pakai `master`")


@pytest.fixture
def editor(monkeypatch, tmp_path):
    (tmp_path / "syne").mkdir()
    (tmp_path / "syne" / "agent.py").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(C, "_write", lambda t: None)
    monkeypatch.setattr(C.termios, "tcgetattr", lambda fd: [])
    monkeypatch.setattr(C.termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(C.tty, "setraw", lambda fd: None)
    monkeypatch.setattr(C.sys.stdin, "fileno", lambda: 0, raising=False)
    monkeypatch.setattr(C, "_term_rows", 30)
    monkeypatch.setattr(C, "_term_cols", 100)
    monkeypatch.setattr(C, "_sr_end", 28)
    monkeypatch.setattr(C, "_sep_row", 29)
    monkeypatch.setattr(C, "_input_row", 30)
    monkeypatch.setattr(C, "_remote_cli", True)
    monkeypatch.setattr(C, "_SLASH_COMMANDS", list(C._REMOTE_SLASH_COMMANDS))
    C._project_cache.clear()

    def run(hist, *keys):
        it = iter(keys)
        monkeypatch.setattr(C, "_read_key", lambda fd: next(it))
        return C._blocking_read_line(list(hist))
    return run


H = ["halo", "/cd syne", "lihat @agent", "/c"]
UP, DOWN, ENTER = ("up", ""), ("down", ""), ("enter", "")


def test_history_walks_past_lookalike_entries(editor):
    assert editor(H, UP, ENTER) == "/c"
    assert editor(H, UP, UP, ENTER) == "lihat @agent"
    assert editor(H, UP, UP, UP, ENTER) == "/cd syne"
    assert editor(H, UP, UP, UP, UP, ENTER) == "halo"
    assert editor(H, UP, UP, UP, DOWN, ENTER) == "lihat @agent"


def test_edited_recall_gets_suggestions_again(editor):
    # typing after a recall: the "@" suggestion is taken by Enter again
    got = editor(["lihat @x"], UP, ("backspace", ""), *[("char", c) for c in "agent"], ENTER, ENTER)
    assert got == "lihat @syne/agent.py "
