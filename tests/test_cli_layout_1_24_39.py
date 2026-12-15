"""v1.24.39: CLI layout — answer marker, list end after a blank line."""
import re

from syne.channels import cli_channel as C


def _render(monkeypatch, text, width=80):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_term_cols", width)
    C._mark_answer_block()
    md = C._MarkdownStream()
    md.feed(text)
    md.flush()
    return re.sub(r"\x1b\[[0-9;]*m", "", "".join(out)).split("\n")


def test_paragraph_after_list_back_at_base_indent(monkeypatch):
    lines = _render(monkeypatch, "Intro.\n\n- satu\n- dua\n\nPenutup di sini.\n")
    assert lines[0] == "● Intro."
    assert "  • satu" in lines and "  • dua" in lines
    assert "  Penutup di sini." in lines          # not "    Penutup..."


def test_indented_continuation_stays_in_list(monkeypatch):
    lines = _render(monkeypatch, "- item\n\n  lanjutan item\n")
    assert "    lanjutan item" in lines


def test_marker_once_per_block(monkeypatch):
    lines = _render(monkeypatch, "Satu.\nDua.\n")
    assert lines[0] == "● Satu." and lines[1] == "  Dua."


def test_tool_box_starts_new_block_and_shell_label(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_term_width", lambda: 80)
    monkeypatch.setattr(C, "_last_tool_key", "")
    C._answer_mark_pending = False
    C._format_tool_activity("shell", {"command": "ls -la"}, "total 8")
    assert C._answer_mark_pending is True
    assert "$ ls -la" in re.sub(r"\x1b\[[0-9;]*m", "", "".join(out))


def test_user_message_gets_prompt_mark():
    import inspect
    src = inspect.getsource(C.run_cli)
    assert '_mark = f"{_DIM}>{_RESET} " if _i == 0 else "  "' in src
