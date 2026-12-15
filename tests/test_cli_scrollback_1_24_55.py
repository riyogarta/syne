"""v1.24.55: the conversation fills the screen from the top and goes on
where it stopped, so no blank stretches end up in the scrollback; the
cursor stays hidden across the self-restart after /update."""
import inspect

from syne.channels import cli_channel as C


def _cap(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    return out


def test_setup_screen_starts_at_top_cursor_hidden(monkeypatch):
    out = _cap(monkeypatch)
    monkeypatch.setattr(C, "_term_height", lambda: 20)
    monkeypatch.setattr(C, "_term_width", lambda: 60)
    C._setup_screen()
    text = "".join(out)
    assert "\033[?25l" in text and text.endswith("\033[1;1H")
    assert C._out_row == 1


def test_to_output_goes_to_noted_row(monkeypatch):
    out = _cap(monkeypatch)
    monkeypatch.setattr(C, "_sr_end", 18)
    monkeypatch.setattr(C, "_out_row", 5)
    C._to_output()
    monkeypatch.setattr(C, "_out_row", None)
    C._to_output()
    assert out == ["\033[5;1H", "\033[18;1H"]


def test_hints_do_not_scroll_short_conversation(monkeypatch):
    out = _cap(monkeypatch)
    monkeypatch.setattr(C, "_sr_end", 18)
    monkeypatch.setattr(C, "_out_row", 5)
    C._set_region_bottom(10)                 # hints appear
    assert "\n" not in "".join(out) and C._out_row == 5
    out.clear()
    C._set_region_bottom(18)                 # they go: rows cleared, no insert
    text = "".join(out)
    import re
    assert not re.search(r"\x1b\[\d+L", text)       # no blank lines inserted at the top
    assert all(f"\033[{r};1H\033[2K" in text for r in range(11, 19))
    assert C._out_row == 5


def test_hints_scroll_only_what_is_needed(monkeypatch):
    out = _cap(monkeypatch)
    monkeypatch.setattr(C, "_sr_end", 18)
    monkeypatch.setattr(C, "_out_row", 17)
    C._set_region_bottom(12)
    assert "".join(out).count("\n") == 5 and C._out_row == 12


def test_unknown_row_keeps_old_behaviour(monkeypatch):
    out = _cap(monkeypatch)
    monkeypatch.setattr(C, "_sr_end", 18)
    monkeypatch.setattr(C, "_out_row", None)
    C._set_region_bottom(12)
    assert "".join(out).count("\n") == 6


def test_note_output_row_ignores_prompt_area(monkeypatch):
    monkeypatch.setattr(C, "_sr_end", 18)
    monkeypatch.setattr(C, "_out_row", 3)
    monkeypatch.setattr(C, "_cursor_row", lambda: 20)
    C._note_output_row()
    assert C._out_row == 3
    monkeypatch.setattr(C, "_cursor_row", lambda: 9)
    C._note_output_row()
    assert C._out_row == 9


def test_typeahead_is_read_first(monkeypatch):
    monkeypatch.setattr(C, "_typeahead", b"ab")
    assert C._in_ready(0, 0) is True
    assert C._in_read(0, 1) == b"a" and C._in_read(0, 5) == b"b"
    assert C._typeahead == b""


def test_restart_keeps_cursor_hidden():
    src = inspect.getsource(C.run_cli)
    i = src.index("if restart_cli:\n            # the screen stays")
    assert "?25h" not in src[i:src.index("else:", i)]
    assert "atexit.register" in src
