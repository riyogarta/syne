"""v1.25.21: syne cli sets its scroll region again after a window resize."""
import inspect

from syne.channels import cli_channel as c


def _run(monkeypatch, rows, cols, at_prompt):
    out = []
    monkeypatch.setattr(c, "_write", lambda t: out.append(t))
    monkeypatch.setattr(c, "_term_height", lambda: rows)
    monkeypatch.setattr(c, "_term_width", lambda: cols)
    monkeypatch.setattr(c, "_at_prompt", at_prompt)
    monkeypatch.setattr(c, "_server_mode", False)
    monkeypatch.setattr(c, "_term_rows", 40)
    monkeypatch.setattr(c, "_term_cols", 80)
    monkeypatch.setattr(c, "_sr_end", 38)
    monkeypatch.setattr(c, "_sep_row", 39)
    monkeypatch.setattr(c, "_input_row", 40)
    monkeypatch.setattr(c, "_out_row", 35)
    monkeypatch.setattr(c, "_prev_editor_height", 3)
    monkeypatch.setattr(c, "_footer_left", "")
    monkeypatch.setattr(c, "_footer_right", "")
    c._on_resize()
    return "".join(out)


def test_smaller_window_sets_region_again(monkeypatch):
    s = _run(monkeypatch, 30, 100, False)
    assert (c._term_rows, c._term_cols) == (30, 100)
    assert (c._sr_end, c._sep_row, c._input_row) == (28, 29, 30)
    assert "\033[1;28r" in s
    assert c._out_row == 28
    assert "\033[29;1H" in s
    assert s.endswith("\033[28;1H\n")
    assert c._prev_editor_height == 1


def test_bigger_window_at_prompt_draws_prompt(monkeypatch):
    s = _run(monkeypatch, 50, 120, True)
    assert "\033[1;48r" in s
    assert "\033[50;1H\033[2K" + c._prompt() in s
    assert s.endswith(f"\033[50;{c._pw() + 1}H")


def test_bigger_window_while_answering_keeps_cursor(monkeypatch):
    s = _run(monkeypatch, 50, 120, False)
    assert s.endswith("\0338")


def test_tiny_window_ignored(monkeypatch):
    assert _run(monkeypatch, 3, 80, False) == ""
    assert c._sr_end == 38


def test_handler_registered():
    src = inspect.getsource(c.run_cli)
    assert "add_signal_handler(signal.SIGWINCH, _on_resize)" in src
