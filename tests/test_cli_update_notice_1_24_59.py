"""v1.24.59: the update notice comes the moment the check is done, also
while you type (a slow GitHub fetch missed the 3 s wait)."""
import inspect

from syne.channels import cli_channel as C


def test_notice_written_once_at_output_row(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_sr_end", 20)
    monkeypatch.setattr(C, "_out_row", 7)
    C._notice_at_prompt("  hello\n\n")
    assert out == ["\0337\033[7;1H\033[2K  hello\n\n\0338"]
    assert C._out_row == 9


def test_notice_at_bottom_stays_in_area(monkeypatch):
    monkeypatch.setattr(C, "_write", lambda t: None)
    monkeypatch.setattr(C, "_sr_end", 20)
    monkeypatch.setattr(C, "_out_row", 20)
    C._notice_at_prompt("  hello\n\n")
    assert C._out_row == 20


def test_no_wait_and_callback_at_prompt():
    src = inspect.getsource(C.run_cli)
    assert "timeout=3" not in src
    assert "_update_check.add_done_callback(_update_done)" in src
    assert 'globals()["_at_prompt"] = True' in src


def test_notice_fits_one_line():
    import syne
    line = C._update_notice_line("1.24.99")
    assert "/update" in line and len(C._REC_ANSI.sub("", line)) < 60
