"""v1.24.62: the suggestion lists (/, @, /cd) scroll. The rows shown follow
the chosen one and a grey line tells how many are above and below; "@"
keeps 100 matches, "/cd" and "/" have no limit."""
import pytest

from syne.channels import cli_channel as C


@pytest.fixture
def screen(monkeypatch, tmp_path):
    for i in range(30):
        (tmp_path / f"d{i:02d}").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(C, "_remote_cli", True)
    C._project_cache.clear()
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
    monkeypatch.setattr(C, "_hint_top", 0)
    monkeypatch.setattr(C, "_hint_moved", False)
    return out


def _show(out, buf, sel):
    C._redraw_input(buf, len(buf))      # the list becomes the current one
    C._hint_sel = sel
    out.clear()
    C._redraw_input(buf, len(buf))
    return "".join(out)


def test_cd_lists_every_folder(screen):
    assert len(C._cd_choices("/cd ", 4)) == 30


def test_window_follows_chosen(screen):
    text = _show(screen, "/cd ", 12)
    assert "› d12/" in text
    assert "d03/" in text and "d02/" not in text and "d13/" not in text
    assert "↑ 3 more" in text and "↓ 17 more" in text


def test_window_back_to_top_on_wrap(screen):
    _show(screen, "/cd ", 12)
    C._hint_sel = 0
    screen.clear()
    C._redraw_input("/cd ", 4)
    text = "".join(screen)
    assert "› d00/" in text and "↑" not in text and "↓ 20 more" in text


def test_short_list_has_no_more_line(screen):
    assert "more" not in _show(screen, "/cd d0", 0)


def test_arrows_reach_rows_beyond_screen(screen, monkeypatch):
    keys = iter([("char", c) for c in "/cd "] + [("down", "")] * 12 + [("enter", ""), ("enter", "")])
    monkeypatch.setattr(C, "_read_key", lambda fd: next(keys))
    assert C._blocking_read_line([]) == "/cd d12/"


def test_slash_list_not_cut(screen, monkeypatch):
    monkeypatch.setattr(C, "_term_rows", 9)
    assert len(C._command_hints("/")) > 3
    assert C._slash_hints("/") == C._command_hints("/")


def test_mention_keeps_100(screen, tmp_path):
    for i in range(150):
        (tmp_path / f"f{i:03d}.txt").write_text("")
    C._project_cache.clear()
    assert len(C._path_suggestions("f", str(tmp_path))) == 100
    text = _show(screen, "@f", 0)
    assert "↓ 90 more" in text and "over 100 matches, type more to narrow" in text
