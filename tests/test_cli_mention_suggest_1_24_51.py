"""v1.24.51: "@" shows matching files and folders as you type (like Claude
Code), chosen with the arrows, put in with Enter or Tab; the "!" and "@"
explanations are dark grey."""
import re
import subprocess

import pytest

from syne.channels import cli_channel as C


@pytest.fixture
def proj(tmp_path, monkeypatch):
    (tmp_path / "syne").mkdir()
    (tmp_path / "syne" / "agent.py").write_text("")
    (tmp_path / "syne" / "subagent.py").write_text("")
    (tmp_path / "syne" / "__pycache__").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_agent.py").write_text("")
    (tmp_path / "README.md").write_text("")
    (tmp_path / "my notes.md").write_text("")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "agent.js").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(C, "_remote_cli", True)
    C._project_cache.clear()
    return tmp_path


def test_project_files_walk_skips_build_dirs(proj):
    files = C._project_files(str(proj))
    assert "syne/agent.py" in files and "syne/" in files and "tests/" in files
    assert not any("node_modules" in f or "__pycache__" in f for f in files)


def test_project_files_uses_git_ignore(proj):
    subprocess.run(["git", "init", "-q", str(proj)], check=True)
    (proj / ".gitignore").write_text("README.md\n")
    C._project_cache.clear()
    files = C._project_files(str(proj))
    assert "README.md" not in files and "syne/agent.py" in files


def test_suggestions_rank_name_first(proj):
    got = C._path_suggestions("agent", str(proj))
    assert got[0] == "syne/agent.py"
    assert got.index("syne/subagent.py") > 0 and "tests/test_agent.py" in got


def test_suggestions_empty_lists_top_level_folders_first(proj):
    got = C._path_suggestions("", str(proj))
    assert got[:2] == ["syne/", "tests/"]


def test_suggestions_inside_folder(proj):
    assert C._path_suggestions("syne/", str(proj)) == ["syne/agent.py", "syne/subagent.py"]
    assert C._path_suggestions("syne/ag", str(proj)) == ["syne/agent.py"]


def test_mention_choices_only_at_end_of_word(proj):
    assert C._mention_choices("lihat @agent", 12)[0] == "syne/agent.py"
    assert C._mention_choices("lihat @agent", 3) == []          # cursor elsewhere
    assert C._mention_choices("email a@agent", 13) == []        # not a mention
    assert C._mention_choices("lihat @syne/agent.py ", 21) == []  # finished


def test_insert_mention():
    assert C._insert_mention("lihat @age", "syne/agent.py") == "lihat @syne/agent.py "
    assert C._insert_mention("lihat @sy", "syne/") == "lihat @syne/"
    assert C._insert_mention("@my", "my notes.md") == '@"my notes.md" '


@pytest.fixture
def editor(monkeypatch, proj):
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
    monkeypatch.setattr(C, "_hint_sel", 0)
    monkeypatch.setattr(C, "_hint_last", [])

    def run(*keys):
        seq = iter(keys)
        monkeypatch.setattr(C, "_read_key", lambda fd: next(seq))
        return C._blocking_read_line([])
    run.out = out
    return run


def _chars(t):
    return [("char", c) for c in t]


def test_enter_puts_chosen_file_then_sends(editor):
    got = editor(*_chars("cek @agent"), ("enter", ""), *_chars("ya"), ("enter", ""))
    assert got == "cek @syne/agent.py ya"


def test_arrows_choose_suggestion(editor):
    got = editor(*_chars("cek @agent"), ("down", ""), ("tab", ""), ("enter", ""))
    assert got == "cek @syne/subagent.py "


def test_folder_goes_on(editor):
    got = editor(*_chars("@sy"), ("tab", ""), *_chars("ag"), ("enter", ""), ("enter", ""))
    assert got == "@syne/agent.py "


def test_no_match_sends_as_typed(editor):
    assert editor(*_chars("cek @zzz"), ("enter", "")) == "cek @zzz"


def test_explanations_are_grey(editor):
    editor(*_chars("!"), ("ctrl-u", ""), ("enter", ""))
    rows = [w for w in editor.out if "Run a command here" in w]
    assert rows and C._HINT_GRAY in rows[-1] and C._BOLD not in rows[-1]


def test_command_hints_are_grey_too(editor, monkeypatch):
    # v1.24.52: the /command list is dark grey like "!" and "@"
    monkeypatch.setattr(C, "_SLASH_COMMANDS", list(C._REMOTE_SLASH_COMMANDS))
    editor(*_chars("/"), ("ctrl-u", ""), ("enter", ""))
    rows = [w for w in editor.out if "Update Syne on this machine" in w]
    assert rows and C._HINT_GRAY in rows[-1] and C._BOLD not in rows[-1]


def test_attachment_notes_sit_under_the_message():
    # v1.24.52: no blank line between the message and its "↳ ..." notes
    import inspect
    src = inspect.getsource(C.run_cli)
    i = src.index("if notes:")
    block = src[i:i + 500]
    assert block.index('_write("\\033[1A")') < block.index("for note in notes:")
    assert "_HINT_GRAY}⎿  {note}" in block
