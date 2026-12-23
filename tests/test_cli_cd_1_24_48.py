"""v1.24.48: /cd in the node CLI moves to another folder and its
conversation; command hints show a readable description."""
import inspect
import os
import re

from syne.channels import cli_channel as C


def test_cd_target(tmp_path):
    home = os.path.expanduser("~")
    assert C._cd_target("", "/x") == home
    assert C._cd_target("~/a", "/x") == os.path.join(home, "a")
    assert C._cd_target("sub", "/x/y") == "/x/y/sub"
    assert C._cd_target("..", "/x/y") == "/x"
    assert C._cd_target("/abs/p/", "/x") == "/abs/p"
    assert C._cd_target('"my dir"', "/x") == "/x/my dir"


def test_complete_dir(tmp_path, monkeypatch):
    (tmp_path / "proyek-a").mkdir()
    (tmp_path / "proyek-b").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "file.txt").write_text("x")
    monkeypatch.chdir(tmp_path)
    assert C._complete_dir("/cd d") == "/cd docs/"
    assert C._complete_dir("/cd pro") == "/cd proyek-"
    assert C._complete_dir("/cd fi") == "/cd fi"            # files are not offered
    assert C._complete_dir("/cd .h") == "/cd .hidden/"
    assert C._complete_dir("/cd zzz") == "/cd zzz"
    assert C._complete_dir(f"/cd {tmp_path}/do") == f"/cd {tmp_path}/docs/"


def test_short_path():
    home = os.path.expanduser("~")
    assert C._short_path(home) == "~"
    assert C._short_path(os.path.join(home, "a")) == "~/a"
    assert C._short_path("/etc") == "/etc"


def test_cd_listed_and_described():
    assert "/cd" in C._REMOTE_SLASH_COMMANDS
    assert "folder" in C._COMMAND_HINTS["/cd"]
    help_src = inspect.getsource(C.run_cli)
    assert "/cd      — Move to another folder" in help_src


def test_cd_handler_switches_session():
    src = inspect.getsource(C.run_cli)
    i = src.index('elif cmd_word == "/cd":')
    block = src[i:i + 2200]
    for part in ("_cd_target(user_input[3:], cwd)", "os.path.isdir(target)", "os.chdir(target)",
                 "cwd = target", "_setup_screen()", "_remote_header(node_client.server_meta, cwd)",
                 "_history.clear()", "node_client.fetch_history(cwd=cwd)", "_render_history("):
        assert part in block, part
    # chat messages use the same cwd variable, so they go to the new folder's session
    assert "await node_client.send_message(outgoing, cwd=cwd, attachments=files, server=_server_mode)" in src


def test_header_shows_folder(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    C._remote_header({"agent_name": "Molt", "model": "m", "version": ""},
                     os.path.join(os.path.expanduser("~"), "proyek"))
    text = re.sub(r"\x1b\[[0-9;]*m", "", "".join(out))
    assert "Folder: ~/proyek" in text


def test_hint_description_not_dim(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_write", out.append)
    monkeypatch.setattr(C, "_SLASH_COMMANDS", list(C._REMOTE_SLASH_COMMANDS))
    monkeypatch.setattr(C, "_term_rows", 30)
    monkeypatch.setattr(C, "_term_cols", 100)
    monkeypatch.setattr(C, "_sr_end", 28)
    monkeypatch.setattr(C, "_sep_row", 29)
    monkeypatch.setattr(C, "_input_row", 30)
    C._redraw_input("/cd", 3)
    row = next(w for w in out if "/cd" in w and "folder" in w)
    assert C._DIM not in row
    assert re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", row).startswith("  /cd  Move to another folder")
