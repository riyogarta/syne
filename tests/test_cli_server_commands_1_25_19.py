"""v1.25.19: in syne cli server mode the only /command is /exit."""
import inspect

from syne.channels import cli_channel as cli


def test_server_mode_lists_only_exit(monkeypatch):
    monkeypatch.setattr(cli, "_server_mode", True)
    assert cli._commands() == ["/exit"]
    assert cli._command_hints("/") == ["/exit"]
    assert cli._command_hints("/n") == []
    assert cli._cmd_hint("/exit") == "Back to this machine"


def test_laptop_mode_lists_all(monkeypatch):
    monkeypatch.setattr(cli, "_server_mode", False)
    assert cli._commands() is cli._SLASH_COMMANDS
    assert cli._cmd_hint("/exit") == cli._COMMAND_HINTS["/exit"]


def test_tab_and_rows_use_mode_list():
    src = inspect.getsource(cli)
    assert "for c in _SLASH_COMMANDS if c.startswith" not in src
    assert '_COMMAND_HINTS.get(c, ""' not in src


def test_other_commands_refused_before_running():
    src = inspect.getsource(cli)
    i = src.index("{_SERVER_ONLY_EXIT}")
    assert src.index('if cmd_word in ("/exit", "/quit", "/q"):') < i
    assert i < src.index('if cmd_word == "/help":')
