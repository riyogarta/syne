"""v1.25.18: after /server the prompt shows [server] before anything is
typed, and after /exit it is "> " again at once."""
import inspect

from syne.channels import cli_channel as cli


def test_prompt_mark_follows_mode(monkeypatch):
    monkeypatch.setattr(cli, "_server_mode", True)
    assert "[server]" in cli._prompt()
    monkeypatch.setattr(cli, "_server_mode", False)
    assert cli._prompt() == "> "


def test_empty_prompt_uses_mode_mark():
    src = inspect.getsource(cli._blocking_read_line)
    assert "2K{_prompt()}" in src
    assert "2K> " not in src


def test_cleared_input_line_uses_mode_mark():
    src = inspect.getsource(cli)
    assert "\\033[2K> " not in src
