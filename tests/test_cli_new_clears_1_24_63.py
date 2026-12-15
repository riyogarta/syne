"""v1.24.63: /new in the node CLI looks like starting the CLI again: the
screen is cleared and shows only the header."""
import inspect

from syne.channels import cli_channel as C


def _new_branch():
    src = inspect.getsource(C.run_cli)
    start = src.index('elif cmd_word == "/new":')
    return src[start:src.index("continue", start)]


def test_new_clears_screen_and_shows_header():
    b = _new_branch()
    assert 'node_client.send_message("/new", cwd=cwd)' in b
    assert b.index("send_message") < b.index("_setup_screen()") < b.index("_remote_header(")


def test_new_keeps_nothing_of_old_conversation():
    b = _new_branch()
    for part in ("_history.clear()", "_pending_terminal.clear()", '_last_answer"] = ""',
                 "_session_usage.total_in = _session_usage.total_out = 0"):
        assert part in b


def test_new_adds_no_extra_line():
    assert "New conversation" not in _new_branch()
