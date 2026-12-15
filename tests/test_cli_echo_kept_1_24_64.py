"""v1.24.64: the answer goes below the user's message, not over it, when
the screen is not full yet (after /new or in a new folder)."""
import inspect

from syne.channels import cli_channel as C


def _echo_part():
    src = inspect.getsource(C.run_cli)
    start = src.index("# Echo user message in scroll region")
    return src[start:src.index('# ── "!" runs a command', start)]


def test_output_row_moves_past_the_message_before_output_goes_on():
    part = _echo_part()
    moved = part.index('globals()["_out_row"] = min(_echo_row + len(_user_lines) + 2, _sr_end)')
    assert moved < part.index("_note_output_row()") < part.rindex("_to_output()")
    assert moved > part.index('_write("\\n\\n")')
