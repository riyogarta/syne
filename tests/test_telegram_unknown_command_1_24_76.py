"""v1.24.76: an unregistered slash command reaches the text handler."""
import re
from pathlib import Path

SRC = (Path(__file__).resolve().parent.parent
       / "syne/communication/telegram.py").read_text()


def _lines():
    return SRC.splitlines()


def test_catch_all_exists():
    assert ("MessageHandler(filters.TEXT & filters.COMMAND, self._handle_message)"
            in SRC)


def test_catch_all_comes_after_every_command_and_location_handler():
    lines = _lines()
    catch = [i for i, l in enumerate(lines)
             if "MessageHandler(filters.TEXT & filters.COMMAND" in l]
    assert len(catch) == 1
    cmd = [i for i, l in enumerate(lines)
           if re.search(r"add_handler\(CommandHandler\(", l)]
    loc = [i for i, l in enumerate(lines) if "self._handle_location))" in l]
    assert cmd and loc
    assert catch[0] > max(cmd)
    assert catch[0] > max(loc)


def test_catch_all_in_default_group():
    line = next(l for l in _lines()
                if "MessageHandler(filters.TEXT & filters.COMMAND" in l)
    assert "group=" not in line


def test_plain_text_handler_unchanged():
    assert ("MessageHandler(filters.TEXT & ~filters.COMMAND, self._handle_message)"
            in SRC)
